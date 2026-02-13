import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict, Optional, Union
import math
import numpy as np

from models.blocks.volumetric_mri_block import PatchProcessor3D


class ProgressiveResolutionProcessor(nn.Module):
    """
    Progressive resolution processing for memory efficiency when working with high-resolution MRI data.
    First processes at low resolution, then refines predictions at higher resolutions.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (24, 160, 160),
        in_channels: int = 1,
        base_filters: int = 32, 
        num_levels: int = 3,
        dropout: float = 0.2,
        features_per_level: List[int] = None,
        output_dim: int = 128,
        use_residual: bool = True
    ):
        """
        Initialize progressive resolution processor.
        
        Args:
            input_shape: Original input shape (D, H, W)
            in_channels: Number of input channels
            base_filters: Base number of filters
            num_levels: Number of resolution levels
            dropout: Dropout rate
            features_per_level: Features to extract at each level
            output_dim: Output feature dimension
            use_residual: Use residual connections
        """
        super().__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.base_filters = base_filters
        self.num_levels = num_levels
        self.dropout = dropout
        self.output_dim = output_dim
        self.use_residual = use_residual
        
        # Default features per level if not provided
        if features_per_level is None:
            self.features_per_level = [base_filters * (2 ** i) for i in range(num_levels)]
        else:
            self.features_per_level = features_per_level
        
        # Calculate shapes at each level
        self.shapes = []
        for i in range(num_levels):
            # Each level has half the resolution of the previous
            level_shape = [
                max(1, input_shape[0] // (2 ** i)),
                max(1, input_shape[1] // (2 ** i)),
                max(1, input_shape[2] // (2 ** i))
            ]
            self.shapes.append(tuple(level_shape))
        
        # Create processors for each level
        self.level_processors = nn.ModuleList()
        
        for i in range(num_levels):
            level_in_channels = in_channels
            if i > 0:
                # Add features from previous level
                level_in_channels += self.features_per_level[i-1]
            
            self.level_processors.append(
                LevelProcessor(
                    in_channels=level_in_channels,
                    out_channels=self.features_per_level[i],
                    shape=self.shapes[i],
                    use_residual=use_residual
                )
            )
        
        # Global aggregation
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # Final feature projection
        total_features = sum(self.features_per_level)
        self.feature_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(total_features, output_dim),
            nn.Dropout(dropout),
            nn.ReLU()
        )
    
    def forward(self, x):
        """
        Forward pass with progressive resolution processing.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
        
        Returns:
            Extracted features [batch_size, output_dim]
        """
        batch_size = x.size(0)
        
        # Process each level
        level_features = []
        
        for i in range(self.num_levels):
            # Downsample to current level
            if i == 0:
                # First level uses original input
                level_input = x
            else:
                # For higher levels, concatenate downsampled input with upsampled features
                downsampled_input = F.interpolate(
                    x, size=self.shapes[i], mode='trilinear', align_corners=False)
                
                # Upsample previous level features
                upsampled_features = F.interpolate(
                    level_features[i-1], size=self.shapes[i], mode='trilinear', align_corners=False)
                
                # Concatenate
                level_input = torch.cat([downsampled_input, upsampled_features], dim=1)
            
            # Process at current level
            level_output = self.level_processors[i](level_input)
            level_features.append(level_output)
        
        # Global pooling for each level
        pooled_features = []
        for features in level_features:
            pooled = self.global_pool(features)
            pooled = pooled.view(batch_size, -1)
            pooled_features.append(pooled)
        
        # Concatenate all levels
        combined = torch.cat(pooled_features, dim=1)
        
        # Final projection
        output = self.feature_projection(combined)
        
        return output


class LevelProcessor(nn.Module):
    """
    Processes MRI data at a specific resolution level.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shape: Tuple[int, int, int],
        use_residual: bool = True,
        conv_layers: int = 2
    ):
        """
        Initialize level processor.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            shape: Input shape at this level
            use_residual: Use residual connections
            conv_layers: Number of convolutional layers
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.shape = shape
        self.use_residual = use_residual
        
        # Feature extraction
        layers = []
        current_channels = in_channels
        
        for i in range(conv_layers):
            layers.append(nn.Conv3d(
                current_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm3d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            current_channels = out_channels
        
        self.features = nn.Sequential(*layers)
        
        # Residual connection if needed
        if use_residual and in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm3d(out_channels)
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x):
        """Process at current level."""
        features = self.features(x)
        
        # Apply residual connection if enabled
        if self.use_residual:
            if x.shape[1] != self.out_channels:
                residual = self.residual(x)
            else:
                residual = x
            
            output = features + residual
        else:
            output = features
        
        return output


class MRICachingProcessor(nn.Module):
    """
    Memory-efficient MRI processing that caches preprocessed features to disk.
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        cache_dir: str = "./mri_cache",
        use_disk_cache: bool = True,
        cache_capacity: int = 1000,
        preprocessing_only: bool = False
    ):
        """
        Initialize the caching processor.
        
        Args:
            feature_extractor: Network for feature extraction
            cache_dir: Directory for caching features
            use_disk_cache: Whether to use disk caching
            cache_capacity: Maximum number of samples in memory cache
            preprocessing_only: Only do preprocessing (for dataset preparation)
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.cache_dir = cache_dir
        self.use_disk_cache = use_disk_cache
        self.cache_capacity = cache_capacity
        self.preprocessing_only = preprocessing_only
        
        # Create cache directory if needed
        if use_disk_cache:
            import os
            os.makedirs(cache_dir, exist_ok=True)
        
        # In-memory cache
        self.memory_cache = {}
    
    def _get_cache_path(self, patient_id, time_point):
        """Get path for cached features."""
        import os
        return os.path.join(self.cache_dir, f"{patient_id}_{time_point}.pt")
    
    def _load_from_cache(self, patient_id, time_point):
        """Load features from cache if available."""
        # Check memory cache first
        cache_key = f"{patient_id}_{time_point}"
        if cache_key in self.memory_cache:
            return self.memory_cache[cache_key]
        
        # Then check disk cache
        if self.use_disk_cache:
            cache_path = self._get_cache_path(patient_id, time_point)
            import os
            if os.path.exists(cache_path):
                try:
                    features = torch.load(cache_path)
                    
                    # Add to memory cache
                    if len(self.memory_cache) >= self.cache_capacity:
                        # Remove oldest item if cache is full
                        oldest_key = next(iter(self.memory_cache))
                        del self.memory_cache[oldest_key]
                    
                    self.memory_cache[cache_key] = features
                    
                    return features
                except Exception as e:
                    print(f"Error loading cache for {cache_key}: {e}")
        
        return None
    
    def _save_to_cache(self, patient_id, time_point, features):
        """Save features to cache."""
        cache_key = f"{patient_id}_{time_point}"
        
        # Save to memory cache
        if len(self.memory_cache) >= self.cache_capacity:
            # Remove oldest item if cache is full
            oldest_key = next(iter(self.memory_cache))
            del self.memory_cache[oldest_key]
        
        self.memory_cache[cache_key] = features
        
        # Save to disk cache
        if self.use_disk_cache:
            cache_path = self._get_cache_path(patient_id, time_point)
            try:
                torch.save(features, cache_path)
            except Exception as e:
                print(f"Error saving cache for {cache_key}: {e}")
    
    def forward(self, x, patient_ids=None, time_points=None):
        """
        Forward pass with caching.
        
        Args:
            x: Input data [batch_size, channels, D, H, W]
            patient_ids: List of patient IDs for caching
            time_points: List of time points for caching
        
        Returns:
            Extracted features [batch_size, ...]
        """
        batch_size = x.size(0)
        
        # If no patient IDs provided, can't use cache
        if patient_ids is None or time_points is None:
            return self.feature_extractor(x)
        
        # Process each sample, using cache when possible
        batch_features = []
        
        for i in range(batch_size):
            patient_id = patient_ids[i]
            time_point = time_points[i]
            
            # Try to get from cache
            cached_features = self._load_from_cache(patient_id, time_point)
            
            if cached_features is not None:
                batch_features.append(cached_features)
            else:
                # Process this sample
                sample = x[i:i+1]
                with torch.no_grad():
                    features = self.feature_extractor(sample)
                
                # Save to cache
                self._save_to_cache(patient_id, time_point, features)
                
                batch_features.append(features)
        
        # Collate batch
        if all(isinstance(f, torch.Tensor) for f in batch_features):
            # If all are tensors, stack them
            return torch.cat(batch_features, dim=0)
        else:
            # If complex objects, return as list
            return batch_features
            

class MemoryEfficientMRIProcessor(nn.Module):
    """
    Memory-efficient MRI processing with multiple strategies:
    1. Progressive resolution processing
    2. Patch-based processing
    3. Gradient checkpointing
    4. Mixed precision training
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (24, 160, 160),
        in_channels: int = 1,
        base_filters: int = 32,
        output_dim: int = 128,
        use_progressive: bool = True,
        use_patch_based: bool = False,
        use_grad_checkpointing: bool = True,
        patch_size: Tuple[int, int, int] = (8, 64, 64),
        progressive_levels: int = 3,
        dropout: float = 0.3,
        use_mixed_precision: bool = True
    ):
        """
        Initialize memory-efficient MRI processor.
        
        Args:
            input_shape: Shape of input volumes (D, H, W)
            in_channels: Number of input channels
            base_filters: Base filter count
            output_dim: Output feature dimension
            use_progressive: Use progressive resolution processing
            use_patch_based: Use patch-based processing
            use_grad_checkpointing: Use gradient checkpointing
            patch_size: Size of patches for patch-based processing
            progressive_levels: Number of resolution levels
            dropout: Dropout rate
            use_mixed_precision: Use mixed precision for processing
        """
        super().__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.base_filters = base_filters
        self.output_dim = output_dim
        self.use_progressive = use_progressive
        self.use_patch_based = use_patch_based
        self.use_grad_checkpointing = use_grad_checkpointing
        self.patch_size = patch_size
        self.progressive_levels = progressive_levels
        self.dropout = dropout
        self.use_mixed_precision = use_mixed_precision
        
        # Create processing modules
        if use_progressive:
            self.processor = ProgressiveResolutionProcessor(
                input_shape=input_shape,
                in_channels=in_channels,
                base_filters=base_filters,
                num_levels=progressive_levels,
                dropout=dropout,
                output_dim=output_dim
            )
        elif use_patch_based:

            # Feature extractor
            self.feature_extractor = nn.Sequential(
                nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                
                nn.Conv3d(base_filters, base_filters*2, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters*2),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                
                nn.Conv3d(base_filters*2, base_filters*4, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters*4),
                nn.ReLU(inplace=True)
            )
            
            # Downscaled shape
            downscaled_shape = [
                input_shape[0] // 4,
                input_shape[1] // 4,
                input_shape[2] // 4
            ]
            
            # Patch processor
            self.patch_processor = PatchProcessor3D(
                channels=base_filters*4,
                patch_size=patch_size,
                volume_size=tuple(downscaled_shape)
            )
            
            # Global pooling
            self.global_pool = nn.AdaptiveAvgPool3d(1)
            
            # Output projection
            self.output_proj = nn.Sequential(
                nn.Flatten(),
                nn.Linear(base_filters*4, output_dim),
                nn.Dropout(dropout),
                nn.ReLU()
            )
        else:
            # Standard volumetric CNN
            self.conv_layers = nn.Sequential(
                nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                
                nn.Conv3d(base_filters, base_filters*2, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters*2),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                
                nn.Conv3d(base_filters*2, base_filters*4, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters*4),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                
                nn.Conv3d(base_filters*4, base_filters*8, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_filters*8),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d(1)
            )
            
            self.fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(base_filters*8, output_dim),
                nn.Dropout(dropout),
                nn.ReLU()
            )
    
    def _checkpoint_forward(self, module, x):
        """Forward with gradient checkpointing."""
        from torch.utils.checkpoint import checkpoint
        return checkpoint(module, x)
    
    def forward(self, x):
        """
        Forward pass with memory efficiency strategies.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
        
        Returns:
            Features [batch_size, output_dim]
        """
        # Use mixed precision if enabled
        if self.use_mixed_precision and self.training:
            with torch.cuda.amp.autocast():
                return self._forward_impl(x)
        else:
            return self._forward_impl(x)
    
    def _forward_impl(self, x):
        """Implementation of forward pass with different strategies."""
        if self.use_progressive:
            # Progressive resolution processing
            if self.use_grad_checkpointing and self.training:
                return self._checkpoint_forward(self.processor, x)
            else:
                return self.processor(x)
        
        elif self.use_patch_based:
            # Patch-based processing
            if self.use_grad_checkpointing and self.training:
                features = self._checkpoint_forward(self.feature_extractor, x)
                features = self._checkpoint_forward(self.patch_processor, features)
            else:
                features = self.feature_extractor(x)
                features = self.patch_processor(features)
            
            pooled = self.global_pool(features)
            return self.output_proj(pooled)
        
        else:
            # Standard volumetric CNN
            if self.use_grad_checkpointing and self.training:
                features = self._checkpoint_forward(self.conv_layers, x)
            else:
                features = self.conv_layers(x)
            
            return self.fc(features)