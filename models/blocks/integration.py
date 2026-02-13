import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Union

from models.blocks.enhanced_volumetric_mri import EnhancedVolumetricMRIBlock
from models.blocks.temporal_mri_block import TemporalMRIBlock


class EnhancedTemporalMRIBlock(nn.Module):
    """
    Integration layer that combines the enhanced 3D volumetric MRI analysis
    with the existing temporal MRI processing.
    
    This module provides a drop-in replacement for the existing TemporalMRIBlock
    while leveraging the advanced 3D volumetric capabilities.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        base_filters: int = 32,
        n_time_points: int = 6,
        num_slices: int = 24,
        dropout: float = 0.2,
        output_dim: int = 128,
        use_temporal_attention: bool = True,
        use_spatial_attention: bool = True,
        use_slice_attention: bool = True,
        use_time_embedding: bool = True,
        temporal_fusion: str = "transformer",  # ["recurrent", "transformer", "attention"]
        # Enhanced 3D parameters
        use_enhanced_3d: bool = True,
        volume_size: Tuple[int, int, int] = (24, 160, 160),
        use_roi_extraction: bool = True,
        use_quality_weighting: bool = True,
        use_adaptive_patches: bool = True,
        use_multi_scale: bool = True,
        # Mode selection
        mode: str = "hybrid"  # ["enhanced_only", "original_only", "hybrid", "ensemble"]
    ):
        """
        Initialize the enhanced temporal MRI block.
        
        Args:
            input_channels: Number of input channels for MRI
            base_filters: Number of base convolutional filters
            n_time_points: Number of time points in MRI data
            num_slices: Number of slices per scan
            dropout: Dropout rate
            output_dim: Output feature dimension
            use_temporal_attention: Whether to use temporal attention across time points
            use_spatial_attention: Whether to use spatial attention within slices
            use_slice_attention: Whether to use attention across slices
            use_time_embedding: Whether to embed time information
            temporal_fusion: Method for temporal fusion ("recurrent", "transformer", "attention")
            use_enhanced_3d: Whether to use enhanced 3D volumetric processing
            volume_size: Size of input volumes (D, H, W)
            use_roi_extraction: Whether to use prostate region extraction
            use_quality_weighting: Whether to use quality-based weighting
            use_adaptive_patches: Whether to use adaptive patch processing
            use_multi_scale: Whether to use multi-scale feature extraction
            mode: Integration mode ("enhanced_only", "original_only", "hybrid", "ensemble")
        """
        super().__init__()
        self.input_channels = input_channels
        self.base_filters = base_filters
        self.n_time_points = n_time_points
        self.num_slices = num_slices
        self.dropout = dropout
        self.output_dim = output_dim
        self.use_temporal_attention = use_temporal_attention
        self.use_spatial_attention = use_spatial_attention
        self.use_slice_attention = use_slice_attention
        self.use_time_embedding = use_time_embedding
        self.temporal_fusion = temporal_fusion
        self.use_enhanced_3d = use_enhanced_3d
        self.volume_size = volume_size
        self.use_roi_extraction = use_roi_extraction
        self.use_quality_weighting = use_quality_weighting
        self.use_adaptive_patches = use_adaptive_patches
        self.use_multi_scale = use_multi_scale
        self.mode = mode
        
        # Create the original temporal MRI block
        if mode in ["original_only", "hybrid", "ensemble"]:
            self.original_block = TemporalMRIBlock(
                input_channels=input_channels,
                base_filters=base_filters,
                n_time_points=n_time_points,
                num_slices=num_slices,
                dropout=dropout,
                output_dim=output_dim,
                use_temporal_attention=use_temporal_attention,
                use_spatial_attention=use_spatial_attention,
                use_slice_attention=use_slice_attention,
                use_time_embedding=use_time_embedding,
                temporal_fusion=temporal_fusion
            )
        
        # Create the enhanced volumetric MRI block
        if mode in ["enhanced_only", "hybrid", "ensemble"]:
            self.enhanced_block = EnhancedVolumetricMRIBlock(
                input_channels=input_channels,
                base_filters=base_filters,
                n_time_points=n_time_points,
                volume_size=volume_size,
                dropout=dropout,
                output_dim=output_dim,
                use_attention=use_temporal_attention,
                use_time_embedding=use_time_embedding,
                use_roi_extraction=use_roi_extraction,
                use_adaptive_patches=use_adaptive_patches,
                use_multi_scale=use_multi_scale,
                use_quality_weighting=use_quality_weighting
            )
        
        # Feature fusion for hybrid mode
        if mode == "hybrid":
            self.feature_fusion = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.LayerNorm(output_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        
        # Weighted ensemble for ensemble mode
        if mode == "ensemble":
            self.ensemble_weights = nn.Parameter(torch.ones(2) / 2)
            self.ensemble_weight_norm = nn.Softmax(dim=0)
    
    def _reshape_for_volumetric(self, images, flags=None):
        """
        Reshape 2D slice-based input to 3D volumetric format.
        
        Args:
            images: [batch_size, n_time_points, num_slices, H, W]
            flags: [batch_size, n_time_points]
        
        Returns:
            volumes: [batch_size, n_time_points, 1, D, H, W]
            flags: [batch_size, n_time_points]
        """
        batch_size, n_time_points, num_slices, height, width = images.shape
        
        # Reshape to volumetric [batch_size, n_time_points, 1, num_slices, H, W]
        volumes = images.unsqueeze(2)
        
        return volumes, flags
    
    def forward(self, images, flags, time_categories=None, time_months=None):
        """
        Process MRI data with temporal integration.
        
        Args:
            images: [batch_size, n_time_points, num_slices, H, W]
            flags: [batch_size, n_time_points] - 1 for missing, 0 for available
            time_categories: [batch_size, n_time_points] - category index for each time point
            time_months: [batch_size, n_time_points] - month value for each time point
            
        Returns:
            features: [batch_size, output_dim]
        """
        batch_size = images.size(0)
        device = images.device
        
        # Process with original 2D slice-based approach
        if self.mode in ["original_only", "hybrid", "ensemble"]:
            original_features = self.original_block(images, flags, time_categories, time_months)
        else:
            original_features = None
        
        # Process with enhanced 3D volumetric approach
        if self.mode in ["enhanced_only", "hybrid", "ensemble"]:
            # Reshape input for volumetric processing
            volumes, vol_flags = self._reshape_for_volumetric(images, flags)
            
            # Process with enhanced block
            enhanced_features = self.enhanced_block(volumes, vol_flags, time_categories)
        else:
            enhanced_features = None
        
        # Determine output based on mode
        if self.mode == "original_only":
            return original_features
        
        elif self.mode == "enhanced_only":
            return enhanced_features
        
        elif self.mode == "hybrid":
            # Concatenate and fuse features
            combined = torch.cat([original_features, enhanced_features], dim=1)
            return self.feature_fusion(combined)
        
        elif self.mode == "ensemble":
            # Apply weighted ensemble
            weights = self.ensemble_weight_norm(self.ensemble_weights)
            ensemble_output = (
                weights[0] * original_features + 
                weights[1] * enhanced_features
            )
            return ensemble_output
        
        # Fallback
        return original_features if original_features is not None else enhanced_features