import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Union
import math

from models.blocks.memory_efficient_mri import MemoryEfficientMRIProcessor
from models.blocks.prostate_roi_module import ProstateROIExtractor, ProstateFocalAttention
from models.blocks.radiomics_feature_extractor import RadiomicsFeatureExtractor


class EnhancedVolumetricMRIBlock(nn.Module):
    """
    Enhanced 3D volumetric MRI processing block designed specifically for prostate cancer detection.
    
    This module implements:
    1. True 3D convolutional networks with efficient memory management
    2. Region-of-interest extraction with prostate-focused attention
    3. Multi-sequence support for different MRI protocols (T2W, DWI, ADC)
    4. Adaptive patch-based processing for memory optimization
    5. Multi-scale feature integration
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        base_filters: int = 64,  # Increased from 32 to 64
        n_time_points: int = 6,
        volume_size: Tuple[int, int, int] = (32, 192, 192),  # (D, H, W) - Increased resolution
        dropout: float = 0.35,  # Slightly increased dropout
        output_dim: int = 256,  # Increased from 128 to 256
        use_attention: bool = True,
        use_time_embedding: bool = True,
        use_roi_extraction: bool = True,
        # Enhanced parameters
        use_multi_sequence: bool = False,
        sequences: List[str] = None,  # e.g., ["T2W", "DWI", "ADC"]
        use_adaptive_patches: bool = True,
        adaptive_patch_size: Tuple[int, int, int] = (8, 64, 64),
        max_patches_per_volume: int = 16,  # Increased from 8 to 16
        use_multi_scale: bool = True,
        use_memory_efficient: bool = True,
        use_quality_weighting: bool = True,
        use_deep_supervision: bool = True,
        # Radiomics integration
        use_radiomics: bool = True,
        radiomics_feature_dim: int = 64,
        use_texture_features: bool = True,
        use_shape_features: bool = True,
        use_margin_features: bool = True,
        use_sequence_specific_radiomics: bool = True,
        radiomics_fusion_method: str = "attention",
        # Advanced attention
        use_advanced_attention: bool = True,
        attention_heads: int = 16  # Increased from 4
    ):
        """
        Initialize the enhanced 3D volumetric MRI processing module.
        
        Args:
            input_channels: Number of input channels (1 for standard MRI)
            base_filters: Base filter count for conv layers
            n_time_points: Number of time points
            volume_size: Size of input volumes (D, H, W)
            dropout: Dropout rate
            output_dim: Output feature dimension
            use_attention: Use self-attention in the model
            use_time_embedding: Add time point embeddings
            use_roi_extraction: Use prostate region-of-interest extraction
            use_multi_sequence: Support multiple MRI sequences
            sequences: List of sequence types to process
            use_adaptive_patches: Use adaptive patch processing for memory efficiency
            adaptive_patch_size: Size of patches for adaptive processing
            max_patches_per_volume: Maximum number of patches to extract per volume
            use_multi_scale: Use multi-scale feature extraction
            use_memory_efficient: Use memory-efficient processing techniques
            use_quality_weighting: Weight features based on MRI quality assessment
            use_deep_supervision: Use deep supervision for better gradient flow
        """
        super().__init__()
        self.input_channels = input_channels
        self.base_filters = base_filters
        self.n_time_points = n_time_points
        self.volume_size = volume_size
        self.dropout = dropout
        self.output_dim = output_dim
        self.use_attention = use_attention
        self.use_time_embedding = use_time_embedding
        self.use_roi_extraction = use_roi_extraction
        self.use_multi_sequence = use_multi_sequence
        self.use_adaptive_patches = use_adaptive_patches
        self.adaptive_patch_size = adaptive_patch_size
        self.max_patches_per_volume = max_patches_per_volume
        self.use_multi_scale = use_multi_scale
        self.use_memory_efficient = use_memory_efficient
        self.use_quality_weighting = use_quality_weighting
        self.use_deep_supervision = use_deep_supervision

        # Radiomics parameters
        self.use_radiomics = use_radiomics
        self.radiomics_feature_dim = radiomics_feature_dim
        self.use_texture_features = use_texture_features
        self.use_shape_features = use_shape_features
        self.use_margin_features = use_margin_features
        self.use_sequence_specific_radiomics = use_sequence_specific_radiomics
        self.radiomics_fusion_method = radiomics_fusion_method

        # Advanced attention
        self.use_advanced_attention = use_advanced_attention
        self.attention_heads = attention_heads

        if sequences is None:
            self.sequences = ["T2W"]
        else:
            self.sequences = sequences

        # If using multi-sequence, adjust input channels
        if self.use_multi_sequence:
            self.actual_input_channels = input_channels * len(self.sequences)
        else:
            self.actual_input_channels = input_channels
        
        # Time embeddings if enabled
        if self.use_time_embedding:
            self.time_embedding = nn.Embedding(n_time_points, base_filters)
        
        # Region of interest extraction if enabled
        if self.use_roi_extraction:
            self.roi_extractor = ProstateROIExtractor(
                input_channels=self.actual_input_channels,
                base_filters=base_filters,
                num_levels=3,
                segmentation_channels=2,  # Background + Prostate
                roi_size=(volume_size[0]//2, volume_size[1]//2, volume_size[2]//2),
                use_deep_supervision=True
            )
            
            # Focal attention for extracted ROI
            self.focal_attention = ProstateFocalAttention(
                input_channels=self.actual_input_channels,
                feature_channels=base_filters,
                use_residual=True,
                use_spatial_context=True
            )
        
        # Multi-scale feature extraction
        if self.use_multi_scale:
            self.multi_scale_encoders = nn.ModuleList()
            scales = [1.0, 0.5, 0.25]
            
            for scale in scales:
                scaled_size = (
                    max(1, int(volume_size[0] * scale)),
                    max(1, int(volume_size[1] * scale)),
                    max(1, int(volume_size[2] * scale))
                )
                
                self.multi_scale_encoders.append(
                    self._create_3d_encoder(
                        in_channels=self.actual_input_channels,
                        base_filters=base_filters,
                        volume_size=scaled_size
                    )
                )
        else:
            # Standard 3D encoder
            self.encoder = self._create_3d_encoder(
                in_channels=self.actual_input_channels,
                base_filters=base_filters,
                volume_size=volume_size
            )
        
        # Memory-efficient processing
        if self.use_memory_efficient:
            self.memory_processor = MemoryEfficientMRIProcessor(
                input_shape=volume_size,
                in_channels=self.actual_input_channels,
                base_filters=base_filters,
                output_dim=output_dim,
                use_progressive=True,
                use_patch_based=self.use_adaptive_patches,
                patch_size=self.adaptive_patch_size,
                progressive_levels=3,
                dropout=dropout
            )
        
        # Adaptive patch processor
        if self.use_adaptive_patches:
            self.patch_processor = AdaptivePatchProcessor(
                in_channels=self.actual_input_channels,
                out_channels=base_filters * 4,
                patch_size=self.adaptive_patch_size,
                volume_size=volume_size,
                max_patches=self.max_patches_per_volume,
                attention_heads=4
            )
        
        # Quality assessment module
        if self.use_quality_weighting:
            self.quality_assessor = MRIQualityAssessor(
                in_channels=self.actual_input_channels,
                volume_size=volume_size
            )

        # Radiomics feature extractor if enabled
        if self.use_radiomics:
            self.radiomics_extractor = RadiomicsFeatureExtractor(
                input_channels=self.actual_input_channels,
                output_dim=self.radiomics_feature_dim,
                feature_dim=min(512, self.radiomics_feature_dim * 2),
                use_texture_features=self.use_texture_features,
                use_shape_features=self.use_shape_features,
                use_margin_features=self.use_margin_features,
                use_sequence_specific=self.use_sequence_specific_radiomics,
                dropout=dropout,
                use_auto_segmentation=self.use_roi_extraction,
                use_pyramid_features=self.use_multi_scale,
                feat_reduction_method=self.radiomics_fusion_method
            )

            # Feature fusion for combining radiomics with CNN features
            self.radiomics_fusion = nn.Sequential(
                nn.Linear(self.radiomics_feature_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

            # Gated integration
            self.radiomics_gate = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim // 2),
                nn.LayerNorm(output_dim // 2),
                nn.GELU(),
                nn.Linear(output_dim // 2, 1),
                nn.Sigmoid()
            )

        # Global spatial pooling
        self.spatial_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Final projection
        self.dropout_layer = nn.Dropout(dropout)

        # Calculate final feature dimension based on configuration
        if self.use_multi_scale:
            feature_dim = base_filters * 4 * len(scales)
        else:
            feature_dim = base_filters * 8

        self.fc = nn.Linear(feature_dim, output_dim)
        
        # Sequence-specific projection if using multi-sequence
        if self.use_multi_sequence:
            self.sequence_projections = nn.ModuleDict()
            for seq in self.sequences:
                self.sequence_projections[seq] = nn.Linear(output_dim, output_dim)
            
            # Sequence integration
            self.sequence_integration = nn.Linear(output_dim * len(self.sequences), output_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _create_3d_encoder(self, in_channels, base_filters, volume_size):
        """Create a 3D encoder network."""
        return nn.Sequential(
            # Level 1
            nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_filters, base_filters, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            
            # Level 2
            nn.Conv3d(base_filters, base_filters*2, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*2),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_filters*2, base_filters*2, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            
            # Level 3
            nn.Conv3d(base_filters*2, base_filters*4, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*4),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_filters*4, base_filters*4, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*4),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            
            # Level 4
            nn.Conv3d(base_filters*4, base_filters*8, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*8),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_filters*8, base_filters*8, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters*8),
            nn.ReLU(inplace=True)
        )
    
    def _init_weights(self):
        """Initialize model weights for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def _process_volume(self, x, time_embedding=None):
        """
        Process a single volume with the 3D encoder.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            time_embedding: Optional time embedding to add
            
        Returns:
            Features from the processed volume
        """
        batch_size = x.size(0)
        
        # Apply quality assessment if enabled
        quality_score = None
        if self.use_quality_weighting:
            quality_score = self.quality_assessor(x)
        
        # Apply ROI extraction if enabled
        roi_features = None
        if self.use_roi_extraction:
            try:
                # Extract ROI from original volume
                rois, seg_probs, roi_coords, _ = self.roi_extractor(x)
                
                # Apply focal attention to ROI
                attended_rois, attention_maps, _, _ = self.focal_attention(rois)
                
                # Process the attended ROI
                if self.use_memory_efficient:
                    roi_features = self.memory_processor(attended_rois)
                else:
                    roi_features = self.encoder(attended_rois)
                    roi_features = self.spatial_pool(roi_features)
                    roi_features = roi_features.view(batch_size, -1)
            except Exception as e:
                # If ROI extraction fails, fall back to processing the whole volume
                print(f"ROI extraction failed: {e}. Using full volume.")
                roi_features = None
        
        # Apply time embedding if provided
        if time_embedding is not None and self.use_time_embedding:
            # Reshape time embedding to add to the volume
            b, c, d, h, w = x.shape
            time_embedding = time_embedding.view(b, -1, 1, 1, 1)
            time_embedding = time_embedding.expand(-1, -1, d, h, w)
            
            # Add time embedding
            if c == time_embedding.size(1):
                x = x + time_embedding
            else:
                # If channel dimensions don't match, repeat the time embedding
                x = x + time_embedding.repeat(1, c // time_embedding.size(1), 1, 1, 1)
        
        # Process with memory-efficient approach
        if self.use_memory_efficient:
            features = self.memory_processor(x)
        
        # Process with multi-scale approach
        elif self.use_multi_scale:
            multi_scale_features = []
            
            for encoder in self.multi_scale_encoders:
                # Resize input to appropriate scale
                scale_idx = self.multi_scale_encoders.index(encoder)
                scale = [1.0, 0.5, 0.25][scale_idx]
                
                if scale != 1.0:
                    scaled_size = (
                        max(1, int(x.size(2) * scale)),
                        max(1, int(x.size(3) * scale)),
                        max(1, int(x.size(4) * scale))
                    )
                    
                    scaled_x = F.interpolate(
                        x, size=scaled_size, mode='trilinear', align_corners=False
                    )
                else:
                    scaled_x = x
                
                # Process at this scale
                scale_features = encoder(scaled_x)
                
                # Global pooling to get feature vector
                scale_features = self.spatial_pool(scale_features)
                scale_features = scale_features.view(batch_size, -1)
                
                multi_scale_features.append(scale_features)
            
            # Concatenate features from all scales
            features = torch.cat(multi_scale_features, dim=1)
        
        # Process with adaptive patches
        elif self.use_adaptive_patches:
            features = self.patch_processor(x)
        
        # Use standard encoder
        else:
            features = self.encoder(x)
            features = self.spatial_pool(features)
            features = features.view(batch_size, -1)
        
        # Combine with ROI features if available
        if roi_features is not None:
            # Simple mean of global and ROI features
            features = (features + roi_features) / 2
        
        # Extract radiomics features if enabled
        radiomics_features = None
        if self.use_radiomics:
            try:
                # Get segmentation mask from ROI extractor or None
                roi_mask = None
                if self.use_roi_extraction and hasattr(self, 'roi_extractor'):
                    _, seg_probs, _, _ = self.roi_extractor(x)
                    # Threshold segmentation probabilities to get mask
                    roi_mask = (seg_probs[:, 1:2] > 0.5).float()  # Use class 1 (prostate)

                # Extract radiomics features
                radiomics_features = self.radiomics_extractor(x, roi_mask)

                # Project to same dimension as CNN features
                radiomics_features = self.radiomics_fusion(radiomics_features)
            except Exception as e:
                print(f"[WARNING] Radiomics extraction failed: {e}")
                radiomics_features = None

        # Apply quality weighting if available
        if quality_score is not None:
            # Apply quality score as confidence weight - clone to avoid in-place operations
            features = features.clone() * quality_score.view(-1, 1)

        # Apply dropout and projection
        features = self.dropout_layer(features)
        features = self.fc(features)

        # Integrate radiomics features if available using gated mechanism
        if radiomics_features is not None:
            # Concatenate CNN and radiomics features for gate calculation
            combined = torch.cat([features, radiomics_features], dim=1)
            gate_value = self.radiomics_gate(combined)

            # Weighted sum using gate value
            features = gate_value * features + (1 - gate_value) * radiomics_features

        return features
    
    def _process_sequence(self, x, seq_type):
        """Process a specific MRI sequence type."""
        # Apply sequence-specific processing logic here
        features = self._process_volume(x)
        
        # Apply sequence-specific projection
        if self.use_multi_sequence and seq_type in self.sequence_projections:
            features = self.sequence_projections[seq_type](features)
        
        return features
    
    def forward(self, volumes, flags=None, time_categories=None, sequence_types=None):
        """
        Process MRI volumes across time points with enhanced 3D processing.
        
        Args:
            volumes: Tensor of shape [batch_size, n_time_points, channels, D, H, W]
                   or [batch_size, n_time_points, n_sequences, channels, D, H, W] if multi-sequence
            flags: Binary flags tensor [batch_size, n_time_points] for missing data
            time_categories: Optional tensor [batch_size, n_time_points] with time categories
            sequence_types: Optional tensor [batch_size, n_sequences] with sequence types
            
        Returns:
            Tensor of shape [batch_size, output_dim] with the MRI features
        """
        batch_size = volumes.size(0)
        device = volumes.device
        
        # Default flags if not provided
        if flags is None:
            flags = torch.zeros(batch_size, self.n_time_points, device=device)
        
        # Process each time point
        time_features = []
        
        for t in range(min(self.n_time_points, volumes.size(1))):
            # Skip if all samples in batch are missing this time point
            if flags is not None and (flags[:, t] == 1).all():
                continue
            
            # Get time embedding if enabled
            time_emb = None
            if self.use_time_embedding:
                time_emb = self.time_embedding(torch.tensor(t, device=device))
                time_emb = time_emb.unsqueeze(0).expand(batch_size, -1)
            
            # Handle multi-sequence vs single sequence
            if self.use_multi_sequence and volumes.dim() == 7:  # [B, T, S, C, D, H, W]
                sequence_features = []
                
                for s, seq_name in enumerate(self.sequences):
                    # Get volumes for this sequence
                    seq_vol = volumes[:, t, s]  # [B, C, D, H, W]
                    
                    # Skip if missing for all batch samples
                    if (seq_vol.sum() < 1e-6).all():
                        continue
                        
                    # Process this sequence
                    seq_feat = self._process_sequence(seq_vol, seq_name)
                    sequence_features.append(seq_feat)
                
                if len(sequence_features) > 0:
                    # Integrate sequence features
                    if len(sequence_features) == 1:
                        # Only one sequence available
                        time_feat = sequence_features[0]
                    else:
                        # Multiple sequences available
                        seq_feats = torch.cat(sequence_features, dim=1)
                        time_feat = self.sequence_integration(seq_feats)
                else:
                    # No sequences available for this time point
                    time_feat = torch.zeros(batch_size, self.output_dim, device=device)
            else:
                # Single sequence processing
                vol_t = volumes[:, t]  # [B, C, D, H, W]
                
                # Process using standard method
                time_feat = self._process_volume(vol_t, time_emb)
            
            # Apply mask for missing samples
            if flags is not None:
                mask_t = (1.0 - flags[:, t]).view(-1, 1)
                time_feat = time_feat * mask_t
            
            time_features.append(time_feat)
        
        # If no time points were available, return zeros
        if len(time_features) == 0:
            return torch.zeros(batch_size, self.output_dim, device=device)
        
        # Stack and combine features from all time points
        all_features = torch.stack(time_features, dim=1)  # [B, T, output_dim]
        
        # Simple mean pooling across available time points
        if flags is not None:
            available_count = (1.0 - flags).sum(dim=1, keepdim=True).clamp(min=1)
            combined_features = all_features.sum(dim=1) / available_count
        else:
            combined_features = all_features.mean(dim=1)
        
        return combined_features


class AdaptivePatchProcessor(nn.Module):
    """
    Memory-efficient patch processing with attention-based importance sampling.
    
    Extracts patches from 3D volumes and processes them with attention to focus
    on the most relevant regions.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: Tuple[int, int, int] = (8, 64, 64),
        volume_size: Tuple[int, int, int] = (24, 160, 160),
        max_patches: int = 8,
        attention_heads: int = 4,
        use_importance_sampling: bool = True
    ):
        """
        Initialize adaptive patch processor.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            patch_size: Size of patches to extract
            volume_size: Size of input volumes
            max_patches: Maximum number of patches to process
            attention_heads: Number of attention heads
            use_importance_sampling: Whether to use importance sampling for patch selection
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.volume_size = volume_size
        self.max_patches = max_patches
        self.attention_heads = attention_heads
        self.use_importance_sampling = use_importance_sampling
        
        # Calculate strides for patch extraction
        self.strides = (
            max(1, (volume_size[0] - patch_size[0]) // max(1, int(math.ceil(volume_size[0] / patch_size[0])))),
            max(1, (volume_size[1] - patch_size[1]) // max(1, int(math.ceil(volume_size[1] / patch_size[1])))),
            max(1, (volume_size[2] - patch_size[2]) // max(1, int(math.ceil(volume_size[2] / patch_size[2]))))
        )
        
        # Importance map generator
        if self.use_importance_sampling:
            self.importance_generator = nn.Sequential(
                nn.Conv3d(in_channels, 16, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm3d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
                nn.Conv3d(16, 8, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm3d(8),
                nn.ReLU(inplace=True),
                nn.Conv3d(8, 1, kernel_size=1),
                nn.Sigmoid()
            )
        
        # Patch processor
        self.patch_processor = nn.Sequential(
            nn.Conv3d(in_channels, out_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels // 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Patch attention
        self.patch_attention = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=attention_heads,
            batch_first=True
        )
        
        # Patch aggregation
        self.aggregation = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def _extract_patches(self, x, importance_map=None):
        """
        Extract patches from volume with optional importance sampling.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            importance_map: Optional importance map for sampling
            
        Returns:
            List of extracted patches
        """
        batch_size = x.size(0)
        patches = []
        patch_positions = []
        patch_importance = []
        
        # Calculate potential patch positions
        positions = []
        for d in range(0, self.volume_size[0] - self.patch_size[0] + 1, self.strides[0]):
            for h in range(0, self.volume_size[1] - self.patch_size[1] + 1, self.strides[1]):
                for w in range(0, self.volume_size[2] - self.patch_size[2] + 1, self.strides[2]):
                    positions.append((d, h, w))
        
        # If using importance sampling
        if importance_map is not None and self.use_importance_sampling:
            # Calculate importance score for each potential patch
            for d, h, w in positions:
                # Extract corresponding region from importance map
                # Need to adjust coordinates for importance map size
                d_factor = importance_map.shape[2] / x.shape[2]
                h_factor = importance_map.shape[3] / x.shape[3]
                w_factor = importance_map.shape[4] / x.shape[4]
                
                d_imp = min(int(d * d_factor), importance_map.shape[2] - 1)
                h_imp = min(int(h * h_factor), importance_map.shape[3] - 1)
                w_imp = min(int(w * w_factor), importance_map.shape[4] - 1)
                
                # Get importance score for this patch
                if d_imp + 1 >= importance_map.shape[2] or h_imp + 1 >= importance_map.shape[3] or w_imp + 1 >= importance_map.shape[4]:
                    importance = importance_map[:, :, d_imp:, h_imp:, w_imp:].mean().item()
                else:
                    importance = importance_map[:, :, d_imp:d_imp+1, h_imp:h_imp+1, w_imp:w_imp+1].mean().item()
                
                patch_positions.append((d, h, w))
                patch_importance.append(importance)
            
            # Sort by importance and select top patches
            if len(patch_importance) > self.max_patches:
                # Sort positions by importance score (descending)
                sorted_positions = [pos for _, pos in sorted(
                    zip(patch_importance, patch_positions), 
                    key=lambda pair: pair[0], 
                    reverse=True
                )]
                
                # Select top positions
                selected_positions = sorted_positions[:self.max_patches]
            else:
                selected_positions = patch_positions
        else:
            # Without importance sampling, use uniform sampling
            if len(positions) > self.max_patches:
                # Sample positions uniformly
                indices = torch.randperm(len(positions))[:self.max_patches]
                selected_positions = [positions[i] for i in indices]
            else:
                selected_positions = positions
        
        # Extract patches from selected positions
        for b in range(batch_size):
            batch_patches = []
            
            for d, h, w in selected_positions:
                # Extract patch
                patch = x[b:b+1, :, 
                         d:d+self.patch_size[0], 
                         h:h+self.patch_size[1], 
                         w:w+self.patch_size[2]]
                
                # Check if patch is valid
                if patch.shape[2:] == self.patch_size:
                    batch_patches.append(patch)
                else:
                    # Pad if needed
                    pad_d = max(0, self.patch_size[0] - patch.shape[2])
                    pad_h = max(0, self.patch_size[1] - patch.shape[3])
                    pad_w = max(0, self.patch_size[2] - patch.shape[4])
                    
                    if pad_d > 0 or pad_h > 0 or pad_w > 0:
                        patch = F.pad(
                            patch, 
                            (0, pad_w, 0, pad_h, 0, pad_d),
                            mode='constant', 
                            value=0
                        )
                    
                    batch_patches.append(patch)
            
            patches.append(batch_patches)
        
        return patches
    
    def forward(self, x):
        """
        Process volume with adaptive patch-based approach.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            
        Returns:
            Features [batch_size, out_channels]
        """
        batch_size = x.size(0)
        
        # Generate importance map if using importance sampling
        importance_map = None
        if self.use_importance_sampling:
            importance_map = self.importance_generator(x)
        
        # Extract patches
        patches = self._extract_patches(x, importance_map)
        
        # Process each patch and combine with attention
        batch_features = []
        
        for b in range(batch_size):
            batch_patches = patches[b]
            
            if not batch_patches:
                # No patches for this sample
                batch_features.append(torch.zeros(
                    1, self.out_channels, device=x.device
                ))
                continue
            
            # Process each patch
            processed_patches = []
            for patch in batch_patches:
                proc_patch = self.patch_processor(patch)
                
                # Global pooling
                pooled_patch = F.adaptive_avg_pool3d(proc_patch, 1)
                pooled_patch = pooled_patch.view(1, self.out_channels)
                
                processed_patches.append(pooled_patch)
            
            # Stack patches
            patch_features = torch.cat(processed_patches, dim=0)  # [n_patches, out_channels]
            
            # Apply self-attention between patches
            if patch_features.size(0) > 1:
                # Add batch dimension
                patch_features_batch = patch_features.unsqueeze(0)  # [1, n_patches, out_channels]
                
                # Apply attention
                attended_features, _ = self.patch_attention(
                    patch_features_batch, 
                    patch_features_batch, 
                    patch_features_batch
                )
                
                # Remove batch dimension
                attended_features = attended_features.squeeze(0)  # [n_patches, out_channels]
                
                # Mean pooling across patches
                global_features = attended_features.mean(dim=0, keepdim=True)  # [1, out_channels]
            else:
                global_features = patch_features
            
            # Aggregation
            global_features = self.aggregation(global_features)
            
            batch_features.append(global_features)
        
        # Combine features from all samples in batch
        output_features = torch.cat(batch_features, dim=0)  # [batch_size, out_channels]
        
        return output_features


class MRIQualityAssessor(nn.Module):
    """
    Assesses the quality of MRI volumes to provide confidence scores.
    
    Detects artifacts and evaluates metrics like signal-to-noise ratio,
    contrast, and resolution to weight the importance of features.
    """
    
    def __init__(
        self,
        in_channels: int,
        volume_size: Tuple[int, int, int]
    ):
        """
        Initialize MRI quality assessor.
        
        Args:
            in_channels: Number of input channels
            volume_size: Size of input volumes
        """
        super().__init__()
        
        # Quality assessment CNN
        self.quality_cnn = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            
            nn.Conv3d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1)
        )
        
        # Quality score prediction
        self.quality_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Scale to [0, 1]
        )
    
    def forward(self, x):
        """
        Assess MRI quality.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            
        Returns:
            Quality scores [batch_size, 1]
        """
        # Calculate basic statistical measures that correlate with quality
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        std = x.std(dim=(2, 3, 4), keepdim=True) + 1e-5
        
        # Basic signal-to-noise estimation
        snr_est = mean / (std + 1e-5)
        
        # Extract deep features for quality
        quality_features = self.quality_cnn(x)
        quality_score = self.quality_fc(quality_features)
        
        # Simple scaling based on SNR estimate
        batch_size = x.size(0)
        snr_weight = torch.clamp(snr_est.view(batch_size, -1).mean(dim=1, keepdim=True), 0.5, 2.0)
        
        # Adjust quality score with SNR weight
        adjusted_score = quality_score * snr_weight
        
        # Clamp final score to valid range
        final_score = torch.clamp(adjusted_score, 0.3, 1.0)
        
        return final_score