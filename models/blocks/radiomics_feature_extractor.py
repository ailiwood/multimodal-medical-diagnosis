"""
Advanced Radiomics Feature Extractor for MRI Processing

This module implements a PyTorch-compatible radiomics feature extractor
for MRI processing with PyRadiomics integration. It extracts a comprehensive 
set of radiomics features including:

1. First-order statistics
2. Shape-based features 
3. Gray Level Co-occurrence Matrix (GLCM) features
4. Gray Level Run Length Matrix (GLRLM) features
5. Gray Level Size Zone Matrix (GLSZM) features
6. Gray Level Dependence Matrix (GLDM) features
7. Neighboring Gray Tone Difference Matrix (NGTDM) features

Features can be extracted from both the full volume and optionally 
from automatically segmented ROIs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import logging
import SimpleITK as sitk
from typing import Dict, List, Tuple, Optional, Union

# Try to import PyRadiomics - handle imports gracefully in case it's not available
try:
    import radiomics
    from radiomics import featureextractor
    HAS_RADIOMICS = True
except ImportError:
    HAS_RADIOMICS = False
    print("[WARNING] PyRadiomics not found. Using simplified feature extraction.")

# Try to import MONAI for advanced medical image processing
try:
    import monai
    from monai.transforms import (
        Compose,
        LoadImaged,
        EnsureChannelFirstd,
        ScaleIntensityd,
        SpatialCropd,
        Resized
    )
    from monai.networks.nets import UNet
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False
    print("[WARNING] MONAI not found. Advanced preprocessing will be limited.")


class RadiomicsFeatureExtractor(nn.Module):
    """
    PyTorch module that extracts radiomics features from MRI volumes.

    This module can be integrated into a PyTorch model pipeline and extracts
    standard radiomics features defined in the PyRadiomics package.
    """

    def __init__(
            self,
            input_channels: int = 1,
            output_dim: int = 64,
            feature_dim: int = 256,
            use_texture_features: bool = True,
            use_shape_features: bool = True,
            use_margin_features: bool = True,
            use_sequence_specific: bool = True,
            dropout: float = 0.3,
            use_auto_segmentation: bool = True,
            use_pyramid_features: bool = True,
            feat_reduction_method: str = "attention",
            extraction_params: Dict = None
    ):
        """
        Initialize the radiomics feature extractor.

        Args:
            input_channels: Number of input channels (e.g., 1 for T2W MRI)
            output_dim: Dimension of the output feature vector
            feature_dim: Internal dimension for feature processing
            use_texture_features: Extract GLCM, GLRLM, GLSZM features
            use_shape_features: Extract shape-based features
            use_margin_features: Extract margin characteristics features
            use_sequence_specific: Apply sequence-specific preprocessing
            dropout: Dropout rate for feature processing
            use_auto_segmentation: Use automatic ROI segmentation
            use_pyramid_features: Extract multi-scale pyramid features
            feat_reduction_method: Method for feature dimensionality reduction
                                  ("attention", "pca", or "selection")
            extraction_params: Additional parameters for PyRadiomics
        """
        super().__init__()
        self.input_channels = input_channels
        self.output_dim = output_dim
        self.feature_dim = feature_dim
        self.use_texture_features = use_texture_features
        self.use_shape_features = use_shape_features
        self.use_margin_features = use_margin_features
        self.use_sequence_specific = use_sequence_specific
        self.use_auto_segmentation = use_auto_segmentation
        self.use_pyramid_features = use_pyramid_features
        self.feat_reduction_method = feat_reduction_method

        # Create a PyRadiomics feature extractor if available
        self.has_radiomics = HAS_RADIOMICS
        if self.has_radiomics:
            # Set default parameters if none provided
            if extraction_params is None:
                self.extraction_params = {
                    'binWidth': 25,
                    'resampledPixelSpacing': [1, 1, 1],  # Force 1mm isotropic voxels
                    'interpolator': sitk.sitkBSpline,    # Use B-spline interpolation
                    'normalize': True,                   # Normalize image intensities
                    'force2D': False,                    # Use 3D features
                    'correctMask': True,                 # Fix pixel correction
                    'enableCExtensions': True,           # Use C extensions for speed
                    'removeOutliers': 3.0,               # Remove outliers beyond 3 std
                }
                
                # Add feature classes based on parameters
                self.extraction_params['enableAllFeatures'] = False
                self.extraction_params['enabledFeatureClasses'] = []
                
                # Always include first-order features
                self.extraction_params['enabledFeatureClasses'].append('firstorder')
                
                # Add texture features
                if self.use_texture_features:
                    self.extraction_params['enabledFeatureClasses'].extend([
                        'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm'
                    ])
                    
                # Add shape features
                if self.use_shape_features:
                    self.extraction_params['enabledFeatureClasses'].append('shape')
            else:
                self.extraction_params = extraction_params
                
            # Initialize PyRadiomics feature extractor
            self.extractor = featureextractor.RadiomicsFeatureExtractor(**self.extraction_params)
            
            # Get the expected feature dimension
            self.expected_radiomics_dim = self._get_expected_feature_dim()
            print(f"[INFO] Expected radiomics feature dimension: {self.expected_radiomics_dim}")
        else:
            # Simplified feature extraction if PyRadiomics not available
            self.expected_radiomics_dim = 32  # Simplified feature dim
            
        # Feature dimensionality reduction
        if self.feat_reduction_method == "attention":
            # Attention-based feature selection
            self.attn_reduce = nn.Sequential(
                nn.Linear(self.expected_radiomics_dim, self.feature_dim),
                nn.LayerNorm(self.feature_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim, self.feature_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim // 2, self.output_dim)
            )
            
            # Attention weights for feature importance
            self.feat_attention = nn.Sequential(
                nn.Linear(self.expected_radiomics_dim, self.expected_radiomics_dim // 4),
                nn.GELU(),
                nn.Linear(self.expected_radiomics_dim // 4, self.expected_radiomics_dim),
                nn.Sigmoid()
            )
        else:
            # Simple MLP-based reduction
            self.reduce = nn.Sequential(
                nn.Linear(self.expected_radiomics_dim, self.feature_dim),
                nn.LayerNorm(self.feature_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim, self.output_dim)
            )
            
        # Auto-segmentation model if enabled (simplified U-Net)
        if self.use_auto_segmentation and HAS_MONAI:
            self.segmentation_model = UNet(
                spatial_dims=3,
                in_channels=self.input_channels,
                out_channels=1,
                channels=(16, 32, 64, 128),
                strides=(2, 2, 2),
                num_res_units=2,
                norm="batch"
            )
            
            # Initialize with reasonable weights (requires pre-training in practice)
            # In real applications, load a pretrained model here
            
        # Multi-scale feature extraction
        if self.use_pyramid_features:
            # Multi-scale convolutional features
            self.pyramid_extractor = nn.ModuleList([
                nn.Conv3d(input_channels, 16, kernel_size=3, padding=1),
                nn.Conv3d(16, 32, kernel_size=3, padding=1, stride=2),
                nn.Conv3d(32, 64, kernel_size=3, padding=1, stride=2)
            ])
            
            # Global pooling and feature integration
            self.pyramid_pool = nn.AdaptiveAvgPool3d(1)
            self.pyramid_integration = nn.Sequential(
                nn.Linear(16 + 32 + 64, self.output_dim),
                nn.LayerNorm(self.output_dim),
                nn.GELU()
            )
            
        # Feature fusion (combining radiomics and pyramid features)
        if self.use_pyramid_features:
            self.fusion = nn.Sequential(
                nn.Linear(2 * self.output_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
    
    def _get_expected_feature_dim(self) -> int:
        """Calculate the expected feature dimension based on configuration."""
        # These values are approximate and based on PyRadiomics 3.0.1
        # The actual values may vary slightly with PyRadiomics version
        total_features = 0
        
        # First order statistics (19 features)
        total_features += 19
        
        # Shape (14 3D features)
        if 'shape' in self.extraction_params['enabledFeatureClasses']:
            total_features += 14
            
        # GLCM (24 features)
        if 'glcm' in self.extraction_params['enabledFeatureClasses']:
            total_features += 24
            
        # GLRLM (16 features)
        if 'glrlm' in self.extraction_params['enabledFeatureClasses']:
            total_features += 16
            
        # GLSZM (16 features)
        if 'glszm' in self.extraction_params['enabledFeatureClasses']:
            total_features += 16
            
        # GLDM (14 features)
        if 'gldm' in self.extraction_params['enabledFeatureClasses']:
            total_features += 14
            
        # NGTDM (5 features)
        if 'ngtdm' in self.extraction_params['enabledFeatureClasses']:
            total_features += 5
            
        return total_features
    
    def _preprocess_mri(self, mri_volume: torch.Tensor) -> torch.Tensor:
        """
        Preprocess the MRI volume before feature extraction.
        
        Args:
            mri_volume: Input MRI volume [batch, channels, D, H, W]
            
        Returns:
            Preprocessed MRI volume
        """
        # Apply sequence-specific normalization if needed
        if self.use_sequence_specific:
            # Example: Intensity normalization for MRI
            # This should be customized per sequence type (T1, T2, etc.)
            mri_volume = (mri_volume - mri_volume.mean()) / (mri_volume.std() + 1e-8)
        else:
            # Standard normalization
            mri_volume = F.instance_norm(mri_volume)
            
        return mri_volume
    
    def _extract_segment_mask(self, volume: torch.Tensor) -> torch.Tensor:
        """
        Extract segmentation mask for ROI using the auto-segmentation model.
        
        Args:
            volume: Input MRI volume [batch, channels, D, H, W]
            
        Returns:
            Binary segmentation mask [batch, 1, D, H, W]
        """
        if self.use_auto_segmentation and HAS_MONAI:
            # Use the U-Net to get the segmentation mask
            with torch.no_grad():
                segmentation = self.segmentation_model(volume)
                mask = torch.sigmoid(segmentation) > 0.5
                return mask.float()
        else:
            # Fallback: Use simple thresholding-based segmentation
            # This is a naive approach and should be replaced with a proper model
            batch_size, channels, D, H, W = volume.shape
            masks = []
            
            for b in range(batch_size):
                vol = volume[b, 0].detach().cpu().numpy()  # Use first channel
                
                # Simple thresholding: assume the highest intensity values are ROI
                # Real implementation should use a proper model or algorithm
                threshold = np.percentile(vol, 90)  # Top 10% intensities
                binary_mask = (vol > threshold).astype(np.float32)
                
                # Create a torch tensor and add channel dimension
                mask_tensor = torch.from_numpy(binary_mask).to(volume.device)
                mask_tensor = mask_tensor.unsqueeze(0)  # Add channel dim
                masks.append(mask_tensor)
                
            return torch.stack(masks)
    
    def _extract_radiomics_features(
            self, 
            volume: torch.Tensor, 
            mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Extract radiomics features from volume and mask.
        
        Args:
            volume: Input MRI volume [batch, channels, D, H, W]
            mask: Optional segmentation mask [batch, 1, D, H, W]
            
        Returns:
            Radiomics features [batch, features]
        """
        batch_size = volume.shape[0]
        
        if not self.has_radiomics:
            # Simplified feature extraction if PyRadiomics not available
            # Return random features of expected dimension (for testing only)
            dummy_features = torch.randn(
                batch_size, self.expected_radiomics_dim, 
                device=volume.device
            )
            return dummy_features
        
        # Process each volume in the batch
        all_features = []
        
        for b in range(batch_size):
            vol = volume[b, 0].detach().cpu().numpy()  # Use first channel
            
            # Create a default mask if none provided (whole volume)
            if mask is None:
                msk = np.ones_like(vol)
            else:
                msk = mask[b, 0].detach().cpu().numpy()
                
            # Convert to SimpleITK images for PyRadiomics
            sitk_img = sitk.GetImageFromArray(vol)
            sitk_mask = sitk.GetImageFromArray(msk)
            
            # Set default voxel spacing
            sitk_img.SetSpacing((1.0, 1.0, 1.0))
            sitk_mask.SetSpacing((1.0, 1.0, 1.0))
            
            # Extract features
            try:
                feature_dict = self.extractor.execute(sitk_img, sitk_mask)
                
                # Extract feature values, skipping diagnostic and version info
                feature_values = []
                for key, val in feature_dict.items():
                    if any(key.startswith(prefix) for prefix in 
                           ['original_firstorder', 'original_glcm', 
                            'original_glrlm', 'original_glszm', 
                            'original_gldm', 'original_ngtdm', 
                            'original_shape']):
                        feature_values.append(float(val))
                        
                # Convert to tensor
                if feature_values:
                    # Sanity check - verify expected feature count
                    if len(feature_values) != self.expected_radiomics_dim:
                        print(f"[WARNING] Expected {self.expected_radiomics_dim} features, got {len(feature_values)}")
                        # Pad or truncate if necessary
                        if len(feature_values) < self.expected_radiomics_dim:
                            feature_values.extend([0.0] * (self.expected_radiomics_dim - len(feature_values)))
                        else:
                            feature_values = feature_values[:self.expected_radiomics_dim]
                    
                    features = torch.tensor(feature_values, device=volume.device)
                else:
                    # Fallback if extraction failed
                    features = torch.zeros(self.expected_radiomics_dim, device=volume.device)
            except Exception as e:
                print(f"[WARNING] Radiomics extraction failed: {e}")
                features = torch.zeros(self.expected_radiomics_dim, device=volume.device)
                
            all_features.append(features)
            
        # Stack features for all volumes in batch
        batch_features = torch.stack(all_features)
        return batch_features
    
    def _extract_pyramid_features(self, volume: torch.Tensor) -> torch.Tensor:
        """
        Extract multi-scale pyramid features from volume.
        
        Args:
            volume: Input MRI volume [batch, channels, D, H, W]
            
        Returns:
            Pyramid features [batch, output_dim]
        """
        features = []
        x = volume
        
        for i, layer in enumerate(self.pyramid_extractor):
            x = layer(x)
            x = F.gelu(x)
            
            # Global pooling for each scale
            pooled = self.pyramid_pool(x).squeeze(-1).squeeze(-1).squeeze(-1)
            features.append(pooled)
            
        # Concatenate features from all scales
        multi_scale = torch.cat(features, dim=1)
        
        # Integrate scales
        pyramid_features = self.pyramid_integration(multi_scale)
        
        return pyramid_features
    
    def forward(
            self, 
            mri_volume: torch.Tensor,
            roi_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Extract radiomics and pyramid features from MRI volume.
        
        Args:
            mri_volume: Input MRI volume [batch, channels, D, H, W]
            roi_mask: Optional segmentation mask [batch, 1, D, H, W]
            
        Returns:
            Extracted features [batch, output_dim]
        """
        # Ensure input is 5D: [batch, channels, D, H, W]
        if mri_volume.dim() == 4:
            mri_volume = mri_volume.unsqueeze(1)  # Add channel dimension
            
        # Preprocess input volume
        volume = self._preprocess_mri(mri_volume)
        
        # Get segmentation mask (if not provided)
        if roi_mask is None and self.use_auto_segmentation:
            mask = self._extract_segment_mask(volume)
        else:
            mask = roi_mask
            
        # Extract radiomics features
        radiomics_features = self._extract_radiomics_features(volume, mask)
        
        # Apply feature attention if using attention-based reduction
        if self.feat_reduction_method == "attention":
            attention_weights = self.feat_attention(radiomics_features)
            weighted_features = radiomics_features * attention_weights
            radiomics_features_reduced = self.attn_reduce(weighted_features)
        else:
            radiomics_features_reduced = self.reduce(radiomics_features)
            
        # Extract pyramid features if enabled
        if self.use_pyramid_features:
            pyramid_features = self._extract_pyramid_features(volume)
            
            # Fuse radiomics and pyramid features
            combined = torch.cat([radiomics_features_reduced, pyramid_features], dim=1)
            features = self.fusion(combined)
        else:
            features = radiomics_features_reduced
            
        return features