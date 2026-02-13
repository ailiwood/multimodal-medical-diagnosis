import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List, Dict, Union


class ProstateFocalAttention(nn.Module):
    """
    Attention module that automatically focuses on the prostate region in MRI scans.
    Uses a lightweight segmentation approach to identify prostate regions and
    applies weighted attention to these areas.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        feature_channels: int = 16,
        attention_channels: int = 8,
        use_residual: bool = True,
        use_spatial_context: bool = True,
        supervision_weight: float = 0.2
    ):
        """
        Initialize the prostate focal attention module.
        
        Args:
            input_channels: Number of input channels (1 for standard MRI)
            feature_channels: Number of channels in feature extraction
            attention_channels: Number of channels in attention maps
            use_residual: Use residual connections
            use_spatial_context: Use spatial context features
            supervision_weight: Weight for auxiliary segmentation loss
        """
        super().__init__()
        self.input_channels = input_channels
        self.feature_channels = feature_channels
        self.attention_channels = attention_channels
        self.use_residual = use_residual
        self.use_spatial_context = use_spatial_context
        self.supervision_weight = supervision_weight
        
        # Feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(input_channels, feature_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_channels, feature_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_channels),
            nn.ReLU(inplace=True)
        )
        
        # Attention generation
        self.attention_generator = nn.Sequential(
            nn.Conv3d(feature_channels, attention_channels, kernel_size=1),
            nn.BatchNorm3d(attention_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(attention_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Prostate region segmentation for supervision
        self.segmentation_head = nn.Sequential(
            nn.Conv3d(feature_channels, attention_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(attention_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(attention_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Spatial context module if enabled
        if self.use_spatial_context:
            self.spatial_context = SpatialContextModule(
                feature_channels, feature_channels
            )
    
    def forward(self, x, segmentation_target=None):
        """
        Apply prostate focal attention to input volume.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            segmentation_target: Optional target segmentation for supervision
                                [batch_size, 1, D, H, W]
        
        Returns:
            Tuple of:
                - Attended features [batch_size, channels, D, H, W]
                - Attention maps [batch_size, 1, D, H, W]
                - Segmentation output [batch_size, 1, D, H, W] if training
                - Segmentation loss if target provided
        """
        # Extract features
        features = self.feature_extractor(x)
        
        # Apply spatial context if enabled
        if self.use_spatial_context:
            context_features = self.spatial_context(features)
            features = features + context_features
        
        # Generate attention map
        attention_map = self.attention_generator(features)
        
        # Generate segmentation prediction
        segmentation = self.segmentation_head(features)
        
        # Apply attention to input
        attended_features = x * attention_map
        
        # If residual connection enabled
        if self.use_residual:
            attended_features = attended_features + x
        
        # Calculate segmentation loss if target provided
        seg_loss = None
        if segmentation_target is not None:
            seg_loss = F.binary_cross_entropy(
                segmentation, segmentation_target, reduction='mean'
            ) * self.supervision_weight
        
        return attended_features, attention_map, segmentation, seg_loss


class SpatialContextModule(nn.Module):
    """
    Captures spatial context information for better prostate localization.
    """
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Multi-scale context
        self.context_scales = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d((d, d, d)),
                nn.Conv3d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            ) for d in [1, 2, 4, 8]
        ])
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv3d(in_channels + out_channels * len(self.context_scales), 
                     out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Get multi-scale context
        contexts = []
        for context_module in self.context_scales:
            # Apply context module
            context = context_module(x)
            # Upsample to original size
            context = F.interpolate(
                context, size=x.shape[2:], mode='trilinear', align_corners=False)
            contexts.append(context)
        
        # Concatenate all contexts with input
        fusion_input = torch.cat([x] + contexts, dim=1)
        
        # Apply fusion
        output = self.fusion(fusion_input)
        
        return output


class ProstateROIExtractor(nn.Module):
    """
    Module for identifying and extracting prostate regions from MRI volumes.
    Combines a lightweight segmentation network with region extraction.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        base_filters: int = 16,
        num_levels: int = 3,
        segmentation_channels: int = 2,  # Background + Prostate
        roi_size: Tuple[int, int, int] = (16, 96, 96),
        use_deep_supervision: bool = True
    ):
        """
        Initialize the prostate ROI extractor.
        
        Args:
            input_channels: Number of input channels
            base_filters: Number of base filters
            num_levels: Number of UNet levels
            segmentation_channels: Number of segmentation classes
            roi_size: Default size for extracted ROIs
            use_deep_supervision: Use deep supervision for better segmentation
        """
        super().__init__()
        self.input_channels = input_channels
        self.base_filters = base_filters
        self.num_levels = num_levels
        self.segmentation_channels = segmentation_channels
        self.roi_size = roi_size
        self.use_deep_supervision = use_deep_supervision
        
        # UNet-like segmentation network
        # Encoder
        self.encoders = nn.ModuleList()
        self.encoder_pools = nn.ModuleList()
        
        # First encoder
        self.encoders.append(self._make_encoder_layer(input_channels, base_filters))
        
        # Rest of encoders
        for i in range(1, num_levels):
            in_channels = base_filters * (2 ** (i-1))
            out_channels = base_filters * (2 ** i)
            self.encoders.append(self._make_encoder_layer(in_channels, out_channels))
            self.encoder_pools.append(nn.MaxPool3d(kernel_size=2, stride=2))
        
        # Center block
        center_in_channels = base_filters * (2 ** (num_levels-1))
        center_out_channels = base_filters * (2 ** num_levels)
        self.center = self._make_encoder_layer(center_in_channels, center_out_channels)
        
        # Decoder
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        
        # Decoder layers
        for i in range(num_levels):
            decoder_in_channels = base_filters * (2 ** (num_levels-i))
            decoder_out_channels = base_filters * (2 ** (num_levels-i-1))
            
            # Account for skip connections
            if i > 0:
                decoder_in_channels += decoder_out_channels
            
            self.decoders.append(self._make_decoder_layer(decoder_in_channels, decoder_out_channels))
            self.upsamples.append(nn.ConvTranspose3d(
                decoder_in_channels, decoder_out_channels, 
                kernel_size=2, stride=2
            ))
        
        # Segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Conv3d(base_filters, base_filters, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_filters),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_filters, segmentation_channels, kernel_size=1)
        )
        
        # Deep supervision heads
        if use_deep_supervision:
            self.deep_heads = nn.ModuleList()
            for i in range(1, num_levels):
                deep_channels = base_filters * (2 ** i)
                self.deep_heads.append(nn.Sequential(
                    nn.Conv3d(deep_channels, deep_channels, kernel_size=3, padding=1),
                    nn.BatchNorm3d(deep_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv3d(deep_channels, segmentation_channels, kernel_size=1)
                ))
    
    def _make_encoder_layer(self, in_channels, out_channels):
        """Create a basic encoder layer."""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def _make_decoder_layer(self, in_channels, out_channels):
        """Create a basic decoder layer."""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, segmentation_target=None):
        """
        Forward pass through the ROI extractor.
        
        Args:
            x: Input volume [batch_size, channels, D, H, W]
            segmentation_target: Optional segmentation target for supervision
        
        Returns:
            Tuple of:
                - Extracted ROI [batch_size, channels, roi_D, roi_H, roi_W]
                - Segmentation map [batch_size, classes, D, H, W]
                - ROI coordinates [batch_size, 6] (z1, y1, x1, z2, y2, x2)
                - Segmentation loss if target provided
        """
        # Save input shape
        input_shape = x.shape
        batch_size = x.shape[0]
        
        # Encoder path
        encoder_features = []
        
        # First encoder
        features = self.encoders[0](x)
        encoder_features.append(features)
        
        # Rest of encoders with pooling
        for i in range(self.num_levels - 1):
            features = self.encoder_pools[i](features)
            features = self.encoders[i+1](features)
            encoder_features.append(features)
        
        # Center
        center = self.center(self.encoder_pools[-1](encoder_features[-1]))
        
        # Deep supervision outputs
        deep_outputs = []
        
        # Decoder path
        decoder_features = center
        
        for i in range(self.num_levels):
            # Upsample
            decoder_features = self.upsamples[i](decoder_features)
            
            # Skip connection if not the last layer
            if i < self.num_levels - 1:
                skip_connection = encoder_features[-(i+1)]
                
                # Adjust dimensions if needed
                if decoder_features.shape[2:] != skip_connection.shape[2:]:
                    decoder_features = F.interpolate(
                        decoder_features, 
                        size=skip_connection.shape[2:],
                        mode='trilinear', 
                        align_corners=False
                    )
                
                decoder_features = torch.cat([decoder_features, skip_connection], dim=1)
            
            # Apply decoder block
            decoder_features = self.decoders[i](decoder_features)
            
            # Add deep supervision at intermediate levels
            if self.use_deep_supervision and i < self.num_levels - 1:
                deep_output = self.deep_heads[i](decoder_features)
                # Upsample to original size
                deep_output = F.interpolate(
                    deep_output, 
                    size=input_shape[2:],
                    mode='trilinear', 
                    align_corners=False
                )
                deep_outputs.append(deep_output)
        
        # Final segmentation
        segmentation = self.segmentation_head(decoder_features)
        
        # Apply softmax if more than one class
        if self.segmentation_channels > 1:
            segmentation_probs = F.softmax(segmentation, dim=1)
            prostate_mask = segmentation_probs[:, 1:2]  # Assuming class 1 is prostate
        else:
            segmentation_probs = torch.sigmoid(segmentation)
            prostate_mask = segmentation_probs
        
        # Calculate ROI coordinates
        roi_coords = []
        for i in range(batch_size):
            mask = prostate_mask[i, 0]
            
            # Get indices where mask is above threshold
            indices = torch.nonzero(mask > 0.5, as_tuple=True)
            
            if len(indices[0]) > 0:  # If any prostate voxels found
                # Get bounds
                z_min, z_max = indices[0].min().item(), indices[0].max().item()
                y_min, y_max = indices[1].min().item(), indices[1].max().item()
                x_min, x_max = indices[2].min().item(), indices[2].max().item()
                
                # Expand to desired ROI size
                z_center = (z_min + z_max) // 2
                y_center = (y_min + y_max) // 2
                x_center = (x_min + x_max) // 2
                
                z_halfsize = self.roi_size[0] // 2
                y_halfsize = self.roi_size[1] // 2
                x_halfsize = self.roi_size[2] // 2
                
                z_min = max(0, z_center - z_halfsize)
                z_max = min(mask.shape[0], z_center + z_halfsize)
                y_min = max(0, y_center - y_halfsize)
                y_max = min(mask.shape[1], y_center + y_halfsize)
                x_min = max(0, x_center - x_halfsize)
                x_max = min(mask.shape[2], x_center + x_halfsize)
                
            else:  # No prostate voxels found, use center of volume
                z_center = mask.shape[0] // 2
                y_center = mask.shape[1] // 2
                x_center = mask.shape[2] // 2
                
                z_halfsize = self.roi_size[0] // 2
                y_halfsize = self.roi_size[1] // 2
                x_halfsize = self.roi_size[2] // 2
                
                z_min = max(0, z_center - z_halfsize)
                z_max = min(mask.shape[0], z_center + z_halfsize)
                y_min = max(0, y_center - y_halfsize)
                y_max = min(mask.shape[1], y_center + y_halfsize)
                x_min = max(0, x_center - x_halfsize)
                x_max = min(mask.shape[2], x_center + x_halfsize)
            
            roi_coords.append([z_min, y_min, x_min, z_max, y_max, x_max])
        
        roi_coords = torch.tensor(roi_coords, device=x.device)
        
        # Extract ROIs
        rois = []
        for i in range(batch_size):
            coords = roi_coords[i]
            roi = x[i:i+1, :, 
                   coords[0]:coords[3], 
                   coords[1]:coords[4], 
                   coords[2]:coords[5]]
            
            # Resize to standard size if needed
            if roi.shape[2:] != self.roi_size:
                roi = F.interpolate(
                    roi, size=self.roi_size, mode='trilinear', align_corners=False)
            
            rois.append(roi)
        
        rois = torch.cat(rois, dim=0)
        
        # Calculate segmentation loss if target provided
        seg_loss = None
        if segmentation_target is not None:
            if self.segmentation_channels > 1:
                seg_loss = F.cross_entropy(segmentation, segmentation_target)
            else:
                seg_loss = F.binary_cross_entropy_with_logits(
                    segmentation, segmentation_target)
            
            # Add deep supervision loss
            if self.use_deep_supervision and deep_outputs:
                for deep_output in deep_outputs:
                    if self.segmentation_channels > 1:
                        deep_loss = F.cross_entropy(deep_output, segmentation_target)
                    else:
                        deep_loss = F.binary_cross_entropy_with_logits(
                            deep_output, segmentation_target)
                    seg_loss += 0.5 * deep_loss
        
        return rois, segmentation_probs, roi_coords, seg_loss