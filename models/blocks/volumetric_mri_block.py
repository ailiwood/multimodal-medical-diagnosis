import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Union


class VolumetricMRIBlock(nn.Module):
    """
    3D volumetric MRI processing block optimized for prostate cancer detection.
    
    This module processes MRI volumes with true 3D convolutions, handling
    multiple time points and supporting memory-efficient processing through
    patch-based approaches.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        base_filters: int = 32,
        n_time_points: int = 6,
        volume_size: Tuple[int, int, int] = (24, 160, 160),  # (D, H, W)
        dropout: float = 0.3,
        output_dim: int = 128,
        use_attention: bool = True,
        use_time_embedding: bool = True,
        use_patch_processing: bool = True,
        patch_size: Tuple[int, int, int] = (8, 64, 64),
        use_residual: bool = True,
        use_deep_supervision: bool = True,
        use_sequence_specific: bool = False
    ):
        """
        Initialize the 3D volumetric MRI processing module.
        
        Args:
            input_channels: Number of input channels (1 for standard MRI)
            base_filters: Base filter count for conv layers
            n_time_points: Number of time points
            volume_size: Size of input volumes (D, H, W)
            dropout: Dropout rate
            output_dim: Output feature dimension
            use_attention: Use self-attention in the model
            use_time_embedding: Add time point embeddings
            use_patch_processing: Process in patches for memory efficiency
            patch_size: Size of patches for patch processing
            use_residual: Use residual connections
            use_deep_supervision: Use deep supervision for better gradient flow
            use_sequence_specific: Apply sequence-specific processing (multi-parametric)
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
        self.use_patch_processing = use_patch_processing
        self.patch_size = patch_size
        self.use_residual = use_residual
        self.use_deep_supervision = use_deep_supervision
        self.use_sequence_specific = use_sequence_specific
        
        # Time embeddings if enabled
        if self.use_time_embedding:
            self.time_embedding = nn.Embedding(n_time_points, base_filters)
        
        # 3D CNN Encoder for volumetric processing
        self.encoder = nn.ModuleList([
            self._make_encoder_layer(input_channels, base_filters),
            self._make_encoder_layer(base_filters, base_filters * 2),
            self._make_encoder_layer(base_filters * 2, base_filters * 4),
            self._make_encoder_layer(base_filters * 4, base_filters * 8)
        ])
        
        # Attention module for focusing on relevant regions
        if self.use_attention:
            self.attention = SelfAttention3D(base_filters * 8)
        
        # For patch processing
        if self.use_patch_processing:
            self.patch_processor = PatchProcessor3D(
                base_filters * 8,
                patch_size=self.patch_size,
                volume_size=(volume_size[0]//8, volume_size[1]//8, volume_size[2]//8)
            )
        
        # Spatial aggregation (pooling)
        self.spatial_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Final projection layers
        self.dropout_layer = nn.Dropout(dropout)
        self.fc = nn.Linear(base_filters * 8, output_dim)
        
        # Deep supervision branches if enabled
        if self.use_deep_supervision:
            self.deep_outputs = nn.ModuleList([
                nn.Sequential(
                    nn.AdaptiveAvgPool3d((1, 1, 1)),
                    nn.Flatten(),
                    nn.Linear(base_filters * (2 ** i), output_dim),
                    nn.ReLU()
                ) for i in range(1, 4)  # For levels 1, 2, 3
            ])
        
        # Initialize weights
        self._init_weights()
    
    def _make_encoder_layer(self, in_channels, out_channels):
        """Create a 3D encoder layer with optional residual connection."""
        layers = []
        
        # Main convolution block
        conv_block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        layers.append(conv_block)
        
        # Add residual connection if enabled and dimensions match or can be projected
        if self.use_residual:
            if in_channels != out_channels:
                res_connection = nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                    nn.BatchNorm3d(out_channels)
                )
                layers.append(res_connection)
        
        # Downsampling layer
        layers.append(nn.MaxPool3d(kernel_size=2, stride=2))
        
        return nn.ModuleList(layers)
    
    def _init_weights(self):
        """Initialize model weights."""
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
        """Process a single volume with the 3D encoder."""
        skip_connections = []
        deep_features = []
        
        # Apply time embedding if provided
        if time_embedding is not None:
            # Reshape time embedding to add to the volume
            b, c, d, h, w = x.shape
            time_embedding = time_embedding.view(b, -1, 1, 1, 1)
            time_embedding = time_embedding.expand(-1, -1, d, h, w)
            x = x + time_embedding
        
        # Encoder path with skip connections
        for i, encoder_layer in enumerate(self.encoder):
            conv_block = encoder_layer[0]
            
            # Apply convolution
            features = conv_block(x)
            
            # Apply residual connection if available
            if self.use_residual and len(encoder_layer) > 2:
                res_connection = encoder_layer[1]
                residual = res_connection(x)
                features = features + residual
            
            # Store features for deep supervision
            if i > 0 and self.use_deep_supervision:
                deep_features.append(features)
            
            # Apply downsampling
            x = encoder_layer[-1](features)
            
            # Store skip connection for future use if needed
            skip_connections.append(features)
        
        # Apply attention if enabled
        if self.use_attention:
            x = self.attention(x)
        
        # Apply patch processing if enabled
        if self.use_patch_processing:
            x = self.patch_processor(x)
        
        # Global pooling to get feature vector
        x = self.spatial_pool(x)
        x = x.view(x.size(0), -1)
        
        # Apply dropout
        x = self.dropout_layer(x)
        
        # Final projection
        output = self.fc(x)
        output = F.relu(output)
        
        # Add deep supervision outputs if enabled
        if self.use_deep_supervision and len(deep_features) > 0:
            deep_outputs = [module(feat) for module, feat in zip(self.deep_outputs, deep_features)]
            return output, deep_outputs
        
        return output, None
    
    def forward(self, volumes, flags=None, time_categories=None):
        """
        Process MRI volumes across time points.
        
        Args:
            volumes: Tensor of shape [batch_size, n_time_points, D, H, W] or 
                   [batch_size, n_time_points, C, D, H, W] if multi-channel
            flags: Binary flags tensor of shape [batch_size, n_time_points],
                  where 1 indicates missing data and 0 indicates available data
            time_categories: Optional tensor of shape [batch_size, n_time_points]
                            with time point category indices
                    
        Returns:
            Tensor of shape [batch_size, output_dim] with the MRI features
        """
        batch_size = volumes.size(0)
        device = volumes.device
        
        # Handle input shape
        if volumes.dim() == 5:  # [B, T, D, H, W]
            volumes = volumes.unsqueeze(2)  # Add channel dim: [B, T, 1, D, H, W]
        
        # Default flags if not provided
        if flags is None:
            flags = torch.zeros(batch_size, self.n_time_points, device=device)
        
        # Process each time point
        time_features = []
        auxiliary_outputs = []
        
        for t in range(min(self.n_time_points, volumes.size(1))):
            # Skip if all samples in batch are missing this time point
            if flags is not None and (flags[:, t] == 1).all():
                continue
            
            # Get volumes for this time point
            vol_t = volumes[:, t]  # [B, C, D, H, W]
            
            # Get time embedding if enabled
            time_emb = None
            if self.use_time_embedding:
                time_emb = self.time_embedding(torch.tensor(t, device=device))
                time_emb = time_emb.unsqueeze(0).expand(batch_size, -1)
            
            # Process this volume
            feat_t, deep_outputs = self._process_volume(vol_t, time_emb)
            
            # Apply mask for any samples missing this time point
            if flags is not None:
                mask_t = (1.0 - flags[:, t]).view(-1, 1)
                feat_t = feat_t * mask_t
            
            time_features.append(feat_t)
            
            # Collect auxiliary outputs if available
            if deep_outputs is not None:
                auxiliary_outputs.append(deep_outputs)
        
        # If no time points were available, return zeros
        if len(time_features) == 0:
            return torch.zeros(batch_size, self.output_dim, device=device)
        
        # Stack and combine features from all time points
        all_features = torch.stack(time_features, dim=1)  # [B, T, output_dim]
        
        # Simple mean pooling across available time points
        # We first calculate a normalization factor based on available time points
        if flags is not None:
            available_count = (1.0 - flags).sum(dim=1, keepdim=True).clamp(min=1)
            combined_features = all_features.sum(dim=1) / available_count
        else:
            combined_features = all_features.mean(dim=1)
        
        # Combine with auxiliary outputs if deep supervision was used
        if self.use_deep_supervision and len(auxiliary_outputs) > 0:
            # Average deep supervision outputs across time
            avg_deep_outputs = []
            for level in range(len(self.deep_outputs)):
                level_outputs = [outputs[level] for outputs in auxiliary_outputs if level < len(outputs)]
                if level_outputs:
                    avg_deep_outputs.append(torch.stack(level_outputs, dim=1).mean(dim=1))
            
            return combined_features, avg_deep_outputs
        
        return combined_features


class SelfAttention3D(nn.Module):
    """
    Self-attention module for 3D volumes to focus on important regions.
    """
    
    def __init__(self, in_channels, reduction_ratio=8):
        super(SelfAttention3D, self).__init__()
        
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        self.inter_channels = max(in_channels // reduction_ratio, 1)
        
        # Convolutions for query, key, value
        self.query = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1)
        self.key = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1)
        self.value = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1)
        
        # Output projection
        self.out_proj = nn.Conv3d(self.inter_channels, in_channels, kernel_size=1)
        
        # Initialization
        nn.init.kaiming_normal_(self.query.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.key.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.value.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.out_proj.weight, mode='fan_out', nonlinearity='relu')
        
        if self.query.bias is not None:
            nn.init.constant_(self.query.bias, 0)
            nn.init.constant_(self.key.bias, 0)
            nn.init.constant_(self.value.bias, 0)
            nn.init.constant_(self.out_proj.bias, 0)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Compute query, key, value
        query = self.query(x).view(batch_size, self.inter_channels, -1)  # B x C' x (D*H*W)
        key = self.key(x).view(batch_size, self.inter_channels, -1)  # B x C' x (D*H*W)
        value = self.value(x).view(batch_size, self.inter_channels, -1)  # B x C' x (D*H*W)
        
        # Transpose for attention
        query = query.permute(0, 2, 1)  # B x (D*H*W) x C'
        
        # Compute attention scores
        energy = torch.bmm(query, key)  # B x (D*H*W) x (D*H*W)
        
        # Scale attention scores
        energy_shape = energy.shape
        energy = energy / (self.inter_channels ** 0.5)
        
        # Apply softmax to get attention weights
        attention = F.softmax(energy, dim=2)
        
        # Apply attention to value
        out = torch.bmm(attention, value.permute(0, 2, 1))  # B x (D*H*W) x C'
        out = out.permute(0, 2, 1)  # B x C' x (D*H*W)
        
        # Reshape to original volume format
        d, h, w = x.size(2), x.size(3), x.size(4)
        out = out.view(batch_size, self.inter_channels, d, h, w)
        
        # Output projection
        out = self.out_proj(out)
        
        # Residual connection
        out = out + x
        
        return out


class PatchProcessor3D(nn.Module):
    """
    Memory-efficient patch processing for 3D volumes.
    """
    
    def __init__(self, channels, patch_size, volume_size):
        super(PatchProcessor3D, self).__init__()
        
        self.channels = channels
        self.patch_size = patch_size
        self.volume_size = volume_size
        
        # Calculate number of patches
        self.n_patches_d = volume_size[0] // patch_size[0]
        self.n_patches_h = volume_size[1] // patch_size[1]
        self.n_patches_w = volume_size[2] // patch_size[2]
        
        # Layer for patch-wise processing
        self.patch_processor = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True)
        )
        
        # Patch aggregation with attention
        self.patch_attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Extract 3D patches
        patches = []
        for d in range(self.n_patches_d):
            for h in range(self.n_patches_h):
                for w in range(self.n_patches_w):
                    d_start = d * self.patch_size[0]
                    h_start = h * self.patch_size[1]
                    w_start = w * self.patch_size[2]
                    
                    d_end = min(d_start + self.patch_size[0], self.volume_size[0])
                    h_end = min(h_start + self.patch_size[1], self.volume_size[1])
                    w_end = min(w_start + self.patch_size[2], self.volume_size[2])
                    
                    patch = x[:, :, d_start:d_end, h_start:h_end, w_start:w_end]
                    patches.append(patch)
        
        # Process each patch
        processed_patches = []
        for patch in patches:
            processed = self.patch_processor(patch)
            attention = self.patch_attention(patch)
            weighted = processed * attention
            processed_patches.append(weighted)
        
        # Reassemble volume
        output = torch.zeros_like(x)
        patch_idx = 0
        
        for d in range(self.n_patches_d):
            for h in range(self.n_patches_h):
                for w in range(self.n_patches_w):
                    d_start = d * self.patch_size[0]
                    h_start = h * self.patch_size[1]
                    w_start = w * self.patch_size[2]
                    
                    d_end = min(d_start + self.patch_size[0], self.volume_size[0])
                    h_end = min(h_start + self.patch_size[1], self.volume_size[1])
                    w_end = min(w_start + self.patch_size[2], self.volume_size[2])
                    
                    output[:, :, d_start:d_end, h_start:h_end, w_start:w_end] = processed_patches[patch_idx]
                    patch_idx += 1
        
        return output