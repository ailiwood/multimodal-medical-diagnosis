import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple
import math

class TemporalMRIBlock(nn.Module):
    """
    Enhanced MRI encoder with temporal dynamics processing.
    Designed to handle irregular time points and missing data.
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
        temporal_fusion: str = "recurrent"  # ["recurrent", "transformer", "attention"]
    ):
        """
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

        # CNN Feature Extractor (shared across time points & slices)
        self.cnn_extractor = nn.Sequential(
            nn.Conv2d(input_channels, base_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_filters, base_filters*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_filters*2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_filters*2, base_filters*4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_filters*4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_filters*4, base_filters*4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_filters*4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.cnn_out_dim = base_filters * 4
        
        # Slice Attention
        if self.use_slice_attention:
            self.slice_attention = nn.Sequential(
                nn.Linear(self.cnn_out_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
        
        # Time Embedding
        if self.use_time_embedding:
            self.time_embedding = nn.Embedding(n_time_points, self.cnn_out_dim)
            
            # Additional time point category embedding (S, 1M, 3M, 6M, 1Y)
            self.time_category_embedding = nn.Embedding(10, self.cnn_out_dim)
            
            # Positional encoding based on relative time in months
            self.positional_encoding = PositionalEncoding(self.cnn_out_dim, dropout=0.1, max_len=48)
        
        # Temporal Fusion module
        if temporal_fusion == "recurrent":
            self.temporal_fusion_module = nn.GRU(
                input_size=self.cnn_out_dim,
                hidden_size=self.cnn_out_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if dropout > 0 else 0
            )
            temporal_output_dim = self.cnn_out_dim * 2  # bidirectional
            
        elif temporal_fusion == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.cnn_out_dim,
                nhead=4,
                dim_feedforward=self.cnn_out_dim*2,
                dropout=dropout,
                batch_first=True
            )
            self.temporal_fusion_module = nn.TransformerEncoder(
                encoder_layer,
                num_layers=2
            )
            temporal_output_dim = self.cnn_out_dim
            
        else:  # "attention"
            self.temporal_fusion_module = TemporalAttention(
                embed_dim=self.cnn_out_dim,
                num_heads=4,
                dropout=dropout
            )
            temporal_output_dim = self.cnn_out_dim
        
        # Temporal Attention
        if self.use_temporal_attention:
            self.temporal_attention = nn.Sequential(
                nn.Linear(temporal_output_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
        
        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(temporal_output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
            nn.ReLU()
        )
        
        # Missing modality compensation
        self.modality_presence_proj = nn.Sequential(
            nn.Linear(n_time_points, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
        
    def forward(self, images: torch.Tensor, flags: torch.Tensor, time_categories: Optional[torch.Tensor] = None, time_months: Optional[torch.Tensor] = None):
        """
        Process MRI data with temporal integration.
        
        Args:
            images: [batch_size, n_time_points, num_slices, H, W]
            flags: [batch_size, n_time_points] - 1 for missing, 0 for available
            time_categories: [batch_size, n_time_points] - category index for each time point (optional)
            time_months: [batch_size, n_time_points] - months value for each time point (optional)
            
        Returns:
            features: [batch_size, output_dim]
        """
        batch_size = images.size(0)
        device = images.device
        
        # Process each time point
        time_points_features = []
        presence_mask = 1.0 - flags  # Convert to 1 for present, 0 for missing
        
        for t in range(self.n_time_points):
            # Skip processing if all samples in batch are missing this time point
            if (flags[:, t] == 1).all():
                # Create zero features for this time point
                time_feat = torch.zeros(batch_size, self.cnn_out_dim, device=device)
                time_points_features.append(time_feat)
                continue
                
            # Process all slices for this time point
            slices_t = images[:, t]  # [batch_size, num_slices, H, W]
            
            # Extract features for each slice
            slice_features = []
            for s in range(self.num_slices):
                # Get single slice and process through CNN
                slice_s = slices_t[:, s].unsqueeze(1)  # Add channel dim [batch_size, 1, H, W]
                feat_s = self.cnn_extractor(slice_s)   # [batch_size, cnn_out_dim, 1, 1]
                feat_s = feat_s.view(batch_size, -1)   # [batch_size, cnn_out_dim]
                
                slice_features.append(feat_s)
                
            # Stack slice features
            slice_features = torch.stack(slice_features, dim=1)  # [batch_size, num_slices, cnn_out_dim]
            
            # Apply slice attention if enabled
            if self.use_slice_attention:
                # Calculate attention weights across slices
                attn_scores = self.slice_attention(
                    slice_features.view(-1, self.cnn_out_dim)
                ).view(batch_size, self.num_slices)
                
                # Mask out padding slices (assumed to be all zeros)
                slice_norms = torch.norm(slice_features, dim=2)
                slice_mask = (slice_norms > 1e-6).float()
                masked_attn_scores = attn_scores.masked_fill(slice_mask == 0, -1e9)
                
                # Normalize with softmax
                attn_weights = F.softmax(masked_attn_scores, dim=1).unsqueeze(2)  # [batch_size, num_slices, 1]
                
                # Apply attention weights
                time_feat = torch.sum(attn_weights * slice_features, dim=1)  # [batch_size, cnn_out_dim]
            else:
                # Simple average across slices
                time_feat = slice_features.mean(dim=1)  # [batch_size, cnn_out_dim]
            
            # Apply time embedding if enabled
            if self.use_time_embedding:
                # Basic positional embedding
                time_emb = self.time_embedding(torch.tensor(t, device=device))
                time_emb = time_emb.unsqueeze(0).expand(batch_size, -1)
                
                # Apply time category embedding if provided
                if time_categories is not None:
                    cat_emb = self.time_category_embedding(time_categories[:, t])
                    time_emb = time_emb + cat_emb
                
                # Apply positional encoding based on months if provided
                if time_months is not None:
                    # Scale months to reasonable position values (0-47 months = 4 years)
                    pos_indices = torch.clamp(time_months[:, t], 0, 47).long()
                    pos_emb = self.positional_encoding(pos_indices)
                    time_emb = time_emb + pos_emb
                
                # Add to feature
                time_feat = time_feat + time_emb
            
            # Apply mask for missing time points in the batch
            time_feat = time_feat * presence_mask[:, t].unsqueeze(1)
            
            time_points_features.append(time_feat)
            
        # Stack features from all time points
        tp_features = torch.stack(time_points_features, dim=1)  # [batch_size, n_time_points, cnn_out_dim]
        
        # Apply temporal fusion
        if self.temporal_fusion == "recurrent":
            # For GRU, we need to handle padding for missing time points
            tp_features_packed = torch.nn.utils.rnn.pack_padded_sequence(
                tp_features, 
                lengths=presence_mask.sum(dim=1).cpu().int().clamp(min=1),
                batch_first=True,
                enforce_sorted=False
            )
            
            tp_output, _ = self.temporal_fusion_module(tp_features_packed)
            
            # Unpack the sequence
            tp_output, _ = torch.nn.utils.rnn.pad_packed_sequence(
                tp_output, 
                batch_first=True,
                total_length=self.n_time_points
            )
            
        elif self.temporal_fusion == "transformer":
            # Create attention mask for transformer
            attn_mask = (flags == 1)  # True where time points are missing
            tp_output = self.temporal_fusion_module(
                tp_features,
                src_key_padding_mask=attn_mask
            )
            
        else:  # attention
            tp_output = self.temporal_fusion_module(
                tp_features,
                key_padding_mask=flags
            )
        
        # Apply temporal attention if enabled
        if self.use_temporal_attention:
            # Calculate attention weights
            temp_attn_scores = self.temporal_attention(
                tp_output.view(-1, tp_output.size(-1))
            ).view(batch_size, self.n_time_points)
            
            # Mask out missing time points
            temp_attn_scores = temp_attn_scores.masked_fill(flags.bool(), -1e9)
            
            # Normalize with softmax
            temp_attn_weights = F.softmax(temp_attn_scores, dim=1).unsqueeze(2)
            
            # Apply attention weights
            combined = torch.sum(temp_attn_weights * tp_output, dim=1)
        else:
            # Weighted average by presence
            weights = presence_mask / (presence_mask.sum(dim=1, keepdim=True) + 1e-8)
            combined = torch.sum(weights.unsqueeze(2) * tp_output, dim=1)
        
        # Modality presence features
        presence_features = self.modality_presence_proj(presence_mask)
        
        # Project to output dimension
        output = self.output_proj(combined)
        
        # Add modality presence information as residual
        output = output + 0.1 * presence_features
        
        return output


class PositionalEncoding(nn.Module):
    """
    Positional encoding for temporal values.
    """
    def __init__(self, d_model, dropout=0.1, max_len=48):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding table
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
        
    def forward(self, pos_indices):
        """
        Args:
            pos_indices: LongTensor of positional indices [batch_size]
        """
        batch_size = pos_indices.size(0)
        encoded = torch.zeros(batch_size, self.pe.size(1), device=pos_indices.device)
        
        for i in range(batch_size):
            if pos_indices[i] < self.pe.size(0):
                encoded[i] = self.pe[pos_indices[i]]
                
        return encoded


class TemporalAttention(nn.Module):
    """
    Multi-head attention module for temporal MRI features.
    """
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, x, key_padding_mask=None):
        """
        Args:
            x: [batch_size, seq_len, embed_dim]
            key_padding_mask: [batch_size, seq_len] - True for positions to mask
        """
        output, _ = self.multihead_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask
        )
        return output