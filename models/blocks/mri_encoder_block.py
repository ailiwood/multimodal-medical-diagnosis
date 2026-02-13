import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class MRIEncoderBlock(nn.Module):
    """
    A simpler MRI encoder with optional single-slice mode and attention.
    Now also supports use_time_embedding to embed each time index into the features.
    """

    def __init__(
        self,
        input_channels: int = 1,
        base_filters: int = 16,
        n_time_points: int = 4,
        num_slices: int = 8,
        dropout: float = 0.1,
        output_dim: int = 64,
        use_attention: bool = True,
        single_slice_mode: bool = True,
        use_time_embedding: bool = False  # NEW
    ):
        """
        Args:
            input_channels: number of channels (1 for MRI).
            base_filters: dimension of conv filters.
            n_time_points: how many time points of MRI data.
            num_slices: how many slices per time point.
            dropout: dropout rate.
            output_dim: final output dimension for the MRI block.
            use_attention: whether to do minimal attention across time points.
            single_slice_mode: whether to only use the middle slice to save memory.
            use_time_embedding: if True, add an embedding for each time point t, and add it to the slice feature.
        """
        super().__init__()
        self.input_channels = input_channels
        self.base_filters = base_filters
        self.n_time_points = n_time_points
        self.num_slices = num_slices
        self.dropout = dropout
        self.output_dim = output_dim
        self.use_attention = use_attention
        self.single_slice_mode = single_slice_mode
        self.use_time_embedding = use_time_embedding

        self.slice_conv = nn.Sequential(
            nn.Conv2d(input_channels, base_filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_filters, base_filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.slice_conv_out_dim = base_filters

        self.slice_project = nn.Linear(self.slice_conv_out_dim, self.slice_conv_out_dim)
        self.dropout_layer = nn.Dropout(self.dropout)

        # Time-point embedding (optional)
        if self.use_time_embedding:
            self.time_embedding = nn.Embedding(self.n_time_points, self.slice_conv_out_dim)
        else:
            self.time_embedding = None

        # Simple attention or average
        if self.use_attention:
            self.time_attention = nn.Sequential(
                nn.Linear(self.slice_conv_out_dim, 1),
                nn.Softmax(dim=1)
            )

        self.output_proj = nn.Sequential(
            nn.Linear(self.slice_conv_out_dim, output_dim),
            nn.Dropout(self.dropout),
            nn.ReLU()
        )

    def forward(self, images: torch.Tensor, flags: torch.Tensor):
        """
        images: [batch_size, n_time_points, num_slices, H, W]
        flags:  [batch_size, n_time_points]
        """
        bsz = images.size(0)

        time_point_feats = []
        for t in range(self.n_time_points):
            slices_t = images[:, t]  # [bsz, num_slices, H, W]

            if self.single_slice_mode:
                mid_index = self.num_slices // 2
                chosen_slice = slices_t[:, mid_index].unsqueeze(1)  # [bsz, 1, H, W]
                slice_feat = self.slice_conv(chosen_slice)         # => [bsz, base_filters, 1, 1]
                slice_feat = slice_feat.view(bsz, -1)              # => [bsz, base_filters]
            else:
                # average across all slices
                slice_feats = []
                for s_idx in range(self.num_slices):
                    one_slice = slices_t[:, s_idx].unsqueeze(1)
                    feat_s = self.slice_conv(one_slice)
                    feat_s = feat_s.view(bsz, -1)
                    slice_feats.append(feat_s)
                slice_feats = torch.stack(slice_feats, dim=1)  # [bsz, num_slices, base_filters]
                slice_feat = slice_feats.mean(dim=1)

            slice_feat = self.slice_project(slice_feat)  # => [bsz, base_filters]
            slice_feat = F.relu(slice_feat)

            # Optional time embedding
            if self.time_embedding is not None:
                # shape => [bsz, base_filters]
                time_emb = self.time_embedding(torch.tensor(t, device=images.device))
                # time_emb shape => [base_filters], we need to expand to [bsz, base_filters]
                time_emb = time_emb.unsqueeze(0).expand(bsz, -1)
                slice_feat = slice_feat + time_emb

            time_point_feats.append(slice_feat)

        # [bsz, n_time_points, base_filters]
        tp_stack = torch.stack(time_point_feats, dim=1)
        # apply dropout
        tp_stack = self.dropout_layer(tp_stack)

        if self.use_attention:
            attn_scores = self.time_attention(tp_stack)  # => [bsz, n_time_points, 1]
            combined = (attn_scores * tp_stack).sum(dim=1)
        else:
            combined = tp_stack.mean(dim=1)

        out = self.output_proj(combined)  # => [bsz, output_dim]
        return out
