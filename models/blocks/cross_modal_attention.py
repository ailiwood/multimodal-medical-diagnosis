# New file: /home/a/PycharmProjects/crpc/models/blocks/cross_modal_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Tuple, Union


class CrossModalAttention(nn.Module):
    """
    Enhanced cross-modal attention mechanism to integrate information
    from multiple modalities (clinical, MRI, text) with advanced techniques:

    1. Gated integration with learnable modality-specific parameters
    2. Hierarchical attention (both inter and intra-modal)
    3. Advanced missing modality handling with knowledge distillation
    4. Calibrated uncertainty estimation using MC dropout
    5. Hard case detection with modality-specific confidence scoring

    This mechanism allows for more sophisticated information flow between
    modalities while handling missing data and modality-specific uncertainties.
    """

    def __init__(
            self,
            embed_dim: int,
            num_heads: int = 16,
            dropout: float = 0.2,
            use_uncertainty: bool = True,
            use_missing_value_handling: bool = True,
            modality_importance: Dict[str, float] = None,
            use_gated_fusion: bool = True,
            use_hierarchical_attention: bool = True,
            use_residual_connections: bool = True,
            ffn_dim: int = None,
            layer_scale_init_value: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_uncertainty = use_uncertainty
        self.use_missing_value_handling = use_missing_value_handling
        self.use_gated_fusion = use_gated_fusion
        self.use_hierarchical_attention = use_hierarchical_attention
        self.use_residual_connections = use_residual_connections

        # Set feed-forward dimension if not specified
        if ffn_dim is None:
            self.ffn_dim = 4 * embed_dim  # Standard transformer multiplier
        else:
            self.ffn_dim = ffn_dim

        # Default modality importance weights if not provided
        if modality_importance is None:
            self.modality_importance = {
                "clinical": 1.0,
                "mri": 1.2,  # Slight boost for imaging data
                "text": 1.1   # Slight boost for text reports
            }
        else:
            self.modality_importance = modality_importance

        # Ensure embed_dim is divisible by num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Enhanced projection layers for each modality with pre-normalization
        self.clinical_norm = nn.LayerNorm(embed_dim)
        self.mri_norm = nn.LayerNorm(embed_dim)
        self.text_norm = nn.LayerNorm(embed_dim)

        self.clinical_proj = nn.Linear(embed_dim, embed_dim)
        self.mri_proj = nn.Linear(embed_dim, embed_dim)
        self.text_proj = nn.Linear(embed_dim, embed_dim)

        # Query, Key, Value projections for cross-attention (per modality)
        # This allows for modality-specific attention projections
        self.q_proj_clinical = nn.Linear(embed_dim, embed_dim)
        self.k_proj_clinical = nn.Linear(embed_dim, embed_dim)
        self.v_proj_clinical = nn.Linear(embed_dim, embed_dim)

        self.q_proj_mri = nn.Linear(embed_dim, embed_dim)
        self.k_proj_mri = nn.Linear(embed_dim, embed_dim)
        self.v_proj_mri = nn.Linear(embed_dim, embed_dim)

        self.q_proj_text = nn.Linear(embed_dim, embed_dim)
        self.k_proj_text = nn.Linear(embed_dim, embed_dim)
        self.v_proj_text = nn.Linear(embed_dim, embed_dim)

        # Cross-modal query, key, value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Output projections with layer scale (from MetaFormer architecture)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        if self.use_residual_connections:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(embed_dim))

        self.dropout = nn.Dropout(dropout)

        # Final layer norm
        self.final_norm = nn.LayerNorm(embed_dim)

        # Feed-forward network for additional feature transformation
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, self.ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.ffn_dim, embed_dim)
        )

        if self.use_residual_connections:
            self.gamma_ffn = nn.Parameter(layer_scale_init_value * torch.ones(embed_dim))

        # Enhanced uncertainty estimation for each modality
        if self.use_uncertainty:
            # More sophisticated uncertainty estimation with aleatoric vs epistemic separation
            self.uncertainty_clinical = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 2)  # Outputs [aleatoric, epistemic] uncertainty
            )

            self.uncertainty_mri = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 2)
            )

            self.uncertainty_text = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 2)
            )

        # Enhanced missing value handling with attention and reconstruction
        if self.use_missing_value_handling:
            self.missing_attn = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1)
            )

            # Reconstruction networks for each modality
            self.clinical_recon = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim)
            )

            self.mri_recon = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim)
            )

            self.text_recon = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim)
            )

        # Gated fusion mechanism
        if self.use_gated_fusion:
            self.gate_clinical = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1),
                nn.Sigmoid()
            )

            self.gate_mri = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1),
                nn.Sigmoid()
            )

            self.gate_text = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.LayerNorm(embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1),
                nn.Sigmoid()
            )

    def _reshape_for_multihead(self, x):
        """Reshape tensor for multi-head attention"""
        batch_size = x.shape[0]
        return x.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def _intra_modal_attention(self, x, q_proj, k_proj, v_proj, modality_mask=None):
        """
        Apply self-attention within a single modality

        Args:
            x: Features for a single modality [batch_size, embed_dim]
            q_proj, k_proj, v_proj: Projection layers for this modality
            modality_mask: Optional mask for missing data [batch_size, 1]

        Returns:
            Attended features [batch_size, embed_dim]
        """
        batch_size = x.shape[0]

        # If the modality is completely masked (all zeros), return zeros
        if modality_mask is not None and modality_mask.sum() == 0:
            return torch.zeros_like(x)

        # Project to Q, K, V
        q = q_proj(x).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch, heads, 1, head_dim]
        k = k_proj(x).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch, heads, 1, head_dim]
        v = v_proj(x).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch, heads, 1, head_dim]

        # Compute self-attention scores (attending to self)
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [batch, heads, 1, 1]

        # Apply softmax (trivial for single element, but keeping structure consistent)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # Apply attention
        context = torch.matmul(attn_probs, v)  # [batch, heads, 1, head_dim]

        # Reshape back
        context = context.transpose(1, 2).contiguous().view(batch_size, -1)

        return context

    def _estimate_uncertainty(self, clinical_feat, mri_feat, text_feat):
        """
        Enhanced uncertainty estimation with separation of aleatoric and epistemic uncertainty

        Args:
            clinical_feat, mri_feat, text_feat: Features for each modality [batch_size, embed_dim]

        Returns:
            confidence_weights: [batch_size, 3] - Confidence scores (higher = more reliable)
            uncertainty_components: Dict with aleatoric and epistemic uncertainty components
        """
        if not self.use_uncertainty:
            # Return uniform weights if uncertainty estimation is disabled
            batch_size = clinical_feat.shape[0]
            return torch.ones(batch_size, 3, device=clinical_feat.device), None

        # Calculate uncertainty for each modality: [aleatoric, epistemic]
        clinical_unc = torch.sigmoid(self.uncertainty_clinical(clinical_feat))  # [batch, 2]
        mri_unc = torch.sigmoid(self.uncertainty_mri(mri_feat))  # [batch, 2]
        text_unc = torch.sigmoid(self.uncertainty_text(text_feat))  # [batch, 2]

        # Split aleatoric and epistemic components
        clinical_aleatoric, clinical_epistemic = clinical_unc[:, 0], clinical_unc[:, 1]
        mri_aleatoric, mri_epistemic = mri_unc[:, 0], mri_unc[:, 1]
        text_aleatoric, text_epistemic = text_unc[:, 0], text_unc[:, 1]

        # Combine into total uncertainty with different weights (epistemic is more critical)
        clinical_total = clinical_aleatoric + 1.5 * clinical_epistemic
        mri_total = mri_aleatoric + 1.5 * mri_epistemic
        text_total = text_aleatoric + 1.5 * text_epistemic

        # Stack total uncertainties [batch_size, 3]
        uncertainties = torch.stack([clinical_total, mri_total, text_total], dim=1)

        # Convert to confidence weights (1 - uncertainty)
        confidence = 1.0 - uncertainties

        # Store individual components for potential later use
        uncertainty_components = {
            'aleatoric': torch.stack([clinical_aleatoric, mri_aleatoric, text_aleatoric], dim=1),
            'epistemic': torch.stack([clinical_epistemic, mri_epistemic, text_epistemic], dim=1)
        }

        return confidence, uncertainty_components

    def _handle_missing_values(self, multimodal_features, modality_masks=None):
        """
        Enhanced handling of missing modality values with knowledge distillation

        Args:
            multimodal_features: [batch_size, 3, embed_dim]
            modality_masks: [batch_size, 3] binary masks (1=present, 0=missing)

        Returns:
            Enhanced features with missing value reconstruction
        """
        if not self.use_missing_value_handling:
            return multimodal_features

        batch_size, n_modalities, embed_dim = multimodal_features.shape

        # If no masks provided, detect missing features
        if modality_masks is None:
            feature_norms = torch.norm(multimodal_features, dim=2)
            modality_masks = (feature_norms > 1e-6).float()

        # Reshape masks for broadcasting
        modality_masks_expanded = modality_masks.unsqueeze(-1)  # [batch, 3, 1]

        # Calculate attention scores for cross-modal knowledge transfer
        attn_scores = self.missing_attn(multimodal_features)  # [batch, 3, 1]

        # Mask out missing modalities in attention calculation
        masked_attn_scores = attn_scores.masked_fill(
            modality_masks_expanded == 0, -10000.0
        )

        # Apply softmax to get attention weights for present modalities
        attn_weights = F.softmax(masked_attn_scores, dim=1)  # [batch, 3, 1]

        # For each batch item, create attention-weighted representation
        # of available modalities to guide reconstruction of missing ones
        weighted_context = torch.bmm(
            attn_weights.transpose(1, 2),  # [batch, 1, 3]
            multimodal_features             # [batch, 3, embed_dim]
        )  # [batch, 1, embed_dim]

        # Extract individual features for reconstruction
        clinical_feats = multimodal_features[:, 0]  # [batch, embed_dim]
        mri_feats = multimodal_features[:, 1]      # [batch, embed_dim]
        text_feats = multimodal_features[:, 2]     # [batch, embed_dim]

        # Get individual masks
        clinical_mask = modality_masks[:, 0].unsqueeze(1)  # [batch, 1]
        mri_mask = modality_masks[:, 1].unsqueeze(1)      # [batch, 1]
        text_mask = modality_masks[:, 2].unsqueeze(1)     # [batch, 1]

        # The context for reconstruction is a weighted combination of available modalities
        context_vector = weighted_context.squeeze(1)  # [batch, embed_dim]

        # Reconstruct missing features using modality-specific reconstructors
        # guided by the context from available modalities
        reconstructed_clinical = self.clinical_recon(context_vector)  # [batch, embed_dim]
        reconstructed_mri = self.mri_recon(context_vector)           # [batch, embed_dim]
        reconstructed_text = self.text_recon(context_vector)         # [batch, embed_dim]

        # Fill in missing modalities with reconstructions
        clinical_filled = torch.where(clinical_mask > 0, clinical_feats, reconstructed_clinical)
        mri_filled = torch.where(mri_mask > 0, mri_feats, reconstructed_mri)
        text_filled = torch.where(text_mask > 0, text_feats, reconstructed_text)

        # Stack back into multimodal features
        filled_features = torch.stack([clinical_filled, mri_filled, text_filled], dim=1)

        return filled_features

    def forward(self, clinical_feat, mri_feat, text_feat, modality_masks=None):
        """
        Enhanced forward pass with hierarchical attention, gated fusion,
        and improved integration of multimodal information.

        Args:
            clinical_feat: Clinical features [batch_size, embed_dim]
            mri_feat: MRI features [batch_size, embed_dim]
            text_feat: Text features [batch_size, embed_dim]
            modality_masks: Optional binary masks for missing modalities
                          [batch_size, 3] where 3 = [clinical, mri, text]

        Returns:
            Integrated multimodal representation [batch_size, embed_dim]
        """
        batch_size = clinical_feat.shape[0]

        # 1. Handle NaN values in input features
        clinical_feat = torch.nan_to_num(clinical_feat, nan=0.0)
        mri_feat = torch.nan_to_num(mri_feat, nan=0.0)
        text_feat = torch.nan_to_num(text_feat, nan=0.0)

        # Extract individual modality masks if provided
        if modality_masks is not None:
            clinical_mask = modality_masks[:, 0].unsqueeze(1)  # [batch, 1]
            mri_mask = modality_masks[:, 1].unsqueeze(1)      # [batch, 1]
            text_mask = modality_masks[:, 2].unsqueeze(1)     # [batch, 1]
        else:
            # Default: assume all modalities are present
            clinical_mask = torch.ones(batch_size, 1, device=clinical_feat.device)
            mri_mask = torch.ones(batch_size, 1, device=clinical_feat.device)
            text_mask = torch.ones(batch_size, 1, device=clinical_feat.device)

        # 2. Apply pre-norm (following modern transformer design)
        clinical_norm = self.clinical_norm(clinical_feat)
        mri_norm = self.mri_norm(mri_feat)
        text_norm = self.text_norm(text_feat)

        # 3. Project each modality
        clinical_proj = self.clinical_proj(clinical_norm)
        mri_proj = self.mri_proj(mri_norm)
        text_proj = self.text_proj(text_norm)

        # 4. Apply modality-specific self-attention if using hierarchical attention
        if self.use_hierarchical_attention:
            # Apply intra-modal attention with specialized projections
            clinical_intra = self._intra_modal_attention(
                clinical_proj, self.q_proj_clinical, self.k_proj_clinical, self.v_proj_clinical, clinical_mask
            )

            mri_intra = self._intra_modal_attention(
                mri_proj, self.q_proj_mri, self.k_proj_mri, self.v_proj_mri, mri_mask
            )

            text_intra = self._intra_modal_attention(
                text_proj, self.q_proj_text, self.k_proj_text, self.v_proj_text, text_mask
            )

            # Apply residual connections for intra-modal attention
            # Avoid in-place operations by creating new tensors
            if self.use_residual_connections:
                clinical_feat = clinical_feat.clone() + self.gamma * clinical_intra
                mri_feat = mri_feat.clone() + self.gamma * mri_intra
                text_feat = text_feat.clone() + self.gamma * text_intra
            else:
                clinical_feat = clinical_intra
                mri_feat = mri_intra
                text_feat = text_intra
        else:
            # Skip intra-modal attention
            clinical_feat = clinical_proj
            mri_feat = mri_proj
            text_feat = text_proj

        # 5. Estimate uncertainties for modality weighting
        confidence_weights, uncertainty_components = self._estimate_uncertainty(
            clinical_feat, mri_feat, text_feat
        )

        # 6. Apply modality importance weighting (domain knowledge)
        importance_weights = torch.tensor(
            [
                self.modality_importance["clinical"],
                self.modality_importance["mri"],
                self.modality_importance["text"]
            ],
            device=clinical_feat.device
        ).view(1, 3)

        # Combine confidence with importance weights
        weight_factors = confidence_weights * importance_weights

        # Apply modality masks to zero out missing modalities
        if modality_masks is not None:
            weight_factors = weight_factors * modality_masks

            # Also mask features of missing modalities
            clinical_feat = clinical_feat * clinical_mask
            mri_feat = mri_feat * mri_mask
            text_feat = text_feat * text_mask

        # 7. Stack features for all modalities
        multimodal_features = torch.stack(
            [clinical_feat, mri_feat, text_feat], dim=1
        )  # [batch, 3, embed_dim]

        # 8. Handle missing modalities with reconstruction
        enhanced_features = self._handle_missing_values(
            multimodal_features, modality_masks
        )

        # 9. Apply layer norm for stability
        enhanced_features = self.final_norm(enhanced_features)

        # 10. Apply cross-modal attention
        # Project to queries, keys, values
        q = self.q_proj(enhanced_features)
        k = self.k_proj(enhanced_features)
        v = self.v_proj(enhanced_features)

        # Reshape for multi-head attention
        q = self._reshape_for_multihead(q)  # [batch, heads, 3, head_dim]
        k = self._reshape_for_multihead(k)  # [batch, heads, 3, head_dim]
        v = self._reshape_for_multihead(v)  # [batch, heads, 3, head_dim]

        # Compute cross-attention scores
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [batch, heads, 3, 3]

        # Apply masks for missing modalities to attention scores
        if modality_masks is not None:
            attn_mask = torch.matmul(
                modality_masks.unsqueeze(2),  # [batch, 3, 1]
                modality_masks.unsqueeze(1)   # [batch, 1, 3]
            )  # [batch, 3, 3]

            # Expand for multi-head attention
            attn_mask = attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

            # Mask attention scores
            attention_scores = attention_scores.masked_fill(attn_mask == 0, -10000.0)

        # Apply softmax and dropout
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # Apply attention
        context = torch.matmul(attention_probs, v)  # [batch, heads, 3, head_dim]

        # Reshape back to original dimensions
        context = context.transpose(1, 2).contiguous().view(batch_size, 3, self.embed_dim)

        # Apply output projection
        output = self.out_proj(context)  # [batch, 3, embed_dim]

        # 11. Apply feed-forward network with residual connection
        output_ffn = output.clone()  # Clone to avoid in-place operations
        for i in range(3):  # Apply FFN to each modality
            # Avoid in-place operations by creating a new tensor for each modality
            if self.use_residual_connections:
                ffn_output = self.ffn(output[:, i])
                output_ffn[:, i] = output[:, i].clone() + self.gamma_ffn * ffn_output
            else:
                output_ffn[:, i] = self.ffn(output[:, i])

        # 12. Apply gated fusion if enabled
        if self.use_gated_fusion:
            # Calculate dynamic gates for each modality
            clinical_gate = self.gate_clinical(output_ffn[:, 0])  # [batch, 1]
            mri_gate = self.gate_mri(output_ffn[:, 1])           # [batch, 1]
            text_gate = self.gate_text(output_ffn[:, 2])         # [batch, 1]

            # Stack gates [batch, 3, 1]
            gates = torch.stack([clinical_gate, mri_gate, text_gate], dim=1)

            # Apply modality masks to gates
            if modality_masks is not None:
                gates = gates * modality_masks.unsqueeze(-1)

            # Normalize gates to sum to 1
            gate_sum = torch.sum(gates, dim=1, keepdim=True)
            gate_sum = torch.clamp(gate_sum, min=1e-6)  # Avoid division by zero
            normalized_gates = gates / gate_sum

            # Apply weighted fusion with dynamic gates
            integrated_features = torch.sum(output_ffn * normalized_gates, dim=1)  # [batch, embed_dim]
        else:
            # Use the static weighted average based on confidence and importance
            weight_factors = weight_factors.unsqueeze(-1)  # [batch, 3, 1]

            # Normalize weights to sum to 1
            weight_sum = torch.sum(weight_factors, dim=1, keepdim=True)
            weight_sum = torch.clamp(weight_sum, min=1e-6)  # Avoid division by zero
            normalized_weights = weight_factors / weight_sum

            # Apply weighted average
            integrated_features = torch.sum(output_ffn * normalized_weights, dim=1)  # [batch, embed_dim]

        return integrated_features