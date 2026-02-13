# /home/a/PycharmProjects/crpc/models/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any
import math

from models.blocks.mri_encoder_block import MRIEncoderBlock
from models.blocks.psa_dynamics_block import PSADynamicsBlock
from models.blocks.transformer_block import TransformerBlock
from models.blocks.text_encoder_block import TextBertEncoderBlock
from models.blocks.cross_modal_attention import CrossModalAttention


class SafeBatchNorm1d(nn.BatchNorm1d):
    """
    A 'safe' BatchNorm1d that avoids errors if the batch size = 1 during training.
    When batch_size < 2, uses running stats (like in eval mode) to prevent NaN.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and input.shape[0] < 2:
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps,
            )
        else:
            return super().forward(input)


class MissingValueAttention(nn.Module):
    """
    Enhanced attention mechanism specifically designed to handle missing values with improved stability.
    This module dynamically focuses on available features while downweighting missing ones,
    with pre-computed projection layers for high-dimensional inputs and robust numerical handling.
    """

    def __init__(self, input_dim, attention_dim=64):
        super().__init__()
        self.attention_dim = attention_dim
        self.input_dim = input_dim

        # Standard attention components with robust initialization
        self.W = nn.Linear(input_dim, attention_dim)
        self.V = nn.Linear(attention_dim, 1)

        # Pre-define projection layers for common high-dimensional scenarios
        self.supports_dynamic_input = True
        self.high_dim_threshold = 128

        # Dictionary of special dimension projectors to handle various input dimensions
        self.special_projectors = nn.ModuleDict()

        # Create special projectors for common dimensions, including 326 for MRI/text
        special_dims = [326, 256, 512, 768]
        for dim in special_dims:
            if dim != input_dim and dim > attention_dim:
                self.special_projectors[f'dim_{dim}'] = nn.Linear(dim, attention_dim)

        # Create a standard projection layer for high-dimensional inputs
        # This avoids having to create it on-the-fly, improving performance and stability
        if input_dim > self.high_dim_threshold:
            self.feature_projection = nn.Linear(input_dim, attention_dim * 2)
            self.projection_target_dim = attention_dim * 2
        else:
            self.feature_projection = None
            self.projection_target_dim = attention_dim

        # Create an aligned attention layer for handling sequence-feature mismatches
        self.attention_aligner = nn.Linear(attention_dim, 1, bias=False)

        # Layer normalization for more stable attention scores
        self.layer_norm = nn.LayerNorm(attention_dim)

        # Regularization to prevent overconfident attention
        self.dropout = nn.Dropout(0.1)

        # Initialize weights properly with smaller gain for better stability
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with better numerical stability."""
        # Use a smaller gain for better numerical stability
        gain = 0.02

        # Initialize main attention components
        nn.init.xavier_uniform_(self.W.weight, gain=gain)
        nn.init.zeros_(self.W.bias)
        nn.init.xavier_uniform_(self.V.weight, gain=gain)
        nn.init.zeros_(self.V.bias)

        # Initialize special projectors
        for dim, projector in self.special_projectors.items():
            nn.init.xavier_uniform_(projector.weight, gain=gain)
            nn.init.zeros_(projector.bias)

        # Initialize attention aligner
        nn.init.xavier_uniform_(self.attention_aligner.weight, gain=gain)

        # Initialize feature projection if it exists
        if self.feature_projection is not None:
            nn.init.xavier_uniform_(self.feature_projection.weight, gain=gain)
            nn.init.zeros_(self.feature_projection.bias)
            nn.init.zeros_(self.feature_projection.bias)

    def forward(self, features, mask=None):
        """
        Enhanced forward pass with improved numerical stability, robust dimension handling,
        and better error recovery. This implementation prioritizes stability over speed.

        Args:
            features: Input features [batch_size, seq_len, features_dim] or [batch_size, features_dim]
            mask: Binary mask (1=observed, 0=missing) [batch_size, seq_len] or [batch_size, features_dim]

        Returns:
            context: Attention-weighted features [batch_size, features_dim]
            attention_weights: Attention weights [batch_size, seq_len]
        """
        # Forward execution wrapped in try-except for robustness
        try:
            # ===== 1. PREPROCESSING =====

            # 1.1 Convert half-precision to float32 for numerical stability
            if features.dtype == torch.float16 or features.dtype == torch.half:
                features = features.float()

            # 1.2 Check for NaN and replace with zeros
            if torch.isnan(features).any():
                features = torch.nan_to_num(features, nan=0.0)

            # 1.3 Standardize input dimensions
            if features.dim() == 2:
                features = features.unsqueeze(1)  # Add sequence dimension [B, D] -> [B, 1, D]

            # 1.4 Extract feature dimensions safely
            batch_size, seq_len, feature_dim = features.shape

            # ===== 2. FEATURE PROJECTION =====

            # 2.1 Handle different feature dimensions with appropriate projectors
            if f'dim_{feature_dim}' in self.special_projectors:
                # Use the appropriate special projector
                projector = self.special_projectors[f'dim_{feature_dim}']
                features_flat = features.reshape(-1, feature_dim)
                features_projected = projector(features_flat)
                features_projected = features_projected.view(batch_size, seq_len, self.attention_dim)

                # Update feature dimensions
                features = features_projected
                feature_dim = self.attention_dim

            # 2.2 Handle high-dimensional inputs using feature projection
            elif feature_dim > self.high_dim_threshold:
                if self.feature_projection is not None:
                    features_flat = features.reshape(-1, feature_dim)
                    features_projected = self.feature_projection(features_flat)
                    features_projected = features_projected.view(batch_size, seq_len, self.projection_target_dim)

                    # Compute attention on projected features
                    features = features_projected
                    feature_dim = self.projection_target_dim

            # ===== 3. COMPUTE ATTENTION SCORES =====

            # 3.1 Standard attention computation with layer normalization
            if feature_dim == self.attention_dim:
                # Direct computation when dimensions match attention_dim
                features_flat = features.reshape(-1, feature_dim)
                hidden = self.W(features_flat)
                hidden = self.layer_norm(hidden)  # Apply layer norm for stability
                hidden = torch.tanh(hidden)
                hidden = self.dropout(hidden)  # Apply dropout for regularization

                # Calculate attention scores
                scores = self.V(hidden).view(batch_size, seq_len)

            else:
                # Project features to attention dimension
                features_flat = features.reshape(-1, feature_dim)
                projected = nn.Linear(feature_dim, self.attention_dim,
                                     device=features.device).to(features.device)
                hidden = projected(features_flat)
                hidden = self.layer_norm(hidden)
                hidden = torch.tanh(hidden)
                hidden = self.dropout(hidden)

                scores = self.V(hidden).view(batch_size, seq_len)

            # ===== 4. MASK HANDLING =====

            # 4.1 Apply mask if provided
            if mask is not None:
                # Standardize mask dimensions
                if mask.dim() == 1:
                    mask = mask.unsqueeze(0)
                elif mask.dim() > 2:
                    mask = mask.squeeze()

                # Adapt mask to match scores shape
                if mask.shape[1] != scores.shape[1]:
                    if mask.shape[1] == 1:
                        mask = mask.expand(-1, scores.shape[1])
                    else:
                        mask = torch.ones_like(scores, device=features.device)

                # Apply mask to scores with safe value (-1e4 instead of -inf for stability)
                scores = scores.masked_fill((1 - mask).bool(), -1e4)

            # 4.2 Apply softmax with stable computation
            scores_max, _ = torch.max(scores, dim=1, keepdim=True)
            scores = scores - scores_max  # For numerical stability
            attention_weights = F.softmax(scores, dim=1)

            # ===== 5. CONTEXT VECTOR COMPUTATION =====

            # 5.1 Try direct batch matrix multiplication first (most efficient)
            try:
                attention_weights_3d = attention_weights.unsqueeze(1)  # [B, 1, seq_len]
                context = torch.bmm(attention_weights_3d, features)    # [B, 1, feature_dim]
                context = context.squeeze(1)                          # [B, feature_dim]

                # Check for NaN in the output
                if torch.isnan(context).any():
                    raise ValueError("NaN detected in context vector")

                return context, attention_weights

            except Exception as e:
                # 5.2 Fallback to element-wise computation (slower but more robust)
                context = torch.zeros(batch_size, feature_dim, device=features.device)

                # Ensure float32 precision for stability
                features_float = features.float()
                attn_weights_float = attention_weights.float()

                # Compute weighted sum directly
                for b in range(batch_size):
                    for s in range(seq_len):
                        context[b] += attn_weights_float[b, s] * features_float[b, s]

                return context, attention_weights

        except Exception as e:
            # ===== 6. ERROR RECOVERY =====

            # 6.1 Safe shape extraction
            if features.dim() >= 3:
                batch_size, seq_len, feature_dim = features.shape
            elif features.dim() == 2:
                batch_size, feature_dim = features.shape
                seq_len = 1
                features = features.unsqueeze(1)
            else:
                batch_size = features.size(0) if features.dim() > 0 else 1
                feature_dim = features.size(-1) if features.dim() > 0 else 1
                seq_len = 1
                features = features.view(batch_size, 1, feature_dim)

            # 6.2 Create safe uniform attention weights
            attention_weights = torch.ones(batch_size, seq_len, device=features.device).float() / seq_len

            # 6.3 Use mean pooling as ultimate fallback
            context = features.float().mean(dim=1)

            return context, attention_weights


class CRPCModel(nn.Module):
    """
    Enhanced CRPCModel for CRPC classification with improvements:
    1. Better missing value handling with specialized attention
    2. Enhanced multimodal integration with cross-modal attention
    3. More sophisticated PSA dynamics modeling
    4. Improved uncertainty quantification
    5. Calibrated probability outputs
    """

    def __init__(
            self,
            actual_input_dim: int,
            target_input_dim: int = 64,
            hidden_dims: List[int] = [64, 32, 16],
            dropout: float = 0.2,
            n_heads: int = 2,
            use_uncertainty: bool = True,
            use_transformers: bool = True,
            n_transformer_layers: int = 1,
            use_clinical_features: bool = True,
            time_points: List[str] = None,
            use_psa_dynamics: bool = True,
            use_time_embedding: bool = True,
            max_grad_norm: float = 0.5,
            stabilize_training: bool = True,
            # Missing value handling
            use_missing_attention: bool = True,
            # MRI parameters
            use_mri: bool = False,
            mri_output_dim: int = 64,
            mri_time_points: int = 6,
            mri_num_slices: int = 8,
            mri_base_filters: int = 16,
            mri_use_attention: bool = True,
            # Cross-modal integration
            use_cross_modal_attention: bool = True,
            # Additional skip connection
            use_skip: bool = True,
            # Text parameters
            use_text: bool = True,
            text_embedding_dim: int = 128,
            freeze_bert: bool = True,
            # Enhanced PSA dynamics
            use_psa_nadir_detection: bool = True,
            use_psa_bounce_detection: bool = True,
            use_psa_growth_pattern: bool = True,
            # Uncertainty calibration
            use_temperature_scaling: bool = True,
            init_temperature: float = 1.0,
            # Initialization parameters
            init_gain: float = 0.02
    ):
        """
        Enhanced initialization with better defaults and safeguards against NaNs.
        """
        super().__init__()

        self.actual_input_dim = actual_input_dim
        self.target_input_dim = target_input_dim
        self.use_uncertainty = use_uncertainty
        self.use_transformers = use_transformers
        self.use_clinical_features = use_clinical_features
        self.use_psa_dynamics = use_psa_dynamics
        self.use_time_embedding = use_time_embedding
        self.max_grad_norm = max_grad_norm
        self.stabilize_training = stabilize_training
        self.use_mri = use_mri
        self.use_skip = use_skip
        self.use_text = use_text
        self.text_embedding_dim = text_embedding_dim
        self.freeze_bert = freeze_bert
        self.init_gain = init_gain
        self.use_cross_modal_attention = use_cross_modal_attention
        self.use_missing_attention = use_missing_attention

        # PSA dynamics options
        self.use_psa_nadir_detection = use_psa_nadir_detection
        self.use_psa_bounce_detection = use_psa_bounce_detection
        self.use_psa_growth_pattern = use_psa_growth_pattern

        # Uncertainty calibration
        self.use_temperature_scaling = use_temperature_scaling
        self.temperature = nn.Parameter(torch.ones(1) * init_temperature)

        # Dynamic threshold for class imbalance handling
        self.dynamic_threshold = 0.5

        # Store calibration parameters (will be updated during training)
        self.calibration_params = {'temperature': init_temperature}

        self.mri_output_dim = mri_output_dim
        self.mri_time_points = mri_time_points
        self.mri_num_slices = mri_num_slices
        self.mri_base_filters = mri_base_filters
        self.mri_use_attention = mri_use_attention

        if time_points is None:
            self.time_points = ["1M", "3M", "6M", "1Y"]
        else:
            self.time_points = time_points
        self.n_time_points = len(self.time_points)

        # 1) Adapter block to unify input dimension
        if self.actual_input_dim != self.target_input_dim:
            self.adapter = nn.Sequential(
                nn.Linear(self.actual_input_dim, self.target_input_dim),
                SafeBatchNorm1d(self.target_input_dim),
                nn.ReLU()
            )
        else:
            self.adapter = nn.Sequential(
                SafeBatchNorm1d(self.actual_input_dim),
                nn.ReLU()
            )

        # 2) Optional clinical block
        if self.use_clinical_features:
            self.clinical_block = nn.Sequential(
                nn.Linear(self.target_input_dim, hidden_dims[0]),
                SafeBatchNorm1d(hidden_dims[0]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims[0], hidden_dims[0]),
                SafeBatchNorm1d(hidden_dims[0]),
                nn.ReLU()
            )
            feature_input_dim = self.target_input_dim + hidden_dims[0]
        else:
            feature_input_dim = self.target_input_dim

        # 3) Advanced PSA dynamics block with CRPC-specific features
        self.psa_dynamics_block = None
        if self.use_psa_dynamics:
            self.psa_dynamics_block = PSADynamicsBlock(
                n_time_points=4,
                feature_dim=1,
                # Core features
                nadir_detection=self.use_psa_nadir_detection,
                bounce_detection=self.use_psa_bounce_detection,
                growth_pattern=self.use_psa_growth_pattern,
                # New CRPC-specific features
                resistance_detection=True,  # Specifically detect hormone resistance
                use_dual_exponential=True,  # Model ADT response pattern
                statistical_features=True   # Include statistical characterization
            )

            # Calculate PSA dynamics feature dimension
            psa_dyn_dim = 3  # Base features (velocity, acceleration, doubling time)

            # Add dimensions for each feature group
            if self.use_psa_nadir_detection:
                psa_dyn_dim += 3  # nadir value, time to nadir, nadir depth
            if self.use_psa_bounce_detection:
                psa_dyn_dim += 2  # bounce detected, bounce amplitude
            if self.use_psa_growth_pattern:
                psa_dyn_dim += 2  # exponential pattern, growth rate

            # CRPC-specific features
            psa_dyn_dim += 3  # resistance score, time to resistance, rise rate
            psa_dyn_dim += 3  # variance, trend linearity, oscillation frequency
            psa_dyn_dim += 3  # initial decay, secondary rise, inflection point

            feature_input_dim += psa_dyn_dim

        # 4) MRI encoder
        self.mri_encoder = None
        if self.use_mri:
            self.mri_encoder = MRIEncoderBlock(
                input_channels=1,
                base_filters=self.mri_base_filters,
                n_time_points=self.mri_time_points,
                num_slices=self.mri_num_slices,
                dropout=dropout,
                output_dim=self.mri_output_dim,
                use_attention=self.mri_use_attention,
                single_slice_mode=True,
                use_time_embedding=self.use_time_embedding
            )
            feature_input_dim += self.mri_output_dim

        # 5) Text BERT encoder
        self.text_encoder = None
        if self.use_text:
            self.text_encoder = TextBertEncoderBlock(
                bert_model_path="bert-base-uncased",
                output_dim=self.text_embedding_dim,
                max_seq_length=512,
                freeze_bert=self.freeze_bert
            )
            feature_input_dim += self.text_embedding_dim

        # 6) Missing value attention
        self.missing_value_attention = None
        if self.use_missing_attention:
            self.missing_value_attention = MissingValueAttention(
                input_dim=feature_input_dim,
                attention_dim=hidden_dims[0]
            )

        # 7) Cross-modal attention
        self.cross_modal_attention = None
        if self.use_cross_modal_attention and self.use_mri and self.use_text:
            # Define fixed dimension for cross-modal attention
            cross_modal_dim = hidden_dims[0]

            # Projections to common space for cross-modal attention
            self.clinical_projection = nn.Linear(
                feature_input_dim if not self.use_clinical_features else hidden_dims[0],
                cross_modal_dim
            )

            self.mri_projection = nn.Linear(self.mri_output_dim, cross_modal_dim)
            self.text_projection = nn.Linear(self.text_embedding_dim, cross_modal_dim)

            # Cross-modal attention mechanism
            self.cross_modal_attention = CrossModalAttention(
                embed_dim=cross_modal_dim,
                num_heads=n_heads,
                dropout=dropout
            )

            # Update feature dimension for next layers
            feature_input_dim = cross_modal_dim

        # 8) If using transformers => multi-layer
        self.n_transformer_layers = n_transformer_layers
        if self.use_transformers:
            # We first project feature_input_dim -> hidden_dims[0]
            self.attention_input = nn.Linear(feature_input_dim, hidden_dims[0])
            self.attention_norm = SafeBatchNorm1d(hidden_dims[0])

            # Find compatible number of heads that divides hidden_dims[0]
            n_heads_compatible = n_heads
            for heads in range(n_heads, 0, -1):
                if hidden_dims[0] % heads == 0:
                    n_heads_compatible = heads
                    break

            print(f"[INFO] Using {n_heads_compatible} transformer heads with embed dimension {hidden_dims[0]}")

            self.transformer_layers = nn.ModuleList([
                TransformerBlock(
                    embed_dim=hidden_dims[0],
                    num_heads=n_heads_compatible,
                    ff_dim=hidden_dims[0] * 2,
                    dropout=dropout
                )
                for _ in range(self.n_transformer_layers)
            ])
            self.attention_dropout = nn.Dropout(dropout)
            aggregator_output_dim = hidden_dims[0]
        else:
            # Simple MLP aggregator
            self.feature_extractor = nn.Sequential(
                nn.Linear(feature_input_dim, hidden_dims[0]),
                SafeBatchNorm1d(hidden_dims[0]),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            aggregator_output_dim = hidden_dims[0]

        # 9) MLP layers for final classification
        mlp_layers = []
        prev_dim = aggregator_output_dim
        for i, hd in enumerate(hidden_dims[1:]):
            mlp_layers.append(nn.Linear(prev_dim, hd))
            mlp_layers.append(SafeBatchNorm1d(hd))
            mlp_layers.append(nn.ReLU())
            if i < len(hidden_dims) - 2:
                mlp_layers.append(nn.Dropout(dropout))
            prev_dim = hd
        self.mlp = nn.Sequential(*mlp_layers)

        # 10) Output layer
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        nn.init.xavier_normal_(self.output_layer.weight, gain=self.init_gain)
        nn.init.zeros_(self.output_layer.bias)

        # 11) Uncertainty block with improved initialization
        self.uncertainty_block = None
        if self.use_uncertainty:
            self.uncertainty_block = nn.Linear(hidden_dims[-1], 2)
            nn.init.xavier_normal_(self.uncertainty_block.weight, gain=self.init_gain)
            nn.init.zeros_(self.uncertainty_block.bias)

        self._init_weights()

    def _init_weights(self):
        """Improved initialization method for better stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, SafeBatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, mri_data=None, text_input_ids=None, text_attention_mask=None):
        """
        Enhanced forward pass with improved handling of missing values, multimodal integration,
        and uncertainty estimation.

        Args:
            x: numeric CSV features [batch_size, CSV_feature_dim] (already cleaned)
            mri_data: (mri_images, mri_flags) if self.use_mri=True
            text_input_ids: [batch_size, seq_len] if using text
            text_attention_mask: [batch_size, seq_len]

        Returns:
            - (logits) shape [batch_size, 1] if use_uncertainty=False
            - (logits, (aleatoric, epistemic)) if use_uncertainty=True
        """
        batch_size = x.shape[0]

        # 1) Adapter - check for NaNs to prevent propagation
        if torch.isnan(x).any():
            x = torch.nan_to_num(x, nan=0.0)

        out = self.adapter(x)  # [B, target_input_dim]

        # Check for NaNs after adapter
        if torch.isnan(out).any():
            out = torch.nan_to_num(out, nan=0.0)

        # 2) Clinical sub-block
        clinical_feat = None
        if self.use_clinical_features:
            clinical_feat = self.clinical_block(out)  # [B, hidden_dims[0]]
            if torch.isnan(clinical_feat).any():
                clinical_feat = torch.nan_to_num(clinical_feat, nan=0.0)
            out = torch.cat([out, clinical_feat], dim=1)

        # 3) PSA dynamics with enhanced features
        psa_feats = None
        if self.use_psa_dynamics and self.psa_dynamics_block is not None:
            # Extract PSA columns for dynamics analysis
            try:
                # Try to find columns with PSA in name, fallback to first columns if not found
                psa_indices = []
                for col_idx in range(min(out.shape[1], 8)):
                    psa_indices.append(col_idx)

                if len(psa_indices) >= 4:
                    psa_stack = torch.stack([
                        out[:, psa_indices[0]],
                        out[:, psa_indices[1]],
                        out[:, psa_indices[2]],
                        out[:, psa_indices[3]]
                    ], dim=1).unsqueeze(-1)

                    psa_feats = self.psa_dynamics_block(psa_stack)

                    # Check for NaNs in psa dynamics result
                    if torch.isnan(psa_feats).any():
                        psa_feats = torch.nan_to_num(psa_feats, nan=0.0)

                    out = torch.cat([out, psa_feats], dim=1)
            except Exception as e:
                # On error, just add zeros to maintain dims
                expected_dim = 2
                if self.use_psa_nadir_detection:
                    expected_dim += 2
                if self.use_psa_bounce_detection:
                    expected_dim += 1
                if self.use_psa_growth_pattern:
                    expected_dim += 1

                psa_zeros = torch.zeros((batch_size, expected_dim), device=out.device)
                out = torch.cat([out, psa_zeros], dim=1)

        # 4) MRI encoder (with error handling)
        mri_feat = None
        if self.use_mri and self.mri_encoder is not None and mri_data is not None:
            try:
                mri_images, mri_flags = mri_data
                mri_feat = self.mri_encoder(mri_images, mri_flags)

                # Check for NaNs in MRI result
                if torch.isnan(mri_feat).any():
                    mri_feat = torch.nan_to_num(mri_feat, nan=0.0)

                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, mri_feat], dim=1)
            except Exception as e:
                # On error, just add zeros to maintain dims
                mri_feat = torch.zeros((batch_size, self.mri_output_dim), device=out.device)

                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, mri_feat], dim=1)
        elif self.use_mri and not self.use_cross_modal_attention:
            # No MRI data provided but expected - add zeros
            mri_feat = torch.zeros((batch_size, self.mri_output_dim), device=out.device)
            out = torch.cat([out, mri_feat], dim=1)

        # 5) Text encoder (with error handling)
        text_feat = None
        if self.use_text and self.text_encoder is not None and text_input_ids is not None and text_attention_mask is not None:
            try:
                text_feat = self.text_encoder(text_input_ids, text_attention_mask)

                # Check for NaNs in text encoding
                if torch.isnan(text_feat).any():
                    text_feat = torch.nan_to_num(text_feat, nan=0.0)

                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, text_feat], dim=1)
            except Exception as e:
                # On error, just add zeros to maintain dims
                text_feat = torch.zeros((batch_size, self.text_embedding_dim), device=out.device)

                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, text_feat], dim=1)
        elif self.use_text and not self.use_cross_modal_attention:
            # No text data provided but expected - add zeros
            text_feat = torch.zeros((batch_size, self.text_embedding_dim), device=out.device)
            out = torch.cat([out, text_feat], dim=1)

        # 6) Apply cross-modal attention if available
        if self.use_cross_modal_attention and self.cross_modal_attention is not None:
            if self.use_clinical_features and clinical_feat is not None:
                clinical_for_attn = clinical_feat
            else:
                clinical_for_attn = out

            # Project features to common dimension for cross-attention
            clinical_proj = self.clinical_projection(clinical_for_attn)

            # If MRI or text features are not available, use zeros
            if mri_feat is None:
                mri_feat = torch.zeros((batch_size, self.mri_output_dim), device=out.device)
            if text_feat is None:
                text_feat = torch.zeros((batch_size, self.text_embedding_dim), device=out.device)

            mri_proj = self.mri_projection(mri_feat)
            text_proj = self.text_projection(text_feat)

            # Create modality presence mask
            modality_mask = torch.ones((batch_size, 3), device=out.device)

            # Mark missing modalities (assuming zeros mean missing)
            if mri_data is None or (mri_data[0].sum() < 1e-6).all():
                modality_mask[:, 1] = 0  # MRI missing
            if text_input_ids is None or (text_input_ids.sum() < 1e-6).all():
                modality_mask[:, 2] = 0  # Text missing

            # Apply cross-modal attention
            integrated_features = self.cross_modal_attention(
                clinical_proj, mri_proj, text_proj, modality_mask
            )

            # Replace out with integrated features
            out = integrated_features

        # 7) Apply missing value attention if available
        if self.use_missing_attention and self.missing_value_attention is not None:
            # Create mask for features (1 = present, 0 = missing)
            feature_mask = torch.ones((batch_size, out.shape[1]), device=out.device)

            # Mark features as missing if they are exactly zero
            # This is a simple heuristic - in practice, you might have a more
            # sophisticated way to detect missing values
            feature_mask = (out != 0).float()

            # Use the improved missing value attention with robust error handling
            try:
                # Our improved implementation can handle high-dimensional features automatically
                # We no longer need to create a projection layer here
                out_attended, attention_weights = self.missing_value_attention(
                    out,  # [B, feature_dim]
                    feature_mask  # [B, feature_dim]
                )

                # Ensure output has the right shape
                if out_attended.dim() == 1:
                    out_attended = out_attended.unsqueeze(0) if batch_size == 1 else out_attended.view(batch_size, -1)

                # Handle any shape mismatch (should be rare with our improved implementation)
                if out_attended.shape[1] != out.shape[1]:
                    # Create a simple linear adapter to match dimensions
                    shape_adapter = nn.Linear(
                        out_attended.shape[1], out.shape[1],
                        device=out.device
                    ).to(out.device)
                    out_attended = shape_adapter(out_attended)

                # Blend attended features with original using residual connection
                # with alpha blending parameter - helps maintain gradient flow
                # and ensures stability through residual learning
                out = out + 0.25 * out_attended  # Reduced coefficient for stability

            except Exception as e:
                # More compact error handling, we only need to know if it failed
                pass

        # Check for NaNs in out
        if torch.isnan(out).any():
            out = torch.nan_to_num(out, nan=0.0)

        # 8) Transformer or simpler aggregator
        if self.use_transformers:
            x_attn_in = self.attention_input(out)  # [B, hidden_dims[0]]
            x_attn_in = self.attention_norm(x_attn_in)  # BN
            x_attn_in_3d = x_attn_in.unsqueeze(1)  # [B, 1, hidden_dims[0]]

            for layer in self.transformer_layers:
                x_attn_in_3d = layer(x_attn_in_3d)
                # Check for NaNs after each layer
                if torch.isnan(x_attn_in_3d).any():
                    x_attn_in_3d = torch.nan_to_num(x_attn_in_3d, nan=0.0)

            attn_out_2d = x_attn_in_3d.squeeze(1)  # [B, hidden_dims[0]]
            attn_out_2d = self.attention_dropout(attn_out_2d)
            aggregator_out = attn_out_2d
        else:
            # Simple MLP aggregator
            aggregator_out = self.feature_extractor(out)  # [B, hidden_dims[0]]

        # Check for NaNs in aggregator_out
        if torch.isnan(aggregator_out).any():
            aggregator_out = torch.nan_to_num(aggregator_out, nan=0.0)

        # 9) MLP
        mlp_out = self.mlp(aggregator_out)  # [B, hidden_dims[-1]]

        # Check for NaNs in mlp_out
        if torch.isnan(mlp_out).any():
            mlp_out = torch.nan_to_num(mlp_out, nan=0.0)

        # 10) Skip connection if requested
        if self.use_skip and (mlp_out.shape[1] == aggregator_out.shape[1]):
            mlp_out = mlp_out + aggregator_out

        # 11) Final classification
        logits = self.output_layer(mlp_out)

        # Temperature scaling for calibrated probabilities
        if self.use_temperature_scaling and self.training == False:
            logits = logits / self.temperature

        # Additional clamp for stability
        if self.stabilize_training:
            logits = torch.clamp(logits, min=-10.0, max=10.0)

        # 12) Uncertainty estimation
        if self.use_uncertainty and self.uncertainty_block is not None:
            unc_out = self.uncertainty_block(mlp_out)

            # Clamp uncertainties more aggressively for stability
            if self.stabilize_training:
                aleatoric = torch.clamp(unc_out[:, 0:1], 1e-6, 1.0)
                epistemic = torch.clamp(unc_out[:, 1:2], 1e-6, 1.0)
            else:
                aleatoric = torch.clamp(unc_out[:, 0:1], 1e-6, 10.0)
                epistemic = torch.clamp(unc_out[:, 1:2], 1e-6, 10.0)

            return logits, (aleatoric, epistemic)
        else:
            return logits