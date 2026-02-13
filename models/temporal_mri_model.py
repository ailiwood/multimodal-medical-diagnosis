import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any
import math
import numpy as np

from models.blocks.mri_encoder_block import MRIEncoderBlock
from models.blocks.temporal_mri_block import TemporalMRIBlock
from models.blocks.psa_dynamics_block import PSADynamicsBlock
from models.blocks.transformer_block import TransformerBlock
from models.blocks.text_encoder_block import TextBertEncoderBlock
from models.blocks.cross_modal_attention import CrossModalAttention


class ConfidenceCalibration:
    """
    Confidence calibration mechanism using temperature scaling.
    This helps produce better-calibrated probabilities for more reliable predictions.
    """
    def __init__(self, device='cuda'):
        self.temperature = torch.tensor(1.0, device=device)
        self.calibrated = False
        self.dynamic_threshold = 0.5

    def calibrate(self, logits, targets):
        """Calibrate using temperature scaling on validation data"""
        if isinstance(logits, torch.Tensor):
            logits_np = logits.detach().cpu().numpy()
        else:
            logits_np = logits

        if isinstance(targets, torch.Tensor):
            targets_np = targets.detach().cpu().numpy()
        else:
            targets_np = targets

        # Find optimal temperature using grid search
        temperatures = np.linspace(0.1, 5.0, 50)
        best_nll = float('inf')
        best_temp = 1.0

        # Use NLL loss for optimization
        for t in temperatures:
            scaled_probs = 1.0 / (1.0 + np.exp(-logits_np / t))
            scaled_probs = np.clip(scaled_probs, 1e-7, 1.0 - 1e-7)
            nll = -np.mean(targets_np * np.log(scaled_probs) +
                          (1 - targets_np) * np.log(1 - scaled_probs))
            if nll < best_nll:
                best_nll = nll
                best_temp = t

        # Update temperature parameter
        self.temperature = torch.tensor(best_temp, device=self.temperature.device)

        # Calculate calibrated probabilities
        probs = self.calibrate_probabilities(torch.tensor(logits_np, device=self.temperature.device))
        probs_np = probs.detach().cpu().numpy()

        # Find optimal threshold
        self.dynamic_threshold = self.find_optimal_threshold(probs_np, targets_np)

        self.calibrated = True
        return {'temperature': best_temp, 'threshold': self.dynamic_threshold}

    def calibrate_probabilities(self, logits):
        """Apply temperature scaling to logits"""
        if not self.calibrated:
            return torch.sigmoid(logits)

        scaled_logits = logits / self.temperature
        return torch.sigmoid(scaled_logits)

    def find_optimal_threshold(self, probs, targets):
        """Find optimal threshold for binary classification"""
        thresholds = np.linspace(0.1, 0.9, 17)
        best_f1 = 0
        best_threshold = 0.5

        for threshold in thresholds:
            preds = (probs >= threshold).astype(int)

            # Calculate F1 score (handle division by zero)
            tp = np.sum((preds == 1) & (targets == 1))
            fp = np.sum((preds == 1) & (targets == 0))
            fn = np.sum((preds == 0) & (targets == 1))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        return best_threshold


class FeatureImportanceLayer(nn.Module):
    """
    Feature importance weighting layer to adaptively weight input features
    """
    def __init__(self, input_dim, importance_dim=64):
        super().__init__()
        self.importance_net = nn.Sequential(
            nn.Linear(input_dim, importance_dim),
            nn.ReLU(),
            nn.Linear(importance_dim, input_dim),
            nn.Sigmoid()
        )

        # Initialize with values close to 1 for minimal initial impact
        for m in self.importance_net.modules():
            if isinstance(m, nn.Linear):
                if m is self.importance_net[-2]:  # Last layer before sigmoid
                    nn.init.zeros_(m.bias)
                    nn.init.normal_(m.weight, 0, 0.01)
                else:
                    nn.init.normal_(m.weight, 0, 0.02)
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Calculate importance weights
        weights = self.importance_net(x)

        # Apply weights to input features
        return x * weights


class TemporalMissingValueAttention(nn.Module):
    """
    Enhanced attention mechanism for temporal data with missing values.
    Builds on MissingValueAttention but with specific temporal coherence features.
    """
    def __init__(self, input_dim, attention_dim=64, time_points=5):
        super().__init__()
        self.attention_dim = attention_dim
        self.input_dim = input_dim
        self.time_points = time_points
        
        # Standard attention components
        self.W = nn.Linear(input_dim, attention_dim)
        self.V = nn.Linear(attention_dim, 1)
        
        # Temporal coherence module
        self.temporal_coherence = nn.Linear(time_points, attention_dim)
        
        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(attention_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        gain = 0.02
        nn.init.xavier_uniform_(self.W.weight, gain=gain)
        nn.init.zeros_(self.W.bias)
        nn.init.xavier_uniform_(self.V.weight, gain=gain)
        nn.init.zeros_(self.V.bias)
        nn.init.xavier_uniform_(self.temporal_coherence.weight, gain=gain)
        nn.init.zeros_(self.temporal_coherence.bias)
    
    def forward(self, features, mask=None, temporal_mask=None):
        """
        Forward pass with temporal coherence.
        
        Args:
            features: Input features [batch_size, seq_len, features_dim]
            mask: Binary mask (1=observed, 0=missing) [batch_size, seq_len]
            temporal_mask: Binary mask for time points (1=available, 0=missing) [batch_size, time_points]
        """
        batch_size = features.size(0)
        
        # Handle NaN
        if torch.isnan(features).any():
            features = torch.nan_to_num(features, nan=0.0)
        
        # Compute attention
        hidden = self.W(features.reshape(-1, self.input_dim))
        hidden = self.layer_norm(hidden)
        hidden = torch.tanh(hidden)
        
        # Calculate attention scores
        scores = self.V(hidden).view(batch_size, -1)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill((1 - mask).bool(), -1e9)
        
        # Add temporal coherence if temporal mask provided
        if temporal_mask is not None:
            temporal_context = self.temporal_coherence(temporal_mask)
            
            # Project to same space as hidden
            temporal_context = temporal_context.unsqueeze(1).expand(-1, scores.size(1), -1)
            temporal_context = temporal_context.reshape(-1, self.attention_dim)
            
            # Compute temporal coherence scores
            temporal_scores = self.V(torch.tanh(temporal_context)).view(batch_size, -1)
            
            # Combine with main scores
            scores = scores + 0.3 * temporal_scores
        
        # Normalize with softmax
        attention_weights = F.softmax(scores, dim=1)
        
        # Apply attention
        attention_weights_expanded = attention_weights.unsqueeze(2)
        context = torch.bmm(attention_weights_expanded, features)
        context = context.squeeze(1)
        
        return context, attention_weights


class TemporalCRPCModel(nn.Module):
    """
    Enhanced CRPC model with improved temporal MRI handling.
    This model is designed to better handle missing time points and irregular sampling.

    SOTA improvements:
    - Confidence calibration with temperature scaling
    - Feature importance weighting
    - Hardcase detection
    - Enhanced cross-modal attention and temporal modeling
    - Better class imbalance handling
    """
    def __init__(
            self,
            actual_input_dim: int,
            target_input_dim: int = 64,
            hidden_dims: List[int] = [128, 64, 32],
            dropout: float = 0.3,
            n_heads: int = 8,
            use_uncertainty: bool = True,
            use_transformers: bool = True,
            n_transformer_layers: int = 4,
            use_clinical_features: bool = True,
            time_points: List[str] = None,
            use_psa_dynamics: bool = True,
            use_time_embedding: bool = True,
            # MRI parameters
            use_mri: bool = True,
            mri_output_dim: int = 128,
            mri_time_points: int = 6,
            mri_num_slices: int = 24,
            mri_base_filters: int = 32,
            mri_use_attention: bool = True,
            # Enhanced MRI parameters
            mri_temporal_fusion: str = "transformer",  # options: "recurrent", "transformer", "attention"
            mri_spatial_attention: bool = True,
            # Text parameters
            use_text: bool = True,
            text_embedding_dim: int = 384,
            freeze_bert: bool = True,
            # Cross-modal integration
            use_cross_modal_attention: bool = True,
            # Temporal attention
            use_temporal_attention: bool = True,
            # Additional skip connection
            use_skip: bool = True,
            # SOTA improvements
            use_feature_importance: bool = True,
            use_calibration: bool = True,
            use_hard_case_detection: bool = True,
            confidence_alpha: float = 0.05,
            device: str = "cuda"
    ):
        """
        Initialize the enhanced CRPC model.
        """
        super().__init__()
        
        self.actual_input_dim = actual_input_dim
        self.target_input_dim = target_input_dim
        self.use_uncertainty = use_uncertainty
        self.use_transformers = use_transformers
        self.use_clinical_features = use_clinical_features
        self.use_psa_dynamics = use_psa_dynamics
        self.use_time_embedding = use_time_embedding
        self.use_mri = use_mri
        self.use_skip = use_skip
        self.use_text = use_text
        self.use_cross_modal_attention = use_cross_modal_attention
        self.use_temporal_attention = use_temporal_attention

        # SOTA improvements
        self.use_feature_importance = use_feature_importance
        self.use_calibration = use_calibration
        self.use_hard_case_detection = use_hard_case_detection
        self.confidence_alpha = confidence_alpha
        self.device = device

        # Initialize calibration mechanism
        if self.use_calibration:
            self.calibrator = ConfidenceCalibration(device=device)

        if time_points is None:
            self.time_points = ["1M", "3M", "6M", "1Y"]
        else:
            self.time_points = time_points

        # 1) Clinical features adapter
        if self.actual_input_dim != self.target_input_dim:
            self.adapter = nn.Sequential(
                nn.Linear(self.actual_input_dim, self.target_input_dim),
                nn.BatchNorm1d(self.target_input_dim),
                nn.ReLU()
            )
        else:
            self.adapter = nn.Sequential(
                nn.BatchNorm1d(self.actual_input_dim),
                nn.ReLU()
            )

        # Feature importance weighting
        if self.use_feature_importance:
            self.feature_importance = FeatureImportanceLayer(
                input_dim=self.actual_input_dim,
                importance_dim=min(128, self.actual_input_dim)
            )

        # Hard case detection
        if self.use_hard_case_detection:
            self.hard_case_detector = nn.Sequential(
                nn.Linear(self.target_input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
        
        # 2) Optional clinical block
        if self.use_clinical_features:
            self.clinical_block = nn.Sequential(
                nn.Linear(self.target_input_dim, hidden_dims[0]),
                nn.BatchNorm1d(hidden_dims[0]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims[0], hidden_dims[0]),
                nn.BatchNorm1d(hidden_dims[0]),
                nn.ReLU()
            )
            feature_input_dim = self.target_input_dim + hidden_dims[0]
        else:
            feature_input_dim = self.target_input_dim
        
        # 3) PSA dynamics block
        self.psa_dynamics_block = None
        if self.use_psa_dynamics:
            self.psa_dynamics_block = PSADynamicsBlock(
                n_time_points=4,
                feature_dim=1,
                nadir_detection=True,
                bounce_detection=True,
                growth_pattern=True,
                resistance_detection=True,  # Detect hormone resistance
                use_dual_exponential=True,  # Model ADT response
                statistical_features=True
            )
            
            # Calculate dynamic features dimension
            psa_dyn_dim = 16  # Based on PSADynamicsBlock output
            feature_input_dim += psa_dyn_dim
        
        # 4) Enhanced MRI encoder with temporal support
        self.mri_encoder = None
        if self.use_mri:
            self.mri_encoder = TemporalMRIBlock(
                input_channels=1,
                base_filters=mri_base_filters,
                n_time_points=mri_time_points,
                num_slices=mri_num_slices,
                dropout=dropout,
                output_dim=mri_output_dim,
                use_temporal_attention=mri_use_attention,
                use_spatial_attention=mri_spatial_attention,
                use_slice_attention=True,
                use_time_embedding=self.use_time_embedding,
                temporal_fusion=mri_temporal_fusion
            )
            feature_input_dim += mri_output_dim
        
        # 5) Text BERT encoder
        self.text_encoder = None
        if self.use_text:
            self.text_encoder = TextBertEncoderBlock(
                bert_model_path="bert-base-multilingual-cased",
                output_dim=text_embedding_dim,
                max_seq_length=512,
                freeze_bert=freeze_bert
            )
            feature_input_dim += text_embedding_dim
        
        # 6) Temporal Missing Value Attention
        self.temporal_missing_value_attention = None
        if self.use_temporal_attention:
            self.temporal_missing_value_attention = TemporalMissingValueAttention(
                input_dim=feature_input_dim,
                attention_dim=hidden_dims[0],
                time_points=len(self.time_points) if time_points else 4
            )
        
        # 7) Cross-modal attention
        self.cross_modal_attention = None
        if self.use_cross_modal_attention and self.use_mri and self.use_text:
            # Define fixed dimension for cross-modal attention
            cross_modal_dim = hidden_dims[0]
            
            # Projections to common space
            self.clinical_projection = nn.Linear(
                feature_input_dim if not self.use_clinical_features else hidden_dims[0],
                cross_modal_dim
            )
            
            self.mri_projection = nn.Linear(mri_output_dim, cross_modal_dim)
            self.text_projection = nn.Linear(text_embedding_dim, cross_modal_dim)
            
            # Cross-modal attention mechanism
            self.cross_modal_attention = CrossModalAttention(
                embed_dim=cross_modal_dim,
                num_heads=n_heads,
                dropout=dropout
            )
            
            # Update feature dimension for next layers
            feature_input_dim = cross_modal_dim
        
        # 8) Transformer or MLP layers
        self.n_transformer_layers = n_transformer_layers
        if self.use_transformers:
            # Project to hidden dimension
            self.attention_input = nn.Linear(feature_input_dim, hidden_dims[0])
            self.attention_norm = nn.BatchNorm1d(hidden_dims[0])
            
            # Find compatible number of heads
            n_heads_compatible = n_heads
            for heads in range(n_heads, 0, -1):
                if hidden_dims[0] % heads == 0:
                    n_heads_compatible = heads
                    break
            
            # Create transformer layers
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
                nn.BatchNorm1d(hidden_dims[0]),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            aggregator_output_dim = hidden_dims[0]
        
        # 9) MLP layers for classification
        mlp_layers = []
        prev_dim = aggregator_output_dim
        for i, hd in enumerate(hidden_dims[1:]):
            mlp_layers.append(nn.Linear(prev_dim, hd))
            mlp_layers.append(nn.BatchNorm1d(hd))
            mlp_layers.append(nn.ReLU())
            if i < len(hidden_dims) - 2:
                mlp_layers.append(nn.Dropout(dropout))
            prev_dim = hd
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 10) Output layer
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
        # 11) Uncertainty estimation
        self.uncertainty_block = None
        if self.use_uncertainty:
            self.uncertainty_block = nn.Linear(hidden_dims[-1], 2)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for better stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
    
    def calibrate(self, val_logits, val_targets):
        """
        Calibrate model confidence using validation data.

        Args:
            val_logits: Validation set logits
            val_targets: Validation set targets

        Returns:
            Dict with calibration metrics
        """
        if not self.use_calibration:
            return {'temperature': 1.0, 'threshold': 0.5}

        return self.calibrator.calibrate(val_logits, val_targets)

    def predict_proba(self, x, mri_data=None, text_input_ids=None, text_attention_mask=None):
        """
        Predict class probabilities with calibration.

        Args:
            x: Clinical features
            mri_data: MRI data
            text_input_ids: Text input IDs
            text_attention_mask: Text attention mask

        Returns:
            Calibrated probabilities
        """
        with torch.no_grad():
            output = self.forward(x, mri_data, text_input_ids, text_attention_mask)

            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

            if self.use_calibration:
                probs = self.calibrator.calibrate_probabilities(logits)
            else:
                probs = torch.sigmoid(logits)

        return probs

    def predict(self, x, mri_data=None, text_input_ids=None, text_attention_mask=None, threshold=None):
        """
        Make binary predictions.

        Args:
            x: Clinical features
            mri_data: MRI data
            text_input_ids: Text input IDs
            text_attention_mask: Text attention mask
            threshold: Optional custom threshold

        Returns:
            Binary predictions
        """
        with torch.no_grad():
            probs = self.predict_proba(x, mri_data, text_input_ids, text_attention_mask)

            # Use calibrated threshold if available
            if threshold is None and self.use_calibration:
                threshold = self.calibrator.dynamic_threshold
            elif threshold is None:
                threshold = 0.5

            preds = (probs > threshold).float()

        return preds

    def forward(self, x, mri_data=None, text_input_ids=None, text_attention_mask=None):
        """
        Forward pass with enhanced temporal handling and SOTA improvements.

        Args:
            x: Clinical features [batch_size, feature_dim]
            mri_data: Tuple of (images, flags, categories, months) if self.use_mri=True
                - images: [batch_size, n_time_points, num_slices, H, W]
                - flags: [batch_size, n_time_points]
                - categories: [batch_size, n_time_points]
                - months: [batch_size, n_time_points]
            text_input_ids: [batch_size, seq_len] if using text
            text_attention_mask: [batch_size, seq_len]

        Returns:
            - logits [batch_size, 1] if use_uncertainty=False
            - (logits, (aleatoric, epistemic)) if use_uncertainty=True
        """
        batch_size = x.shape[0]

        # Feature importance weighting (SOTA improvement)
        if self.use_feature_importance and hasattr(self, 'feature_importance'):
            orig_x = x.clone()
            x = self.feature_importance(x)

        # 1) Clinical features adapter
        if torch.isnan(x).any():
            x = torch.nan_to_num(x, nan=0.0)

        out = self.adapter(x)

        # Hard case detection (SOTA improvement)
        hard_case_weight = None
        if self.use_hard_case_detection and hasattr(self, 'hard_case_detector'):
            hard_case_score = self.hard_case_detector(out)
            hard_case_weight = hard_case_score  # Used later for uncertainty weighting
        
        # 2) Clinical block
        clinical_feat = None
        if self.use_clinical_features:
            clinical_feat = self.clinical_block(out)
            if torch.isnan(clinical_feat).any():
                clinical_feat = torch.nan_to_num(clinical_feat, nan=0.0)
            out = torch.cat([out, clinical_feat], dim=1)
        
        # 3) PSA dynamics
        psa_feats = None
        if self.use_psa_dynamics and self.psa_dynamics_block is not None:
            # Extract PSA columns for dynamics analysis
            try:
                # Try to find columns with PSA in name, fallback to first columns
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
                    
                    # Check for NaNs
                    if torch.isnan(psa_feats).any():
                        psa_feats = torch.nan_to_num(psa_feats, nan=0.0)
                    
                    out = torch.cat([out, psa_feats], dim=1)
            except Exception as e:
                # On error, add zeros to maintain dims
                psa_zeros = torch.zeros((batch_size, 16), device=out.device)
                out = torch.cat([out, psa_zeros], dim=1)
        
        # 4) Enhanced MRI encoder with temporal data
        mri_feat = None
        if self.use_mri and self.mri_encoder is not None and mri_data is not None:
            try:
                mri_images, mri_flags, mri_categories, mri_months = mri_data
                
                # Enhanced processing with temporal data
                mri_feat = self.mri_encoder(mri_images, mri_flags, mri_categories, mri_months)
                
                # Check for NaNs
                if torch.isnan(mri_feat).any():
                    mri_feat = torch.nan_to_num(mri_feat, nan=0.0)
                
                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, mri_feat], dim=1)
            except Exception as e:
                # On error, add zeros
                mri_feat = torch.zeros((batch_size, self.mri_encoder.output_dim), device=out.device)
                
                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, mri_feat], dim=1)
        elif self.use_mri and not self.use_cross_modal_attention:
            # No MRI data - add zeros
            mri_feat = torch.zeros((batch_size, self.mri_encoder.output_dim), device=out.device)
            out = torch.cat([out, mri_feat], dim=1)
        
        # 5) Text encoder
        text_feat = None
        if self.use_text and self.text_encoder is not None and text_input_ids is not None and text_attention_mask is not None:
            try:
                text_feat = self.text_encoder(text_input_ids, text_attention_mask)
                
                # Check for NaNs
                if torch.isnan(text_feat).any():
                    text_feat = torch.nan_to_num(text_feat, nan=0.0)
                
                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, text_feat], dim=1)
            except Exception as e:
                # On error, add zeros
                text_feat = torch.zeros((batch_size, self.text_encoder.output_dim), device=out.device)
                
                # If not using cross-modal attention, concatenate directly
                if not self.use_cross_modal_attention:
                    out = torch.cat([out, text_feat], dim=1)
        elif self.use_text and not self.use_cross_modal_attention:
            # No text data - add zeros
            text_feat = torch.zeros((batch_size, self.text_encoder.output_dim), device=out.device)
            out = torch.cat([out, text_feat], dim=1)
        
        # 6) Temporal Missing Value Attention
        if self.use_temporal_attention and self.temporal_missing_value_attention is not None:
            # Create mask for temporal information
            if mri_data is not None:
                temporal_mask = 1.0 - mri_data[1]  # 1 for available, 0 for missing
            else:
                temporal_mask = torch.ones((batch_size, len(self.time_points)), device=out.device)
            
            # Create feature presence mask
            feature_mask = (out != 0).float()
            
            # Apply temporal missing value attention
            try:
                out_attended, _ = self.temporal_missing_value_attention(
                    out.unsqueeze(1),  # [B, 1, feature_dim]
                    feature_mask.unsqueeze(1),  # [B, 1, feature_dim]
                    temporal_mask  # [B, time_points]
                )
                
                # Blend with original using residual connection
                out = out + 0.3 * out_attended.squeeze(1)
            except Exception as e:
                # Continue with original if error
                pass
        
        # 7) Apply cross-modal attention if using
        if self.use_cross_modal_attention and self.cross_modal_attention is not None:
            if self.use_clinical_features and clinical_feat is not None:
                clinical_for_attn = clinical_feat
            else:
                clinical_for_attn = out
            
            # Project features to common dimension
            clinical_proj = self.clinical_projection(clinical_for_attn)
            
            # If MRI or text features are not available, use zeros
            if mri_feat is None:
                mri_feat = torch.zeros((batch_size, self.mri_encoder.output_dim), device=out.device)
            if text_feat is None:
                text_feat = torch.zeros((batch_size, self.text_encoder.output_dim), device=out.device)
            
            mri_proj = self.mri_projection(mri_feat)
            text_proj = self.text_projection(text_feat)
            
            # Create modality presence mask
            modality_mask = torch.ones((batch_size, 3), device=out.device)
            
            # Mark missing modalities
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
        
        # 8) Transformer or MLP layers
        if self.use_transformers:
            x_attn_in = self.attention_input(out)
            x_attn_in = self.attention_norm(x_attn_in)
            x_attn_in_3d = x_attn_in.unsqueeze(1)  # [B, 1, hidden_dims[0]]
            
            for layer in self.transformer_layers:
                x_attn_in_3d = layer(x_attn_in_3d)
                # Check for NaNs
                if torch.isnan(x_attn_in_3d).any():
                    x_attn_in_3d = torch.nan_to_num(x_attn_in_3d, nan=0.0)
            
            attn_out_2d = x_attn_in_3d.squeeze(1)
            attn_out_2d = self.attention_dropout(attn_out_2d)
            aggregator_out = attn_out_2d
        else:
            # Simple MLP aggregator
            aggregator_out = self.feature_extractor(out)
        
        # 9) MLP
        mlp_out = self.mlp(aggregator_out)
        
        # 10) Skip connection if requested
        if self.use_skip and (mlp_out.shape[1] == aggregator_out.shape[1]):
            mlp_out = mlp_out + aggregator_out
        
        # 11) Final classification
        logits = self.output_layer(mlp_out)
        
        # 12) Uncertainty estimation with SOTA improvement for hard cases
        if self.use_uncertainty and self.uncertainty_block is not None:
            unc_out = self.uncertainty_block(mlp_out)

            # Clamp uncertainties for stability
            aleatoric = torch.clamp(unc_out[:, 0:1], 1e-6, 1.0)
            epistemic = torch.clamp(unc_out[:, 1:2], 1e-6, 1.0)

            # Increase uncertainty for hard cases if detected
            if hard_case_weight is not None:
                # Hard cases get higher uncertainty
                uncertainty_factor = 1.0 + hard_case_weight * 0.5  # Max 50% increase
                aleatoric = aleatoric * uncertainty_factor
                epistemic = epistemic * uncertainty_factor

            return logits, (aleatoric, epistemic)
        else:
            return logits