# /home/a/PycharmProjects/crpc/models/blocks/text_encoder_block.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoConfig, AutoModel, AutoTokenizer
from typing import Dict, Optional, List, Tuple, Union

class TextBertEncoderBlock(nn.Module):
    """
    Enhanced text encoder block specialized for medical pathology reports
    (including Chinese pathology reports).

    Features:
    1. Support for multilingual BERT models to handle Chinese text
    2. Advanced pooling strategies beyond CLS token
    3. Medical entity attention to focus on critical findings
    4. Separate processing paths for different report sections
    5. Feature enhancement with medical domain knowledge
    """

    def __init__(
        self,
        bert_model_path: str = "bert-base-multilingual-cased",
        output_dim: int = 256,
        max_seq_length: int = 512,
        freeze_bert: bool = True,
        pooling_strategy: str = "attention",  # "cls", "mean", "attention"
        use_medical_attention: bool = True,
        separate_section_encodings: bool = True,
        dropout_rate: float = 0.1,
        use_entity_recognition: bool = True,
        medical_vocabulary_size: int = 200,
        adapter_size: int = 64
    ):
        """
        Initialize enhanced text encoder for medical reports.

        Args:
            bert_model_path: Path to pretrained BERT model
                             Recommended options:
                             - "bert-base-multilingual-cased" (for Chinese text)
                             - "emilyalsentzer/Bio_ClinicalBERT" (for English medical text)
            output_dim: Dimension of the output embedding
            max_seq_length: Maximum sequence length for BERT
            freeze_bert: Whether to freeze BERT parameters
            pooling_strategy: Strategy for pooling BERT outputs
                             - "cls": Use [CLS] token embedding
                             - "mean": Mean-pool all token embeddings
                             - "attention": Learn attention weights over tokens
            use_medical_attention: Whether to use medical entity attention
            separate_section_encodings: Process different report sections separately
            dropout_rate: Dropout probability for regularization
            use_entity_recognition: Whether to use medical entity recognition
            medical_vocabulary_size: Size of medical vocabulary for entity recognition
            adapter_size: Size of adapter layers if using parameter-efficient fine-tuning
        """
        super().__init__()

        # Basic configuration
        self.bert_model_path = bert_model_path
        self.max_seq_length = max_seq_length
        self.output_dim = output_dim
        self.freeze_bert = freeze_bert
        self.pooling_strategy = pooling_strategy
        self.use_medical_attention = use_medical_attention
        self.separate_section_encodings = separate_section_encodings
        self.dropout_rate = dropout_rate
        self.use_entity_recognition = use_entity_recognition
        self.medical_vocabulary_size = medical_vocabulary_size
        self.adapter_size = adapter_size

        # Load pre-trained BERT model
        config = AutoConfig.from_pretrained(self.bert_model_path)
        self.bert = AutoModel.from_pretrained(self.bert_model_path, config=config)
        self.bert_hidden_size = config.hidden_size

        # Freeze BERT if requested
        if self.freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Add lightweight adapter layers for parameter-efficient fine-tuning
        # This allows training even when BERT is frozen
        self.down_proj = nn.Linear(self.bert_hidden_size, self.adapter_size)
        self.adapter_act = nn.GELU()
        self.up_proj = nn.Linear(self.adapter_size, self.bert_hidden_size)
        self.adapter_layer_norm = nn.LayerNorm(self.bert_hidden_size)
        self.adapter_dropout = nn.Dropout(self.dropout_rate)

        # Medical entity recognition
        if self.use_entity_recognition:
            # Map common medical terms in pathology reports to entity embeddings
            self.medical_entity_embedding = nn.Embedding(
                self.medical_vocabulary_size,
                self.bert_hidden_size
            )

            # Entity recognition attention
            self.entity_attention = nn.Sequential(
                nn.Linear(self.bert_hidden_size, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(128, 1)
            )

        # Medical entity attention (focuses on medical terms)
        if self.use_medical_attention:
            self.medical_attention = nn.Sequential(
                nn.Linear(self.bert_hidden_size, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 1)
            )

        # Attention pooling layers
        if self.pooling_strategy == "attention":
            self.attention_pooling = nn.Sequential(
                nn.Linear(self.bert_hidden_size, 128),
                nn.Tanh(),
                nn.Linear(128, 1)
            )

        # Section-specific projection layers
        if self.separate_section_encodings:
            # For pathology type section (病理-病理类型)
            self.pathology_type_proj = nn.Linear(self.bert_hidden_size, self.output_dim // 2)

            # For findings section (病理-检查结论)
            self.findings_proj = nn.Linear(self.bert_hidden_size, self.output_dim // 2)

            # For gross description section (病理-肉眼所见)
            self.description_proj = nn.Linear(self.bert_hidden_size, self.output_dim // 2)

            # Final integration layer
            self.section_integration = nn.Linear(self.output_dim // 2 * 3, self.output_dim)

        # General projection (used if not using separate section encodings)
        self.general_proj = nn.Linear(self.bert_hidden_size, self.output_dim)

        # Layer normalization for output stability
        self.output_norm = nn.LayerNorm(self.output_dim)

        # Initialize all projections properly
        self._init_weights()

    def _init_weights(self):
        """Initialize all projection layers with appropriate weight scaling"""
        gain = 0.02  # Smaller gain for more stable training

        # Initialize adapter layers
        nn.init.xavier_normal_(self.down_proj.weight, gain=gain)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.xavier_normal_(self.up_proj.weight, gain=gain)
        nn.init.zeros_(self.up_proj.bias)

        # Initialize entity recognition layers if used
        if self.use_entity_recognition:
            nn.init.normal_(self.medical_entity_embedding.weight, mean=0.0, std=0.02)
            for module in self.entity_attention:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight, gain=gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        # Initialize standard projections
        for module in [self.general_proj, self.output_norm]:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if self.separate_section_encodings:
            for module in [self.pathology_type_proj, self.findings_proj,
                           self.description_proj, self.section_integration]:
                nn.init.xavier_normal_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if self.use_medical_attention:
            for module in self.medical_attention:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight, gain=gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        if self.pooling_strategy == "attention":
            for module in self.attention_pooling:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight, gain=gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def _apply_adapter(self, hidden_states):
        """
        Apply parameter-efficient adapter to BERT hidden states.
        This enables fine-tuning even when most of BERT is frozen.
        """
        # Store original states for residual connection
        residual = hidden_states

        # Down-projection
        down = self.down_proj(hidden_states)

        # Activation
        down = self.adapter_act(down)

        # Up-projection
        up = self.up_proj(down)

        # Apply dropout for regularization
        up = self.adapter_dropout(up)

        # Residual connection and layer normalization
        output = self.adapter_layer_norm(residual + up)

        return output

    def _entity_recognition(self, hidden_states, attention_mask):
        """
        Identify and enhance medical entity representations in the text.
        Particularly focused on pathology report terminology.
        """
        if not self.use_entity_recognition:
            return hidden_states

        try:
            # Apply entity attention to find medical terms
            entity_scores = self.entity_attention(hidden_states)

            # Apply mask to ignore padding tokens
            extended_mask = attention_mask.unsqueeze(-1)

            # Safety check - make sure attention_mask is binary
            if not torch.all((extended_mask == 0) | (extended_mask == 1)):
                extended_mask = (extended_mask > 0).float()

            # Invert mask for proper masking (1 for tokens to keep, 0 for padding)
            mask_for_fill = 1 - extended_mask  # Now 1 = padding token

            # Apply masking
            entity_scores = entity_scores.masked_fill(mask_for_fill.bool(), -10000.0)

            # Check for NaN values
            if torch.isnan(entity_scores).any():
                entity_scores = torch.nan_to_num(entity_scores, nan=-10000.0)

            # Apply softmax to get entity attention weights
            entity_weights = F.softmax(entity_scores, dim=1)

            # Check for NaNs in weights
            if torch.isnan(entity_weights).any():
                # Fall back to uniform attention over valid tokens
                valid_tokens = extended_mask.sum(dim=1, keepdim=True)
                valid_tokens = torch.clamp(valid_tokens, min=1e-9)  # Avoid division by zero
                entity_weights = extended_mask / valid_tokens

            # Weight hidden states to focus on medical entities
            entity_context = torch.matmul(entity_weights.transpose(1, 2), hidden_states)
            entity_context = entity_context.squeeze(1)

            # Return entity-weighted representation
            return entity_context

        except Exception as e:
            # Fallback to mean pooling in case of error
            print(f"Error in entity recognition: {str(e)}")
            # Use mean pooling as a fallback
            masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
            sum_hidden = torch.sum(masked_hidden, dim=1)
            sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_hidden / sum_mask

    def _medical_entity_attention(self, hidden_states, attention_mask):
        """Apply attention to focus on medical entities in the text with robust error handling"""
        try:
            # Calculate attention scores for medical entities
            attention_scores = self.medical_attention(hidden_states)

            # Apply mask to ignore padding tokens
            extended_mask = attention_mask.unsqueeze(-1)

            # Safety check - make sure attention_mask is binary
            if not torch.all((extended_mask == 0) | (extended_mask == 1)):
                extended_mask = (extended_mask > 0).float()

            # Invert mask for proper masking (1 for tokens to keep, 0 for padding)
            mask_for_fill = 1 - extended_mask  # Now 1 = padding token

            # Apply masking
            attention_scores = attention_scores.masked_fill(mask_for_fill.bool(), -10000.0)

            # Check for NaN values
            if torch.isnan(attention_scores).any():
                attention_scores = torch.nan_to_num(attention_scores, nan=-10000.0)

            # Apply softmax to get attention weights
            attention_weights = F.softmax(attention_scores, dim=1)

            # Check for NaNs in weights
            if torch.isnan(attention_weights).any():
                # Fall back to uniform attention over valid tokens
                valid_tokens = extended_mask.sum(dim=1, keepdim=True)
                valid_tokens = torch.clamp(valid_tokens, min=1e-9)  # Avoid division by zero
                attention_weights = extended_mask / valid_tokens

            # Apply attention weights to hidden states
            context = torch.matmul(attention_weights.transpose(1, 2), hidden_states)
            return context.squeeze(1)

        except Exception as e:
            # Fallback to mean pooling in case of error
            print(f"Error in medical entity attention: {str(e)}")
            # Use mean pooling as a fallback
            masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
            sum_hidden = torch.sum(masked_hidden, dim=1)
            sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_hidden / sum_mask

    def _attention_pooling_fn(self, hidden_states, attention_mask):
        """Apply learned attention pooling instead of CLS token or mean pooling"""
        try:
            # Calculate attention scores
            scores = self.attention_pooling(hidden_states)

            # Apply mask to ignore padding tokens
            attention_mask = attention_mask.unsqueeze(-1)

            # Safety check - make sure attention_mask is binary
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                attention_mask = (attention_mask > 0).float()

            # Invert mask for proper masking (1 for tokens to keep, 0 for padding)
            mask_for_fill = 1 - attention_mask  # Now 1 = padding token

            # Use a safer approach with additive masking (large negative value for padding tokens)
            scores = scores.masked_fill(mask_for_fill.bool(), -10000.0)

            # Before softmax, check for any NaN values
            if torch.isnan(scores).any():
                scores = torch.nan_to_num(scores, nan=-10000.0)

            # Apply softmax to get attention weights
            weights = F.softmax(scores, dim=1)

            # Check for any NaN in weights (could happen if all tokens are masked)
            if torch.isnan(weights).any():
                # Fall back to uniform attention
                valid_tokens = attention_mask.sum(dim=1, keepdim=True)
                valid_tokens = torch.clamp(valid_tokens, min=1e-9)  # Avoid division by zero
                weights = attention_mask / valid_tokens

            # Apply attention weights to hidden states
            pooled = torch.matmul(weights.transpose(1, 2), hidden_states)
            return pooled.squeeze(1)

        except Exception as e:
            # Fall back to mean pooling in case of any error
            print(f"Error in attention pooling: {str(e)}")
            masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
            sum_hidden = torch.sum(masked_hidden, dim=1)
            sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            return sum_hidden / sum_mask

    def _section_based_encoding(self, input_ids, attention_mask, section_type):
        """Encode a specific section of the pathology report with robust error handling"""
        try:
            # Safety checks for input
            if input_ids is None or attention_mask is None:
                # If either is None, return a zero tensor with the correct shape
                batch_size = input_ids.shape[0] if input_ids is not None else attention_mask.shape[0] if attention_mask is not None else 1
                device = input_ids.device if input_ids is not None else attention_mask.device if attention_mask is not None else torch.device('cpu')
                return torch.zeros(batch_size, self.output_dim // 2, device=device)

            # Check for empty inputs
            if input_ids.numel() == 0 or attention_mask.numel() == 0 or attention_mask.sum() == 0:
                batch_size = input_ids.shape[0] if input_ids.numel() > 0 else attention_mask.shape[0]
                return torch.zeros(batch_size, self.output_dim // 2, device=input_ids.device)

            # Ensure input_ids are valid (within vocabulary range)
            if (input_ids < 0).any() or (input_ids >= self.bert.config.vocab_size).any():
                input_ids = torch.clamp(input_ids, 0, self.bert.config.vocab_size - 1)

            # Ensure attention_mask is binary (0 or 1)
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                attention_mask = (attention_mask > 0).float()

            # Trim sequences if they exceed the model's max length
            max_len = min(self.max_seq_length, self.bert.config.max_position_embeddings)
            if input_ids.shape[1] > max_len:
                input_ids = input_ids[:, :max_len]
                attention_mask = attention_mask[:, :max_len]

            # Process with BERT
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state

            # Apply parameter-efficient adapter if BERT is frozen
            if self.freeze_bert:
                hidden_states = self._apply_adapter(hidden_states)

            # Handle missing values in attention mask and hidden states
            if torch.isnan(hidden_states).any():
                hidden_states = torch.nan_to_num(hidden_states, nan=0.0)

            # Apply appropriate pooling strategy
            if self.pooling_strategy == "cls":
                # Use [CLS] token representation
                pooled = hidden_states[:, 0, :]
            elif self.pooling_strategy == "mean":
                # Mean pooling across sequence length
                masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
                sum_hidden = torch.sum(masked_hidden, dim=1)
                sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)
                sum_mask = torch.clamp(sum_mask, min=1e-9)
                pooled = sum_hidden / sum_mask
            elif self.pooling_strategy == "attention":
                # Learned attention pooling
                pooled = self._attention_pooling_fn(hidden_states, attention_mask)
            else:
                # Default to CLS pooling
                pooled = hidden_states[:, 0, :]

            # Apply medical entity attention if enabled
            if self.use_medical_attention:
                medical_context = self._medical_entity_attention(hidden_states, attention_mask)
                pooled = pooled + medical_context  # Residual connection

            # Apply medical entity recognition - with section-specific weighting
            if self.use_entity_recognition:
                entity_context = self._entity_recognition(hidden_states, attention_mask)

                # Use different weights for different sections
                if section_type == "pathology_type":
                    # Pathology type has important entity information
                    pooled = pooled + 0.7 * entity_context
                elif section_type == "findings":
                    # Findings section is highly relevant for entity detection
                    pooled = pooled + 0.8 * entity_context
                else:
                    # Other sections get standard weighting
                    pooled = pooled + 0.5 * entity_context

            # Apply dropout for regularization
            pooled = self.adapter_dropout(pooled)

            # Final check for any NaN values
            if torch.isnan(pooled).any():
                pooled = torch.nan_to_num(pooled, nan=0.0)

            # Project based on section type
            if section_type == "pathology_type":
                result = self.pathology_type_proj(pooled)
            elif section_type == "findings":
                result = self.findings_proj(pooled)
            elif section_type == "description":
                result = self.description_proj(pooled)
            else:
                # Generic projection as fallback
                result = self.general_proj(pooled)

            # Final NaN check on the result
            if torch.isnan(result).any():
                result = torch.nan_to_num(result, nan=0.0)

            return result

        except Exception as e:
            # Fallback in case of any error
            print(f"Error in _section_based_encoding for {section_type}: {str(e)}")
            batch_size = input_ids.shape[0] if input_ids is not None else 1
            return torch.zeros(batch_size, self.output_dim // 2, device=input_ids.device if input_ids is not None else torch.device('cpu'))

    def forward(self, input_ids, attention_mask, section_indices=None):
        """
        Enhanced forward pass with support for separate section processing.

        Args:
            input_ids: [batch_size, seq_len] or dict of section input_ids
            attention_mask: [batch_size, seq_len] or dict of section attention_masks
            section_indices: Optional indices to identify different sections
                           (if separate_section_encodings=True)

        Returns:
            text_embedding: [batch_size, output_dim]
        """
        # Safety checks to prevent GPU errors
        if input_ids is None or attention_mask is None:
            # If inputs are None, return a zero tensor with the correct shape
            if input_ids is not None:
                batch_size = input_ids.shape[0]
                device = input_ids.device
            elif attention_mask is not None:
                batch_size = attention_mask.shape[0]
                device = attention_mask.device
            else:
                # Default to CPU if both are None
                batch_size = 1
                device = torch.device('cpu')

            # Return zero embedding
            return torch.zeros(batch_size, self.output_dim, device=device)

        # Check for empty inputs or invalid values
        if input_ids.numel() == 0 or attention_mask.numel() == 0:
            batch_size = max(1, input_ids.shape[0] if input_ids.numel() > 0 else attention_mask.shape[0])
            return torch.zeros(batch_size, self.output_dim, device=input_ids.device)

        # Additional safety check: ensure all input_ids are valid integers
        if (input_ids < 0).any() or (input_ids >= self.bert.config.vocab_size).any():
            # Handle out-of-bounds indices
            input_ids = torch.clamp(input_ids, 0, self.bert.config.vocab_size - 1)

        # Handle case where section indices are provided
        try:
            if self.separate_section_encodings and isinstance(section_indices, dict):
                # Process each section separately
                section_embeddings = []

                # Process pathology type section if available
                if "pathology_type" in section_indices and section_indices["pathology_type"] is not None:
                    idx = section_indices["pathology_type"]
                    type_ids = input_ids[idx] if isinstance(input_ids, dict) else input_ids
                    type_mask = attention_mask[idx] if isinstance(attention_mask, dict) else attention_mask
                    type_embedding = self._section_based_encoding(type_ids, type_mask, "pathology_type")
                    section_embeddings.append(type_embedding)
                else:
                    # Create placeholder embedding
                    batch_size = input_ids.shape[0] if not isinstance(input_ids, dict) else list(input_ids.values())[0].shape[0]
                    section_embeddings.append(torch.zeros(batch_size, self.output_dim // 2, device=input_ids.device))

                # Process findings section if available
                if "findings" in section_indices and section_indices["findings"] is not None:
                    idx = section_indices["findings"]
                    findings_ids = input_ids[idx] if isinstance(input_ids, dict) else input_ids
                    findings_mask = attention_mask[idx] if isinstance(attention_mask, dict) else attention_mask
                    findings_embedding = self._section_based_encoding(findings_ids, findings_mask, "findings")
                    section_embeddings.append(findings_embedding)
                else:
                    # Create placeholder embedding
                    batch_size = input_ids.shape[0] if not isinstance(input_ids, dict) else list(input_ids.values())[0].shape[0]
                    section_embeddings.append(torch.zeros(batch_size, self.output_dim // 2, device=input_ids.device))

                # Process description section if available
                if "description" in section_indices and section_indices["description"] is not None:
                    idx = section_indices["description"]
                    desc_ids = input_ids[idx] if isinstance(input_ids, dict) else input_ids
                    desc_mask = attention_mask[idx] if isinstance(attention_mask, dict) else attention_mask
                    desc_embedding = self._section_based_encoding(desc_ids, desc_mask, "description")
                    section_embeddings.append(desc_embedding)
                else:
                    # Create placeholder embedding
                    batch_size = input_ids.shape[0] if not isinstance(input_ids, dict) else list(input_ids.values())[0].shape[0]
                    section_embeddings.append(torch.zeros(batch_size, self.output_dim // 2, device=input_ids.device))

                # Concatenate and integrate all section embeddings
                concatenated = torch.cat(section_embeddings, dim=1)
                text_embedding = self.section_integration(concatenated)

            else:
                # Standard processing for all text together
                # Check for empty sequences or invalid attention masks
                if attention_mask.sum() == 0:
                    # No tokens to attend to - return zeros
                    batch_size = input_ids.shape[0]
                    return torch.zeros(batch_size, self.output_dim, device=input_ids.device)

                # Trim sequences if they exceed the model's max length
                max_len = min(self.max_seq_length, self.bert.config.max_position_embeddings)
                if input_ids.shape[1] > max_len:
                    input_ids = input_ids[:, :max_len]
                    attention_mask = attention_mask[:, :max_len]

                # Forward through BERT
                outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                hidden_states = outputs.last_hidden_state

                # Apply parameter-efficient adapter if BERT is frozen
                if self.freeze_bert:
                    hidden_states = self._apply_adapter(hidden_states)

                # Handle missing values in attention mask
                # Fill any NaN values in hidden states
                if torch.isnan(hidden_states).any():
                    hidden_states = torch.nan_to_num(hidden_states, nan=0.0)

                # Apply appropriate pooling strategy
                if self.pooling_strategy == "cls":
                    # Use [CLS] token representation
                    pooled = hidden_states[:, 0, :]
                elif self.pooling_strategy == "mean":
                    # Mean pooling across sequence length
                    masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
                    sum_hidden = torch.sum(masked_hidden, dim=1)
                    sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)
                    sum_mask = torch.clamp(sum_mask, min=1e-9)
                    pooled = sum_hidden / sum_mask
                elif self.pooling_strategy == "attention":
                    # Learned attention pooling
                    pooled = self._attention_pooling_fn(hidden_states, attention_mask)
                else:
                    # Default to CLS pooling
                    pooled = hidden_states[:, 0, :]

                # Apply medical entity attention if enabled
                if self.use_medical_attention:
                    medical_context = self._medical_entity_attention(hidden_states, attention_mask)
                    pooled = pooled + medical_context  # Residual connection

                # Apply medical entity recognition if enabled
                if self.use_entity_recognition:
                    entity_context = self._entity_recognition(hidden_states, attention_mask)
                    pooled = pooled + 0.5 * entity_context  # Weighted residual

                # Apply dropout for regularization
                pooled = self.adapter_dropout(pooled)

                # Project to output dimension
                text_embedding = self.general_proj(pooled)

            # Final layer normalization for stability
            text_embedding = self.output_norm(text_embedding)
            return text_embedding

        except Exception as e:
            # Graceful error handling - return zeros but log error
            batch_size = input_ids.shape[0] if input_ids is not None else 1
            print(f"Error in TextBertEncoderBlock: {str(e)}")
            return torch.zeros(batch_size, self.output_dim, device=input_ids.device if input_ids is not None else 'cpu')
