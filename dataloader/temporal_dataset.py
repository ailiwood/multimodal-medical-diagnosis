import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import logging
from typing import List, Optional, Dict, Any, Tuple, Union

from .enhanced_mri_dataset import EnhancedMRIDataset


class TemporalCRPCDataset(Dataset):
    """
    Enhanced temporal dataset that better handles multi-modal data with irregular time points.
    Specifically designed for CRPC prediction with improved MRI handling.
    """

    def __init__(
            self,
            csv_file: str,
            mri_base_dir: Optional[str] = None,
            transform = None,
            time_points: Optional[List[str]] = None,
            include_mri: bool = True,
            image_size: Tuple[int, int] = (160, 160),
            num_slices: int = 24,
            include_text: bool = True,
            text_columns: Optional[List[str]] = None,
            bert_model_path: str = "bert-base-multilingual-cased",
            text_max_length: int = 512,
            drop_all_null_cols: bool = True,
            log_transform_psa: bool = True,
            replace_empty_with_zero: bool = True,
            # New parameters for enhanced MRI handling
            min_slices_required: int = 3,
            time_point_mapping: Optional[Dict[str, Dict[str, Any]]] = None,
            use_time_value_detection: bool = True,
            # Enhanced time handling for clinical data
            clinical_time_columns: Optional[List[str]] = None,
            handle_missing_with_special_value: bool = True
    ):
        """
        Initialize the enhanced temporal dataset.
        
        Args:
            csv_file: Path to CSV file with clinical data
            mri_base_dir: Path to MRI data directory
            transform: Optional transform for clinical features
            time_points: List of time points to include for MRI
            include_mri: Whether to include MRI data
            image_size: Size for MRI images
            num_slices: Number of slices per time point
            include_text: Whether to process textual columns
            text_columns: Column names that contain text for BERT encoding
            bert_model_path: Huggingface BERT model path
            text_max_length: Max sequence length for text encoding
            drop_all_null_cols: Whether to drop columns that are entirely null
            log_transform_psa: Whether to log-transform PSA columns
            replace_empty_with_zero: Replace empty strings with '0'
            min_slices_required: Minimum slices required to consider a timepoint valid
            time_point_mapping: Advanced mapping for time points with categories and month values
            use_time_value_detection: Automatically detect month values from folder names
            clinical_time_columns: Columns in CSV that correspond to different timepoints
            handle_missing_with_special_value: Use -1 for missing values in clinical data
        """
        self.csv_file = csv_file
        self.transform = transform
        self.include_mri = include_mri and (mri_base_dir is not None)
        self.mri_base_dir = mri_base_dir
        self.include_text = include_text
        self.text_columns = text_columns if text_columns else [
            '病理-病理类型', '病理-肉眼所见', '病理-检查结论', 'T', 'N', 'M', 'P63', 'P504S', 'CK5/6'
        ]
        self.bert_model_path = bert_model_path
        self.text_max_length = text_max_length
        self.log_transform_psa = log_transform_psa
        self.replace_empty_with_zero = replace_empty_with_zero
        self.min_slices_required = min_slices_required
        self.time_point_mapping = time_point_mapping
        self.use_time_value_detection = use_time_value_detection
        self.clinical_time_columns = clinical_time_columns
        self.handle_missing_with_special_value = handle_missing_with_special_value
        
        # Set default time points if not provided
        self.time_points = time_points if time_points else ["S", "1M", "3M", "6M", "1Y"]
        
        # Load as string to prevent automatic conversion issues
        self.df = pd.read_csv(self.csv_file, dtype=str)
        
        # Drop duplicates if any
        self.df.drop_duplicates(inplace=True)
        
        # Preprocess the raw DataFrame
        self._preprocess_df(drop_all_null_cols=drop_all_null_cols)
        
        # Identify target column (CRPC or CRPC_Status)
        target_col = self._identify_target_column()
        
        # Print class distribution
        if target_col is not None:
            class_counts = self.df[target_col].value_counts()
            print(f"[INFO] Using {target_col} as target column")
            print(f"[INFO] Class distribution: {dict(class_counts)}")
        
        # Identify numeric columns and convert to float
        possible_numeric_cols = []
        for c in self.df.columns:
            if c not in self.text_columns and c != target_col:
                possible_numeric_cols.append(c)
        
        self.numeric_cols = []
        for col in possible_numeric_cols:
            # If conversion to float fails, we skip the column
            valid_float_mask = self.df[col].apply(lambda x: self._is_float_convertible(x))
            if valid_float_mask.all():
                self.numeric_cols.append(col)
            else:
                print(f"[INFO] Excluding column due to non-numeric entries: {col}")
        
        # Convert numeric columns to float
        for col in self.numeric_cols:
            # Now that we know all values in col are numeric or empty,
            # we can do a final replacement of '' -> '0' if needed:
            if self.replace_empty_with_zero:
                # Convert any leftover '' to '0'
                self.df[col] = self.df[col].apply(
                    lambda s: '0' if pd.isna(s) or str(s).strip() == '' else s
                )
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        # Organize time-specific columns
        self.time_specific_cols = {}
        if self.clinical_time_columns:
            for time_point in self.time_points:
                time_cols = []
                for col in self.numeric_cols:
                    if any(tc in col for tc in self.clinical_time_columns) and time_point in col:
                        time_cols.append(col)
                self.time_specific_cols[time_point] = time_cols
                print(f"[INFO] Found {len(time_cols)} columns for time point {time_point}")
        
        # Impute missing values in numeric columns
        for col in self.numeric_cols:
            if self.handle_missing_with_special_value:
                # Use -1 as special value for missing data
                self.df[col] = self.df[col].fillna(-1.0)
            else:
                # Use median imputation
                median_val = self.df[col].median()
                self.df[col] = self.df[col].fillna(median_val)
        
        # Apply transformations to numeric columns
        for col in self.numeric_cols:
            if col.startswith('PSA_') and self.log_transform_psa:
                # Log transform PSA values (add small epsilon to avoid log(0))
                # Keep missing values (-1) as is
                mask = self.df[col] > 0
                self.df.loc[mask, col] = np.log1p(self.df.loc[mask, col].clip(lower=1e-6))
            else:
                # Z-score normalization for other columns
                # Only normalize non-missing values
                if not self.handle_missing_with_special_value:
                    mean_val = self.df[col].mean()
                    std_val = self.df[col].std()
                    if std_val > 0:  # Avoid division by zero
                        self.df[col] = (self.df[col] - mean_val) / std_val
                else:
                    # Only normalize non-missing values (not -1)
                    mask = self.df[col] != -1
                    if mask.any():
                        mean_val = self.df.loc[mask, col].mean()
                        std_val = self.df.loc[mask, col].std()
                        if std_val > 0:
                            self.df.loc[mask, col] = (self.df.loc[mask, col] - mean_val) / std_val
        
        # Process target column
        if target_col == 'CRPC_Status':
            # Make a copy to avoid modification warnings
            self.df['CRPC'] = self.df['CRPC_Status']
            target_col = 'CRPC'

        if target_col not in self.df.columns:
            # Create default target column if not existing
            self.df['CRPC'] = 0
            target_col = 'CRPC'

        # Ensure target is numeric - handle missing values properly
        # Convert to numeric, fill NaN with 0 (no CRPC), and ensure it's binary (0 or 1)
        self.df[target_col] = pd.to_numeric(self.df[target_col], errors='coerce').fillna(0)
        # Ensure values are either 0 or 1 (fix any other values)
        self.df[target_col] = (self.df[target_col] > 0).astype(int)

        # Print class balance information
        pos_count = self.df[target_col].sum()
        total_count = len(self.df)
        print(f"[INFO] Class balance after processing: Positive={pos_count} ({pos_count/total_count:.2%}), Negative={total_count-pos_count} ({1-pos_count/total_count:.2%})")
        
        # Keep references
        self.label_col = target_col
        self.features = self.df[self.numeric_cols].values.astype(np.float32)
        self.labels = self.df[target_col].values.astype(np.float32)
        
        # BERT text handling
        self.tokenizer = None
        self.input_ids = None
        self.attention_masks = None
        if self.include_text and len(self.text_columns) > 0:
            print(f"[INFO] Loading BERT tokenizer from {bert_model_path}")
            print(f"[INFO] Processing text columns: {self.text_columns}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.bert_model_path)
            all_texts = []
            for idx in range(len(self.df)):
                row_str_list = []
                for tcol in self.text_columns:
                    if tcol in self.df.columns:
                        val = str(self.df.iloc[idx][tcol]).strip() if not pd.isna(self.df.iloc[idx][tcol]) else ""
                    else:
                        val = ""
                    row_str_list.append(val)
                combined_text = " ".join(row_str_list)
                all_texts.append(combined_text)
            
            print(f"[INFO] Processed {len(all_texts)} text samples")
            encodings = self.tokenizer(
                all_texts,
                padding='max_length',
                truncation=True,
                max_length=self.text_max_length,
                return_tensors='pt'
            )
            self.input_ids = encodings['input_ids']
            self.attention_masks = encodings['attention_mask']
        
        # Enhanced MRI handler
        self.mri_handler = None
        self.patient_ids = {}
        if self.include_mri and self.mri_base_dir:
            self.mri_handler = EnhancedMRIDataset(
                base_dir=self.mri_base_dir,
                time_points=self.time_points,
                image_size=image_size,
                num_slices=num_slices,
                min_slices_required=self.min_slices_required,
                time_point_mapping=self.time_point_mapping,
                use_time_value_detection=self.use_time_value_detection
            )
            
            # Map patient IDs to actual identifiers
            if 'Patient_ID' in self.df.columns:
                col_id = 'Patient_ID'
                print(f"[INFO] Using '{col_id}' for patient ID mapping")
            elif 'Pat_ID' in self.df.columns:
                col_id = 'Pat_ID'
                print(f"[INFO] Using '{col_id}' for patient ID mapping")
            else:
                col_id = None
                print("[INFO] No patient ID column found, using row indices")
            
            if col_id is not None:
                for i in range(len(self.df)):
                    self.patient_ids[i] = str(self.df.iloc[i][col_id])
            else:
                for i in range(len(self.df)):
                    self.patient_ids[i] = str(i)
    
    def _identify_target_column(self):
        """Identify the target column in the dataset."""
        if 'CRPC' in self.df.columns:
            return 'CRPC'
        elif 'CRPC_Status' in self.df.columns:
            return 'CRPC_Status'
        else:
            return None
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Returns a 7-tuple:
            (clinical_x, text_input_ids, text_attention_mask, 
             mri_images, mri_flags, mri_categories, mri_months, label)
        """
        clinical_x = self.features[idx]
        if self.transform:
            clinical_x = self.transform(clinical_x)
        label = self.labels[idx]
        
        # Text
        text_ids = torch.zeros((1,), dtype=torch.long)
        text_mask = torch.zeros((1,), dtype=torch.long)
        if self.include_text and (self.input_ids is not None) and (self.attention_masks is not None):
            text_ids = self.input_ids[idx]
            text_mask = self.attention_masks[idx]
        
        # Enhanced MRI with time information
        if self.include_mri and self.mri_handler is not None:
            pid = self.patient_ids.get(idx, None)
            if pid is not None:
                mri_images, mri_flags, mri_categories, mri_months = self.mri_handler.get_patient_data(pid)
            else:
                dims = self.mri_handler.get_feature_dimension()
                mri_images = torch.zeros(dims['images'], dtype=torch.float32)
                mri_flags = torch.ones(dims['flags'], dtype=torch.float32)
                mri_categories = torch.zeros(dims['categories'], dtype=torch.long)
                mri_months = torch.zeros(dims['months'], dtype=torch.float32)
        else:
            # Create dummy tensors if MRI not included
            mri_images = torch.zeros((len(self.time_points), 1, 1, 1), dtype=torch.float32)
            mri_flags = torch.ones((len(self.time_points),), dtype=torch.float32)
            mri_categories = torch.zeros((len(self.time_points),), dtype=torch.long)
            mri_months = torch.zeros((len(self.time_points),), dtype=torch.float32)
        
        return (
            torch.tensor(clinical_x, dtype=torch.float32),
            text_ids,
            text_mask,
            mri_images,
            mri_flags,
            mri_categories,
            mri_months,
            torch.tensor(label, dtype=torch.float32)
        )
    
    def get_time_specific_features(self, idx, time_point):
        """
        Get features specific to a time point.
        
        Args:
            idx: Sample index
            time_point: Time point string (e.g., "1M", "3M")
            
        Returns:
            Tensor of features for the specific time point
        """
        if time_point not in self.time_specific_cols:
            return torch.tensor([], dtype=torch.float32)
        
        cols = self.time_specific_cols[time_point]
        if not cols:
            return torch.tensor([], dtype=torch.float32)
        
        features = self.df.iloc[idx][cols].values.astype(np.float32)
        return torch.tensor(features, dtype=torch.float32)
    
    def _preprocess_df(self, drop_all_null_cols=True):
        """
        Clean the dataframe in-place:
         1) Drop all-null columns if requested
         2) Replace commas with dots, remove '>' or '<' for numeric-like fields
         3) Strip whitespace from cells
        """
        df = self.df
        
        # 1) Drop columns that are entirely null or empty
        if drop_all_null_cols:
            before_cols = df.columns.tolist()
            df.dropna(axis=1, how='all', inplace=True)
            after_cols = df.columns.tolist()
            dropped = set(before_cols) - set(after_cols)
            if len(dropped) > 0:
                print(f"[INFO] Dropped all-null columns: {dropped}")
        
        # 2) Global cleaning of numeric-like columns
        for col in df.columns:
            str_vals = df[col].fillna('').astype(str)
            str_vals = str_vals.str.strip()
            str_vals = str_vals.str.replace('>', '')
            str_vals = str_vals.str.replace('<', '')
            str_vals = str_vals.str.replace(',', '.')
            df[col] = str_vals
        
        self.df = df
    
    def _is_float_convertible(self, x_str):
        """
        Check if x_str can be safely converted to float.
        We treat '', 'nan', and 'None' as numeric (they will become 0.0 or NaN),
        but disallow other random text.
        """
        if x_str is None:
            return True
        x_str = str(x_str).strip().lower()
        if x_str in ['', 'nan', 'none']:
            return True  # we treat as numeric => 0 or NaN
        
        # Check a pattern for valid float
        allowed_chars = ".0123456789e+-"
        for ch in x_str:
            if ch not in allowed_chars:
                return False
                
        # Ensure there's at least one digit or decimal
        has_digit = any(ch.isdigit() for ch in x_str)
        if not has_digit:
            # If it's just '.' or '+' or similar, consider it numeric => 0
            return True
            
        return True