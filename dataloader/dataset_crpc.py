# /home/a/PycharmProjects/crpc/dataloader/dataset_crpc.py
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from imblearn.over_sampling import SMOTE
import logging

from .mri_dataset import MRIDataset


class CRPCDataset(Dataset):
    """
    A PyTorch Dataset for CRPC classification with optional MRI and text modality.
    This version includes extensive data cleaning and preprocessing.
    Columns that are entirely null are dropped. Numeric columns are parsed safely
    (removing ',' or '>'/'<'), and missing values are filled with 0.
    Text columns are processed with BERT tokenization.
    """

    def __init__(
            self,
            csv_file,
            mri_base_dir=None,
            transform=None,
            time_points=None,
            include_mri=True,
            image_size=(128, 128),
            num_slices=16,
            include_text=True,  # Set to True by default to use text
            text_columns=None,
            bert_model_path="bert-base-uncased",
            text_max_length=512,  # Increased from 128 to handle longer text
            drop_all_null_cols=True,
            log_transform_psa=True,
            replace_empty_with_zero=True
    ):
        """
        Args:
            csv_file (str): path to csv file.
            mri_base_dir (str): path to MRI data directory.
            transform (callable, optional): Optional transform for clinical features.
            time_points (list): List of time points to include for MRI.
            include_mri (bool): Whether to include MRI data.
            image_size (tuple): Size for MRI images.
            num_slices (int): Number of slices per time point.
            include_text (bool): Whether to process textual columns.
            text_columns (list): Column names that contain text for BERT encoding.
            bert_model_path (str): Huggingface BERT model path (e.g. "bert-base-uncased").
            text_max_length (int): Max sequence length for text encoding.
            drop_all_null_cols (bool): Whether to drop columns that are entirely null (default True).
            log_transform_psa (bool): Whether to log-transform PSA columns for stability (default True).
            replace_empty_with_zero (bool): Replace empty strings '' with '0' so float conversion doesn't fail.
        """
        self.csv_file = csv_file
        self.transform = transform
        self.include_mri = include_mri and (mri_base_dir is not None)
        self.include_text = include_text
        self.text_columns = text_columns if text_columns else [
            '病理-病理类型', '病理-肉眼所见', '病理-检查结论', 'T', 'N', 'M', 'P63', 'P504S', 'CK5/6'
        ]
        self.bert_model_path = bert_model_path
        self.text_max_length = text_max_length
        self.log_transform_psa = log_transform_psa
        self.replace_empty_with_zero = replace_empty_with_zero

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
                self.df[col] = self.df[col].apply(lambda s: '0' if pd.isna(s) or str(s).strip() == '' else s)
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        # Impute missing values in numeric columns using median for each column
        for col in self.numeric_cols:
            median_val = self.df[col].median()
            self.df[col] = self.df[col].fillna(median_val)

        # Standardize numeric columns (for better model convergence)
        for col in self.numeric_cols:
            if col.startswith('PSA_') and self.log_transform_psa:
                # Log transform PSA values (add small epsilon to avoid log(0))
                self.df[col] = np.log1p(self.df[col].clip(lower=1e-6))
            else:
                # Z-score normalization for other numeric columns
                mean_val = self.df[col].mean()
                std_val = self.df[col].std()
                if std_val > 0:  # Avoid division by zero
                    self.df[col] = (self.df[col] - mean_val) / std_val

        # Process target column
        if target_col == 'CRPC_Status':
            self.df.rename(columns={'CRPC_Status': 'CRPC'}, inplace=True)
            target_col = 'CRPC'

        if target_col not in self.df.columns:
            # Create default target column if not existing
            self.df['CRPC'] = 0
            target_col = 'CRPC'

        # Ensure target is numeric
        self.df[target_col] = pd.to_numeric(self.df[target_col], errors='coerce').fillna(0).astype(int)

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

        # MRI
        self.mri_handler = None
        self.patient_ids = {}
        if self.include_mri:
            self.mri_handler = MRIDataset(
                base_dir=mri_base_dir,
                time_points=time_points,
                image_size=image_size,
                num_slices=num_slices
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
        Returns a 6-tuple:
            (clinical_x, text_input_ids, text_attention_mask, mri_images, mri_flags, label)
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

        # MRI
        if self.include_mri and self.mri_handler is not None:
            pid = self.patient_ids.get(idx, None)
            if pid is not None:
                imgs, flags = self.mri_handler.get_patient_data(pid)
                mri_images = imgs
                mri_flags = flags
            else:
                dims = self.mri_handler.get_feature_dimension()
                mri_images = torch.zeros(dims['images'], dtype=torch.float32)
                mri_flags = torch.ones(dims['flags'], dtype=torch.float32)
        else:
            mri_images = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
            mri_flags = torch.ones((1,), dtype=torch.float32)

        return (
            torch.tensor(clinical_x, dtype=torch.float32),
            text_ids,
            text_mask,
            mri_images,
            mri_flags,
            torch.tensor(label, dtype=torch.float32)
        )

    def _preprocess_df(self, drop_all_null_cols=True):
        """
        Clean the dataframe in-place:
         1) Drop all-null columns (like DGT_1M, DPSA_3M (%), etc.) if requested.
         2) Replace commas with dots, remove '>' or '<' for numeric-like fields.
         3) Strip whitespace from cells.
        """
        df = self.df

        # 1) Drop columns that are entirely null or empty (if drop_all_null_cols)
        if drop_all_null_cols:
            before_cols = df.columns.tolist()
            df.dropna(axis=1, how='all', inplace=True)
            after_cols = df.columns.tolist()
            dropped = set(before_cols) - set(after_cols)
            if len(dropped) > 0:
                print(f"[INFO] Dropped all-null columns: {dropped}")

        # 2) Global cleaning of numeric-like columns: remove '>', '<', replace commas with dots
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
        Check if x_str can be safely converted to float without using try-except.
        We treat '', 'nan', and 'None' as numeric (they will become 0.0 or NaN),
        but disallow other random text.
        """
        if x_str is None:
            return True
        x_str = str(x_str).strip().lower()
        if x_str in ['', 'nan', 'none']:
            return True  # we treat as numeric => 0 or NaN
        # Check a pattern for valid float (digits, sign, decimal, exponent).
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