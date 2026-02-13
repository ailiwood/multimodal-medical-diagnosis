import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from typing import Optional, List, Dict, Tuple, Any, Union

from .temporal_dataset import TemporalCRPCDataset


def create_temporal_dataloaders(
        csv_file: str,
        mri_base_dir: Optional[str] = None,
        batch_size: int = 32,
        num_workers: int = 0,
        split_ratio: float = 0.8,
        seed: int = 42,
        include_mri: bool = True,
        time_points: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (160, 160),
        num_slices: int = 24,
        use_weighted_sampler: bool = False,
        include_text: bool = True,
        text_columns: Optional[List[str]] = None,
        bert_model_path: str = "bert-base-multilingual-cased",
        text_max_length: int = 512,
        use_smote: bool = True,
        # Enhanced MRI parameters
        min_slices_required: int = 3,
        time_point_mapping: Optional[Dict[str, Dict[str, Any]]] = None,
        use_time_value_detection: bool = True,
        # Enhanced time handling for clinical data
        clinical_time_columns: Optional[List[str]] = None,
        handle_missing_with_special_value: bool = True,
        # Stratification options
        stratify_split: bool = True
):
    """
    Create train and validation DataLoaders with enhanced temporal data handling.
    
    Args:
        csv_file: Path to clinical data CSV
        mri_base_dir: Path to MRI data directory
        batch_size: Batch size for DataLoaders
        num_workers: Number of DataLoader workers
        split_ratio: Train/validation split ratio (e.g., 0.8)
        seed: Random seed for reproducibility
        include_mri: Whether to include MRI data
        time_points: List of time points to include for MRI
        image_size: Size for MRI images
        num_slices: Number of slices per time point
        use_weighted_sampler: If True, use WeightedRandomSampler
        include_text: Whether to include text columns
        text_columns: Which columns contain text (list of column names)
        bert_model_path: The huggingface BERT model path
        text_max_length: Max length for text tokenization
        use_smote: If True, apply SMOTE to the training set to balance classes
        min_slices_required: Minimum slices required to consider a timepoint valid
        time_point_mapping: Advanced mapping for time points with categories and month values
        use_time_value_detection: Automatically detect month values from folder names
        clinical_time_columns: Columns in CSV that correspond to different timepoints
        handle_missing_with_special_value: Use -1 for missing values in clinical data
        stratify_split: Whether to stratify the train/val split
        
    Returns:
        tuple: (train_loader, val_loader)
    """
    # Create the enhanced dataset
    dataset = TemporalCRPCDataset(
        csv_file=csv_file,
        mri_base_dir=mri_base_dir,
        include_mri=include_mri,
        time_points=time_points,
        image_size=image_size,
        num_slices=num_slices,
        include_text=include_text,
        text_columns=text_columns,
        bert_model_path=bert_model_path,
        text_max_length=text_max_length,
        min_slices_required=min_slices_required,
        time_point_mapping=time_point_mapping,
        use_time_value_detection=use_time_value_detection,
        clinical_time_columns=clinical_time_columns,
        handle_missing_with_special_value=handle_missing_with_special_value
    )
    
    # Create train/val split with stratification
    num_data = len(dataset)
    
    if stratify_split:
        # Get labels for stratification
        labels = dataset.labels
        
        # Create stratified split
        train_indices, val_indices = train_test_split(
            np.arange(num_data),
            test_size=1-split_ratio,
            random_state=seed,
            stratify=labels
        )
    else:
        # Simple random split
        indices = np.arange(num_data)
        np.random.seed(seed)
        np.random.shuffle(indices)
        
        train_size = int(num_data * split_ratio)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
    
    # Extract features and labels for the training set
    train_features = []
    train_labels = []
    
    for idx in train_indices:
        features, _, _, _, _, _, _, label = dataset[idx]
        train_features.append(features.numpy())
        train_labels.append(int(label.item()))
    
    train_features = np.array(train_features)
    train_labels = np.array(train_labels)
    
    # Apply SMOTE for class balancing if requested
    if use_smote:
        print("[INFO] Applying SMOTE to training data...")
        print(f"[INFO] SMOTE resampling: before={dict(zip(*np.unique(train_labels, return_counts=True)))}", end='')
        try:
            smote = SMOTE(random_state=seed)
            train_features_resampled, train_labels_resampled = smote.fit_resample(train_features, train_labels)
            print(f", after={dict(zip(*np.unique(train_labels_resampled, return_counts=True)))}")
            print(f"[INFO] Created SMOTE-resampled training set with {len(train_features_resampled)} samples")
            
            # Create a custom dataset for the resampled data
            class ResampledDataset(Dataset):
                def __init__(self, features, labels, original_dataset):
                    self.features = features
                    self.labels = labels
                    self.original_dataset = original_dataset
                
                def __len__(self):
                    return len(self.features)
                
                def __getitem__(self, idx):
                    # Use the resampled feature, but get text, MRI data from closest original sample
                    feature = self.features[idx]
                    label = self.labels[idx]
                    
                    # Find a sample from original dataset with same label
                    orig_indices = [i for i, idx in enumerate(train_indices)
                                    if dataset.labels[idx] == label]
                    if orig_indices:
                        orig_idx = train_indices[np.random.choice(orig_indices)]
                        _, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = dataset[orig_idx]
                    else:
                        # Fallback to first sample
                        _, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = dataset[train_indices[0]]
                    
                    return (
                        torch.tensor(feature, dtype=torch.float32),
                        text_ids,
                        text_mask,
                        mri_images,
                        mri_flags,
                        mri_categories,
                        mri_months,
                        torch.tensor(label, dtype=torch.float32)
                    )
            
            train_subset = ResampledDataset(train_features_resampled, train_labels_resampled, dataset)
        except Exception as e:
            print(f"Error applying SMOTE: {e}. Using original training set.")
            train_subset = Subset(dataset, train_indices)
    else:
        train_subset = Subset(dataset, train_indices)
    
    val_subset = Subset(dataset, val_indices)
    
    # Create samplers if needed
    sampler = None
    if use_weighted_sampler and not use_smote:  # Only use one of them
        class_counts = np.bincount(train_labels)
        if len(class_counts) > 1:
            class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
            sample_weights = class_weights[train_labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
    
    # Create data loaders
    if sampler is not None:
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            num_workers=num_workers,
            sampler=sampler
        )
    else:
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, val_loader