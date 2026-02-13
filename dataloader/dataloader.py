# /home/a/PycharmProjects/crpc/dataloader/dataloader.py
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import numpy as np

# Set multiprocessing strategy to prevent forking issues
torch.multiprocessing.set_sharing_strategy('file_system')

from .dataset_crpc import CRPCDataset
from .mri_dataset import MRIDataset

from transformers import AutoTokenizer


def create_dataloaders(
        csv_file,
        mri_base_dir=None,
        batch_size=32,
        num_workers=0,
        split_ratio=0.8,
        seed=42,
        include_mri=True,
        time_points=None,
        image_size=(128, 128),
        num_slices=16,
        use_weighted_sampler=False,
        include_text=True,
        text_columns=None,
        bert_model_path="bert-base-uncased",
        text_max_length=512,
        use_smote=True  # Enable SMOTE by default
):
    """
    Create train and validation DataLoaders with optional MRI data support,
    optional text data support, and optional SMOTE/WeightedRandomSampler
    to address class imbalance.

    Args:
        csv_file (str): Path to clinical data CSV.
        mri_base_dir (str): Path to MRI data directory.
        batch_size (int): Batch size for DataLoaders.
        num_workers (int): Number of DataLoader workers.
        split_ratio (float): Train/validation split ratio (e.g., 0.8).
        seed (int): Random seed for reproducibility.
        include_mri (bool): Whether to include MRI data.
        time_points (list): List of time points to include for MRI.
        image_size (tuple): Size for MRI images.
        num_slices (int): Number of slices per time point.
        use_weighted_sampler (bool): If True, the training set uses WeightedRandomSampler.
        include_text (bool): Whether to include text columns.
        text_columns (list): Which columns contain text (list of column names).
        bert_model_path (str): The huggingface BERT model path.
        text_max_length (int): Max length for text tokenization.
        use_smote (bool): If True, apply SMOTE to the training set to balance classes.

    Returns:
        tuple: (train_loader, val_loader)
    """
    dataset = CRPCDataset(
        csv_file=csv_file,
        mri_base_dir=mri_base_dir,
        include_mri=include_mri,
        time_points=time_points,
        image_size=image_size,
        num_slices=num_slices,
        include_text=include_text,
        text_columns=text_columns,
        bert_model_path=bert_model_path,
        text_max_length=text_max_length
    )

    num_data = len(dataset)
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
        features, _, _, _, _, label = dataset[idx]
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
                    # Use the original feature, but get text, MRI data from closest original sample
                    feature = self.features[idx]
                    label = self.labels[idx]

                    # Find a sample from original dataset with same label
                    orig_indices = [i for i, idx in enumerate(train_indices)
                                    if dataset.labels[idx] == label]
                    if orig_indices:
                        orig_idx = train_indices[np.random.choice(orig_indices)]
                        _, text_ids, text_mask, mri_images, mri_flags, _ = dataset[orig_idx]
                    else:
                        # Fallback to first sample
                        _, text_ids, text_mask, mri_images, mri_flags, _ = dataset[train_indices[0]]

                    return (
                        torch.tensor(feature, dtype=torch.float32),
                        text_ids,
                        text_mask,
                        mri_images,
                        mri_flags,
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
        # Safer DataLoader configuration to avoid CUDA memory issues
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,  # Disabled to avoid CUDA pin memory errors
            persistent_workers=False,  # Disabled to avoid memory leaks
            prefetch_factor=1 if num_workers > 0 else None  # Reduced to avoid memory issues
        )

    # Safer DataLoader configuration to avoid CUDA memory issues
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,  # Disabled to avoid CUDA pin memory errors
        persistent_workers=False,  # Disabled to avoid memory leaks
        prefetch_factor=1 if num_workers > 0 else None  # Reduced to avoid memory issues
    )

    return train_loader, val_loader