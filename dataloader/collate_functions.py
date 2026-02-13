import torch
import numpy as np
from typing import List, Dict, Any, Tuple


def temporal_collate_fn(batch):
    """
    Custom collate function for batching irregular MRI data.
    
    This function handles the unique challenges of the MRI dataset:
    1. Different patients have data at different time points
    2. Some patients are missing certain time points
    3. The number of slices may vary
    
    Args:
        batch: List of data samples from TemporalCRPCDataset
              Each sample is a tuple: (clinical_x, text_ids, text_mask, mri_images, 
                                      mri_flags, mri_categories, mri_months, label)
    
    Returns:
        Tuple of batched tensors
    """
    # Extract components
    clinical_features = []
    text_ids = []
    text_masks = []
    mri_images = []
    mri_flags = []
    mri_categories = []
    mri_months = []
    labels = []
    
    for item in batch:
        clinical_features.append(item[0])
        text_ids.append(item[1])
        text_masks.append(item[2])
        mri_images.append(item[3])
        mri_flags.append(item[4])
        mri_categories.append(item[5])
        mri_months.append(item[6])
        labels.append(item[7])
    
    # Stack simple tensors
    clinical_batch = torch.stack(clinical_features, dim=0)
    text_ids_batch = torch.stack(text_ids, dim=0)
    text_masks_batch = torch.stack(text_masks, dim=0)
    labels_batch = torch.stack(labels, dim=0)
    
    # For MRI data, handle potentially variable shapes
    # First check if all MRI shapes are the same
    mri_shapes = [img.shape for img in mri_images]
    flags_shapes = [flag.shape for flag in mri_flags]
    categories_shapes = [cat.shape for cat in mri_categories]
    months_shapes = [month.shape for month in mri_months]
    
    # If all shapes are identical, we can just stack
    if all(shape == mri_shapes[0] for shape in mri_shapes):
        mri_images_batch = torch.stack(mri_images, dim=0)
    else:
        # Otherwise, pad to the maximum shape in each dimension
        max_time_points = max(shape[0] for shape in mri_shapes)
        max_slices = max(shape[1] for shape in mri_shapes)
        height, width = mri_images[0].shape[2], mri_images[0].shape[3]
        
        # Create a padded batch
        mri_images_batch = torch.zeros(
            (len(mri_images), max_time_points, max_slices, height, width),
            dtype=mri_images[0].dtype,
            device=mri_images[0].device
        )
        
        # Fill in the data
        for i, img in enumerate(mri_images):
            time_points, slices = img.shape[0], img.shape[1]
            mri_images_batch[i, :time_points, :slices] = img
    
    # Handle flags, categories, and months similarly
    if all(shape == flags_shapes[0] for shape in flags_shapes):
        mri_flags_batch = torch.stack(mri_flags, dim=0)
    else:
        max_time_points = max(shape[0] for shape in flags_shapes)
        mri_flags_batch = torch.ones(
            (len(mri_flags), max_time_points),
            dtype=mri_flags[0].dtype,
            device=mri_flags[0].device
        )  # Default to missing (1)
        
        for i, flag in enumerate(mri_flags):
            time_points = flag.shape[0]
            mri_flags_batch[i, :time_points] = flag
    
    if all(shape == categories_shapes[0] for shape in categories_shapes):
        mri_categories_batch = torch.stack(mri_categories, dim=0)
    else:
        max_time_points = max(shape[0] for shape in categories_shapes)
        mri_categories_batch = torch.zeros(
            (len(mri_categories), max_time_points),
            dtype=mri_categories[0].dtype,
            device=mri_categories[0].device
        )
        
        for i, cat in enumerate(mri_categories):
            time_points = cat.shape[0]
            mri_categories_batch[i, :time_points] = cat
    
    if all(shape == months_shapes[0] for shape in months_shapes):
        mri_months_batch = torch.stack(mri_months, dim=0)
    else:
        max_time_points = max(shape[0] for shape in months_shapes)
        mri_months_batch = torch.zeros(
            (len(mri_months), max_time_points),
            dtype=mri_months[0].dtype,
            device=mri_months[0].device
        )
        
        for i, month in enumerate(mri_months):
            time_points = month.shape[0]
            mri_months_batch[i, :time_points] = month
    
    # Return the batched data
    return (
        clinical_batch,
        text_ids_batch,
        text_masks_batch,
        mri_images_batch,
        mri_flags_batch,
        mri_categories_batch,
        mri_months_batch,
        labels_batch
    )


def get_temporal_dataloader(dataset, batch_size, shuffle=True, num_workers=0):
    """
    Create a DataLoader with the custom temporal collate function.
    
    Args:
        dataset: The dataset to load from
        batch_size: Batch size
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader with custom collate function
    """
    from torch.utils.data import DataLoader
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=temporal_collate_fn,
        pin_memory=torch.cuda.is_available()
    )