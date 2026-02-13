import os
import numpy as np
import torch
import pydicom
from torch.utils.data import Dataset
import glob
import re
from collections import defaultdict
from typing import Optional, Dict, List, Tuple, Union
import logging

class EnhancedMRIDataset:
    """
    Enhanced MRI dataset handler that supports:
    1. Relative time point matching with month-based values
    2. Flexible time point handling with better directory matching
    3. Automatic time category detection
    4. Improved slice selection with adaptive slice normalization
    5. Better missing data handling
    """

    def __init__(
        self,
        base_dir: str,
        time_points: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (160, 160),
        num_slices: int = 24,
        use_middle_slices: bool = True,
        default_value: float = 0.0,
        min_slices_required: int = 1,
        # More sophisticated time point handling
        time_point_mapping: Optional[Dict[str, Dict[str, Union[int, str]]]] = None,
        use_time_value_detection: bool = True
    ):
        """
        Initialize enhanced MRI dataset handler.

        Args:
            base_dir: Base directory containing patient subdirectories
            time_points: List of time points to include (e.g., ["S", "1M", "3M", "6M", "1Y"])
            image_size: Target size for the images (height, width)
            num_slices: Number of slices to include for each time point
            use_middle_slices: Whether to use middle slices when more are available
            default_value: Default value for missing data
            min_slices_required: Minimum slices required to consider a timepoint valid
            time_point_mapping: Advanced mapping for time points with categories and month values
                Example: {
                    "S": {"category": 0, "months": 0, "aliases": ["S", "surgery", "sx"]},
                    "1M": {"category": 1, "months": 1, "aliases": ["1M", "M1"]},
                    "3M": {"category": 2, "months": 3, "aliases": ["3M", "M3"]},
                    "6M": {"category": 3, "months": 6, "aliases": ["6M", "M6"]},
                    "1Y": {"category": 4, "months": 12, "aliases": ["1Y", "Y1", "12M"]},
                    "M61230197": {"category": 4, "months": 12, "aliases": ["M61230197"]}
                }
            use_time_value_detection: Automatically try to detect month values from folder names
        """
        self.base_dir = base_dir
        self.time_points = time_points if time_points else ["S", "1M", "3M", "6M", "1Y"]
        self.image_size = image_size
        self.num_slices = num_slices
        self.use_middle_slices = use_middle_slices
        self.default_value = default_value
        self.min_slices_required = min_slices_required
        self.use_time_value_detection = use_time_value_detection

        # Set up time point mapping with defaults if not provided
        if time_point_mapping is None:
            self.time_point_mapping = {
                "S": {"category": 0, "months": 0, "aliases": ["S", "surgery", "sx"]},
                "1M": {"category": 1, "months": 1, "aliases": ["1M", "M1"]},
                "3M": {"category": 2, "months": 3, "aliases": ["3M", "M3"]},
                "6M": {"category": 3, "months": 6, "aliases": ["6M", "M6"]},
                "1Y": {"category": 4, "months": 12, "aliases": ["1Y", "Y1", "12M"]},
            }
            
            # Add special "M" prefixed directories based on common pattern
            for i in range(5000000, 7000000):
                folder_name = f"M{i}"
                self.time_point_mapping[folder_name] = {
                    "category": 5,  # Special category for M-prefixed
                    "months": 6,    # Default to 6 months if unknown
                    "aliases": [folder_name]
                }
        else:
            self.time_point_mapping = time_point_mapping

        # Build inverse mapping for alias lookup
        self.alias_to_timepoint = {}
        for tp, info in self.time_point_mapping.items():
            for alias in info["aliases"]:
                self.alias_to_timepoint[alias.lower()] = tp

        # Mapping between patient IDs and directory names
        self.patient_dirs = {}
        # Map of actual available time points for each patient
        self.patient_time_points = defaultdict(list)
        # Scan directories
        self._scan_patient_directories()

    def _scan_patient_directories(self):
        """Scan base directory to find all patient folders and their available time points."""
        if not os.path.exists(self.base_dir):
            logging.warning(f"MRI base directory {self.base_dir} does not exist!")
            return

        for item in os.listdir(self.base_dir):
            item_path = os.path.join(self.base_dir, item)
            if os.path.isdir(item_path):
                try:
                    patient_id = item  # Directly use folder name as the patient ID
                    self.patient_dirs[patient_id] = item_path
                    
                    # Scan for available time points
                    available_time_points = []
                    for subdir in os.listdir(item_path):
                        subdir_path = os.path.join(item_path, subdir)
                        if os.path.isdir(subdir_path):
                            available_time_points.append(subdir)
                    
                    self.patient_time_points[patient_id] = available_time_points
                    
                except Exception as e:
                    logging.warning(f"Error processing patient directory {item}: {e}")
                    continue

    def _load_dicom_file(self, file_path):
        """Load and preprocess a single DICOM file with enhanced normalization."""
        try:
            dicom = pydicom.dcmread(file_path)
            # Extract the pixel array
            image = dicom.pixel_array.astype(np.float32)

            # Standardize to zero mean and unit variance
            mean_val = np.mean(image)
            std_val = np.std(image)
            
            if std_val > 0:
                image = (image - mean_val) / std_val
            else:
                # Edge case: all pixels the same => blank
                image.fill(0.0)
                
            # Clip extreme values (3 standard deviations)
            image = np.clip(image, -3.0, 3.0)
            
            # Normalize to [0, 1] range
            image = (image + 3.0) / 6.0

            # Resize if needed
            if image.shape != self.image_size:
                from scipy.ndimage import zoom
                zoom_factors = (
                    self.image_size[0] / image.shape[0],
                    self.image_size[1] / image.shape[1]
                )
                image = zoom(image, zoom_factors, order=1)

            return image
        except Exception as e:
            logging.error(f"Error loading DICOM file {file_path}: {e}")
            return None

    def _extract_time_value(self, dirname):
        """
        Extract month value from directory name using patterns.
        Returns (category_index, month_value) tuple.
        """
        dirname_lower = dirname.lower()
        
        # First check if it's in our alias mapping
        if dirname_lower in self.alias_to_timepoint:
            tp = self.alias_to_timepoint[dirname_lower]
            return (
                self.time_point_mapping[tp]["category"],
                self.time_point_mapping[tp]["months"]
            )
            
        # Try to extract numeric month value from name
        if dirname_lower.startswith('m'):
            # Try to extract month from M prefix (M3, M6, etc.)
            match = re.search(r'^m(\d+)', dirname_lower)
            if match:
                months = int(match.group(1))
                if months <= 12:
                    return 1, months  # Category 1 for months
                else:
                    return 5, 6  # Special M-prefixed ID, default to 6 months
                    
        elif dirname_lower.endswith('m'):
            # Try to extract from suffix (3M, 6M)
            match = re.search(r'(\d+)m$', dirname_lower)
            if match:
                months = int(match.group(1))
                return 1, months
                
        elif dirname_lower.endswith('y') or dirname_lower.startswith('y'):
            # Try year pattern (1Y or Y1)
            match = re.search(r'(\d+)y$|^y(\d+)', dirname_lower)
            if match:
                years = int(match.group(1) if match.group(1) else match.group(2))
                return 4, years * 12
                
        elif dirname_lower == 's' or dirname_lower == 'surgery' or dirname_lower == 'sx':
            return 0, 0
            
        # If it's a special M-prefixed ID
        if dirname.startswith('M') and len(dirname) > 5:
            return 5, 6  # Default to 6 months
            
        # Fallback: return unknown category and 0 months
        return 9, 0

    def _match_time_point(self, target_timepoint, available_timepoints):
        """
        Enhanced time point matching with better fuzzy matching.
        
        Returns:
            Tuple of (matched_dir, category_index, month_value)
        """
        # Direct match first
        if target_timepoint in available_timepoints:
            category, months = self._extract_time_value(target_timepoint)
            return target_timepoint, category, months
            
        # If target is in our mapping, check all its aliases
        target_aliases = []
        if target_timepoint in self.time_point_mapping:
            target_info = self.time_point_mapping[target_timepoint]
            target_aliases = [a.lower() for a in target_info["aliases"]]
            target_category = target_info["category"]
            target_months = target_info["months"]
        else:
            target_category, target_months = self._extract_time_value(target_timepoint)
            
        # Check for alias matches
        for tp in available_timepoints:
            tp_lower = tp.lower()
            if tp_lower in target_aliases:
                return tp, target_category, target_months
            
            # Check if the available time point contains the target as substring
            for alias in target_aliases:
                if alias in tp_lower or tp_lower in alias:
                    return tp, target_category, target_months
        
        # No direct match, find nearest month value
        if target_months > 0:
            best_match = None
            best_diff = float('inf')
            best_category = 9
            best_months = 0
            
            for tp in available_timepoints:
                category, months = self._extract_time_value(tp)
                diff = abs(months - target_months)
                
                if diff < best_diff:
                    best_diff = diff
                    best_match = tp
                    best_category = category
                    best_months = months
                    
            # Only consider it a match if within reasonable range
            if best_diff <= 3:  # Within 3 months
                return best_match, best_category, best_months
                
        # No match found
        return "", 9, 0

    def _get_time_point_files(self, patient_id, time_point):
        """
        Get all DICOM files for a specific patient and time point using enhanced matching.
        Returns tuple of (dicom_files, category_index, month_value)
        """
        if patient_id not in self.patient_dirs:
            return [], 9, 0

        patient_dir = self.patient_dirs[patient_id]
        available_timepoints = self.patient_time_points[patient_id]
        
        # Match time point using enhanced algorithm
        matched_dir, category, months = self._match_time_point(time_point, available_timepoints)
        
        if not matched_dir:
            # No matching time point found
            return [], category, months

        # Get all DICOM files
        time_point_dir = os.path.join(patient_dir, matched_dir)
        dicom_files = []
        
        for root, _, files in os.walk(time_point_dir):
            for file in files:
                if file.lower().endswith(('.dcm', '.dicom')):
                    dicom_files.append(os.path.join(root, file))

        return sorted(dicom_files), category, months

    def get_patient_data(self, patient_id):
        """
        Get enhanced MRI data for a specific patient across all requested time points.

        Returns:
            A tuple of (image_tensor, availability_flags, category_indices, month_values)
            - image_tensor: shape [num_time_points, num_slices, H, W]
            - availability_flags: shape [num_time_points] with 1 for missing, 0 for available
            - category_indices: shape [num_time_points] with category index for each time point
            - month_values: shape [num_time_points] with month value for each time point
        """
        images = []
        flags = []
        categories = []
        month_values = []

        for t_idx, tp in enumerate(self.time_points):
            dicom_files, category, months = self._get_time_point_files(patient_id, tp)

            if not dicom_files or len(dicom_files) < self.min_slices_required:
                # Missing this time point or not enough slices
                time_point_images = np.full(
                    (self.num_slices, *self.image_size),
                    self.default_value,
                    dtype=np.float32
                )
                flag = 1  # missing
            else:
                # We have enough files
                if len(dicom_files) > self.num_slices:
                    if self.use_middle_slices:
                        start_idx = max(0, (len(dicom_files) - self.num_slices) // 2)
                        selected_files = dicom_files[start_idx : start_idx + self.num_slices]
                    else:
                        # Step-based selection for more representative coverage
                        step = len(dicom_files) / self.num_slices
                        indices = [int(i * step) for i in range(self.num_slices)]
                        selected_files = [dicom_files[i] for i in indices]
                else:
                    selected_files = dicom_files

                loaded_images = []
                for fp in selected_files:
                    img = self._load_dicom_file(fp)
                    if img is not None:
                        loaded_images.append(img)
                    else:
                        # fallback to all-zero image
                        loaded_images.append(np.zeros(self.image_size, dtype=np.float32))

                # Pad if we still do not have enough
                while len(loaded_images) < self.num_slices:
                    loaded_images.append(np.zeros(self.image_size, dtype=np.float32))

                time_point_images = np.stack(loaded_images, axis=0)
                flag = 0  # available

            images.append(time_point_images)
            flags.append(flag)
            categories.append(category)
            month_values.append(months)

        # Stack all tensors
        all_images = np.stack(images, axis=0)
        all_flags = np.array(flags, dtype=np.float32)
        all_categories = np.array(categories, dtype=np.int64)
        all_month_values = np.array(month_values, dtype=np.float32)

        return (
            torch.tensor(all_images, dtype=torch.float32),
            torch.tensor(all_flags, dtype=torch.float32),
            torch.tensor(all_categories, dtype=torch.long),
            torch.tensor(all_month_values, dtype=torch.float32)
        )

    def get_feature_dimension(self):
        """
        Get the shape of the processed MRI data
        """
        return {
            'images': (len(self.time_points), self.num_slices, *self.image_size),
            'flags': (len(self.time_points),),
            'categories': (len(self.time_points),),
            'months': (len(self.time_points),)
        }
        
    def get_available_timepoints(self, patient_id):
        """Get list of available time points for a patient"""
        if patient_id not in self.patient_dirs:
            return []
        return self.patient_time_points[patient_id]