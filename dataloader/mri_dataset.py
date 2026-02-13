# /home/a/PycharmProjects/crpc/dataloader/mri_dataset.py

import os
import numpy as np
import torch
import pydicom
from torch.utils.data import Dataset
import glob
from collections import defaultdict
from typing import Optional, Dict

class MRIDataset:
    """
    A class to handle loading and processing of MRI DICOM files.
    This implementation supports loading MRI data from specific time points,
    and handles missing data with flags. Additionally, it provides a 'best match'
    approach when the exact time point subfolder does not exist.
    """

    def __init__(
        self,
        base_dir: str,
        time_points=None,
        image_size=(128, 128),
        num_slices=16,
        use_middle_slices=True,
        default_value=0.0,
        # NEW param for better strategy:
        time_point_alias: Optional[Dict[str, int]] = None
    ):
        """
        Initialize MRI dataset handler.

        Args:
            base_dir: Base directory containing patient subdirectories
            time_points: List of time points to include (e.g., ["1M", "3M", "6M"])
                         Typically something like ["S", "1M", "3M", "6M", "1Y", "M61230197"].
            image_size: Target size for the images (height, width)
            num_slices: Number of slices to include for each time point
            use_middle_slices: Whether to use middle slices when more are available
            default_value: Default value for missing data
            time_point_alias: A dictionary mapping subdirectory names (e.g. "1M","3M","S","M61230197")
                              to approximate integer month values for "best match" fallback.
                              Example: {"S":0,"1M":1,"3M":3,"6M":6,"1Y":12}
                              If not provided, exact subfolder match is attempted.
        """
        self.base_dir = base_dir
        # If no user-provided time_points, we give a fallback
        self.time_points = time_points if time_points else ["S", "1M", "3M", "6M", "1Y"]
        self.image_size = image_size
        self.num_slices = num_slices
        self.use_middle_slices = use_middle_slices
        self.default_value = default_value

        # This alias helps us interpret the month or approximate month for each subfolder
        # to do best matching if an exact subfolder is missing.
        # Example: {"S":0, "1M":1, "3M":3, "6M":6, "1Y":12, "M61230197":12}
        self.time_point_alias = time_point_alias if time_point_alias else {}

        # Mapping between patient IDs and directory names
        self.patient_dirs = {}
        self._scan_patient_directories()

    def _scan_patient_directories(self):
        """Scan base directory to find all patient folders."""
        if not os.path.exists(self.base_dir):
            print(f"Warning: MRI base directory {self.base_dir} does not exist!")
            return

        for item in os.listdir(self.base_dir):
            item_path = os.path.join(self.base_dir, item)
            if os.path.isdir(item_path):
                try:
                    patient_id = item  # Directly use folder name as the patient ID
                    self.patient_dirs[patient_id] = item_path
                except ValueError:
                    continue

    def _load_dicom_file(self, file_path):
        """Load and preprocess a single DICOM file with basic normalization."""
        try:
            dicom = pydicom.dcmread(file_path)
            # Extract the pixel array
            image = dicom.pixel_array.astype(np.float32)

            # Normalize to [0, 1] range
            max_val = image.max()
            min_val = image.min()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                # Edge case: all pixels the same => blank
                image.fill(0.0)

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
            print(f"Error loading DICOM file {file_path}: {e}")
            return None

    def _match_subdirectory_time(self, time_point_name: str, subdirs: list) -> str:
        """
        NEW HELPER:
        Attempt to find the best subdirectory that matches the desired time_point_name,
        using self.time_point_alias (dictionary of approximate month values).
        If time_point_alias does not exist for these subdirs, we fallback to direct match.

        Returns:
            matched_subdir: The best subfolder name from 'subdirs' that is closest to 'time_point_name'.
            If none are found, returns an empty string.
        """
        # If direct subdir match is present, we do that
        if time_point_name in subdirs:
            return time_point_name

        # If we do not have an alias for either the requested time_point
        # or for the subdirs, we fallback to exact
        if (time_point_name not in self.time_point_alias) or (len(subdirs) == 0):
            # fallback: check if any subdir partially matches the requested time_point
            # else return empty
            for sd in subdirs:
                if time_point_name in sd:
                    return sd  # partial match
            return ""

        # At this point, we do a "best month difference" approach
        requested_month = self.time_point_alias[time_point_name]

        # Build a list of (subdir_name, month_val)
        subdir_info = []
        for sd in subdirs:
            # see if sd is in alias
            if sd in self.time_point_alias:
                subdir_info.append((sd, self.time_point_alias[sd]))
            else:
                # partial check: maybe "M61230197" is the folder, but user wants "1Y"
                # if "6123" in the name, maybe we guess 12 months, etc. or user can define alias
                # If no known month => skip or put None
                subdir_info.append((sd, None))

        # Filter out any that are None
        subdir_info = [x for x in subdir_info if x[1] is not None]
        if len(subdir_info) == 0:
            # fallback to partial or empty
            for sd in subdirs:
                if time_point_name in sd:
                    return sd
            return ""

        # Find best match by min absolute difference
        best_sd = None
        best_diff = 999999
        for (sd_name, sd_month) in subdir_info:
            diff = abs(sd_month - requested_month)
            if diff < best_diff:
                best_diff = diff
                best_sd = sd_name
        return best_sd if best_sd else ""

    def _get_time_point_files(self, patient_id: str, time_point: str):
        """
        Get all DICOM files for a specific patient and time point using best-match logic.
        """
        if patient_id not in self.patient_dirs:
            return []

        patient_dir = self.patient_dirs[patient_id]
        # 1) list all subdirectories in patient_dir
        subdirs = []
        for entry in os.listdir(patient_dir):
            path_ = os.path.join(patient_dir, entry)
            if os.path.isdir(path_):
                subdirs.append(entry)

        # Attempt to match
        matched_subdir_name = self._match_subdirectory_time(time_point, subdirs)
        if not matched_subdir_name:
            # Time point folder not found
            return []

        time_point_dir = os.path.join(patient_dir, matched_subdir_name)
        if not os.path.exists(time_point_dir):
            # No match
            return []

        dicom_files = []
        for root, _, files in os.walk(time_point_dir):
            for file in files:
                if file.endswith(".DCM"):
                    dicom_files.append(os.path.join(root, file))

        return sorted(dicom_files)

    def get_patient_data(self, patient_id: str):
        """
        Get MRI data for a specific patient across all requested self.time_points.

        Returns:
            A tuple of (image_tensor, availability_flags)
            - image_tensor: shape [num_time_points, num_slices, H, W]
            - availability_flags: shape [num_time_points] with 1 for missing, 0 for available
        """
        images = []
        flags = []

        for t_idx, tp in enumerate(self.time_points):
            dicom_files = self._get_time_point_files(patient_id, tp)

            if not dicom_files:
                # Missing this time point
                time_point_images = np.full(
                    (self.num_slices, *self.image_size),
                    self.default_value,
                    dtype=np.float32
                )
                flag = 1  # missing
            else:
                # We have some files
                if len(dicom_files) > self.num_slices:
                    if self.use_middle_slices:
                        start_idx = max(0, (len(dicom_files) - self.num_slices) // 2)
                        selected_files = dicom_files[start_idx : start_idx + self.num_slices]
                    else:
                        # Step-based selection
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
                flag = 0

            images.append(time_point_images)
            flags.append(flag)

        # shape => [num_time_points, num_slices, H, W]
        all_images = np.stack(images, axis=0)
        all_flags = np.array(flags, dtype=np.float32)

        return torch.tensor(all_images), torch.tensor(all_flags)

    def get_feature_dimension(self):
        """
        Get the shape of the processed MRI data: a dict with 'images' and 'flags'.
        """
        return {
            'images': (len(self.time_points), self.num_slices, *self.image_size),
            'flags': (len(self.time_points),)
        }
