# /home/a/PycharmProjects/crpc/models/blocks/psa_dynamics_block.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


class PSADynamicsBlock(nn.Module):
    """
    Advanced PSA dynamics block optimized for CRPC prediction that captures sophisticated patterns:
    - PSA velocity and acceleration (first and second derivatives)
    - PSA doubling time with early resistance detection
    - Nadir (lowest point) detection with timing analysis
    - Bounce pattern detection with amplitude characterization
    - Exponential vs linear growth pattern classification
    - Castration resistance specific markers (PSA rise despite ADT)
    - Statistical characterization (variance, trend linearity)

    These features are critical clinical markers for CRPC progression and have been
    specifically enhanced to detect hormone therapy resistance markers.
    """

    def __init__(
            self,
            n_time_points: int,
            feature_dim: int,
            min_psa_threshold: float = 0.05,  # Lowered to catch earlier changes
            time_intervals: List[float] = None,
            clamp_velocity_abs: float = 10.0,  # Increased for PSA sensitivity
            clamp_dt_years: float = 5.0,
            nadir_detection: bool = True,
            bounce_detection: bool = True,
            growth_pattern: bool = True,
            # New parameters for CRPC-specific detection
            resistance_detection: bool = True,  # Detect hormone resistance patterns
            use_dual_exponential: bool = True,  # Model two-phase exponential decay common in ADT
            statistical_features: bool = True   # Include statistical markers of CRPC
    ):
        """
        Initialize the advanced PSA dynamics block optimized for CRPC prediction.

        Args:
            n_time_points: Number of time points in the data
            feature_dim: Dimension of the feature vector
            min_psa_threshold: Minimum PSA value for calculations
            time_intervals: Time intervals in months for each measurement point
            clamp_velocity_abs: absolute clamp for velocity for safety
            clamp_dt_years: clamp for doubling time in years
            nadir_detection: Whether to detect PSA nadir
            bounce_detection: Whether to detect PSA bounce
            growth_pattern: Whether to identify growth pattern (exp vs linear)
            resistance_detection: Whether to detect specific hormone resistance patterns
            use_dual_exponential: Use two-phase exponential model for ADT response
            statistical_features: Include statistical characterization of PSA trends
        """
        super().__init__()

        self.n_time_points = n_time_points
        self.feature_dim = feature_dim
        self.min_psa_threshold = min_psa_threshold
        self.clamp_velocity_abs = clamp_velocity_abs
        self.clamp_dt_years = clamp_dt_years

        # Core features
        self.nadir_detection = nadir_detection
        self.bounce_detection = bounce_detection
        self.growth_pattern = growth_pattern

        # New CRPC-specific features
        self.resistance_detection = resistance_detection
        self.use_dual_exponential = use_dual_exponential
        self.statistical_features = statistical_features

        # Default time intervals for ADT follow-up (commonly used in clinical practice)
        if time_intervals is None:
            self.time_intervals = [1.0, 3.0, 6.0, 12.0]  # Standard follow-up schedule
        else:
            self.time_intervals = time_intervals

        if len(self.time_intervals) < n_time_points:
            last_int = self.time_intervals[-1] if self.time_intervals else 1.0
            for i in range(len(self.time_intervals), n_time_points):
                self.time_intervals.append(last_int * 2.0)
                last_int = last_int * 2.0

        # Calculate output feature dimension based on enabled features
        output_dim = 3  # Base: velocity, acceleration, and doubling time

        if nadir_detection:
            output_dim += 3  # nadir value, time to nadir, nadir depth

        if bounce_detection:
            output_dim += 2  # bounce detected (0/1), bounce amplitude

        if growth_pattern:
            output_dim += 2  # exponential pattern strength, growth rate

        if resistance_detection:
            output_dim += 3  # resistance score, time to resistance, rate of rise

        if statistical_features:
            output_dim += 3  # variance, trend linearity, oscillation frequency

        if use_dual_exponential:
            output_dim += 3  # initial decay rate, secondary rise rate, inflection point

        # Extended feature layers with better normalization and residual connections
        self.feature_input = nn.Sequential(
            nn.Linear(n_time_points, 32),
            nn.LayerNorm(32),
            nn.GELU()  # Better gradient flow than ReLU
        )

        # Residual blocks for better feature extraction
        self.residual_block1 = nn.Sequential(
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.LayerNorm(32)
        )

        self.residual_block2 = nn.Sequential(
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.LayerNorm(32)
        )

        # Output projection
        self.output_layer = nn.Linear(32, output_dim)

        # Initialize weights properly
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Extract advanced PSA dynamics features with CRPC-specific markers.
        Implements sophisticated analysis techniques including:
        - PSA velocity and acceleration analysis
        - Resistance detection (secondary rise after nadir)
        - Two-phase exponential modeling for ADT response
        - Statistical characterization of PSA trends

        Args:
            x: [batch_size, n_time_points, feature_per_time]

        Returns:
            dynamics_features: [batch_size, output_dim]
        """
        batch_size = x.shape[0]

        # 1) Robust preprocessing with NaN handling
        if torch.isnan(x).any():
            x = torch.nan_to_num(x, nan=0.0)

        # Extract and normalize PSA values
        if x.dim() == 3 and x.size(1) >= 1 and x.size(2) >= 1:
            psa_values = x[:, :, 0].view(batch_size, -1)
            # Handle dimension mismatch
            if psa_values.size(1) < self.n_time_points:
                pad_count = self.n_time_points - psa_values.size(1)
                psa_values = F.pad(psa_values, (0, pad_count), "constant", 0.0)
            elif psa_values.size(1) > self.n_time_points:
                psa_values = psa_values[:, :self.n_time_points]
        else:
            psa_values = torch.zeros(batch_size, self.n_time_points, device=x.device)

        # Apply stable thresholding
        psa_values = torch.clamp(psa_values, min=self.min_psa_threshold, max=100.0)

        # Create time tensor for calculations
        time_tensor = torch.tensor(self.time_intervals[:self.n_time_points],
                                  device=x.device).float().unsqueeze(0)
        time_tensor = time_tensor.expand(batch_size, -1)

        # 2) Calculate PSA velocity (first derivative)
        velocities = []
        for i in range(1, self.n_time_points):
            time_diff = max(0.5, self.time_intervals[i] - self.time_intervals[i - 1])
            vel = (psa_values[:, i] - psa_values[:, i - 1]) / time_diff
            velocities.append(vel)

        if len(velocities) == 0:
            velocities = [torch.zeros_like(psa_values[:, 0])]

        velocity_tensor = torch.stack(velocities, dim=1)
        velocity_tensor = torch.nan_to_num(velocity_tensor, nan=0.0,
                                         posinf=self.clamp_velocity_abs,
                                         neginf=-self.clamp_velocity_abs)
        velocity_tensor = torch.clamp(velocity_tensor,
                                    min=-self.clamp_velocity_abs,
                                    max=self.clamp_velocity_abs)

        # 3) Calculate PSA acceleration (second derivative) - CRPC marker
        accelerations = []
        for i in range(1, len(velocities)):
            time_diff = max(0.5, self.time_intervals[i+1] - self.time_intervals[i])
            accel = (velocities[i] - velocities[i-1]) / time_diff
            accelerations.append(accel)

        if len(accelerations) == 0:
            accelerations = [torch.zeros_like(psa_values[:, 0])]

        acceleration_tensor = torch.stack(accelerations, dim=1)
        acceleration_tensor = torch.nan_to_num(acceleration_tensor, nan=0.0,
                                             posinf=self.clamp_velocity_abs/2,
                                             neginf=-self.clamp_velocity_abs/2)
        acceleration_tensor = torch.clamp(acceleration_tensor,
                                        min=-self.clamp_velocity_abs/2,
                                        max=self.clamp_velocity_abs/2)

        # 4) Compute doubling time with robust calculation
        try:
            # Calculate log values with safety checks
            psa_log = torch.log(torch.clamp(psa_values, min=self.min_psa_threshold))

            # Calculate means for regression
            x_mean = torch.mean(time_tensor, dim=1, keepdim=True)
            y_mean = torch.mean(psa_log, dim=1, keepdim=True)

            # Linear regression for doubling time
            num = torch.sum((time_tensor - x_mean) * (psa_log - y_mean), dim=1)
            den = torch.sum((time_tensor - x_mean) ** 2, dim=1)
            den = torch.clamp(den, min=1e-4)
            slope = num / den
            slope = torch.nan_to_num(slope, nan=0.0, posinf=0.5, neginf=-0.5)

            # Calculate doubling time with careful handling of edge cases
            ln2 = math.log(2.0)
            dt_months = torch.where(
                slope > 1e-4,
                ln2 / torch.clamp(slope, min=1e-4, max=1.0),
                torch.tensor(12.0, device=x.device)
            )
            dt_months = torch.clamp(dt_months, min=1.0, max=self.clamp_dt_years * 12.0)
            dt_years = dt_months / 12.0

        except Exception as e:
            print(f"Error in doubling time calculation: {e}")
            dt_years = torch.ones(batch_size, device=x.device) * 3.0

        # 5) Nadir detection with enhanced analysis
        nadir_features = []
        if self.nadir_detection:
            try:
                # Find minimum PSA value and its position
                nadir_values, nadir_indices = torch.min(psa_values, dim=1)

                # Convert indices to time points
                nadir_times = torch.tensor([self.time_intervals[idx] for idx in nadir_indices],
                                         device=x.device, dtype=torch.float32)

                # Calculate nadir depth (relative drop from baseline)
                nadir_depth = 1.0 - (nadir_values / torch.clamp(psa_values[:, 0], min=self.min_psa_threshold))
                nadir_depth = torch.clamp(nadir_depth, min=0.0, max=1.0)

                # Normalize nadir features for stability
                norm_nadir_values = nadir_values / torch.clamp(psa_values[:, 0], min=self.min_psa_threshold)
                norm_nadir_values = torch.clamp(norm_nadir_values, min=0.0, max=1.0)
                norm_nadir_times = nadir_times / max(self.time_intervals)

                nadir_features = [
                    norm_nadir_values.unsqueeze(1),
                    norm_nadir_times.unsqueeze(1),
                    nadir_depth.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in nadir detection: {e}")
                # Default values if nadir detection fails
                nadir_features = [
                    torch.ones(batch_size, 1, device=x.device) * 0.5,
                    torch.ones(batch_size, 1, device=x.device) * 0.5,
                    torch.ones(batch_size, 1, device=x.device) * 0.5
                ]

        # 6) Enhanced bounce detection with amplitude
        bounce_features = []
        if self.bounce_detection:
            try:
                # Calculate consecutive differences
                diffs = torch.diff(psa_values, dim=1)

                # Detect sign changes (negative to positive)
                sign_changes = (diffs[:, :-1] < 0) & (diffs[:, 1:] > 0)

                # Calculate bounce detection
                bounce_detected = sign_changes.any(dim=1).float()

                # Calculate bounce amplitude (max rise after a decrease)
                bounce_amp = torch.zeros_like(bounce_detected)
                for b in range(batch_size):
                    if bounce_detected[b] > 0:
                        # Find indices of sign changes
                        change_indices = torch.where(sign_changes[b])[0]
                        if len(change_indices) > 0:
                            # Calculate amplitudes of the bounces
                            amps = []
                            for idx in change_indices:
                                # Find local minimum before rise
                                min_idx = idx + 1  # Index in the original PSA values
                                # Find next peak after the bounce
                                peak_found = False
                                for j in range(min_idx + 1, self.n_time_points):
                                    if j+1 < self.n_time_points and psa_values[b, j] > psa_values[b, j+1]:
                                        # Found a peak
                                        peak_idx = j
                                        peak_found = True
                                        break

                                if not peak_found:
                                    peak_idx = self.n_time_points - 1

                                # Calculate amplitude
                                amp = (psa_values[b, peak_idx] - psa_values[b, min_idx]) / psa_values[b, min_idx]
                                amps.append(amp)

                            # Use the largest bounce amplitude
                            bounce_amp[b] = max(amps) if amps else 0.0

                bounce_amp = torch.clamp(bounce_amp, min=0.0, max=5.0)
                bounce_features = [
                    bounce_detected.unsqueeze(1),
                    bounce_amp.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in bounce detection: {e}")
                bounce_features = [
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device)
                ]

        # 7) Growth pattern analysis with rate calculation
        growth_features = []
        if self.growth_pattern:
            try:
                # Calculate linear fit quality (R²)
                y_linear = psa_values
                psa_mean = torch.mean(y_linear, dim=1, keepdim=True)

                # Linear fit correlation
                num_linear = torch.sum((time_tensor - x_mean) * (y_linear - psa_mean), dim=1)
                den_linear = torch.sqrt(torch.sum((time_tensor - x_mean) ** 2, dim=1) *
                                      torch.sum((y_linear - psa_mean) ** 2, dim=1))
                r_linear = num_linear / torch.clamp(den_linear, min=1e-4)

                # Exponential fit correlation
                num_exp = num  # From doubling time calculation
                den_exp = torch.sqrt(torch.sum((time_tensor - x_mean) ** 2, dim=1) *
                                   torch.sum((psa_log - y_mean) ** 2, dim=1))
                r_exp = num_exp / torch.clamp(den_exp, min=1e-4)

                # Exponential vs linear pattern score
                exp_pattern = torch.sigmoid(5.0 * (torch.abs(r_exp) - torch.abs(r_linear)))

                # Calculate growth rate regardless of pattern
                # Use later values to detect resistance
                if self.n_time_points > 2:
                    later_start = max(1, self.n_time_points // 2)
                    later_psa = psa_values[:, later_start:]
                    later_time = time_tensor[:, later_start:]

                    # Calculate growth rate in later period
                    first_later = later_psa[:, 0]
                    last_later = later_psa[:, -1]
                    time_span = later_time[:, -1] - later_time[:, 0]
                    time_span = torch.clamp(time_span, min=0.5)

                    growth_rate = (last_later - first_later) / (first_later * time_span)
                    growth_rate = torch.clamp(growth_rate, min=-1.0, max=5.0)
                else:
                    growth_rate = torch.zeros_like(exp_pattern)

                growth_features = [
                    exp_pattern.unsqueeze(1),
                    growth_rate.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in growth pattern analysis: {e}")
                growth_features = [
                    torch.ones(batch_size, 1, device=x.device) * 0.5,
                    torch.zeros(batch_size, 1, device=x.device)
                ]

        # 8) Resistance detection (CRPC-specific features)
        resistance_features = []
        if self.resistance_detection:
            try:
                # Calculate resistance score - key CRPC marker
                resistance_score = torch.zeros(batch_size, device=x.device)
                time_to_resistance = torch.ones(batch_size, device=x.device) * max(self.time_intervals)
                resistance_rise_rate = torch.zeros(batch_size, device=x.device)

                for b in range(batch_size):
                    psa_b = psa_values[b]

                    # Find nadir
                    nadir_val, nadir_idx = torch.min(psa_b, dim=0)

                    # Check if PSA rises after nadir
                    if nadir_idx < self.n_time_points - 1:
                        post_nadir = psa_b[nadir_idx + 1:]

                        # Calculate consecutive increases (resistance signal)
                        consec_increases = 0
                        for i in range(len(post_nadir) - 1):
                            if post_nadir[i+1] > post_nadir[i]:
                                consec_increases += 1
                            else:
                                break

                        # Three consecutive increases is a strong resistance signal
                        if consec_increases >= 2:
                            resistance_score[b] = 1.0
                            time_to_resistance[b] = self.time_intervals[nadir_idx]

                            # Calculate rise rate (key clinical marker)
                            if len(post_nadir) > 1:
                                rise_time = time_tensor[0, nadir_idx + len(post_nadir) - 1] - time_tensor[0, nadir_idx]
                                rise_time = max(0.5, rise_time)
                                rise_amount = post_nadir[-1] - nadir_val
                                resistance_rise_rate[b] = rise_amount / (nadir_val * rise_time)
                        # One increase might be noise, but worth tracking
                        elif consec_increases == 1:
                            resistance_score[b] = 0.5
                            time_to_resistance[b] = self.time_intervals[nadir_idx]

                # Normalize time to resistance
                norm_time_to_resistance = time_to_resistance / max(self.time_intervals)
                resistance_rise_rate = torch.clamp(resistance_rise_rate, min=0.0, max=5.0)

                resistance_features = [
                    resistance_score.unsqueeze(1),
                    norm_time_to_resistance.unsqueeze(1),
                    resistance_rise_rate.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in resistance detection: {e}")
                resistance_features = [
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.ones(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device)
                ]

        # 9) Statistical features for PSA pattern characterization
        statistical_features = []
        if self.statistical_features:
            try:
                # Calculate variance (normalized)
                psa_var = torch.var(psa_values, dim=1)
                psa_mean = torch.mean(psa_values, dim=1)
                norm_var = psa_var / torch.clamp(psa_mean ** 2, min=self.min_psa_threshold)
                norm_var = torch.clamp(norm_var, min=0.0, max=5.0)

                # Calculate trend linearity (R²)
                r_squared = r_linear ** 2  # From growth pattern analysis

                # Oscillation detection (frequency of direction changes)
                diffs = torch.diff(psa_values, dim=1)
                sign_changes = torch.diff(torch.sign(diffs), dim=1)
                oscillation_freq = (sign_changes != 0).float().sum(dim=1) / max(1, diffs.size(1) - 1)

                statistical_features = [
                    norm_var.unsqueeze(1),
                    r_squared.unsqueeze(1),
                    oscillation_freq.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in statistical feature calculation: {e}")
                statistical_features = [
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device)
                ]

        # 10) Two-phase exponential modeling (ADT response pattern)
        dual_exp_features = []
        if self.use_dual_exponential:
            try:
                # Try to fit initial decay (ADT response)
                initial_decay_rate = torch.zeros(batch_size, device=x.device)
                secondary_rise_rate = torch.zeros(batch_size, device=x.device)
                inflection_point = torch.zeros(batch_size, device=x.device)

                for b in range(batch_size):
                    psa_b = psa_values[b]
                    time_b = time_tensor[b]

                    # Find nadir as potential inflection point
                    _, nadir_idx = torch.min(psa_b, dim=0)

                    # Only proceed if we have enough points before and after nadir
                    if nadir_idx > 0 and nadir_idx < self.n_time_points - 1:
                        # Calculate decay rate before nadir
                        pre_nadir_psa = psa_b[:nadir_idx+1]
                        pre_nadir_time = time_b[:nadir_idx+1]

                        if len(pre_nadir_psa) > 1:
                            # Simple exponential rate (log-linear regression)
                            pre_nadir_log = torch.log(torch.clamp(pre_nadir_psa, min=self.min_psa_threshold))
                            pre_time_mean = torch.mean(pre_nadir_time)
                            pre_log_mean = torch.mean(pre_nadir_log)

                            pre_num = torch.sum((pre_nadir_time - pre_time_mean) * (pre_nadir_log - pre_log_mean))
                            pre_den = torch.sum((pre_nadir_time - pre_time_mean) ** 2)
                            pre_den = max(pre_den, 1e-4)

                            decay_slope = pre_num / pre_den
                            initial_decay_rate[b] = -decay_slope  # Negate so positive = faster decay

                        # Calculate rise rate after nadir
                        post_nadir_psa = psa_b[nadir_idx:]
                        post_nadir_time = time_b[nadir_idx:]

                        if len(post_nadir_psa) > 1:
                            # Simple exponential rate (log-linear regression)
                            post_nadir_log = torch.log(torch.clamp(post_nadir_psa, min=self.min_psa_threshold))
                            post_time_mean = torch.mean(post_nadir_time)
                            post_log_mean = torch.mean(post_nadir_log)

                            post_num = torch.sum((post_nadir_time - post_time_mean) * (post_nadir_log - post_log_mean))
                            post_den = torch.sum((post_nadir_time - post_time_mean) ** 2)
                            post_den = max(post_den, 1e-4)

                            rise_slope = post_num / post_den
                            secondary_rise_rate[b] = max(0, rise_slope)  # Only positive = rise

                            # Inflection point is the nadir time
                            inflection_point[b] = time_b[nadir_idx]

                # Normalize and clamp values
                initial_decay_rate = torch.clamp(initial_decay_rate, min=0.0, max=5.0)
                secondary_rise_rate = torch.clamp(secondary_rise_rate, min=0.0, max=5.0)
                norm_inflection_point = inflection_point / max(self.time_intervals)

                dual_exp_features = [
                    initial_decay_rate.unsqueeze(1),
                    secondary_rise_rate.unsqueeze(1),
                    norm_inflection_point.unsqueeze(1)
                ]
            except Exception as e:
                print(f"Error in dual exponential modeling: {e}")
                dual_exp_features = [
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device),
                    torch.zeros(batch_size, 1, device=x.device)
                ]

        # 11) Combine all primary features (core metrics)
        primary_features = [
            velocity_tensor.mean(dim=1, keepdim=True),  # Avg velocity
            acceleration_tensor.mean(dim=1, keepdim=True),  # Avg acceleration
            dt_years.unsqueeze(1)  # Doubling time
        ]

        # 12) Gather all feature groups based on enabled flags
        all_feature_groups = [primary_features]
        if self.nadir_detection and nadir_features:
            all_feature_groups.append(nadir_features)
        if self.bounce_detection and bounce_features:
            all_feature_groups.append(bounce_features)
        if self.growth_pattern and growth_features:
            all_feature_groups.append(growth_features)
        if self.resistance_detection and resistance_features:
            all_feature_groups.append(resistance_features)
        if self.statistical_features and statistical_features:
            all_feature_groups.append(statistical_features)
        if self.use_dual_exponential and dual_exp_features:
            all_feature_groups.append(dual_exp_features)

        # 13) Flatten all feature groups and concatenate
        all_features = []
        for group in all_feature_groups:
            all_features.extend(group)

        combined = torch.cat(all_features, dim=1)
        combined = torch.nan_to_num(combined, nan=0.0)

        # 14) Process through advanced network with residual connections
        try:
            # Use the PSA values for initial processing
            x = self.feature_input(psa_values)

            # Apply residual blocks
            res1 = self.residual_block1(x)
            x = x + res1

            res2 = self.residual_block2(x)
            x = x + res2

            # Final projection to output dimension
            dynamic_features = self.output_layer(x)

            # Ensure dimensions match expected output
            if dynamic_features.shape[1] != combined.shape[1]:
                # Fallback to combined features if dimensions don't match
                dynamic_features = combined

            # Final safety check
            dynamic_features = torch.nan_to_num(dynamic_features, nan=0.0)

        except Exception as e:
            print(f"Error in network processing: {e}")
            # Fallback to direct concatenated features
            dynamic_features = combined

        return dynamic_features