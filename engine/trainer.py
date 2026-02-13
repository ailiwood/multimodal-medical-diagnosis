# /home/a/PycharmProjects/crpc/engine/trainer.py
import math
import os
import time
from datetime import datetime
import csv
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm
from torch.amp import autocast, GradScaler
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    confusion_matrix, roc_auc_score, recall_score, precision_score,
    f1_score, precision_recall_curve, auc, roc_curve,
    accuracy_score, balanced_accuracy_score
)
import seaborn as sns

from util.metrics import accuracy_binary, f1_score_binary
from util.logger import log_to_csv, create_run_dir
from util.utils import fix_seed
from .evaluator import evaluate_with_uncertainty, find_optimal_threshold, calibrate_predictions


class EnhancedAsymmetricFocalLoss(nn.Module):
    """
    Enhanced implementation of Asymmetric Focal Loss specifically optimized for
    severely imbalanced CRPC prediction with additional improvements:

    1. Different focus parameters (gamma) for positive and negative examples
    2. Automatic alpha adjustment based on class balance
    3. Support for uncertainty weighting from model outputs
    4. Dynamic threshold adjustment during training
    5. Improved numerical stability with better gradient behavior

    This loss function is especially effective for the severe class imbalance
    in CRPC prediction, emphasizing the correct classification of positive cases
    while still maintaining reasonable specificity.
    """

    def __init__(
            self,
            gamma_pos: float = 5.0,        # Increased from 3.0 for better focus on hard positives
            gamma_neg: float = 2.0,        # Standard value for negative examples
            alpha_pos: float = 0.85,       # Increased from 0.5 to favor positives more
            alpha_neg: float = 0.15,       # Decreased to balance alpha_pos
            reduction: str = "mean",
            pos_weight: float = 1.0,
            use_uncertainty: bool = True,  # Whether to use uncertainty weighting
            auto_balance: bool = True      # Whether to auto-adjust alpha based on batch stats
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg
        self.reduction = reduction
        self.pos_weight = pos_weight
        self.use_uncertainty = use_uncertainty
        self.auto_balance = auto_balance

        # For numerical stability
        self.eps = 1e-7
        self.min_alpha = 0.1  # Minimum alpha value
        self.max_alpha = 0.9  # Maximum alpha value

        # Statistics tracking for adaptive tuning
        self.running_pos_count = 0
        self.running_neg_count = 0
        self.update_count = 0
        # Store a BCEWithLogitsLoss internally to handle the pos_weight scaling
        self.bce_func = nn.BCEWithLogitsLoss(
            reduction='none',
            pos_weight=torch.tensor(pos_weight)
        )

    def update_class_balance(self, targets):
        """
        Update the running statistics of class distribution and adjust
        alpha_pos and alpha_neg accordingly to improve performance for
        highly imbalanced datasets.
        """
        if not self.auto_balance:
            return

        # Count positive and negative examples
        pos_count = (targets == 1).sum().item()
        neg_count = (targets == 0).sum().item()

        # Update running counts with exponential moving average
        alpha = 0.9  # smoothing factor
        self.running_pos_count = alpha * self.running_pos_count + (1 - alpha) * pos_count
        self.running_neg_count = alpha * self.running_neg_count + (1 - alpha) * neg_count
        self.update_count += 1

        # Only update after enough data has been seen
        if self.update_count < 10:
            return

        # Calculate class distribution
        total = self.running_pos_count + self.running_neg_count
        if total > 0:
            pos_ratio = self.running_pos_count / total

            # Set alpha based on inverse class frequency, but clamped
            # This gives more weight to minority class
            raw_alpha_pos = 1 - pos_ratio  # higher for rare class

            # Apply smoothing and clamping
            self.alpha_pos = min(max(raw_alpha_pos, self.min_alpha), self.max_alpha)
            self.alpha_neg = 1 - self.alpha_pos

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, uncertainty=None) -> torch.Tensor:
        # Update class balance if auto-adjustment is enabled
        if self.auto_balance:
            self.update_class_balance(targets)

        # First, clamp logits for enhanced stability
        logits = torch.clamp(logits, min=-50.0, max=50.0)

        # Get BCE loss (shape [batch])
        bce_loss = self.bce_func(logits, targets)

        # Compute probabilities
        probas = torch.sigmoid(logits)

        # Separate predictions for positive and negative examples
        pos_mask = targets == 1
        neg_mask = ~pos_mask

        # Initialize focal weights
        focal_weights = torch.ones_like(targets)

        # Apply different focus for positive and negative examples
        if pos_mask.any():
            # For positive examples: (1-p)^gamma_pos - harder when probability is low
            pos_pt = probas[pos_mask]
            # Add epsilon to avoid numerical issues near 0
            pos_focal_weights = (1.0 - pos_pt + self.eps) ** self.gamma_pos
            focal_weights[pos_mask] = pos_focal_weights

        if neg_mask.any():
            # For negative examples: p^gamma_neg - harder when probability is high
            neg_pt = probas[neg_mask]
            # Add epsilon to avoid numerical issues near 0
            neg_focal_weights = (neg_pt + self.eps) ** self.gamma_neg
            focal_weights[neg_mask] = neg_focal_weights

        # Apply alpha weighting - different for positive and negative examples
        alpha_factor = torch.ones_like(targets)
        alpha_factor[pos_mask] = self.alpha_pos
        alpha_factor[neg_mask] = self.alpha_neg

        # Apply uncertainty weighting if provided
        if uncertainty is not None and self.use_uncertainty:
            if isinstance(uncertainty, tuple) and len(uncertainty) == 2:
                # Unpack aleatoric and epistemic uncertainty
                aleatoric, epistemic = uncertainty

                # Combine uncertainties - higher uncertainty means lower weight
                # Epistemic uncertainty is weighted less than aleatoric
                combined_certainty = 1.0 / (1.0 + aleatoric + 0.5 * epistemic)

                # Apply certainty as additional weighting factor
                focal_weights = focal_weights * combined_certainty

        # Compute final loss with all weights applied
        loss = alpha_factor * focal_weights * bce_loss

        # Apply reduction
        if self.reduction == 'mean':
            # Calculate separate means for positive and negative samples for better balance
            pos_loss = loss[pos_mask].mean() if pos_mask.any() else torch.tensor(0.0, device=logits.device)
            neg_loss = loss[neg_mask].mean() if neg_mask.any() else torch.tensor(0.0, device=logits.device)

            # Combine positive and negative losses
            return pos_loss + neg_loss
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class AsymmetricFocalLoss(nn.Module):
    """
    Implementation of Asymmetric Focal Loss for imbalanced data.
    This class is maintained for backward compatibility.
    For new implementations, use EnhancedAsymmetricFocalLoss instead.
    """

    def __init__(
            self,
            gamma_pos: float = 4.0,
            gamma_neg: float = 2.0,
            alpha_pos: float = 0.7,
            alpha_neg: float = 0.3,
            reduction: str = "mean",
            pos_weight: float = 1.0
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg
        self.reduction = reduction
        self.pos_weight = pos_weight
        # Store a BCEWithLogitsLoss internally to handle the pos_weight scaling
        self.bce_func = nn.BCEWithLogitsLoss(
            reduction='none',
            pos_weight=torch.tensor(pos_weight)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, uncertainty=None) -> torch.Tensor:
        # First, clamp logits for stability
        logits = torch.clamp(logits, min=-50.0, max=50.0)

        # Get BCE loss (shape [batch])
        bce_loss = self.bce_func(logits, targets)

        # Compute probabilities
        probas = torch.sigmoid(logits)

        # Separate predictions for positive and negative examples
        pos_mask = targets == 1
        neg_mask = ~pos_mask

        # Initialize focal weights
        focal_weights = torch.ones_like(targets)

        # Apply different focus for positive and negative examples
        if pos_mask.any():
            # For positive examples: (1-p)^gamma_pos
            pos_pt = probas[pos_mask]
            pos_focal_weights = (1.0 - pos_pt + 1e-7) ** self.gamma_pos
            focal_weights[pos_mask] = pos_focal_weights

        if neg_mask.any():
            # For negative examples: p^gamma_neg
            neg_pt = probas[neg_mask]
            neg_focal_weights = (neg_pt + 1e-7) ** self.gamma_neg
            focal_weights[neg_mask] = neg_focal_weights

        # Apply alpha weighting - different for positive and negative examples
        alpha_factor = torch.ones_like(targets)
        alpha_factor[pos_mask] = self.alpha_pos
        alpha_factor[neg_mask] = self.alpha_neg

        # Compute final loss with all weights applied
        loss = alpha_factor * focal_weights * bce_loss

        # Apply reduction
        if self.reduction == 'mean':
            # Calculate separate means for positive and negative samples
            pos_loss = loss[pos_mask].mean() if pos_mask.any() else torch.tensor(0.0, device=logits.device)
            neg_loss = loss[neg_mask].mean() if neg_mask.any() else torch.tensor(0.0, device=logits.device)

            # Combine positive and negative losses
            return pos_loss + neg_loss
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class FocalLoss(nn.Module):
    """
    Implementation of Focal Loss for imbalanced data with improved stability.
    """

    def __init__(
            self,
            alpha: float = 0.5,
            gamma: float = 2.0,
            reduction: str = "mean",
            pos_weight: float = 1.0
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.pos_weight = pos_weight
        # Store a BCEWithLogitsLoss internally to handle the pos_weight scaling
        self.bce_func = nn.BCEWithLogitsLoss(
            reduction='none',
            pos_weight=torch.tensor(pos_weight)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # First, clamp logits for stability
        logits = torch.clamp(logits, min=-50.0, max=50.0)

        # Get BCE loss (shape [batch])
        bce_loss = self.bce_func(logits, targets)

        # Compute focal weights
        probas = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probas, 1 - probas)
        # Clamp pt away from 0 and 1 for numerical stability
        pt = torch.clamp(pt, 1e-7, 1.0 - 1e-7)

        # Compute focal term
        focal_term = (1.0 - pt) ** self.gamma

        # Apply alpha weighting
        alpha_factor = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # Compute final loss
        loss = alpha_factor * focal_term * bce_loss

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class Trainer:
    """
    Enhanced Trainer class with improved class balance handling, metrics
    tracking, and error handling.
    """

    def __init__(
            self,
            model,
            train_loader,
            val_loader,
            config,
            device="cuda"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        self.epochs = config["epochs"]
        self.lr = config["learning_rate"]
        self.weight_decay = config["weight_decay"]
        self.max_grad_norm = config["max_grad_norm"]
        self.use_amp = config["use_amp"]

        # Focal Loss hyperparams - enhanced for SOTA performance
        self.use_focal_loss = config.get("use_focal_loss", True)
        self.use_asymmetric_focal_loss = config.get("use_asymmetric_focal_loss", True)
        self.focal_alpha = config.get("focal_alpha", 0.75)  # Increased to favor positive class
        self.focal_gamma = config.get("focal_gamma", 2.5)   # Increased for hard examples

        # Asymmetric focal loss parameters for severe class imbalance
        self.focal_gamma_pos = config.get("focal_gamma_pos", 5.0)  # Higher gamma for positive class
        self.focal_gamma_neg = config.get("focal_gamma_neg", 2.0)  # Lower gamma for negative class
        self.focal_alpha_pos = config.get("focal_alpha_pos", 0.85) # Higher alpha for positive class
        self.focal_alpha_neg = config.get("focal_alpha_neg", 0.15) # Lower alpha for negative class
        self.use_uncertainty_weighting = config.get("use_uncertainty_weighting", True)
        self.auto_balance_alpha = config.get("auto_balance_alpha", True)

        # Dynamic threshold optimization (SOTA improvement)
        self.use_dynamic_threshold = config.get("use_dynamic_threshold", True)
        self.threshold_metric = config.get("threshold_metric", "precision_recall")

        # Calibration parameters (SOTA improvement)
        self.use_calibration = config.get("use_calibration", True)
        self.calibration_method = config.get("calibration_method", "temperature")
        self.focal_gamma = config.get("focal_gamma", 2.0)

        # Dynamic focal alpha adjustment
        self.use_dynamic_focal_alpha = config.get("use_dynamic_focal_alpha", True)
        self.dynamic_alpha_lr = config.get("dynamic_alpha_lr", 0.01)
        self.dynamic_alpha_min = config.get("dynamic_alpha_min", 0.2)
        self.dynamic_alpha_max = config.get("dynamic_alpha_max", 0.8)
        self.dynamic_alpha_target_recall = config.get("dynamic_alpha_target_recall", 0.6)

        # Uncertainty evaluation
        self.eval_uncertainty = config.get("eval_uncertainty", True)
        self.mc_samples = config.get("mc_samples", 20)

        # Set random seed for reproducibility
        fix_seed(config["seed"])

        # Setup run directories
        now_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_name = f"{config['run_name']}_{now_str}"
        self.run_dir = create_run_dir(config["output_dir"], self.run_name)
        self.checkpoints_dir = os.path.join(self.run_dir, config["checkpoints_dir"])
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        self.logs_dir = os.path.join(self.run_dir, config["logs_dir"])
        os.makedirs(self.logs_dir, exist_ok=True)

        self.train_log_file = os.path.join(self.logs_dir, "train_log.csv")
        self.val_log_file = os.path.join(self.logs_dir, "val_log.csv")

        # Setup wandb logging
        self.use_wandb = config["use_wandb"]
        if self.use_wandb:
            wandb.init(
                project=config["project_name"],
                name=self.run_name,
                entity=config.get("wandb_entity", None),
                config=config
            )
            wandb.watch(self.model, log_freq=100)

        # Initialize loss function, optimizer, and scheduler
        self._check_class_imbalance(train_loader)

        # Initialize AMP scaler
        self.scaler = GradScaler(enabled=self.use_amp)

        # Check if forced CPU usage is requested
        if config.get("use_cpu", False):
            self.device = torch.device("cpu")
            print("[INFO] Forced CPU usage based on configuration")

        self.model.to(self.device)

        # Early stopping
        self.early_stop_patience = config["early_stop_patience"]
        self.best_val_loss = float('inf')
        self.early_stop_counter = 0

        # Advanced learning rate scheduling
        self.use_warmup = config.get("use_warmup", False)
        self.warmup_epochs = config.get("warmup_epochs", 0)
        self.scheduler_type = config.get("scheduler_type", "plateau").lower()

        # Setup for SWA (Stochastic Weight Averaging)
        self.use_swa = config.get("use_swa", False)
        if self.use_swa:
            try:
                from torch.optim.swa_utils import AveragedModel, SWALR
                self.swa_start_epoch = config.get("swa_start_epoch", self.epochs // 2)
                self.swa_freq = config.get("swa_freq", 5)
                self.swa_lr = config.get("swa_lr", 0.0001)
                print(f"[INFO] Using SWA starting from epoch {self.swa_start_epoch} with frequency {self.swa_freq}")
                self.swa_model = AveragedModel(self.model)
                self.swa_scheduler = SWALR(self.optimizer,
                                          swa_lr=self.swa_lr,
                                          anneal_epochs=5)
                self.swa_active = False  # Will be set to True when SWA starts
            except ImportError:
                print("[WARNING] SWA imports failed. SWA will be disabled.")
                self.use_swa = False

        # Set up learning rate scheduler based on type
        if self.scheduler_type == "one_cycle":
            # OneCycleLR for better convergence with super-convergence
            max_lr = config.get("max_lr", 0.001)
            min_lr = config.get("min_lr", 0.00001)
            div_factor = config.get("div_factor", 25)
            final_div_factor = config.get("final_div_factor", 10000)
            pct_start = config.get("pct_start", 0.3)
            use_cyclic_momentum = config.get("use_cyclic_momentum", True)

            # Calculate steps per epoch for total_steps
            steps_per_epoch = len(self.train_loader)
            total_steps = steps_per_epoch * self.epochs

            print(f"[INFO] Using OneCycleLR scheduler: max_lr={max_lr}, steps={total_steps}")
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=max_lr,
                total_steps=total_steps,
                pct_start=pct_start,
                div_factor=div_factor,
                final_div_factor=final_div_factor,
                cycle_momentum=use_cyclic_momentum
            )
            # OneCycleLR should be called after every batch, not every epoch
            self.scheduler_batch_update = True

        elif self.scheduler_type == "cosine_annealing_warm_restarts":
            # Cosine annealing with warm restarts
            T_0 = config.get("t_0", 10)  # Number of epochs per restart
            T_mult = config.get("t_mult", 2)  # Multiplication factor for T_0 after restart
            eta_min = config.get("min_lr", 0.00001)

            print(f"[INFO] Using CosineAnnealingWarmRestarts: T_0={T_0}, T_mult={T_mult}")
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=T_0,
                T_mult=T_mult,
                eta_min=eta_min
            )
            self.scheduler_batch_update = False

        elif self.scheduler_type == "cosine":
            # Standard cosine annealing
            print(f"[INFO] Using CosineAnnealingLR: epochs={self.epochs}")
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs
            )
            self.scheduler_batch_update = False

        elif self.scheduler_type == "step":
            # Step decay
            step_size = config.get("step_size", 10)
            gamma = config.get("gamma", 0.2)

            print(f"[INFO] Using StepLR: step_size={step_size}, gamma={gamma}")
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=gamma
            )
            self.scheduler_batch_update = False

        elif self.scheduler_type == "plateau":
            # Reduce on plateau
            factor = config.get("plateau_factor", 0.5)
            patience = config.get("plateau_patience", 15)
            min_lr = config.get("min_lr", 0.00001)

            print(f"[INFO] Using ReduceLROnPlateau: factor={factor}, patience={patience}")
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=factor,
                patience=patience,
                min_lr=min_lr
            )
            self.scheduler_batch_update = False

        elif self.scheduler_type == "exponential":
            # Exponential decay
            gamma = config.get("exp_gamma", 0.95)

            print(f"[INFO] Using ExponentialLR: gamma={gamma}")
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=gamma
            )
            self.scheduler_batch_update = False

        else:
            print(f"[WARNING] Unknown scheduler type: {self.scheduler_type}. No scheduler will be used.")
            self.scheduler = None
            self.scheduler_batch_update = False

        # Handle warmup separately
        if self.use_warmup and self.warmup_epochs > 0:
            print(f"[INFO] Using learning rate warmup for {self.warmup_epochs} epochs")

        # Metrics tracking
        self.best_auroc = 0.0
        self.best_f1 = 0.0
        self.nan_count = 0
        self.max_nan_tolerance = 5
        self.perform_test_after_training = config.get("perform_test_after_training", True)

        # Log per-class metrics
        self.track_per_class_metrics = config.get("track_per_class_metrics", True)

        # Print model parameter count
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[INFO] Model has {total_params:,} total parameters ({trainable_params:,} trainable)")

        # Calculate model size in MB
        model_size_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 * 1024)
        print(f"[INFO] Model size: {model_size_mb:.2f} MB")

    # Update the Trainer class in /home/a/PycharmProjects/crpc/engine/trainer.py

    def _check_class_imbalance(self, loader):
        """
        Analyze class distribution in the training set and setup
        appropriate loss function.
        """
        pos_count = 0
        neg_count = 0
        for batch_data in loader:
            # Updated to handle both traditional and temporal dataloaders
            # The labels are always the last item in the batch
            targets = batch_data[-1]
            pos_count += torch.sum(targets).item()
            neg_count += (targets.size(0) - torch.sum(targets)).item()

        total = pos_count + neg_count
        if total < 1e-6:
            # No data at all
            print("[WARNING] No samples in training set. Using default BCEWithLogitsLoss.")
            self.criterion = nn.BCEWithLogitsLoss()
            self._build_optimizer()
            return

        if pos_count < 1e-6:
            # Zero positive => pos_weight -> inf => produce NaN
            print("[WARNING] Found ZERO positive samples => using BCEWithLogitsLoss pos_weight=1.0")
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, device=self.device))
            self._build_optimizer()
            return

        # Calculate class weights based on inverse frequency
        pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

        # Create appropriate loss function
        if self.use_focal_loss:
            # Determine if we should use asymmetric focal loss
            use_asymmetric = self.config.get("use_asymmetric_focal_loss", True)

            if use_asymmetric:
                # For severe imbalance in CRPC, use asymmetric with higher gamma_pos
                gamma_pos = self.config.get("focal_gamma_pos", 3.0)
                gamma_neg = self.config.get("focal_gamma_neg", 2.0)
                alpha_pos = self.config.get("focal_alpha_pos", 0.7)  # Favor positive class
                alpha_neg = self.config.get("focal_alpha_neg", 0.3)

                print(f"[INFO] Using asymmetric focal loss with gamma_pos={gamma_pos}, gamma_neg={gamma_neg}, "
                      f"alpha_pos={alpha_pos}, alpha_neg={alpha_neg}, pos_weight={pos_weight:.3f}")

                self.criterion = EnhancedAsymmetricFocalLoss(
                    gamma_pos=gamma_pos,
                    gamma_neg=gamma_neg,
                    alpha_pos=alpha_pos,
                    alpha_neg=alpha_neg,
                    reduction="mean",
                    pos_weight=pos_weight,
                    use_uncertainty=self.config.get("use_uncertainty_weighting", True),
                    auto_balance=self.config.get("auto_balance_alpha", True)
                )
            else:
                # Use regular focal loss
                self.criterion = FocalLoss(
                    alpha=self.focal_alpha,
                    gamma=self.focal_gamma,
                    reduction="mean",
                    pos_weight=pos_weight
                )
        else:
            self.criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(pos_weight, device=self.device),
                reduction='mean'
            )

        self._build_optimizer()

    def _build_optimizer(self):
        """
        Build the optimizer with parameter groups for different components,
        allowing for different learning rates.
        """
        # Group parameters by component
        clinical_params = []
        attention_params = []
        text_params = []
        mri_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'clinical_block' in name:
                clinical_params.append(param)
            elif ('attention' in name) or ('transformer' in name):
                attention_params.append(param)
            elif 'text_encoder' in name:
                if 'bert' in name and hasattr(self.model, 'freeze_bert') and self.model.freeze_bert:
                    # Skip BERT params if frozen
                    continue
                text_params.append(param)
            elif 'mri_encoder' in name:
                mri_params.append(param)
            else:
                other_params.append(param)

        # Create optimizer with parameter groups
        param_groups = [
            {'params': clinical_params, 'lr': float(self.lr) * 1.0},
            {'params': attention_params, 'lr': float(self.lr) * 1.2},
            {'params': other_params, 'lr': float(self.lr) * 0.8}
        ]

        # Add text and MRI params only if used and have params
        if len(text_params) > 0:
            param_groups.append({'params': text_params, 'lr': float(self.lr) * 0.5})

        if len(mri_params) > 0:
            param_groups.append({'params': mri_params, 'lr': float(self.lr) * 0.7})

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=float(self.weight_decay)
        )

    def _safe_loss(self, logits, targets, uncertainty=None, uncertainty_weight=0.01):
        """
        Calculate loss with safeguards against NaN/Inf values.
        Returns None if a valid loss cannot be computed.

        Enhanced with SOTA improvements:
        - Better asymmetric focal loss handling
        - Advanced uncertainty-weighting
        - Improved numerical stability
        """
        # 1) Clamp logits for stability
        logits = torch.clamp(logits, min=-10.0, max=10.0)

        # 2) Compute base_loss with uncertainty handling for asymmetric focal loss
        if isinstance(self.criterion, EnhancedAsymmetricFocalLoss) and self.use_uncertainty_weighting and uncertainty is not None:
            # Pass uncertainty to the enhanced focal loss
            base_loss = self.criterion(logits, targets, uncertainty)
        else:
            # Standard loss function
            base_loss = self.criterion(logits, targets)

        if torch.isnan(base_loss).any() or torch.isinf(base_loss).any():
            print("WARNING: Base loss is NaN/Inf => skipping backward for this batch.")
            return None  # We'll interpret None as "skip backward"

        # 3) Add uncertainty penalty if required
        total_loss = base_loss
        if uncertainty is not None and not isinstance(self.criterion, EnhancedAsymmetricFocalLoss):
            # Process the uncertainty tuple if provided (aleatoric, epistemic)
            if isinstance(uncertainty, tuple) and len(uncertainty) == 2:
                aleatoric, epistemic = uncertainty
                # Combine with weighting - epistemic gets lower weight
                unc = torch.clamp(aleatoric + 0.5 * epistemic, min=1e-7, max=1.0).mean()
            else:
                unc = torch.clamp(uncertainty, min=1e-7, max=1.0).mean()

            if torch.isnan(unc) or torch.isinf(unc):
                print("WARNING: Uncertainty is NaN/Inf => ignoring it.")
            else:
                total_loss = total_loss + uncertainty_weight * unc

        # Final check
        if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
            print("WARNING: Final loss is NaN/Inf => skipping backward for this batch.")
            return None

        return total_loss

    def train(self):
        """
        Train the model with comprehensive logging, early stopping,
        and NaN handling.
        """
        best_val_loss = float('inf')
        best_val_auroc = 0.0
        best_val_f1 = 0.0
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            train_loss_accum = 0.0
            train_correct = 0
            train_total = 0
            epoch_nan_count = 0
            train_targets = []
            train_preds = []
            train_probs = []

            # Training loop
            for batch_idx, batch_data in enumerate(
                    tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.epochs} [Train]")):
                # Extract data from batch - handling both temporal and standard dataloaders
                # Get labels (always last element)
                targets = batch_data[-1].to(self.device)

                # Extract other components based on dataloader type
                if len(batch_data) == 8:  # Temporal dataloader
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    mri_categories = mri_categories.to(self.device)
                    mri_months = mri_months.to(self.device)
                    # Use tuple with time information for temporal models
                    mri_data = (mri_images, mri_flags, mri_categories, mri_months)
                else:  # Standard dataloader (6 elements)
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    # Use simpler tuple for standard models
                    mri_data = (mri_images, mri_flags)

                self.optimizer.zero_grad()

                # Forward pass with AMP
                with autocast(device_type='cpu' if self.device == 'cpu' else 'cuda', enabled=self.use_amp):
                    if self.model.use_uncertainty:
                        out = self.model(
                            x=clinical_x,
                            mri_data=mri_data,  # Now uses the correct tuple format based on dataloader
                            text_input_ids=text_ids,
                            text_attention_mask=text_mask
                        )
                        logits, (aleatoric_unc, epistemic_unc) = out
                        logits = logits.squeeze(-1)
                        total_unc = aleatoric_unc + epistemic_unc
                        loss_val = self._safe_loss(logits, targets, total_unc, uncertainty_weight=0.1)
                    else:
                        logits = self.model(
                            x=clinical_x,
                            mri_data=mri_data,  # Now uses the correct tuple format based on dataloader
                            text_input_ids=text_ids,
                            text_attention_mask=text_mask
                        )
                        logits = logits.squeeze(-1)
                        loss_val = self._safe_loss(logits, targets)

                # Skip backward if loss is invalid
                if loss_val is None:
                    print(f"Skipping backward at epoch={epoch + 1}, batch={batch_idx + 1}")
                    epoch_nan_count += 1
                    continue

                # Scale gradients and update model
                self.scaler.scale(loss_val).backward()
                self.scaler.unscale_(self.optimizer)

                # Clip gradients to prevent explosion
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Update OneCycleLR scheduler after each batch, if used
                if self.scheduler is not None and self.scheduler_batch_update:
                    self.scheduler.step()

                # Track metrics
                train_loss_accum += loss_val.item()
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                train_correct += (preds == targets).sum().item()
                train_total += targets.size(0)

                # Store for per-class metrics - FIX: Adding detach() before cpu().numpy()
                train_preds.extend(preds.detach().cpu().numpy())
                train_targets.extend(targets.detach().cpu().numpy())
                train_probs.extend(probs.detach().cpu().numpy())

            # Calculate training metrics
            avg_train_loss = train_loss_accum / max(1, len(self.train_loader))
            train_acc = 100.0 * train_correct / max(1, train_total)

            # Per-class metrics for training
            train_metrics = {}
            if self.track_per_class_metrics and len(train_targets) > 0:
                train_metrics = self._calculate_metrics(train_targets, train_preds, train_probs, prefix="train")

            # Validation
            val_loss, val_acc, val_auroc, val_auprc, preds_np, targets_np, probs_np = self._validate_with_preds()

            # Per-class metrics for validation
            val_metrics = {}
            if self.track_per_class_metrics and len(targets_np) > 0:
                val_metrics = self._calculate_metrics(targets_np, preds_np, probs_np, prefix="val")

            # Update focal loss alpha if dynamic adjustment is enabled
            if self.use_focal_loss and self.use_dynamic_focal_alpha:
                self._update_dynamic_focal_alpha(targets_np, preds_np)

            # Evaluate uncertainty if enabled
            uncertainty_metrics = {}
            if self.eval_uncertainty and self.model.use_uncertainty:
                metrics_dict, unc_metrics_dict = self._validate_with_uncertainty()
                uncertainty_metrics = {
                    "unc_eval_acc": metrics_dict["accuracy"],
                    "unc_eval_f1": metrics_dict["f1"],
                    "unc_eval_auroc": metrics_dict["auroc"],
                    "unc_eval_auprc": metrics_dict["auprc"],
                    "unc_eval_mean_unc": unc_metrics_dict["mean_uncertainty"],
                    "unc_eval_ece": unc_metrics_dict["ece"]
                }
                print(f"[Uncertainty Eval] acc={metrics_dict['accuracy']:.4f}, "
                      f"f1={metrics_dict['f1']:.4f}, auroc={metrics_dict['auroc']:.4f}, "
                      f"auprc={metrics_dict['auprc']:.4f}")
                print(f"[Uncertainty Eval] mean_unc={unc_metrics_dict['mean_uncertainty']:.4f}, "
                      f"ECE={unc_metrics_dict['ece']:.4f}")

            # Log metrics to wandb
            if self.use_wandb:
                log_dict = {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_auroc": val_auroc,
                    "val_auprc": val_auprc
                }
                # Add per-class metrics
                log_dict.update(train_metrics)
                log_dict.update(val_metrics)
                # Add uncertainty metrics
                log_dict.update(uncertainty_metrics)
                wandb.log(log_dict)

            # Advanced learning rate scheduling and SWA handling
            if self.use_swa and not self.swa_active and epoch >= self.swa_start_epoch:
                self.swa_active = True
                print(f"[INFO] SWA activated at epoch {epoch+1}")

            # SWA model update
            if self.use_swa and self.swa_active and (epoch + 1) % self.swa_freq == 0:
                self.swa_model.update_parameters(self.model)
                print(f"[INFO] SWA model updated at epoch {epoch+1}")

            # Learning rate scheduling
            if self.scheduler is not None and not self.scheduler_batch_update:
                if self.use_swa and self.swa_active:
                    # Use SWA scheduler when SWA is active
                    self.swa_scheduler.step()
                elif isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss if not math.isnan(val_loss) else 999.0)
                else:
                    self.scheduler.step()

            # Log current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"[INFO] Current learning rate: {current_lr:.7f}")
            if self.use_wandb:
                wandb.log({"learning_rate": current_lr})

            # Early stopping based on validation loss
            if (not math.isnan(val_loss)) and val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), os.path.join(self.checkpoints_dir, "best_model.pth"))
            else:
                patience_counter += 1
                if patience_counter >= self.early_stop_patience:
                    print(f"[INFO] Early stopping triggered at epoch {epoch + 1}")
                    break

            # Also save model if it achieves a new best AUROC
            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                torch.save(self.model.state_dict(), os.path.join(self.checkpoints_dir, "best_auroc_model.pth"))

            # Also save model if it achieves a new best F1 score
            if val_metrics.get("val_f1", 0) > best_val_f1:
                best_val_f1 = val_metrics.get("val_f1", 0)
                torch.save(self.model.state_dict(), os.path.join(self.checkpoints_dir, "best_f1_model.pth"))

            # Track epochs with NaN values
            if epoch_nan_count > 0:
                self.nan_count += 1
                if self.nan_count >= self.max_nan_tolerance:
                    print("[ERROR] Too many epochs with NaN => stopping.")
                    break

            print(f"Epoch {epoch + 1}/{self.epochs} => "
                  f"train_loss={avg_train_loss:.4f}, train_acc={train_acc:.2f}%, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%, "
                  f"auroc={val_auroc:.4f}, auprc={val_auprc:.4f}")

        # SWA finalization if used
        if self.use_swa and self.swa_active:
            # Update batch norm statistics for the SWA model
            print("[INFO] Updating batch normalization statistics for SWA model...")
            try:
                from torch.optim.swa_utils import update_bn
                update_bn(self.train_loader, self.swa_model, device=self.device)

                # Save SWA model
                swa_model_path = os.path.join(self.checkpoints_dir, "swa_model.pth")
                torch.save(self.swa_model.module.state_dict(), swa_model_path)
                print(f"[INFO] SWA model saved to {swa_model_path}")

                # Evaluate SWA model
                print("[INFO] Evaluating SWA model performance...")
                original_model = self.model
                self.model = self.swa_model.module
                _, val_acc, val_auroc, val_auprc, _, _, _ = self._validate_with_preds()
                print(f"[INFO] SWA model performance: val_acc={val_acc:.2f}%, val_auroc={val_auroc:.4f}, val_auprc={val_auprc:.4f}")

                # If SWA model is better than best model, use it for testing
                best_model_path = os.path.join(self.checkpoints_dir, "best_model.pth")
                if val_auroc > self.best_auroc:
                    print("[INFO] SWA model outperforms best model! Using SWA model for testing.")
                    self.model = self.swa_model.module
                    torch.save(self.model.state_dict(), best_model_path)
                else:
                    # Restore original model for testing
                    self.model = original_model

            except ImportError as e:
                print(f"[WARNING] SWA finalization failed: {e}")
                # Load best model as fallback
                best_model_path = os.path.join(self.checkpoints_dir, "best_model.pth")
                if os.path.exists(best_model_path):
                    self.model.load_state_dict(torch.load(best_model_path))
        else:
            # Load best model for testing (standard case)
            best_model_path = os.path.join(self.checkpoints_dir, "best_model.pth")
            if os.path.exists(best_model_path):
                self.model.load_state_dict(torch.load(best_model_path))

        # Save last model
        torch.save(self.model.state_dict(), os.path.join(self.checkpoints_dir, "last.pt"))

        # Perform final evaluation
        if self.perform_test_after_training:
            print("[INFO] Performing final evaluation with best model...")
            self.test()
            self.shap_analysis()

        # Finalize wandb
        if self.use_wandb:
            wandb.finish()


    def _calculate_metrics(self, targets, preds, probs, prefix=""):
        """Calculate and return a dict of classification metrics."""
        metrics = {}

        # Convert to numpy if they're not
        if isinstance(targets, list):
            targets = np.array(targets)
        if isinstance(preds, list):
            preds = np.array(preds)
        if isinstance(probs, list):
            probs = np.array(probs)

        # Overall metrics
        metrics[f"{prefix}_accuracy"] = accuracy_score(targets, preds)
        metrics[f"{prefix}_balanced_acc"] = balanced_accuracy_score(targets, preds)

        # Class-specific metrics
        metrics[f"{prefix}_precision"] = precision_score(targets, preds, zero_division=0)
        metrics[f"{prefix}_recall"] = recall_score(targets, preds, zero_division=0)
        metrics[f"{prefix}_f1"] = f1_score(targets, preds, zero_division=0)

        # AUC metrics if we have both classes present
        if len(np.unique(targets)) > 1:
            metrics[f"{prefix}_auroc"] = roc_auc_score(targets, probs)
            precision_curve, recall_curve, _ = precision_recall_curve(targets, probs)
            metrics[f"{prefix}_auprc"] = auc(recall_curve, precision_curve)

        # Class-specific counts
        pos_count = np.sum(targets == 1)
        neg_count = np.sum(targets == 0)
        metrics[f"{prefix}_pos_count"] = pos_count
        metrics[f"{prefix}_neg_count"] = neg_count

        # True/false positives/negatives
        metrics[f"{prefix}_tp"] = np.sum((preds == 1) & (targets == 1))
        metrics[f"{prefix}_fp"] = np.sum((preds == 1) & (targets == 0))
        metrics[f"{prefix}_tn"] = np.sum((preds == 0) & (targets == 0))
        metrics[f"{prefix}_fn"] = np.sum((preds == 0) & (targets == 1))

        return metrics

    def _validate_with_preds(self):
        """
        Evaluate on validation set, returning metrics and predictions.
        With dynamic threshold optimization and probability calibration.
        """
        self.model.eval()
        val_loss_accum = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_targets = []
        all_probs = []
        all_uncertainties = []

        with torch.no_grad():
            for batch_data in tqdm(self.val_loader, desc="Validation"):
                # Extract data from batch - handling both temporal and standard dataloaders
                # Get labels (always last element)
                targets = batch_data[-1].to(self.device)

                # Extract other components based on dataloader type
                if len(batch_data) == 8:  # Temporal dataloader
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    mri_categories = mri_categories.to(self.device)
                    mri_months = mri_months.to(self.device)
                    # Use tuple with time information for temporal models
                    mri_data = (mri_images, mri_flags, mri_categories, mri_months)
                else:  # Standard dataloader (6 elements)
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    # Use simpler tuple for standard models
                    mri_data = (mri_images, mri_flags)

                with autocast(device_type='cpu' if self.device == 'cpu' else 'cuda', enabled=self.use_amp):
                    if self.model.use_uncertainty:
                        out = self.model(
                            x=clinical_x,
                            mri_data=mri_data,  # Now uses the correct tuple format
                            text_input_ids=text_ids,
                            text_attention_mask=text_mask
                        )
                        logits, (aleatoric_unc, epistemic_unc) = out
                        logits = logits.squeeze(-1)
                        total_unc = aleatoric_unc + epistemic_unc
                        all_uncertainties.append(total_unc.cpu())
                        val_loss_batch = self._safe_loss(logits, targets, total_unc, 0.1)
                    else:
                        logits = self.model(
                            x=clinical_x,
                            mri_data=mri_data,  # Now uses the correct tuple format
                            text_input_ids=text_ids,
                            text_attention_mask=text_mask
                        )
                        logits = logits.squeeze(-1)
                        val_loss_batch = self._safe_loss(logits, targets)

                if val_loss_batch is not None:
                    val_loss_accum += val_loss_batch.item()

                probs = torch.sigmoid(logits)

                # Get current threshold (will be optimized later)
                current_threshold = getattr(self.model, 'dynamic_threshold', 0.5)
                preds = (probs > current_threshold).float()

                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)
                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())
                all_probs.append(probs.cpu())

        if len(self.val_loader) > 0:
            val_loss = val_loss_accum / len(self.val_loader)
        else:
            val_loss = 999.0

        # Process collected data
        if len(all_preds) > 0:
            all_preds_np = torch.cat(all_preds).numpy()
            all_targets_np = torch.cat(all_targets).numpy()
            all_probs_np = torch.cat(all_probs).numpy()

            # Apply optimal threshold finding for better class balance
            if self.config.get("use_dynamic_threshold", True):
                # Determine which metric to optimize based on class imbalance severity
                optimize_metric = self.config.get("threshold_metric", "f1")

                # Find optimal threshold
                optimal_threshold, threshold_metrics = find_optimal_threshold(
                    all_targets_np, all_probs_np, metric=optimize_metric
                )

                # Update model's threshold
                self.model.dynamic_threshold = optimal_threshold

                # Update predictions with new threshold
                preds_at_optimal = (all_probs_np > optimal_threshold).astype(np.float32)
                val_acc = 100.0 * accuracy_score(all_targets_np, preds_at_optimal)

                # Log threshold details
                print(f"[INFO] Optimal threshold={optimal_threshold:.3f}, "
                      f"F1={threshold_metrics['f1']:.3f}, "
                      f"P={threshold_metrics['precision']:.3f}, "
                      f"R={threshold_metrics['recall']:.3f}")

                # Update confusion matrix for logging
                tn, fp, fn, tp = (
                    ((preds_at_optimal == 0) & (all_targets_np == 0)).sum(),
                    ((preds_at_optimal == 1) & (all_targets_np == 0)).sum(),
                    ((preds_at_optimal == 0) & (all_targets_np == 1)).sum(),
                    ((preds_at_optimal == 1) & (all_targets_np == 1)).sum()
                )
                print(f"[INFO] Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

                # Apply calibration if enabled (SOTA improvement)
                if self.use_calibration:
                    # Use model's built-in calibration if available (SOTA method)
                    if hasattr(self.model, 'calibrate') and callable(getattr(self.model, 'calibrate')):
                        # Convert to tensors for model calibration
                        logits_tensor = torch.from_numpy(all_probs_np).to(self.device)
                        targets_tensor = torch.from_numpy(all_targets_np).to(self.device)

                        # Calibrate using model's built-in method
                        calib_metrics = self.model.calibrate(logits_tensor, targets_tensor)

                        # Log calibration results
                        print(f"[INFO] SOTA Calibration applied. "
                              f"Temperature={calib_metrics.get('temperature', 1.0):.3f}, "
                              f"Threshold={calib_metrics.get('threshold', 0.5):.3f}")
                    else:
                        # Fallback to traditional calibration
                        calibration_method = self.calibration_method
                        calibration_params, calib_metrics = calibrate_predictions(
                            all_probs_np, all_targets_np, method=calibration_method
                        )

                        # Store calibration parameters for inference
                        if not hasattr(self.model, 'calibration_params'):
                            self.model.calibration_params = {}

                        # Update model's calibration parameters
                        self.model.calibration_params = calibration_params

                        # Log calibration results
                        if 'ece' in calib_metrics and calib_metrics['ece'] < 0.1:
                            print(f"[INFO] Calibration improved confidence estimates. "
                                  f"ECE: {calib_metrics['ece']:.4f}, "
                                  f"Brier: {calib_metrics['brier']:.4f}")
            else:
                # Use default threshold
                val_acc = 100.0 * val_correct / max(1, val_total)
        else:
            all_preds_np = np.array([])
            all_targets_np = np.array([])
            all_probs_np = np.array([])
            val_acc = 0.0

        # AUC / AUPRC
        if len(np.unique(all_targets_np)) > 1 and len(all_probs_np) == len(all_targets_np) > 0:
            val_auroc = roc_auc_score(all_targets_np, all_probs_np)
            prec, rec, _ = precision_recall_curve(all_targets_np, all_probs_np)
            val_auprc = auc(rec, prec)
        else:
            val_auroc = 0.0
            val_auprc = 0.0

        return val_loss, val_acc, val_auroc, val_auprc, all_preds_np, all_targets_np, all_probs_np

    def _update_dynamic_focal_alpha(self, val_targets, val_preds):
        """
        Enhanced dynamic alpha adjustment that balances precision and recall
        with stability safeguards and more sophisticated tuning.
        """
        # Need at least one positive example to compute metrics
        if val_targets.sum() == 0 or len(val_targets) == 0:
            print("[INFO] No positive examples in validation set. Skipping alpha adjustment.")
            return

        # Calculate precision-recall at multiple thresholds for better tuning
        precisions, recalls, thresholds = precision_recall_curve(val_targets, val_preds)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

        # Find optimal threshold based on target recall
        target_recall = self.config.get("dynamic_alpha_target_recall", 0.95)
        min_precision = self.config.get("dynamic_alpha_min_precision", 0.15)

        # Find the highest threshold that achieves our target recall
        valid_indices = np.where(recalls >= target_recall)[0]

        if len(valid_indices) > 0:
            # Among thresholds with recall ≥ target, find one with best precision
            best_idx = valid_indices[np.argmax(precisions[valid_indices])]
            best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
            best_precision = precisions[best_idx]
            best_recall = recalls[best_idx]
            best_f1 = f1_scores[best_idx]
        else:
            # If no threshold achieves target recall, use the one with highest recall
            best_idx = np.argmax(recalls)
            best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
            best_precision = precisions[best_idx]
            best_recall = recalls[best_idx]
            best_f1 = f1_scores[best_idx]

        # Compute standard metrics at this threshold for logging
        binary_preds = (val_preds >= best_threshold).astype(np.int32)
        confusion = confusion_matrix(val_targets, binary_preds, labels=[0, 1])
        tn, fp, fn, tp = confusion.ravel() if confusion.size == 4 else (0, 0, 0, 0)

        # Calculate current model metrics at best threshold
        precision = precision_score(val_targets, binary_preds, zero_division=0)
        recall = recall_score(val_targets, binary_preds, zero_division=0)
        f1 = f1_score(val_targets, binary_preds, zero_division=0)

        # Get standard recall at 0.5 threshold for comparison
        std_binary_preds = (val_preds >= 0.5).astype(np.int32)
        std_recall = recall_score(val_targets, std_binary_preds, zero_division=0)

        # Adjust alpha based on balanced precision-recall optimization
        # If recall is good but precision is too low, slightly reduce alpha to improve precision
        alpha_lr = float(self.config.get("dynamic_alpha_lr", 0.005))

        # Calculate alpha adjustment with exponential weighting toward target recall
        if std_recall >= target_recall and precision < min_precision:
            # If recall is fine but precision is too low
            alpha_diff = -alpha_lr * (min_precision - precision) * 0.5  # Small reduction to improve precision
        else:
            # Otherwise standard adjustment based on recall
            alpha_diff = alpha_lr * ((target_recall - std_recall) * 3.0)  # Stronger push toward target recall

        # Update alpha with bounds
        old_alpha = self.focal_alpha
        alpha_min = self.config.get("dynamic_alpha_min", 0.6)
        alpha_max = self.config.get("dynamic_alpha_max", 0.9)

        new_alpha = min(max(old_alpha + alpha_diff, alpha_min), alpha_max)
        self.focal_alpha = new_alpha

        # Log detailed metrics
        print(f"[INFO] Updated focal alpha: {old_alpha:.3f} → {new_alpha:.3f}")
        print(f"[INFO] Best threshold={best_threshold:.3f}, P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
        print(f"[INFO] Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        # If we are still using FocalLoss or AsymmetricFocalLoss, update it
        pos_weight_val = 1.0
        if hasattr(self.criterion, 'bce_func') and hasattr(self.criterion.bce_func, 'pos_weight'):
            pw = self.criterion.bce_func.pos_weight
            if pw is not None:
                pos_weight_val = float(pw.item())

        if isinstance(self.criterion, FocalLoss):
            self.criterion = FocalLoss(
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
                reduction="mean",
                pos_weight=pos_weight_val
            )
        elif isinstance(self.criterion, AsymmetricFocalLoss):
            # Update alpha values while preserving asymmetry
            alpha_pos = max(0.5, self.focal_alpha)
            alpha_neg = min(0.5, 1.0 - self.focal_alpha)

            self.criterion = AsymmetricFocalLoss(
                gamma_pos=self.config.get("focal_gamma_pos", 4.0),
                gamma_neg=self.config.get("focal_gamma_neg", 2.0),
                alpha_pos=alpha_pos,
                alpha_neg=alpha_neg,
                reduction="mean",
                pos_weight=pos_weight_val
            )
        elif isinstance(self.criterion, EnhancedAsymmetricFocalLoss):
            # Update alpha values while preserving asymmetry
            alpha_pos = max(0.5, self.focal_alpha)
            alpha_neg = min(0.5, 1.0 - self.focal_alpha)

            self.criterion = EnhancedAsymmetricFocalLoss(
                gamma_pos=self.config.get("focal_gamma_pos", 5.0),
                gamma_neg=self.config.get("focal_gamma_neg", 2.0),
                alpha_pos=alpha_pos,
                alpha_neg=alpha_neg,
                reduction="mean",
                pos_weight=pos_weight_val,
                use_uncertainty=self.config.get("use_uncertainty_weighting", True),
                auto_balance=self.config.get("auto_balance_alpha", True)
            )

    def _validate_with_uncertainty(self):
        """
        Perform Monte Carlo dropout evaluation for uncertainty quantification.
        Also saves ROC curve data to CSV and visualizes it if desired.
        """
        self.model.eval()
        metrics, unc_metrics = evaluate_with_uncertainty(
            model=self.model,
            loader=self.val_loader,
            criterion=self.criterion,
            device=self.device,
            mc_samples=self.mc_samples
        )

        # Save ROC and PR curve data to CSV if available
        if 'roc_data' in metrics and 'fpr' in metrics['roc_data'] and len(metrics['roc_data']['fpr']) > 0:
            # Create DataFrame for ROC data
            roc_df = pd.DataFrame({
                'threshold': metrics['roc_data']['thresholds'],
                'fpr': metrics['roc_data']['fpr'],
                'tpr': metrics['roc_data']['tpr']
            })

            # Save to CSV
            roc_csv_path = os.path.join(self.run_dir, "uncertainty_roc_data.csv")
            roc_df.to_csv(roc_csv_path, index=False)
            print(f"[INFO] Saved uncertainty ROC data to {roc_csv_path}")

            # Log to wandb
            if self.use_wandb and wandb.run is not None and not wandb.run._is_finished:
                wandb.log({
                    "uncertainty_roc_data": wandb.Table(dataframe=roc_df),
                    "uncertainty_roc_auc": metrics['auroc']
                })

            # Create enhanced ROC visualization
            if len(roc_df) > 5:  # Only if we have enough data points
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.plot(roc_df['fpr'], roc_df['tpr'], lw=2, label=f"ROC Curve (AUC = {metrics['auroc']:.3f})")
                ax.plot([0, 1], [0, 1], 'k--', lw=1)

                # Add threshold annotations at specific points
                threshold_points = [0.1, 0.3, 0.5, 0.7, 0.9]
                for t in threshold_points:
                    # Find closest threshold
                    if len(metrics['roc_data']['thresholds']) > 0:
                        idx = np.abs(metrics['roc_data']['thresholds'] - t).argmin()
                        if idx < len(metrics['roc_data']['fpr']) and idx < len(metrics['roc_data']['tpr']):
                            ax.scatter(metrics['roc_data']['fpr'][idx], metrics['roc_data']['tpr'][idx], s=50)
                            ax.annotate(
                                f'T={t:.1f}',
                                (metrics['roc_data']['fpr'][idx], metrics['roc_data']['tpr'][idx]),
                                xytext=(10, 10),
                                textcoords='offset points',
                                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7)
                            )

                ax.set_xlim([0.0, 1.0])
                ax.set_ylim([0.0, 1.05])
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title('Uncertainty-Aware ROC Curve (Monte Carlo Dropout)')
                ax.legend(loc="lower right")
                ax.grid(True, alpha=0.3)

                # Save the figure
                unc_roc_path = os.path.join(self.run_dir, "uncertainty_roc_curve.png")
                fig.savefig(unc_roc_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"[INFO] Saved uncertainty ROC curve to {unc_roc_path}")

                # Log to wandb
                if self.use_wandb and wandb.run is not None and not wandb.run._is_finished:
                    wandb.log({"uncertainty_roc_curve": wandb.Image(unc_roc_path)})

        return metrics, unc_metrics

    def test(self):
        """
        Final evaluation with detailed metrics and visualizations.
        """
        # Load best model for final evaluation
        best_model_path = os.path.join(self.checkpoints_dir, "best_model.pth")
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path))

        self.model.eval()
        all_preds = []
        all_targets = []
        all_probs = []

        # Initialize metrics dictionary at the beginning of the function to fix bug
        metrics = {}

        with torch.no_grad():
            for batch_data in tqdm(self.val_loader, desc="Testing (Confusion Matrix)"):
                # Extract data from batch - handling both temporal and standard dataloaders
                # Get labels (always last element)
                targets = batch_data[-1].to(self.device)

                # Extract other components based on dataloader type
                if len(batch_data) == 8:  # Temporal dataloader
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    mri_categories = mri_categories.to(self.device)
                    mri_months = mri_months.to(self.device)
                    # Use tuple with time information for temporal models
                    mri_data = (mri_images, mri_flags, mri_categories, mri_months)
                else:  # Standard dataloader (6 elements)
                    clinical_x, text_ids, text_mask, mri_images, mri_flags, _ = batch_data
                    clinical_x = clinical_x.to(self.device)
                    text_ids = text_ids.to(self.device)
                    text_mask = text_mask.to(self.device)
                    mri_images = mri_images.to(self.device)
                    mri_flags = mri_flags.to(self.device)
                    # Use simpler tuple for standard models
                    mri_data = (mri_images, mri_flags)

                out = self.model(
                    x=clinical_x,
                    mri_data=mri_data,
                    text_input_ids=text_ids,
                    text_attention_mask=text_mask
                )
                if isinstance(out, tuple):
                    logits = out[0]
                else:
                    logits = out
                logits = logits.squeeze(-1)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())
                all_probs.append(probs.cpu())

        if len(all_preds) == 0:
            print("[TEST] No samples to test.")
            return

        all_preds_np = torch.cat(all_preds).numpy()
        all_targets_np = torch.cat(all_targets).numpy()
        all_probs_np = torch.cat(all_probs).numpy()

        # 1. Confusion Matrix Visualization
        cm = confusion_matrix(all_targets_np, all_preds_np)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)

        # Add normalized values in parentheses
        norm_cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j + 0.5, i + 0.5, f'\n({norm_cm[i, j]:.1%})',
                        ha='center', va='center', color='black' if cm[i, j] < cm.max() / 2 else 'white')

        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.xaxis.set_ticklabels(['CRPC Negative', 'CRPC Positive'])
        ax.yaxis.set_ticklabels(['CRPC Negative', 'CRPC Positive'])

        cm_path = os.path.join(self.run_dir, "confusion_matrix.png")
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f"[INFO] Saved confusion matrix to {cm_path}")

        # 4. Detailed Metrics Report - Calculate metrics before visualizations that need them
        metrics = {
            'Accuracy': accuracy_score(all_targets_np, all_preds_np),
            'Balanced Accuracy': balanced_accuracy_score(all_targets_np, all_preds_np),
            'Precision': precision_score(all_targets_np, all_preds_np, zero_division=0),
            'Recall': recall_score(all_targets_np, all_preds_np, zero_division=0),
            'F1 Score': f1_score(all_targets_np, all_preds_np, zero_division=0),
            'ROC AUC': roc_auc_score(all_targets_np, all_probs_np) if len(np.unique(all_targets_np)) > 1 else 0,
        }

        # 2. Enhanced ROC Curve Visualization with Threshold Annotations
        if len(np.unique(all_targets_np)) > 1:
            fpr, tpr, thresholds = roc_curve(all_targets_np, all_probs_np)
            roc_auc = roc_auc_score(all_targets_np, all_probs_np)

            # Create enhanced figure
            fig, ax = plt.subplots(figsize=(10, 8))

            # Main ROC curve
            roc_line = ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', lw=2, color='#1f77b4')
            ax.plot([0, 1], [0, 1], 'k--', lw=1)

            # Add threshold annotations at specific points
            threshold_points = [0.1, 0.3, 0.5, 0.7, 0.9]
            threshold_colors = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

            # Find indices closest to our desired thresholds
            threshold_indices = []
            for t in threshold_points:
                # Handle edge case where thresholds might be empty
                if len(thresholds) == 0:
                    continue
                # Find index of closest threshold
                idx = np.abs(thresholds - t).argmin()
                threshold_indices.append((idx, t))

            # Plot threshold points and add annotations
            for i, (idx, t) in enumerate(threshold_indices):
                if idx < len(fpr) and idx < len(tpr):  # Safety check
                    color = threshold_colors[i % len(threshold_colors)]
                    # Plot point
                    ax.scatter(fpr[idx], tpr[idx], s=100, color=color, zorder=10)

                    # Calculate precision at this threshold
                    precision = np.sum((all_probs_np >= thresholds[idx]) & (all_targets_np == 1)) / max(1, np.sum(all_probs_np >= thresholds[idx]))

                    # Add annotation with threshold, precision and recall values
                    ax.annotate(
                        f'T={t:.1f}\nP={precision:.2f}\nR={tpr[idx]:.2f}',
                        (fpr[idx], tpr[idx]),
                        xytext=(10, -10 + (i * 5)),  # Offset each annotation slightly
                        textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7),
                        fontsize=8
                    )

            # Enhance aesthetics
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.05])
            ax.set_xlabel('False Positive Rate', fontsize=12)
            ax.set_ylabel('True Positive Rate', fontsize=12)
            ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
            ax.legend(loc="lower right", fontsize=10)
            ax.grid(True, alpha=0.3)

            # Add detailed stats in the corner
            stats_text = (
                f"AUC: {roc_auc:.3f}\n"
                f"Accuracy: {metrics['Accuracy']:.3f}\n"
                f"F1: {metrics['F1 Score']:.3f}\n"
                f"Precision: {metrics['Precision']:.3f}\n"
                f"Recall: {metrics['Recall']:.3f}"
            )
            ax.text(0.05, 0.05, stats_text, transform=ax.transAxes,
                    fontsize=9, va='bottom', ha='left',
                    bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8))

            # Save the ROC curve image
            roc_path = os.path.join(self.run_dir, "roc_curve_enhanced.png")
            fig.savefig(roc_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f"[INFO] Saved enhanced ROC curve to {roc_path}")

            # Export ROC data to CSV for further analysis
            roc_data = {
                'threshold': thresholds,
                'fpr': fpr,
                'tpr': tpr,
                'precision': [np.sum((all_probs_np >= t) & (all_targets_np == 1)) / max(1, np.sum(all_probs_np >= t)) for t in thresholds]
            }
            roc_df = pd.DataFrame(roc_data)
            roc_csv_path = os.path.join(self.run_dir, "roc_data.csv")
            roc_df.to_csv(roc_csv_path, index=False)
            print(f"[INFO] Saved ROC data to {roc_csv_path}")

            # Log to wandb
            if self.use_wandb and wandb.run is not None and not wandb.run._is_finished:
                wandb.log({
                    "roc_curve_enhanced": wandb.Image(roc_path),
                    "roc_auc": roc_auc,
                    "roc_data_table": wandb.Table(dataframe=roc_df)
                })

        # 3. Precision-Recall Curve
        if len(np.unique(all_targets_np)) > 1:
            precision, recall, thresholds = precision_recall_curve(all_targets_np, all_probs_np)
            pr_auc = auc(recall, precision)

            # Add PR AUC to metrics
            metrics['PR AUC'] = pr_auc

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})', lw=2)
            # Add baseline based on class distribution
            baseline = all_targets_np.mean()
            ax.plot([0, 1], [baseline, baseline], 'k--', lw=1, label=f'Baseline ({baseline:.3f})')

            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title('Precision-Recall Curve')
            ax.legend(loc="lower left")
            ax.grid(True, alpha=0.3)

            pr_path = os.path.join(self.run_dir, "pr_curve.png")
            fig.savefig(pr_path, dpi=150)
            plt.close(fig)
            print(f"[INFO] Saved Precision-Recall curve to {pr_path}")

        # Add confusion matrix metrics to the metrics dictionary
        if cm.shape[0] > 1:
            metrics.update({
                'True Positives': cm[1, 1],
                'False Positives': cm[0, 1],
                'True Negatives': cm[0, 0],
                'False Negatives': cm[1, 0]
            })

        # Save metrics to CSV
        metrics_df = pd.DataFrame([metrics])
        metrics_path = os.path.join(self.run_dir, "test_metrics.csv")
        metrics_df.to_csv(metrics_path, index=False)

        # Print metrics
        print("\n[TEST] Evaluation Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

        # Log to wandb if enabled
        if self.use_wandb and wandb.run is not None and not wandb.run._is_finished:
            log_dict = {
                "confusion_matrix": wandb.Image(cm_path) if os.path.exists(cm_path) else None,
                "pr_curve": wandb.Image(pr_path) if os.path.exists(pr_path) else None,
                **{f"test_{k.lower().replace(' ', '_')}": v for k, v in metrics.items()}
            }

            # Add roc_curve_enhanced if it exists, otherwise fallback to regular roc_curve
            roc_path_enhanced = os.path.join(self.run_dir, "roc_curve_enhanced.png")
            if os.path.exists(roc_path_enhanced):
                log_dict["roc_curve"] = wandb.Image(roc_path_enhanced)
            elif os.path.exists(roc_path):
                log_dict["roc_curve"] = wandb.Image(roc_path)

            # Add ROC data table if it exists
            roc_csv_path = os.path.join(self.run_dir, "roc_data.csv")
            if os.path.exists(roc_csv_path):
                try:
                    roc_df = pd.read_csv(roc_csv_path)
                    log_dict["roc_data_table"] = wandb.Table(dataframe=roc_df)
                except Exception as e:
                    print(f"[WARNING] Failed to load ROC data CSV: {e}")

            wandb.log(log_dict)

    def shap_analysis(self, background_size=50, test_size=20):
        """
        Perform SHAP analysis for model interpretability with actual column names.
        """
        try:
            import shap
            import matplotlib.pyplot as plt
            import pandas as pd
            from dataloader.dataset_crpc import CRPCDataset

            self.model.eval()

            # Create a temporary dataset to get column names
            temp_dataset = CRPCDataset(
                csv_file=self.config["data_path"],
                include_text=self.config.get("use_text", False),
                text_columns=self.config.get("text_columns", []),
                drop_all_null_cols=True,
                log_transform_psa=True,
                replace_empty_with_zero=True
            )

            # Get actual column names from the numeric columns
            feature_names = temp_dataset.numeric_cols
            print(f"[SHAP] Using {len(feature_names)} features: {feature_names[:10]}...")  # Show first 10

            # Gather background from train
            background_samples = []
            count_bg = 0
            for batch_data in self.train_loader:
                # Extract clinical features (always first element)
                clinical_x = batch_data[0]
                background_samples.append(clinical_x)
                count_bg += clinical_x.size(0)
                if count_bg >= background_size:
                    break

            if len(background_samples) == 0:
                print("[SHAP] No training data to build background.")
                return

            background_tensor = torch.cat(background_samples, dim=0)[:background_size].to(self.device)

            # Gather test from val
            test_samples = []
            count_test = 0
            for batch_data in self.val_loader:
                # Extract clinical features (always first element)
                clinical_x = batch_data[0]
                test_samples.append(clinical_x)
                count_test += clinical_x.size(0)
                if count_test >= test_size:
                    break

            if len(test_samples) == 0:
                print("[SHAP] No validation data to test SHAP.")
                return

            test_tensor = torch.cat(test_samples, dim=0)[:test_size].to(self.device)

            # Wrapper ignoring text/MRI
            def model_forward(data_np):
                data_torch = torch.from_numpy(data_np).float().to(self.device)
                with torch.no_grad():
                    out = self.model(
                        data_torch,
                        mri_data=None,
                        text_input_ids=None,
                        text_attention_mask=None
                    )
                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out
                    return logits.squeeze(-1).cpu().numpy()

            background_data = background_tensor.cpu().numpy()
            test_data = test_tensor.cpu().numpy()

            # Create explainer
            explainer = shap.KernelExplainer(model_forward, background_data)
            shap_values = explainer.shap_values(test_data, nsamples=100)

            # Plot SHAP summary with actual feature names
            summary_fig_path = os.path.join(self.run_dir, "shap_summary.png")
            shap.summary_plot(shap_values, test_data, feature_names=feature_names, show=False)
            plt.savefig(summary_fig_path, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"[SHAP] Saved SHAP summary to {summary_fig_path}")

            # Plot SHAP bar plot with actual feature names
            bar_fig_path = os.path.join(self.run_dir, "shap_bar.png")
            shap.summary_plot(shap_values, test_data, feature_names=feature_names, plot_type="bar", show=False)
            plt.savefig(bar_fig_path, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"[SHAP] Saved SHAP bar plot to {bar_fig_path}")

            # Save SHAP values to CSV with column names for further analysis
            shap_df = pd.DataFrame(shap_values, columns=feature_names)
            shap_csv_path = os.path.join(self.run_dir, "shap_values.csv")
            shap_df.to_csv(shap_csv_path, index=False)
            print(f"[SHAP] Saved SHAP values to {shap_csv_path}")

            # Create a more detailed feature importance report
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': mean_abs_shap
            }).sort_values('importance', ascending=False)

            importance_csv_path = os.path.join(self.run_dir, "feature_importance.csv")
            feature_importance_df.to_csv(importance_csv_path, index=False)
            print(f"[SHAP] Saved feature importance ranking to {importance_csv_path}")

            # Log to wandb if enabled
            if self.use_wandb and wandb.run is not None and not wandb.run._is_finished:
                wandb.log({
                    "shap_summary": wandb.Image(summary_fig_path),
                    "shap_bar": wandb.Image(bar_fig_path),
                    "shap_values": wandb.Table(dataframe=shap_df),
                    "feature_importance": wandb.Table(dataframe=feature_importance_df)
                })

        except ImportError:
            print("[SHAP] SHAP package not installed. Skipping SHAP analysis.")
        except Exception as e:
            print(f"[SHAP] Error in SHAP analysis: {e}")
            import traceback
            print(traceback.format_exc())