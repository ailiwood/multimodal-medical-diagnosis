# /home/a/PycharmProjects/crpc/engine/evaluator.py
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, roc_curve,
    accuracy_score, f1_score, precision_score, recall_score,
    average_precision_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from util.metrics import accuracy_binary, f1_score_binary


@torch.no_grad()
def evaluate_model(
        model,
        loader,
        criterion,
        device="cuda",
        return_predictions=False,
        mc_samples=5
):
    """
    Evaluate the model on a given loader with comprehensive metrics.
    Supports all batch structures:
    - 8-tuple: (clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, targets)
    - 6-tuple: (clinical_x, text_ids, text_mask, mri_images, mri_flags, targets)
    - 2-tuple: (inputs, targets)

    Args:
        model: PyTorch model
        loader: DataLoader (each batch can be 2-tuple, 6-tuple, or 8-tuple)
        criterion: Loss function
        device: 'cuda' or 'cpu'
        return_predictions: if True, also return predictions and targets
        mc_samples: Number of Monte Carlo samples for uncertainty
                    (not used here; left for interface consistency)

    Returns:
        By default: (avg_loss, accuracy, f1, auroc, auprc).
        If return_predictions=True => (..., all_preds, all_targets, all_logits, [all_uncertainties]).
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_preds = []
    all_targets = []
    all_logits = []
    all_uncertainties = []

    # Handle potential NaN issues
    nan_count = 0

    # We do not do MC dropout here; that is in evaluate_with_uncertainty.
    for batch_data in loader:
        # Get targets (always the last element)
        targets = batch_data[-1].to(device)

        # Handle batch structure: 8-tuple (temporal), 6-tuple (standard), or 2-tuple (legacy)
        if len(batch_data) == 8:  # Temporal dataloader format
            clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = batch_data
            clinical_x = clinical_x.to(device)
            text_ids = text_ids.to(device)
            text_mask = text_mask.to(device)
            mri_images = mri_images.to(device)
            mri_flags = mri_flags.to(device)
            mri_categories = mri_categories.to(device)
            mri_months = mri_months.to(device)

            # Forward pass with temporal data
            try:
                out = model(
                    x=clinical_x,
                    mri_data=(mri_images, mri_flags, mri_categories, mri_months),
                    text_input_ids=text_ids,
                    text_attention_mask=text_mask
                )
            except Exception as e:
                print(f"Error in model forward pass: {e}")
                nan_count += 1
                continue
        
        elif len(batch_data) == 6:  # Standard dataloader format
            clinical_x, text_ids, text_mask, mri_images, mri_flags, _ = batch_data
            clinical_x = clinical_x.to(device)
            text_ids = text_ids.to(device)
            text_mask = text_mask.to(device)
            mri_images = mri_images.to(device)
            mri_flags = mri_flags.to(device)

            # Forward pass with standard data
            try:
                out = model(
                    x=clinical_x,
                    mri_data=(mri_images, mri_flags),
                    text_input_ids=text_ids,
                    text_attention_mask=text_mask
                )
            except Exception as e:
                print(f"Error in model forward pass: {e}")
                nan_count += 1
                continue

        elif len(batch_data) == 2:  # Legacy format
            # old style: (inputs, targets)
            inputs, _ = batch_data
            inputs = inputs.to(device)
            try:
                out = model(inputs, mri_data=None)
            except Exception as e:
                print(f"Error in model forward pass: {e}")
                nan_count += 1
                continue
        else:
            # If some other shape => skip
            print(f"[EVAL] Unexpected batch size: {len(batch_data)} items. Skipping.")
            continue

        # If model returns (logits, uncertainty)
        if isinstance(out, tuple):
            logits, unc_tuple = out
            # store uncertainty if needed
            all_uncertainties.append(unc_tuple[0].cpu() + unc_tuple[1].cpu())  # Sum aleatoric and epistemic
        else:
            logits = out

        # Handle any NaN in logits
        if torch.isnan(logits).any():
            logits = torch.nan_to_num(logits, nan=0.0)
            nan_count += 1

        # Compute loss
        try:
            loss = criterion(logits, targets)
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                loss = torch.tensor(0.0, device=device)
                nan_count += 1
            total_loss += loss.item() * targets.size(0)
        except Exception as e:
            print(f"Error computing loss: {e}")
            nan_count += 1
            loss = torch.tensor(0.0, device=device)
            total_loss += loss.item() * targets.size(0)

        # Get predictions - use dynamic threshold if available
        try:
            probs = torch.sigmoid(logits)

            # Use dynamic threshold if set on the model, otherwise default to 0.5
            threshold = getattr(model, 'dynamic_threshold', 0.5)
            preds = (probs > threshold).float()
        except Exception as e:
            print(f"Error in sigmoid/threshold: {e}")
            preds = torch.zeros_like(targets)
            nan_count += 1

        # Collect arrays
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())
        all_logits.append(logits.cpu())

        # Update total samples
        total_samples += targets.size(0)

    # If NaN count is high, log warning
    if nan_count > 0:
        print(f"WARNING: {nan_count} batches had NaN values during evaluation")

    # Compute average loss
    avg_loss = total_loss / max(1, total_samples)

    # Concat
    if len(all_preds) > 0:
        all_preds_tensor = torch.cat(all_preds)
        all_targets_tensor = torch.cat(all_targets)
        all_logits_tensor = torch.cat(all_logits)
    else:
        all_preds_tensor = torch.Tensor([])
        all_targets_tensor = torch.Tensor([])
        all_logits_tensor = torch.Tensor([])

    # Calculate metrics
    metrics_dict = {}

    if all_preds_tensor.numel() > 0:
        metrics_dict["accuracy"] = accuracy_score(all_targets_tensor.numpy(), all_preds_tensor.numpy())
        metrics_dict["f1"] = f1_score(all_targets_tensor.numpy(), all_preds_tensor.numpy(), zero_division=0)
        metrics_dict["precision"] = precision_score(all_targets_tensor.numpy(), all_preds_tensor.numpy(),
                                                    zero_division=0)
        metrics_dict["recall"] = recall_score(all_targets_tensor.numpy(), all_preds_tensor.numpy(), zero_division=0)

        # Compute AUROC / AUPRC only if we have both classes present
        unique_targets = np.unique(all_targets_tensor.numpy())
        if len(unique_targets) > 1 and len(all_targets_tensor) == len(all_logits_tensor) > 0:
            probs_np = torch.sigmoid(all_logits_tensor).numpy()
            targets_np = all_targets_tensor.numpy()

            # Calculate AUROC
            metrics_dict["auroc"] = roc_auc_score(targets_np, probs_np)

            # Calculate AUPRC
            precision, recall, _ = precision_recall_curve(targets_np, probs_np)
            metrics_dict["auprc"] = auc(recall, precision)

            # Calculate ROC curve data
            fpr, tpr, thresholds = roc_curve(targets_np, probs_np)
            metrics_dict["roc_curve_data"] = {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}
        else:
            metrics_dict["auroc"] = 0.0
            metrics_dict["auprc"] = 0.0
    else:
        metrics_dict["accuracy"] = 0.0
        metrics_dict["f1"] = 0.0
        metrics_dict["precision"] = 0.0
        metrics_dict["recall"] = 0.0
        metrics_dict["auroc"] = 0.0
        metrics_dict["auprc"] = 0.0

    if len(all_uncertainties) > 0:
        all_uncertainties_tensor = torch.cat(all_uncertainties)
    else:
        all_uncertainties_tensor = None

    if return_predictions:
        if all_uncertainties_tensor is not None:
            return (
                avg_loss,
                metrics_dict["accuracy"],
                metrics_dict["f1"],
                metrics_dict["auroc"],
                metrics_dict["auprc"],
                all_preds_tensor.numpy(),
                all_targets_tensor.numpy(),
                all_logits_tensor.numpy(),
                all_uncertainties_tensor.numpy()
            )
        else:
            return (
                avg_loss,
                metrics_dict["accuracy"],
                metrics_dict["f1"],
                metrics_dict["auroc"],
                metrics_dict["auprc"],
                all_preds_tensor.numpy(),
                all_targets_tensor.numpy(),
                all_logits_tensor.numpy()
            )
    else:
        return (
            avg_loss,
            metrics_dict["accuracy"],
            metrics_dict["f1"],
            metrics_dict["auroc"],
            metrics_dict["auprc"]
        )


@torch.no_grad()
def evaluate_with_uncertainty(
        model,
        loader,
        criterion,
        device="cuda",
        mc_samples=30
):
    """
    Evaluate the model with uncertainty quantification using Monte Carlo Dropout.
    This performs multiple forward passes with dropout enabled to estimate model uncertainty.

    We support three batch structures:
      - 8-tuple: (clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, targets)
      - 6-tuple: (clinical_x, text_ids, text_mask, mri_images, mri_flags, targets)
      - 2-tuple: (inputs, targets) - legacy format

    Steps:
     1) Put the model in train() mode (to enable dropout).
     2) For each batch, run MC sampling mc_samples times.
     3) Collect predicted probabilities => measure mean & std for uncertainty.

    Returns:
      metrics: Dictionary with performance metrics (acc, f1, auroc, auprc).
      uncertainty_metrics: Dictionary with calibration metrics (ECE, etc.).
    """
    # Enable dropout by setting the model to train mode
    model.train()

    all_probs_collect = []
    all_targets_collect = []

    # Handle potential NaN issues
    nan_count = 0

    for batch_data in loader:
        # Get targets (always the last element)
        targets = batch_data[-1].to(device)

        # Process based on batch structure
        if len(batch_data) == 8:  # Temporal dataloader format
            clinical_x, text_ids, text_mask, mri_images, mri_flags, mri_categories, mri_months, _ = batch_data
            clinical_x = clinical_x.to(device)
            text_ids = text_ids.to(device)
            text_mask = text_mask.to(device)
            mri_images = mri_images.to(device)
            mri_flags = mri_flags.to(device)
            mri_categories = mri_categories.to(device)
            mri_months = mri_months.to(device)
            
            # Temporal model format with categories and months
            mri_data = (mri_images, mri_flags, mri_categories, mri_months)
            
            # Repeated forward passes with error handling
            batch_all_probs = []
            for _ in range(mc_samples):
                try:
                    out = model(
                        x=clinical_x,
                        mri_data=mri_data,
                        text_input_ids=text_ids,
                        text_attention_mask=text_mask
                    )
                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out

                    # Handle NaN in logits
                    if torch.isnan(logits).any():
                        logits = torch.nan_to_num(logits, nan=0.0)
                        nan_count += 1

                    probs = torch.sigmoid(logits)
                    batch_all_probs.append(probs)
                except Exception as e:
                    print(f"Error in MC forward pass: {e}")
                    # Use zeros as fallback
                    batch_all_probs.append(torch.zeros_like(targets))
                    nan_count += 1

            if len(batch_all_probs) > 0:
                batch_all_probs = torch.stack(batch_all_probs, dim=1).squeeze(-1)  # [B, mc_samples]
                all_probs_collect.append(batch_all_probs.cpu())
                all_targets_collect.append(targets.cpu())

        elif len(batch_data) == 6:  # Standard dataloader format
            clinical_x, text_ids, text_mask, mri_images, mri_flags, _ = batch_data
            clinical_x = clinical_x.to(device)
            text_ids = text_ids.to(device)
            text_mask = text_mask.to(device)
            mri_images = mri_images.to(device)
            mri_flags = mri_flags.to(device)

            # Standard format without categories and months
            mri_data = (mri_images, mri_flags)
            
            # Repeated forward passes with error handling
            batch_all_probs = []
            for _ in range(mc_samples):
                try:
                    out = model(
                        x=clinical_x,
                        mri_data=mri_data,
                        text_input_ids=text_ids,
                        text_attention_mask=text_mask
                    )
                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out

                    # Handle NaN in logits
                    if torch.isnan(logits).any():
                        logits = torch.nan_to_num(logits, nan=0.0)
                        nan_count += 1

                    probs = torch.sigmoid(logits)
                    batch_all_probs.append(probs)
                except Exception as e:
                    print(f"Error in MC forward pass: {e}")
                    # Use zeros as fallback
                    batch_all_probs.append(torch.zeros_like(targets))
                    nan_count += 1

            if len(batch_all_probs) > 0:
                batch_all_probs = torch.stack(batch_all_probs, dim=1).squeeze(-1)  # [B, mc_samples]
                all_probs_collect.append(batch_all_probs.cpu())
                all_targets_collect.append(targets.cpu())

        elif len(batch_data) == 2:  # Legacy format
            inputs, _ = batch_data
            inputs = inputs.to(device)

            batch_all_probs = []
            for _ in range(mc_samples):
                try:
                    out = model(inputs, mri_data=None)
                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out

                    # Handle NaN in logits
                    if torch.isnan(logits).any():
                        logits = torch.nan_to_num(logits, nan=0.0)
                        nan_count += 1

                    probs = torch.sigmoid(logits)
                    batch_all_probs.append(probs)
                except Exception as e:
                    print(f"Error in MC forward pass: {e}")
                    # Use zeros as fallback
                    batch_all_probs.append(torch.zeros_like(targets))
                    nan_count += 1

            if len(batch_all_probs) > 0:
                batch_all_probs = torch.stack(batch_all_probs, dim=1).squeeze(-1)
                all_probs_collect.append(batch_all_probs.cpu())
                all_targets_collect.append(targets.cpu())

        else:
            # If unexpected structure
            print(f"[UNCERTAINTY] Unexpected batch structure len={len(batch_data)} => skipping.")
            continue
            
    # If NaN count is high, log warning
    if nan_count > 0:
        print(f"WARNING: {nan_count} instances had NaN values during uncertainty evaluation")

    # If no data => return zeros
    if len(all_probs_collect) == 0:
        return (
            {
                'accuracy': 0.0,
                'f1': 0.0,
                'auroc': 0.0,
                'auprc': 0.0,
                'precision': 0.0,
                'recall': 0.0
            },
            {
                'mean_uncertainty': 0.0,
                'error_uncertainty_correlation': 0.0,
                'ece': 0.0,
                'quantile_errors': [],
                'quantile_uncertainties': []
            }
        )

    # Concatenate all
    all_probs_tensor = torch.cat(all_probs_collect, dim=0)  # [N, mc_samples]
    all_targets_tensor = torch.cat(all_targets_collect, dim=0)  # [N]

    # Mean prediction & predictive uncertainty
    mean_preds = all_probs_tensor.mean(dim=1)  # shape [N]
    uncertainties = all_probs_tensor.std(dim=1)  # shape [N]

    mean_preds_np = mean_preds.numpy()
    targets_np = all_targets_tensor.numpy()

    # Binary preds from mean
    all_binary_preds = (mean_preds > 0.5).float().numpy()

    # Calculate metrics
    metrics = {}
    metrics['accuracy'] = accuracy_score(targets_np, all_binary_preds)
    metrics['f1'] = f1_score(targets_np, all_binary_preds, zero_division=0)
    metrics['precision'] = precision_score(targets_np, all_binary_preds, zero_division=0)
    metrics['recall'] = recall_score(targets_np, all_binary_preds, zero_division=0)

    if len(np.unique(targets_np)) > 1:
        # Calculate AUROC
        metrics['auroc'] = roc_auc_score(targets_np, mean_preds_np)

        # Calculate ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(targets_np, mean_preds_np)
        metrics['roc_data'] = {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': roc_thresholds
        }

        # Calculate AUPRC
        prec, rec, pr_thresholds = precision_recall_curve(targets_np, mean_preds_np)
        metrics['auprc'] = auc(rec, prec)
        metrics['pr_data'] = {
            'precision': prec,
            'recall': rec,
            'thresholds': pr_thresholds[:-1] if len(pr_thresholds) > 0 else []  # Last element doesn't have corresponding precision/recall
        }
    else:
        metrics['auroc'] = 0.0
        metrics['auprc'] = 0.0
        metrics['roc_data'] = {'fpr': [], 'tpr': [], 'thresholds': []}
        metrics['pr_data'] = {'precision': [], 'recall': [], 'thresholds': []}

    # Sort by uncertainty descending
    sorted_indices = torch.argsort(uncertainties, descending=True)
    sorted_unc = uncertainties[sorted_indices]
    sorted_preds = torch.from_numpy(all_binary_preds)[sorted_indices]
    sorted_targets_torch = torch.from_numpy(targets_np)[sorted_indices].float()
    sorted_errors = (sorted_preds != sorted_targets_torch).float()

    # Error rate per quantile
    quantiles = 10
    samples_per_q = len(sorted_indices) // quantiles if quantiles > 0 and len(sorted_indices) > 0 else 1
    if samples_per_q < 1:
        quantiles = 1
        samples_per_q = len(sorted_indices)

    quantile_errors = []
    quantile_uncertainties = []
    for i in range(quantiles):
        start_i = i * samples_per_q
        end_i = (i + 1) * samples_per_q if i < quantiles - 1 else len(sorted_indices)
        if start_i < len(sorted_errors) and end_i <= len(sorted_errors) and start_i < end_i:
            sub_errors = sorted_errors[start_i:end_i]
            sub_unc = sorted_unc[start_i:end_i]
            if len(sub_errors) > 0:
                e_mean = sub_errors.mean().item()
                u_mean = sub_unc.mean().item()
            else:
                e_mean = 0.0
                u_mean = 0.0
            quantile_errors.append(e_mean)
            quantile_uncertainties.append(u_mean)

    # ECE-like metric (Expected Calibration Error)
    total_len = len(sorted_indices)
    ece = 0.0
    if total_len > 0 and len(quantile_errors) == len(quantile_uncertainties):
        offset = 0
        for e, u in zip(quantile_errors, quantile_uncertainties):
            seg_len = samples_per_q
            # in last quantile, might need to adjust
            if (offset + seg_len) > total_len:
                seg_len = total_len - offset
            offset += seg_len
            ece += abs(e - u) * seg_len / total_len

    # Uncertainty metrics
    unc_metrics = {
        'mean_uncertainty': uncertainties.mean().item(),
        'error_uncertainty_correlation': 0.0,
        'ece': ece,
        'quantile_errors': quantile_errors,
        'quantile_uncertainties': quantile_uncertainties
    }

    # Correlation between errors & uncertainties if we have multiple samples
    if len(sorted_indices) > 1:
        # compute correlation
        try:
            corr_mat = np.corrcoef(sorted_errors.numpy(), sorted_unc.numpy())
            if corr_mat.shape == (2, 2):
                unc_metrics['error_uncertainty_correlation'] = float(corr_mat[0, 1])
        except Exception as e:
            print(f"Error computing correlation: {e}")
            unc_metrics['error_uncertainty_correlation'] = 0.0

    return metrics, unc_metrics


def find_optimal_threshold(targets, probs, metric='f1'):
    """
    Find the optimal threshold for binary classification by optimizing a specific metric.

    Args:
        targets: Binary ground truth labels (numpy array)
        probs: Predicted probabilities (numpy array)
        metric: Metric to optimize ('f1', 'precision_recall', 'balanced_accuracy', 'youden')

    Returns:
        optimal_threshold: The optimal threshold value
        threshold_metrics: Dictionary with performance metrics at this threshold
    """
    # Default fallback
    if len(targets) == 0 or len(probs) == 0:
        return 0.5, {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0}

    thresholds = np.linspace(0.01, 0.99, 99)
    best_metric_value = -1
    best_threshold = 0.5
    best_metrics = {}

    # For each threshold, compute the desired metric
    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)

        # Calculate metrics
        cur_precision = precision_score(targets, preds, zero_division=0)
        cur_recall = recall_score(targets, preds, zero_division=0)
        cur_f1 = f1_score(targets, preds, zero_division=0)
        cur_accuracy = accuracy_score(targets, preds)

        if metric == 'f1':
            cur_metric_value = cur_f1
        elif metric == 'precision_recall':
            # Harmonic mean penalizes imbalance between precision and recall
            if cur_precision + cur_recall > 0:
                cur_metric_value = 2 * (cur_precision * cur_recall) / (cur_precision + cur_recall)
            else:
                cur_metric_value = 0
        elif metric == 'balanced_accuracy':
            # Average of recall and specificity
            tn, fp, fn, tp = (
                ((preds == 0) & (targets == 0)).sum(),
                ((preds == 1) & (targets == 0)).sum(),
                ((preds == 0) & (targets == 1)).sum(),
                ((preds == 1) & (targets == 1)).sum()
            )
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            cur_metric_value = (cur_recall + specificity) / 2
        elif metric == 'youden':
            # Youden's J statistic: sensitivity + specificity - 1
            tn, fp, fn, tp = (
                ((preds == 0) & (targets == 0)).sum(),
                ((preds == 1) & (targets == 0)).sum(),
                ((preds == 0) & (targets == 1)).sum(),
                ((preds == 1) & (targets == 1)).sum()
            )
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            cur_metric_value = cur_recall + specificity - 1
        else:
            cur_metric_value = cur_f1  # Default to F1

        # Update best if improvement found
        if cur_metric_value > best_metric_value:
            best_metric_value = cur_metric_value
            best_threshold = threshold
            best_metrics = {
                'f1': cur_f1,
                'precision': cur_precision,
                'recall': cur_recall,
                'accuracy': cur_accuracy
            }

    return best_threshold, best_metrics


def calibrate_predictions(probs, targets, method='temperature'):
    """
    Calibrate probabilities to improve reliability of confidence scores.

    Args:
        probs: Predicted probabilities
        targets: Ground truth labels
        method: Calibration method ('temperature', 'isotonic')

    Returns:
        calibration_params: Parameters for calibration
        calibration_metrics: Calibration performance metrics
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import train_test_split

    # Default fallback
    if len(targets) == 0 or len(probs) == 0:
        return {'temperature': 1.0}, {'ece': 1.0, 'brier': 0.5}

    # Split for proper evaluation (if we have enough data)
    if len(targets) > 20:
        probs_train, probs_val, targets_train, targets_val = train_test_split(
            probs, targets, test_size=0.3, random_state=42
        )
    else:
        probs_train, probs_val = probs, probs
        targets_train, targets_val = targets, targets

    calibration_params = {}

    if method == 'temperature':
        # Temperature scaling for binary classification
        def nll_loss(T):
            # Temperature scaling: divide logits by T
            scaled_probs = 1.0 / (1.0 + np.exp(-(np.log(probs_train / (1 - probs_train + 1e-7)) / T)))
            # Negative log likelihood loss
            eps = 1e-7
            scaled_probs = np.clip(scaled_probs, eps, 1-eps)
            loss = -np.mean(targets_train * np.log(scaled_probs) + (1 - targets_train) * np.log(1 - scaled_probs))
            return loss

        # Simple grid search for temperature
        best_T = 1.0
        best_loss = nll_loss(best_T)

        for T in np.linspace(0.1, 10.0, 100):
            loss = nll_loss(T)
            if loss < best_loss:
                best_loss = loss
                best_T = T

        calibration_params['temperature'] = best_T

        # Apply temperature scaling to validation set
        calibrated_probs = 1.0 / (1.0 + np.exp(-(np.log(probs_val / (1 - probs_val + 1e-7)) / best_T)))

    elif method == 'isotonic':
        # Isotonic Regression (non-parametric)
        ir = IsotonicRegression(out_of_bounds='clip')
        ir.fit(probs_train, targets_train)
        calibrated_probs = ir.predict(probs_val)
        calibration_params['model'] = ir

    else:  # Default - no calibration
        calibrated_probs = probs_val
        calibration_params['identity'] = True

    # Calculate ECE (Expected Calibration Error)
    prob_bins = np.linspace(0, 1, 11)  # 10 bins
    bin_indices = np.digitize(calibrated_probs, prob_bins) - 1
    ece = 0.0

    for bin_idx in range(10):  # 10 bins
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) > 0:
            bin_probs = calibrated_probs[bin_mask]
            bin_targets = targets_val[bin_mask]
            bin_confidence = np.mean(bin_probs)
            bin_accuracy = np.mean(bin_targets)
            bin_size = np.sum(bin_mask) / len(targets_val)
            ece += bin_size * np.abs(bin_confidence - bin_accuracy)

    # Calculate Brier score
    brier = brier_score_loss(targets_val, calibrated_probs)

    calibration_metrics = {
        'ece': ece,
        'brier': brier
    }

    return calibration_params, calibration_metrics