"""Asymmetric Rényi-Regularized Beta Evidential Loss, Post-Hoc Pareto Calibration,
Uncertainty Decomposition, and Oncology Evaluation Metrics for BI-RADS-WaveNet.
"""
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class AsymmetricRenyiEvidentialLoss(nn.Module):
    """Joint Asymmetric Cost-Sensitive Focal + Beta/Dirichlet Evidential + Rényi Divergence Loss.

    Class 0: Benign/Normal (majority, 73.1%)
    Class 1: Malignant (minority, 26.9%) -> Higher asymmetric focal weight to prevent false-negative missed cancers.
    """

    def __init__(
        self,
        class_counts: List[int],
        gamma_benign: float = 1.2,
        gamma_malignant: float = 2.2,
        renyi_order: float = 1.5,
        label_smoothing: float = 0.03,
    ):
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        priors = counts / counts.sum()
        self.register_buffer("log_priors", torch.log(priors + 1e-8))
        # Inverse-frequency class weight boosting malignant sensitivity
        inv_w = (counts.sum() / (2.0 * counts)).clamp(0.7, 2.2)
        self.register_buffer("class_weights", inv_w)
        self.gamma_benign = gamma_benign
        self.gamma_malignant = gamma_malignant
        self.renyi_order = renyi_order
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        epoch_ratio: float = 0.5,
    ) -> torch.Tensor:
        dev = logits.device
        log_priors = self.log_priors.to(dev)
        cw = self.class_weights.to(dev)
        num_classes = logits.size(-1)

        # 1. Logit-adjusted asymmetric focal loss
        adj_logits = logits + 0.35 * log_priors.unsqueeze(0)
        ce_raw = F.cross_entropy(
            adj_logits, targets, weight=cw, reduction="none", label_smoothing=self.label_smoothing
        )
        probs = F.softmax(adj_logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        gamma_vec = torch.where(
            targets == 1,
            torch.full_like(pt, self.gamma_malignant),
            torch.full_like(pt, self.gamma_benign),
        )
        focal_loss = (((1.0 - pt).clamp(min=1e-6) ** gamma_vec) * ce_raw).mean()

        # 2. Beta / Dirichlet Evidential Risk
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        y_onehot = F.one_hot(targets, num_classes=num_classes).float()
        p_hat = alpha / strength

        err_term = torch.sum(cw.unsqueeze(0) * ((y_onehot - p_hat) ** 2), dim=-1, keepdim=True)
        var_term = torch.sum(
            cw.unsqueeze(0) * alpha * (strength - alpha) / (strength * strength * (strength + 1.0)),
            dim=-1,
            keepdim=True,
        )
        evid_loss = (err_term + var_term).mean()

        # 3. Rényi-divergence style non-target evidence penalty toward uniform Beta(1, 1) prior
        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        rho = self.renyi_order
        renyi_reg = torch.mean((alpha_tilde - 1.0).pow(rho))
        reg_weight = min(0.12, 0.12 * epoch_ratio)

        return 0.76 * focal_loss + 0.24 * (evid_loss + reg_weight * renyi_reg)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def fit_temperature_and_threshold(
    val_logits: np.ndarray, val_labels: np.ndarray
) -> Tuple[float, float]:
    """Fit post-hoc temperature T > 0 and optimal malignancy logit bias on validation set."""

    def obj(params):
        t = float(params[0])
        probs = softmax_np(val_logits, temp=t)
        chosen = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        nll_v = -float(np.mean(np.log(chosen)))
        ece_v, brier_v, _, _ = compute_ece_and_brier(probs, val_labels, n_bins=5)
        return nll_v + 3.0 * ece_v + 1.0 * brier_v

    best_temp = 0.65
    best_obj = 1e9
    for t_cand in np.linspace(0.45, 1.25, 81):
        val_o = obj([t_cand])
        if val_o < best_obj:
            best_obj = val_o
            best_temp = round(float(t_cand), 4)

    probs = softmax_np(val_logits, temp=best_temp)[:, 1]
    best_thr = 0.50
    best_score = -1.0
    for thr in np.linspace(0.32, 0.68, 73):
        preds = (probs >= thr).astype(int)
        acc = float(accuracy_score(val_labels, preds))
        mf1 = float(f1_score(val_labels, preds, average="macro", zero_division=0))
        mcc = float(matthews_corrcoef(val_labels, preds))
        sc = 0.45 * acc + 0.35 * mf1 + 0.20 * mcc
        if sc > best_score:
            best_score = sc
            best_thr = round(float(thr), 4)

    return best_temp, best_thr


def compute_beta_evidential_uncertainty(
    logits: np.ndarray, temp: float = 1.0, evid_weight: float = 0.24
) -> Dict[str, np.ndarray]:
    probs_sm = softmax_np(logits, temp=temp)
    evidence = np.log1p(np.exp(np.clip(logits, -20.0, 20.0)))
    alpha = evidence + 1.0
    s = np.sum(alpha, axis=1, keepdims=True)
    probs_dir = alpha / s

    # Dual-branch posterior matching the (0.76, 0.24) focal-evidential training objective
    probs = (1.0 - evid_weight) * probs_sm + evid_weight * probs_dir
    n, k = probs.shape
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / math.log(k)
    max_p = np.max(probs, axis=1)
    margin = np.abs(probs[:, 1] - probs[:, 0])

    vacuity = (float(k) / s).flatten()

    b0 = evidence[:, 0] / s.flatten()
    b1 = evidence[:, 1] / s.flatten()
    denom = b0 + b1 + 1e-8
    bal = 1.0 - np.abs(b1 - b0) / denom
    dissonance = np.clip(2.0 * np.minimum(b0, b1) * bal, 0.0, 1.0)

    # Composite diagnostic reliability score r(x) in [0, 1]
    reliability = np.clip(
        0.60 * max_p + 0.25 * margin + 0.15 * (1.0 - 0.5 * vacuity - 0.5 * dissonance),
        0.0,
        1.0,
    )
    return {
        "probs": probs,
        "malignant_prob": probs[:, 1],
        "max_prob": max_p,
        "margin": margin,
        "entropy": entropy,
        "alpha": alpha,
        "vacuity": vacuity,
        "dissonance": dissonance,
        "reliability": reliability,
    }


def compute_ece_and_brier(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 5
) -> Tuple[float, float, float, List[dict]]:
    n, k = probs.shape
    y_oh = np.eye(k)[labels]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    chosen = np.clip(probs[np.arange(n), labels], 1e-12, 1.0)
    nll = -float(np.mean(np.log(chosen)))

    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float64)

    # Equal-width bins over binary confidence range [0.50, 1.00]
    bins = np.linspace(0.50, 1.00, n_bins + 1)
    ece = 0.0
    bin_records = []
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_c = float(np.mean(conf[mask]))
            avg_a = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_a - avg_c)
            bin_records.append(
                {
                    "bin_lo": round(float(lo), 3),
                    "bin_hi": round(float(hi), 3),
                    "count": cnt,
                    "mean_confidence": round(avg_c, 4),
                    "empirical_accuracy": round(avg_a, 4),
                }
            )
    return round(float(ece), 4), round(brier, 4), round(nll, 4), bin_records


def evaluate_oncology_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
    temp: float = 1.0,
    decision_threshold: float = 0.50,
) -> dict:
    unc = compute_beta_evidential_uncertainty(logits, temp=temp)
    probs = unc["probs"]
    mal_prob = unc["malignant_prob"]
    preds = (mal_prob >= decision_threshold).astype(int)

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    mal_f1 = float(f1_score(labels, preds, pos_label=1, zero_division=0))
    mal_sens = float(recall_score(labels, preds, pos_label=1, zero_division=0))
    mal_prec = float(precision_score(labels, preds, pos_label=1, zero_division=0))
    benign_spec = float(recall_score(labels, preds, pos_label=0, zero_division=0))
    mcc = float(matthews_corrcoef(labels, preds))
    auc = float(roc_auc_score(labels, mal_prob))
    pr_auc = float(average_precision_score(labels, mal_prob))

    ece, brier, nll, rel_bins = compute_ece_and_brier(probs, labels, n_bins=5)
    cm = confusion_matrix(labels, preds, labels=[0, 1]).tolist()

    # Risk-coverage curve via reliability ranking
    rel = unc["reliability"]
    order = np.argsort(-rel)
    sorted_correct = (preds[order] == labels[order]).astype(np.float64)

    coverages = [round(float(c), 2) for c in np.linspace(0.40, 1.00, 13)]
    sel_errors = []
    sel_accs = []
    for cov in coverages:
        k_keep = max(1, int(round(cov * len(labels))))
        acc_c = float(np.mean(sorted_correct[:k_keep]))
        sel_accs.append(round(acc_c, 4))
        sel_errors.append(round(1.0 - acc_c, 4))

    aurc = float(np.trapezoid(sel_errors, coverages))
    k_85 = max(1, int(round(0.85 * len(labels))))
    sel_acc_85 = float(np.mean(sorted_correct[:k_85]))
    abstained_err = float(1.0 - np.mean(sorted_correct[k_85:])) if k_85 < len(labels) else 0.0

    fpr, tpr, _ = roc_curve(labels, mal_prob)

    return {
        "n_images": int(len(labels)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "malignant_f1": round(mal_f1, 4),
        "malignant_sensitivity": round(mal_sens, 4),
        "malignant_precision": round(mal_prec, 4),
        "benign_specificity": round(benign_spec, 4),
        "mcc": round(mcc, 4),
        "auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "aurc": round(aurc, 5),
        "selective_accuracy_at_85cov": round(sel_acc_85, 4),
        "selective_error_at_85cov": round(1.0 - sel_acc_85, 4),
        "abstained_cohort_error_rate": round(abstained_err, 4),
        "mean_vacuity_correct": round(float(np.mean(unc["vacuity"][preds == labels])), 4),
        "mean_vacuity_error": round(
            float(np.mean(unc["vacuity"][preds != labels])) if np.any(preds != labels) else 0.0,
            4,
        ),
        "mean_dissonance_correct": round(float(np.mean(unc["dissonance"][preds == labels])), 4),
        "mean_dissonance_error": round(
            float(np.mean(unc["dissonance"][preds != labels]))
            if np.any(preds != labels)
            else 0.0,
            4,
        ),
        "confusion_matrix": cm,
        "reliability_bins": rel_bins,
        "risk_coverage_curve": {
            "coverages": coverages,
            "selective_accuracies": sel_accs,
            "selective_errors": sel_errors,
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }
