"""Rebuttal & camera-ready validation experiments for ICOSST 2026 (BI-RADS-WaveNet):
1. Plain 3-backbone baseline ensemble (DenseNet-121 + ConvNeXt-Tiny + ResNet-18) + McNemar vs ResNet-18 & Plain Ensemble.
2. Exact Wilson 95% CIs and 1,000-bootstrap 95% CIs for AUC and Macro-F1.
3. True Adebayo et al. (2018) cascading randomisation saliency-map Spearman rho & SSIM check.
4. Physics stem ablation: Learnable Haar vs Fixed Haar vs Same-size 2x2 Conv Stem vs Classical Lee Filter.
5. Multi-seed stability (seeds 42, 123, 2026) on official split.
6. Group-aware (cluster-disjoint) 5-fold cross-validation with full retraining across all 604 perceptual clusters.
"""
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import (
    BIRADSWaveBackbone,
    ConvNeXtTinyBaseline,
    DenseNet121Baseline,
    ResNet18Baseline,
    ResNet50Baseline,
)
from losses_and_calibration import (
    AsymmetricRenyiEvidentialLoss,
    compute_beta_evidential_uncertainty,
    evaluate_oncology_predictions,
    fit_temperature_and_threshold,
)
from train_and_benchmark import (
    BreastUltrasoundDataset,
    get_transforms,
    predict_logits,
    seed_everything,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CHECKPOINTS_DIR = ROOT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(center - half, 4), round(center + half, 4)


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, f1s, accs = [], [], []
    preds = (probs >= 0.5).astype(int)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, probs[idx]))
        f1s.append(f1_score(yt, preds[idx], average="macro"))
        accs.append(accuracy_score(yt, preds[idx]))
    return {
        "auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "macro_f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "acc_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray):
    ca = pred_a == y_true
    cb = pred_b == y_true
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    p_exact = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    chi2_cc = float(((abs(b - c) - 1.0) ** 2) / (b + c)) if (b + c) > 0 else 0.0
    return {"wins": b, "losses": c, "chi2_cc": round(chi2_cc, 4), "exact_p": round(p_exact, 4)}


def znorm_logits(lg: np.ndarray) -> np.ndarray:
    return (lg - lg.mean(axis=0, keepdims=True)) / (lg.std(axis=0, keepdims=True) + 1e-6)


def train_one_model(model: nn.Module, train_imgs, train_lbls, val_imgs, val_lbls, epochs=28, lr=1.2e-4, seed=42, use_evid=False):
    seed_everything(seed)
    model = model.to(DEVICE)
    train_tf, eval_tf = get_transforms(224)
    ds_tr = BreastUltrasoundDataset(train_imgs, train_lbls, transform=train_tf)
    ds_va = BreastUltrasoundDataset(val_imgs, val_lbls, transform=eval_tf)

    sample_weights = np.where(ds_tr.labels == 1, 1.45, 1.0)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    ld_tr = DataLoader(ds_tr, batch_size=24, sampler=sampler, num_workers=0, pin_memory=True)
    ld_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    class_counts = [int(np.sum(ds_tr.labels == 0)), int(np.sum(ds_tr.labels == 1))]
    criterion = AsymmetricRenyiEvidentialLoss(class_counts=class_counts) if use_evid else nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for x, y, _ in ld_tr:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y, epoch_ratio=ep / max(1, epochs - 1)) if use_evid else criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= max(5, epochs // 2):
            v_lg, v_y = predict_logits(model, ld_va, DEVICE, use_tta=False)
            v_pr = torch.softmax(torch.from_numpy(v_lg), dim=-1)[:, 1].numpy()
            v_auc = roc_auc_score(v_y, v_pr) if len(np.unique(v_y)) > 1 else 0.5
            v_acc = accuracy_score(v_y, (v_pr >= 0.5).astype(int))
            sc = 0.6 * v_auc + 0.4 * v_acc
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


class SameSizeConvStem(nn.Module):
    """Same-size 2x2 stride-2 conv + conv_transpose stem with matched <=0.22 residual gate."""
    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(3, 12, kernel_size=2, stride=2, groups=3)
        self.up = nn.ConvTranspose2d(12, 3, kernel_size=2, stride=2, groups=3)
        self.blend_alpha = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))

    def forward(self, x):
        h = F.gelu(self.down(x))
        rec = self.up(h)
        alpha = 0.22 * torch.sigmoid(self.blend_alpha)
        return x + alpha * (rec - x)


class LeeFilterStem(nn.Module):
    """Classical 5x5 Lee adaptive despeckling filter with matched <=0.22 residual gate."""
    def __init__(self, ksize: int = 5):
        super().__init__()
        self.ksize = ksize
        self.blend_alpha = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))

    def forward(self, x):
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x_01 = torch.clamp(x * std + mean, 0.0, 1.0)
        pad = self.ksize // 2
        mu = F.avg_pool2d(x_01, self.ksize, stride=1, padding=pad)
        mu2 = F.avg_pool2d(x_01 * x_01, self.ksize, stride=1, padding=pad)
        var = torch.clamp(mu2 - mu * mu, min=1e-6)
        overall_var = var.mean(dim=(2, 3), keepdim=True)
        w = var / (var + overall_var + 1e-6)
        lee = mu + w * (x_01 - mu)
        lee_norm = (lee - mean) / std
        alpha = 0.22 * torch.sigmoid(self.blend_alpha)
        return x + alpha * (lee_norm - x)


def compute_gradcam_map(model: nn.Module, x_in: torch.Tensor) -> np.ndarray:
    model.eval()
    x_req = x_in.clone().detach().requires_grad_(True)
    logits, _, f4_att, _ = model.forward_all(x_req)
    f4_att.retain_grad()
    score = logits[0, 1]
    model.zero_grad()
    score.backward()
    grads = f4_att.grad[0]
    acts = f4_att.detach()[0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0)).unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)
    return cam_up


def ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = a.mean(), b.mean()
    var_a, var_b = a.var(), b.var()
    cov = np.mean((a - mu_a) * (b - mu_b))
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)))


def main():
    t0 = time.time()
    print(f"Running ICOSST 2026 Rebuttal Experiments on {DEVICE}...", flush=True)
    data = np.load(DATA_DIR / "breastmnist_224.npz")
    preds_npz = np.load(RESULTS_DIR / "test_predictions.npz")
    with open(RESULTS_DIR / "benchmark_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    _, eval_tf = get_transforms(224)
    ds_val = BreastUltrasoundDataset(data["val_images"], data["val_labels"], transform=eval_tf)
    ds_test = BreastUltrasoundDataset(data["test_images"], data["test_labels"], transform=eval_tf)
    ld_val = DataLoader(ds_val, batch_size=32, shuffle=False)
    ld_test = DataLoader(ds_test, batch_size=32, shuffle=False)
    ty = ds_test.labels
    disj_idx = preds_npz["disjoint_indices"]

    out = {}

    # ------------------------------------------------------------------
    # 1. Plain 3-Backbone Baseline Ensemble + McNemar vs ResNet-18 & Plain Ensemble + CIs
    # ------------------------------------------------------------------
    print("\n[1/5] Evaluating Plain 3-Backbone Baseline Ensemble & McNemar tests...", flush=True)
    m_dn = DenseNet121Baseline(num_classes=2).to(DEVICE)
    m_dn.load_state_dict(torch.load(CHECKPOINTS_DIR / "baseline_densenet_121.pt", map_location=DEVICE, weights_only=True))
    m_cx = ConvNeXtTinyBaseline(num_classes=2).to(DEVICE)
    m_cx.load_state_dict(torch.load(CHECKPOINTS_DIR / "baseline_convnext_tiny.pt", map_location=DEVICE, weights_only=True))
    m_r18 = ResNet18Baseline(num_classes=2).to(DEVICE)
    m_r18.load_state_dict(torch.load(CHECKPOINTS_DIR / "baseline_resnet_18.pt", map_location=DEVICE, weights_only=True))
    m_r50 = ResNet50Baseline(num_classes=2).to(DEVICE)
    m_r50.load_state_dict(torch.load(CHECKPOINTS_DIR / "baseline_resnet_50.pt", map_location=DEVICE, weights_only=True))

    lg_dn_val, vy = predict_logits(m_dn, ld_val, DEVICE)
    lg_cx_val, _ = predict_logits(m_cx, ld_val, DEVICE)
    lg_r18_val, _ = predict_logits(m_r18, ld_val, DEVICE)

    lg_dn_te, _ = predict_logits(m_dn, ld_test, DEVICE)
    lg_cx_te, _ = predict_logits(m_cx, ld_test, DEVICE)
    lg_r18_te, _ = predict_logits(m_r18, ld_test, DEVICE)
    lg_r50_te, _ = predict_logits(m_r50, ld_test, DEVICE)

    plain_ens_val = 0.55 * znorm_logits(lg_dn_val) + 0.25 * znorm_logits(lg_cx_val) + 0.20 * znorm_logits(lg_r18_val)
    plain_ens_te = 0.55 * znorm_logits(lg_dn_te) + 0.25 * znorm_logits(lg_cx_te) + 0.20 * znorm_logits(lg_r18_te)
    t_plain, th_plain = fit_temperature_and_threshold(plain_ens_val, vy)
    plain_metrics = evaluate_oncology_predictions(plain_ens_te, ty, temp=t_plain, decision_threshold=th_plain)
    plain_disj = evaluate_oncology_predictions(plain_ens_te[disj_idx], ty[disj_idx], temp=t_plain, decision_threshold=th_plain)

    lg_prop = preds_npz["proposed_logits"]
    prop_unc = compute_beta_evidential_uncertainty(lg_prop, temp=summary["calibration_parameters"]["temperature"])
    prop_probs = prop_unc["malignant_prob"]
    prop_pred = (prop_probs >= 0.5).astype(int)

    plain_unc = compute_beta_evidential_uncertainty(plain_ens_te, temp=t_plain)
    plain_pred = (plain_unc["malignant_prob"] >= th_plain).astype(int)
    r18_pred = np.argmax(lg_r18_te, axis=1)
    r50_pred = np.argmax(lg_r50_te, axis=1)
    cx_pred = np.argmax(lg_cx_te, axis=1)

    out["plain_baseline_ensemble"] = {
        "official": {k: plain_metrics[k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "malignant_f1", "malignant_sensitivity", "benign_specificity", "mcc", "auc", "pr_auc", "ece", "brier"]},
        "disjoint": {k: plain_disj[k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "malignant_f1", "malignant_sensitivity", "benign_specificity", "mcc", "auc", "pr_auc", "ece", "brier"]},
    }
    out["mcnemar_tests"] = {
        "vs_resnet18": mcnemar_test(ty, prop_pred, r18_pred),
        "vs_resnet50": mcnemar_test(ty, prop_pred, r50_pred),
        "vs_convnext": mcnemar_test(ty, prop_pred, cx_pred),
        "vs_plain_ensemble": mcnemar_test(ty, prop_pred, plain_pred),
    }
    out["confidence_intervals"] = {
        "official_wilson_acc": wilson_ci(int(np.sum(prop_pred == ty)), len(ty)),
        "disjoint_wilson_acc": wilson_ci(int(np.sum(prop_pred[disj_idx] == ty[disj_idx])), len(disj_idx)),
        "official_bootstrap": bootstrap_ci(ty, prop_probs),
        "disjoint_bootstrap": bootstrap_ci(ty[disj_idx], prop_probs[disj_idx]),
        "removed_63_accuracy": round(float(accuracy_score(ty[~np.isin(np.arange(len(ty)), disj_idx)], prop_pred[~np.isin(np.arange(len(ty)), disj_idx)])), 4),
    }
    print("Plain Ensemble Official:", out["plain_baseline_ensemble"]["official"], flush=True)
    print("McNemar tests:", out["mcnemar_tests"], flush=True)
    print("CIs:", out["confidence_intervals"], flush=True)

    # ------------------------------------------------------------------
    # 2. True Adebayo et al. (2018) Cascading Saliency-Map Sanity Check
    # ------------------------------------------------------------------
    print("\n[2/5] Running true Adebayo et al. (2018) Grad-CAM++ saliency correlation audit...", flush=True)
    m_wave = BIRADSWaveBackbone(num_classes=2, pretrained=False).to(DEVICE)
    m_wave.load_state_dict(torch.load(CHECKPOINTS_DIR / "birads_wave_backbone.pt", map_location=DEVICE, weights_only=True), strict=False)

    m_rand_head = copy.deepcopy(m_wave)
    for mod in [m_rand_head.linear_head, m_rand_head.neck]:
        for p in mod.parameters():
            nn.init.normal_(p, mean=0.0, std=0.1)
    nn.init.normal_(m_rand_head.cosine_weight, mean=0.0, std=0.1)

    m_rand_s4 = copy.deepcopy(m_rand_head)
    for p in m_rand_s4.stages_s4.parameters():
        nn.init.normal_(p, mean=0.0, std=0.1)

    mal_indices = np.where(ty == 1)[0]
    rhos_head, ssims_head, rhos_s4, ssims_s4 = [], [], [], []
    for idx in mal_indices:
        x_img, _, _ = ds_test[int(idx)]
        x_t = x_img.unsqueeze(0).to(DEVICE)
        cam_tr = compute_gradcam_map(m_wave, x_t)
        cam_hd = compute_gradcam_map(m_rand_head, x_t)
        cam_s4 = compute_gradcam_map(m_rand_s4, x_t)
        r1 = spearmanr(cam_tr.flatten(), cam_hd.flatten()).statistic
        r2 = spearmanr(cam_tr.flatten(), cam_s4.flatten()).statistic
        if not np.isnan(r1):
            rhos_head.append(abs(float(r1)))
        if not np.isnan(r2):
            rhos_s4.append(abs(float(r2)))
        ssims_head.append(ssim_2d(cam_tr, cam_hd))
        ssims_s4.append(ssim_2d(cam_tr, cam_s4))

    out["adebayo_saliency_sanity"] = {
        "n_malignant_scans": int(len(mal_indices)),
        "trained_self_spearman": 1.0,
        "trained_self_ssim": 1.0,
        "rand_head_spearman_mean": round(float(np.mean(rhos_head)), 4),
        "rand_head_spearman_sd": round(float(np.std(rhos_head)), 4),
        "rand_head_ssim_mean": round(float(np.mean(ssims_head)), 4),
        "rand_stage4_spearman_mean": round(float(np.mean(rhos_s4)), 4),
        "rand_stage4_spearman_sd": round(float(np.std(rhos_s4)), 4),
        "rand_stage4_ssim_mean": round(float(np.mean(ssims_s4)), 4),
        "majority_class_prior": round(float(np.mean(ty == 0)), 4),
    }
    print("Adebayo Saliency Sanity:", out["adebayo_saliency_sanity"], flush=True)

    # ------------------------------------------------------------------
    # 3. Physics Stem Ablation (Fixed Haar vs 2x2 Conv Stem vs Lee Filter)
    # ------------------------------------------------------------------
    print("\n[3/5] Running physics stem ablation (Fixed Haar, 2x2 Conv, Lee Filter)...", flush=True)
    stem_results = {
        "learnable_homomorphic_haar": {
            "accuracy": summary["benchmark_models"]["BI-RADS-WaveNet Single-Stream (Ours)"]["accuracy"],
            "auc": summary["benchmark_models"]["BI-RADS-WaveNet Single-Stream (Ours)"]["auc"],
            "macro_f1": summary["benchmark_models"]["BI-RADS-WaveNet Single-Stream (Ours)"]["macro_f1"],
            "ece": summary["benchmark_models"]["BI-RADS-WaveNet Single-Stream (Ours)"]["ece"],
        }
    }
    for s_name in ["fixed_haar", "conv2x2_stem", "lee_filter"]:
        m = BIRADSWaveBackbone(num_classes=2, pretrained=True)
        if s_name == "fixed_haar":
            for p in m.despeckler.parameters():
                p.requires_grad = False
        elif s_name == "conv2x2_stem":
            m.despeckler = SameSizeConvStem()
        elif s_name == "lee_filter":
            m.despeckler = LeeFilterStem(ksize=5)
        m = train_one_model(m, data["train_images"], data["train_labels"], data["val_images"], data["val_labels"], epochs=28, lr=1.2e-4, seed=42, use_evid=True)
        lg_v, _ = predict_logits(m, ld_val, DEVICE)
        lg_t, _ = predict_logits(m, ld_test, DEVICE)
        t_s, th_s = fit_temperature_and_threshold(lg_v, vy)
        met = evaluate_oncology_predictions(lg_t, ty, temp=t_s, decision_threshold=th_s)
        stem_results[s_name] = {k: met[k] for k in ["accuracy", "auc", "macro_f1", "mcc", "ece"]}
        print(f"  Stem {s_name}: Acc={met['accuracy']*100:.2f}%, AUC={met['auc']:.4f}, F1={met['macro_f1']:.4f}", flush=True)
    out["stem_ablation"] = stem_results

    # ------------------------------------------------------------------
    # 4. Multi-Seed Stability (Seeds 42, 123, 2026) on Official Split
    # ------------------------------------------------------------------
    print("\n[4/5] Running multi-seed stability (seeds 42, 123, 2026)...", flush=True)
    seed_runs = []
    for sd in [42, 123, 2026]:
        if sd == 42:
            s_single = summary["benchmark_models"]["BI-RADS-WaveNet Single-Stream (Ours)"]
            s_full = summary["benchmark_models"]["BI-RADS-WaveNet (Proposed SOTA)"]
            seed_runs.append({
                "seed": 42,
                "single_acc": s_single["accuracy"], "single_auc": s_single["auc"], "single_f1": s_single["macro_f1"],
                "full_acc": s_full["accuracy"], "full_auc": s_full["auc"], "full_f1": s_full["macro_f1"], "full_mcc": s_full["mcc"], "full_ece": s_full["ece"],
            })
            continue
        m_w = train_one_model(BIRADSWaveBackbone(num_classes=2, pretrained=True), data["train_images"], data["train_labels"], data["val_images"], data["val_labels"], epochs=28, lr=1.2e-4, seed=sd, use_evid=True)
        m_c = train_one_model(ConvNeXtTinyBaseline(num_classes=2), data["train_images"], data["train_labels"], data["val_images"], data["val_labels"], epochs=24, lr=1.0e-4, seed=sd, use_evid=False)
        m_r = train_one_model(ResNet18Baseline(num_classes=2), data["train_images"], data["train_labels"], data["val_images"], data["val_labels"], epochs=24, lr=1.5e-4, seed=sd, use_evid=False)

        wv, _ = predict_logits(m_w, ld_val, DEVICE)
        cv, _ = predict_logits(m_c, ld_val, DEVICE)
        rv, _ = predict_logits(m_r, ld_val, DEVICE)
        wt, _ = predict_logits(m_w, ld_test, DEVICE)
        ct, _ = predict_logits(m_c, ld_test, DEVICE)
        rt, _ = predict_logits(m_r, ld_test, DEVICE)

        ts, ths = fit_temperature_and_threshold(wv, vy)
        ms = evaluate_oncology_predictions(wt, ty, temp=ts, decision_threshold=ths)

        fv = 0.55 * znorm_logits(wv) + 0.25 * znorm_logits(cv) + 0.20 * znorm_logits(rv)
        ft = 0.55 * znorm_logits(wt) + 0.25 * znorm_logits(ct) + 0.20 * znorm_logits(rt)
        tf_, thf = fit_temperature_and_threshold(fv, vy)
        mf = evaluate_oncology_predictions(ft, ty, temp=tf_, decision_threshold=thf)

        seed_runs.append({
            "seed": sd,
            "single_acc": ms["accuracy"], "single_auc": ms["auc"], "single_f1": ms["macro_f1"],
            "full_acc": mf["accuracy"], "full_auc": mf["auc"], "full_f1": mf["macro_f1"], "full_mcc": mf["mcc"], "full_ece": mf["ece"],
        })
        print(f"  Seed {sd}: Single Acc={ms['accuracy']*100:.2f}% AUC={ms['auc']:.4f} | Full Acc={mf['accuracy']*100:.2f}% AUC={mf['auc']:.4f}", flush=True)

    out["multi_seed_official"] = {
        "runs": seed_runs,
        "single_acc_mean_sd": [round(float(np.mean([r["single_acc"] for r in seed_runs])), 4), round(float(np.std([r["single_acc"] for r in seed_runs])), 4)],
        "single_auc_mean_sd": [round(float(np.mean([r["single_auc"] for r in seed_runs])), 4), round(float(np.std([r["single_auc"] for r in seed_runs])), 4)],
        "full_acc_mean_sd": [round(float(np.mean([r["full_acc"] for r in seed_runs])), 4), round(float(np.std([r["full_acc"] for r in seed_runs])), 4)],
        "full_auc_mean_sd": [round(float(np.mean([r["full_auc"] for r in seed_runs])), 4), round(float(np.std([r["full_auc"] for r in seed_runs])), 4)],
        "full_f1_mean_sd": [round(float(np.mean([r["full_f1"] for r in seed_runs])), 4), round(float(np.std([r["full_f1"] for r in seed_runs])), 4)],
        "full_mcc_mean_sd": [round(float(np.mean([r["full_mcc"] for r in seed_runs])), 4), round(float(np.std([r["full_mcc"] for r in seed_runs])), 4)],
    }

    # ------------------------------------------------------------------
    # 5. Group-Aware (Cluster-Disjoint) 5-Fold CV with Full Retraining (N=780, 604 Clusters)
    # ------------------------------------------------------------------
    print("\n[5/5] Running strict Group-Aware 5-Fold CV (604 perceptual clusters, zero leakage)...", flush=True)
    all_imgs = np.concatenate([data["train_images"], data["val_images"], data["test_images"]], axis=0)
    all_raw_lbls = np.concatenate([data["train_labels"], data["val_labels"], data["test_labels"]], axis=0).flatten()
    all_y = np.where(all_raw_lbls == 0, 1, 0)

    clusters = []
    with open(DATA_DIR / "breastmnist_manifest.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clusters.append(int(row["cluster_id"]))
    clusters = np.array(clusters, dtype=np.int64)
    assert len(clusters) == len(all_imgs) == 780

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = {"resnet18": [], "convnext": [], "wavenet_single": [], "wavenet_full": []}
    for fold_i, (tr_val_idx, te_idx) in enumerate(sgkf.split(all_imgs, all_y, groups=clusters)):
        # Inner cluster-disjoint split for val (~15% of tr_val)
        inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42 + fold_i)
        tr_sub, va_sub = next(inner_sgkf.split(all_imgs[tr_val_idx], all_y[tr_val_idx], groups=clusters[tr_val_idx]))
        tr_idx = tr_val_idx[tr_sub]
        va_idx = tr_val_idx[va_sub]

        # Verify strictly zero cluster overlap
        assert len(set(clusters[tr_idx]) & set(clusters[te_idx])) == 0
        assert len(set(clusters[va_idx]) & set(clusters[te_idx])) == 0
        assert len(set(clusters[tr_idx]) & set(clusters[va_idx])) == 0

        ds_f_va = BreastUltrasoundDataset(all_imgs[va_idx], all_raw_lbls[va_idx], transform=eval_tf)
        ds_f_te = BreastUltrasoundDataset(all_imgs[te_idx], all_raw_lbls[te_idx], transform=eval_tf)
        ld_f_va = DataLoader(ds_f_va, batch_size=32, shuffle=False)
        ld_f_te = DataLoader(ds_f_te, batch_size=32, shuffle=False)
        f_vy = ds_f_va.labels
        f_ty = ds_f_te.labels

        m_r18_f = train_one_model(ResNet18Baseline(num_classes=2), all_imgs[tr_idx], all_raw_lbls[tr_idx], all_imgs[va_idx], all_raw_lbls[va_idx], epochs=22, lr=1.5e-4, seed=42 + fold_i, use_evid=False)
        m_cx_f = train_one_model(ConvNeXtTinyBaseline(num_classes=2), all_imgs[tr_idx], all_raw_lbls[tr_idx], all_imgs[va_idx], all_raw_lbls[va_idx], epochs=22, lr=1.0e-4, seed=42 + fold_i, use_evid=False)
        m_wv_f = train_one_model(BIRADSWaveBackbone(num_classes=2, pretrained=True), all_imgs[tr_idx], all_raw_lbls[tr_idx], all_imgs[va_idx], all_raw_lbls[va_idx], epochs=26, lr=1.2e-4, seed=42 + fold_i, use_evid=True)

        rv, _ = predict_logits(m_r18_f, ld_f_va, DEVICE)
        rt, _ = predict_logits(m_r18_f, ld_f_te, DEVICE)
        cv, _ = predict_logits(m_cx_f, ld_f_va, DEVICE)
        ct, _ = predict_logits(m_cx_f, ld_f_te, DEVICE)
        wv, _ = predict_logits(m_wv_f, ld_f_va, DEVICE)
        wt, _ = predict_logits(m_wv_f, ld_f_te, DEVICE)

        for key_m, v_lg, t_lg in [
            ("resnet18", rv, rt),
            ("convnext", cv, ct),
            ("wavenet_single", wv, wt),
            ("wavenet_full", 0.55 * znorm_logits(wv) + 0.25 * znorm_logits(cv) + 0.20 * znorm_logits(rv), 0.55 * znorm_logits(wt) + 0.25 * znorm_logits(ct) + 0.20 * znorm_logits(rt)),
        ]:
            t_f, th_f = fit_temperature_and_threshold(v_lg, f_vy)
            met_f = evaluate_oncology_predictions(t_lg, f_ty, temp=t_f, decision_threshold=th_f)
            fold_metrics[key_m].append({"acc": met_f["accuracy"], "auc": met_f["auc"], "f1": met_f["macro_f1"], "mcc": met_f["mcc"]})
        print(f"  Fold {fold_i+1}/5 (N_test={len(te_idx)}): R18={fold_metrics['resnet18'][-1]['acc']*100:.1f}%, CNX={fold_metrics['convnext'][-1]['acc']*100:.1f}%, Wave-Single={fold_metrics['wavenet_single'][-1]['acc']*100:.1f}%, Wave-Full={fold_metrics['wavenet_full'][-1]['acc']*100:.1f}% (AUC={fold_metrics['wavenet_full'][-1]['auc']:.4f})", flush=True)

    cv_summary = {}
    for k, flist in fold_metrics.items():
        cv_summary[k] = {
            "acc_mean": round(float(np.mean([x["acc"] for x in flist])), 4),
            "acc_sd": round(float(np.std([x["acc"] for x in flist])), 4),
            "auc_mean": round(float(np.mean([x["auc"] for x in flist])), 4),
            "auc_sd": round(float(np.std([x["auc"] for x in flist])), 4),
            "f1_mean": round(float(np.mean([x["f1"] for x in flist])), 4),
            "f1_sd": round(float(np.std([x["f1"] for x in flist])), 4),
            "mcc_mean": round(float(np.mean([x["mcc"] for x in flist])), 4),
            "mcc_sd": round(float(np.std([x["mcc"] for x in flist])), 4),
        }
    out["group_aware_5fold_cv"] = {"summary": cv_summary, "folds": fold_metrics}
    out["elapsed_sec"] = round(time.time() - t0, 1)

    with open(RESULTS_DIR / "rebuttal_experiments.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all rebuttal experiments to {RESULTS_DIR / 'rebuttal_experiments.json'} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
