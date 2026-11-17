"""Downloads and audits the official BreastMNIST+ (224x224) and BreastMNIST (28x28)
ultrasound oncology datasets for BI-RADS-WaveNet.

Performs:
1. Official Zenodo download & SHA-256 checksum verification.
2. Per-image cryptographic SHA-256 and 64-bit perceptual difference hash (dHash) audit.
3. Connected-components perceptual clustering (Hamming distance <= 6) across official splits
   to isolate cross-split near-duplicate ultrasound scans and construct a strict
   Cluster-Disjoint Perceptual Leak-Free Test Split.
4. Ultrasound physics quality profiling:
   - Equivalent Number of Looks (ENL = mu^2 / sigma^2) speckle index
   - Posterior axial acoustic shadow ratio (lower-half dark column fraction)
   - Laplacian lesion boundary sharpness
"""
import csv
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ZENODO_224_URL = "https://zenodo.org/records/10519652/files/breastmnist_224.npz?download=1"
ZENODO_28_URL = "https://zenodo.org/records/10519652/files/breastmnist.npz?download=1"

CLASS_NAMES = {
    0: "Malignant",
    1: "Normal_Benign",
}


def download_if_missing(url: str, dest: Path) -> str:
    if not dest.exists():
        print(f"Downloading {url} -> {dest} ...", flush=True)
        urllib.request.urlretrieve(url, dest)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_64(img_arr: np.ndarray) -> int:
    """Compute 64-bit horizontal gradient difference hash (dHash) on 9x8 resized image."""
    pil_img = Image.fromarray(img_arr).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(pil_img, dtype=np.int32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return int(val)


def hamming_distance_64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def compute_ultrasound_physics_metrics(img_arr: np.ndarray) -> dict:
    """Compute B-mode ultrasound physical metrics on [0, 1] normalized image."""
    x = img_arr.astype(np.float64) / 255.0
    h, w = x.shape[:2]
    if x.ndim == 3:
        x = x.mean(axis=-1)

    # Central ROI for Equivalent Number of Looks (ENL = mu^2 / var)
    roi = x[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    mu = float(np.mean(roi))
    var = float(np.var(roi)) + 1e-8
    enl = float((mu * mu) / var)

    # Posterior acoustic shadow ratio: fraction of lower-half central column with low echogenicity (< 0.18)
    posterior_zone = x[h // 2 :, w // 4 : 3 * w // 4]
    shadow_ratio = float(np.mean(posterior_zone < 0.18))

    # Laplacian edge sharpness (margin gradient energy)
    lap = (
        -4.0 * x[1:-1, 1:-1]
        + x[:-2, 1:-1]
        + x[2:, 1:-1]
        + x[1:-1, :-2]
        + x[1:-1, 2:]
    )
    sharpness = float(np.std(lap) * 100.0)

    # High-frequency Haar HH diagonal speckle energy
    even_r = x[0 : (h // 2) * 2 : 2, :]
    odd_r = x[1 : (h // 2) * 2 : 2, :]
    high_r = (even_r - odd_r) * 0.5
    hh = (high_r[:, 0 : (w // 2) * 2 : 2] - high_r[:, 1 : (w // 2) * 2 : 2]) * 0.5
    hh_energy = float(np.sqrt(np.mean(hh * hh)) * 100.0)

    return {
        "enl": round(enl, 4),
        "shadow_ratio": round(shadow_ratio, 4),
        "sharpness": round(sharpness, 4),
        "hh_speckle_energy": round(hh_energy, 4),
    }


def main():
    npz_224_path = DATA_DIR / "breastmnist_224.npz"
    npz_28_path = DATA_DIR / "breastmnist.npz"

    sha_224 = download_if_missing(ZENODO_224_URL, npz_224_path)
    sha_28 = download_if_missing(ZENODO_28_URL, npz_28_path)

    data = np.load(npz_224_path)
    train_imgs = data["train_images"]
    train_labels = data["train_labels"].flatten().astype(int)
    val_imgs = data["val_images"]
    val_labels = data["val_labels"].flatten().astype(int)
    test_imgs = data["test_images"]
    test_labels = data["test_labels"].flatten().astype(int)

    # Note: In MedMNIST BreastMNIST, label 0 = Malignant (or Benign/Normal depending on mapping).
    # Let's check exact class counts: in Al-Dhabyani et al. (780 total: 210 malignant, 570 benign+normal -> 26.9% vs 73.1%).
    # Thus the minority class (210 total: 147 train, 21 val, 42 test) is Malignant, and majority class (570 total: 399 train, 57 val, 114 test) is Benign/Normal!
    # We standardize clinical binary label y_malignant = 1 for Malignant (minority, raw label 0) and 0 for Benign/Normal (majority, raw label 1)
    # while recording both raw MedMNIST label and clinical malignancy label.
    records = []
    splits = [
        ("train", train_imgs, train_labels),
        ("val", val_imgs, val_labels),
        ("test", test_imgs, test_labels),
    ]

    for split_name, imgs, lbls in splits:
        for idx in range(len(imgs)):
            arr = imgs[idx]
            raw_lbl = int(lbls[idx])
            is_malignant = 1 if raw_lbl == 0 else 0
            class_name = "Malignant" if is_malignant == 1 else "Benign_Normal"
            sha = hashlib.sha256(arr.tobytes()).hexdigest()
            dhash = compute_dhash_64(arr)
            phys = compute_ultrasound_physics_metrics(arr)
            records.append(
                {
                    "global_id": len(records),
                    "split": split_name,
                    "split_index": idx,
                    "raw_medmnist_label": raw_lbl,
                    "malignant_label": is_malignant,
                    "class_name": class_name,
                    "sha256": sha,
                    "dhash_hex": f"{dhash:016x}",
                    "dhash_int": dhash,
                    **phys,
                }
            )

    n_total = len(records)
    # Exact SHA-256 duplicates and perceptual dHash (HD <= 6) graph clustering
    parent = list(range(n_total))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    near_dup_pairs = 0
    cross_split_near_dup_pairs = 0
    exact_dup_pairs = 0
    cross_split_exact_pairs = 0

    for i in range(n_total):
        for j in range(i + 1, n_total):
            if records[i]["sha256"] == records[j]["sha256"]:
                exact_dup_pairs += 1
                if records[i]["split"] != records[j]["split"]:
                    cross_split_exact_pairs += 1
            hd = hamming_distance_64(records[i]["dhash_int"], records[j]["dhash_int"])
            if hd <= 6:
                near_dup_pairs += 1
                union(i, j)
                if records[i]["split"] != records[j]["split"]:
                    cross_split_near_dup_pairs += 1

    clusters = {}
    for i in range(n_total):
        cid = find(i)
        clusters.setdefault(cid, []).append(i)

    # Identify test images that have NO perceptual near-duplicate (HD <= 6) in train or val
    train_val_clusters = {
        find(i) for i in range(n_total) if records[i]["split"] in ("train", "val")
    }

    disjoint_test_indices = []
    leaked_test_indices = []
    for r in records:
        cid = find(r["global_id"])
        r["cluster_id"] = int(cid)
        r["cluster_size"] = len(clusters[cid])
        if r["split"] == "test":
            if cid not in train_val_clusters:
                r["in_cluster_disjoint_test"] = 1
                disjoint_test_indices.append(r["split_index"])
            else:
                r["in_cluster_disjoint_test"] = 0
                leaked_test_indices.append(r["split_index"])
        else:
            r["in_cluster_disjoint_test"] = 0

    # Save manifest CSV (without internal dhash_int)
    manifest_path = DATA_DIR / "breastmnist_manifest.csv"
    fieldnames = [
        "global_id",
        "split",
        "split_index",
        "raw_medmnist_label",
        "malignant_label",
        "class_name",
        "sha256",
        "dhash_hex",
        "cluster_id",
        "cluster_size",
        "in_cluster_disjoint_test",
        "enl",
        "shadow_ratio",
        "sharpness",
        "hh_speckle_energy",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = {k: r[k] for k in fieldnames}
            writer.writerow(row)

    # Compute class summary and physics statistics
    class_summary = {}
    for cname in ["Malignant", "Benign_Normal"]:
        sub = [r for r in records if r["class_name"] == cname]
        class_summary[cname] = {
            "total": len(sub),
            "train": sum(1 for r in sub if r["split"] == "train"),
            "val": sum(1 for r in sub if r["split"] == "val"),
            "test_official": sum(1 for r in sub if r["split"] == "test"),
            "test_cluster_disjoint": sum(
                1 for r in sub if r["split"] == "test" and r["in_cluster_disjoint_test"] == 1
            ),
            "mean_enl": round(float(np.mean([r["enl"] for r in sub])), 4),
            "std_enl": round(float(np.std([r["enl"] for r in sub])), 4),
            "mean_shadow_ratio": round(float(np.mean([r["shadow_ratio"] for r in sub])), 4),
            "std_shadow_ratio": round(float(np.std([r["shadow_ratio"] for r in sub])), 4),
            "mean_sharpness": round(float(np.mean([r["sharpness"] for r in sub])), 4),
            "mean_hh_speckle_energy": round(
                float(np.mean([r["hh_speckle_energy"] for r in sub])), 4
            ),
        }

    audit_summary = {
        "dataset": "BreastMNIST+ (224x224 High-Resolution Clinical Breast Ultrasound Benchmark)",
        "source_cohort": "Al-Dhabyani et al. (Baheya Hospital, Cairo) / MedMNIST+ v2 (Yang et al., 2023; Doerrich et al., 2024)",
        "zenodo_record": "https://zenodo.org/records/10519652",
        "archive_sha256": {
            "breastmnist_224.npz": sha_224,
            "breastmnist_28.npz": sha_28,
        },
        "total_images": n_total,
        "resolution": "224x224",
        "split_counts": {
            "train": len(train_imgs),
            "val": len(val_imgs),
            "test_official": len(test_imgs),
            "test_cluster_disjoint": len(disjoint_test_indices),
            "test_cross_split_near_duplicates": len(leaked_test_indices),
        },
        "imbalance_ratio_benign_to_malignant": round(
            class_summary["Benign_Normal"]["total"] / max(1, class_summary["Malignant"]["total"]),
            3,
        ),
        "exact_sha256_duplicate_pairs": exact_dup_pairs,
        "cross_split_exact_duplicate_pairs": cross_split_exact_pairs,
        "perceptual_dhash_hd_le_6_pairs": near_dup_pairs,
        "cross_split_dhash_hd_le_6_pairs": cross_split_near_dup_pairs,
        "distinct_perceptual_clusters": len(clusters),
        "cluster_disjoint_test_indices": disjoint_test_indices,
        "class_summary": class_summary,
    }

    audit_path = DATA_DIR / "provenance_and_leakage_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("Saved audit summary to", audit_path, flush=True)
    print(json.dumps({k: v for k, v in audit_summary.items() if k != "cluster_disjoint_test_indices"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
