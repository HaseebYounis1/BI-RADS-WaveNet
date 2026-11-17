"""Neural network architectures for BI-RADS-WaveNet on BreastMNIST+ (224x224 B-Mode Breast Ultrasound).

Includes:
1. HomomorphicWaveletDespeckler:
   - Log-domain homomorphic transformation of multiplicative Rayleigh ultrasound speckle
   - Differentiable 2D Discrete Haar Wavelet Transform (DWT: LL, LH, HL, HH)
   - Learnable soft-thresholding shrinkage S_tau(HH) for diagonal speckle suppression
   - Learnable anisotropic subband amplification (gamma_LH for horizontal tissue interfaces,
     gamma_HL for vertical posterior acoustic shadowing columns) and exact Haar IDWT reconstruction.
2. BIRADSMorphAttention:
   - Anisotropic Axial-Lateral BI-RADS Morphological Attention capturing vertical acoustic
     shadowing columns (H x 1) and horizontal lesion boundary spiculation (1 x W).
3. Comparative Baselines:
   - ResNet18Baseline (MedMNIST+ standard baseline)
   - ResNet50Baseline (MedMNIST+ standard baseline)
   - DenseNet121Baseline (Dense multi-scale CNN baseline)
   - SwinTinyBaseline (Hierarchical Vision Transformer baseline)
   - ConvNeXtTinyBaseline (Modernized ConvNet baseline)
4. BIRADSWaveNet (Proposed):
   - HomomorphicWaveletDespeckler + Multi-Scale Stage-3/Stage-4 ConvNeXt-Small & DenseNet-121
     Feature Pyramid + BIRADSMorphAttention + GeMPool2d + Cosine-Metric & Beta/Dirichlet Evidential Head.
"""
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class HomomorphicWaveletDespeckler(nn.Module):
    """Differentiable 2D Homomorphic Haar Wavelet Despeckler for B-mode Ultrasound."""

    def __init__(self, init_tau: float = 0.045, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        # Fixed 2x2 orthonormal 2D Haar DWT filters: LL, LH (horizontal edges), HL (vertical columns), HH (diagonal speckle)
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)

        # Shape: (4, 1, 2, 2) repeated for 3 channels via groups=3 -> (12, 1, 2, 2)
        dwt_bank = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1).repeat(3, 1, 1, 1)
        self.register_buffer("dwt_bank", dwt_bank)

        # Learnable soft-thresholding shrinkage tau for HH diagonal Rayleigh speckle
        self.raw_tau = nn.Parameter(torch.tensor(init_tau, dtype=torch.float32))
        # Learnable directional gains for LH (horizontal tissue layers) and HL (vertical acoustic shadow columns)
        self.gamma_lh = nn.Parameter(torch.tensor(1.18, dtype=torch.float32))
        self.gamma_hl = nn.Parameter(torch.tensor(1.24, dtype=torch.float32))
        # Residual blending factor with normalized input
        self.blend_alpha = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))

    def decompose_and_reconstruct(
        self, x_01: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Input x_01 in [0, 1], shape (B, 3, H, W). Returns despeckled x_01 and wavelet subbands."""
        x_clamped = torch.clamp(x_01, min=0.0, max=1.0)
        log_x = torch.log(x_clamped + self.eps)

        # 2D Haar DWT via stride-2 grouped convolution: output shape (B, 12, H/2, W/2)
        coeffs = F.conv2d(log_x, self.dwt_bank, stride=2, groups=3)
        b, _, h2, w2 = coeffs.shape
        coeffs = coeffs.view(b, 3, 4, h2, w2)

        w_ll = coeffs[:, :, 0]
        w_lh = coeffs[:, :, 1]
        w_hl = coeffs[:, :, 2]
        w_hh = coeffs[:, :, 3]

        # Soft-thresholding shrinkage on diagonal high-frequency speckle subband W_HH
        tau = F.softplus(self.raw_tau) * 0.15
        w_hh_denoised = torch.sign(w_hh) * F.relu(torch.abs(w_hh) - tau)

        # Directional structural enhancement on LH and HL
        g_lh = torch.clamp(self.gamma_lh, 0.8, 1.8)
        g_hl = torch.clamp(self.gamma_hl, 0.8, 1.8)
        w_lh_enh = g_lh * w_lh
        w_hl_enh = g_hl * w_hl

        # Exact 2D Haar IDWT via transposed grouped convolution
        rec_coeffs = torch.stack([w_ll, w_lh_enh, w_hl_enh, w_hh_denoised], dim=2).view(
            b, 12, h2, w2
        )
        log_rec = F.conv_transpose2d(rec_coeffs, self.dwt_bank, stride=2, groups=3)
        x_despec = torch.clamp(torch.exp(log_rec) - self.eps, 0.0, 1.0)

        subbands = {
            "LL": w_ll.mean(dim=1, keepdim=True),
            "LH": w_lh_enh.mean(dim=1, keepdim=True),
            "HL": w_hl_enh.mean(dim=1, keepdim=True),
            "HH_raw": w_hh.mean(dim=1, keepdim=True),
            "HH_denoised": w_hh_denoised.mean(dim=1, keepdim=True),
            "despeckled_01": x_despec,
        }
        return x_despec, subbands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts ImageNet-normalized tensor x (B, 3, H, W) and injects manifold-preserving wavelet residual."""
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x_01 = torch.clamp(x * std + mean, 0.0, 1.0)

        x_despec, _ = self.decompose_and_reconstruct(x_01)
        x_despec_norm = (x_despec - mean) / std

        # Residual wavelet structural enhancement preserving pretrained BN statistics
        alpha = 0.22 * torch.sigmoid(self.blend_alpha)
        return x + alpha * (x_despec_norm - x)


class BIRADSMorphAttention(nn.Module):
    """Anisotropic Axial-Lateral BI-RADS Morphological Attention.

    Captures:
    - Vertical axial acoustic propagation columns (H x 1) for posterior shadowing / enhancement
    - Horizontal lateral margin gradients (1 x W) for lesion contour spiculation
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(16, channels // reduction)
        self.axial_conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.lateral_conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.gate_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def forward_with_maps(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = f.shape
        # Axial column profile (B, C, H, 1) -> captures vertical acoustic beam & shadow column
        z_axial = F.adaptive_avg_pool2d(f, (h, 1))
        a_axial = self.axial_conv(z_axial)

        # Lateral row profile (B, C, 1, W) -> captures horizontal margin transitions
        z_lat = F.adaptive_avg_pool2d(f, (1, w))
        a_lat = self.lateral_conv(z_lat)

        attn_map = torch.sigmoid(a_axial + a_lat)
        scale = torch.clamp(self.gate_scale, 0.0, 1.0)
        out = f * (1.0 + scale * attn_map)
        return out, attn_map

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_maps(f)
        return out


class GeMPool2d(nn.Module):
    """Generalized Mean (GeM) spatial pooling for focal breast lesion localization."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, 1.0, 6.0)
        return (
            F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(p), (1, 1))
            .pow(1.0 / p)
            .flatten(1)
        )


class ResNet18Baseline(nn.Module):
    """Standard MedMNIST+ ResNet-18 baseline."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.head = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ResNet50Baseline(nn.Module):
    """Standard MedMNIST+ ResNet-50 baseline."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.head = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(2048, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class DenseNet121Baseline(nn.Module):
    """DenseNet-121 baseline."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.head = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(1024, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.features(x), inplace=False)
        return F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class SwinTinyBaseline(nn.Module):
    """Swin-Tiny hierarchical vision transformer baseline."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        base = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.norm = base.norm
        self.permute = base.permute
        self.avgpool = base.avgpool
        self.flatten = base.flatten
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(p=0.25),
            nn.Linear(768, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.avgpool(self.permute(self.norm(self.features(x)))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class ConvNeXtTinyBaseline(nn.Module):
    """ConvNeXt-Tiny baseline."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(p=0.25),
            nn.Linear(768, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class BIRADSWaveBackbone(nn.Module):
    """Primary BI-RADS-WaveNet Stream:
    HomomorphicWaveletDespeckler + Multi-Scale Dense-ConvNeXt Pyramid + Anisotropic BI-RADS Attention + GeM + Cosine/Evidential Head.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.despeckler = HomomorphicWaveletDespeckler(init_tau=0.042)
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.densenet121(weights=weights)

        # Split DenseNet-121 into early/mid stages (up to transition3: 512 channels, 14x14) and late stage (denseblock4+norm5: 1024 channels, 7x7)
        feat_children = list(base.features.children())
        self.stages_s3 = nn.Sequential(*feat_children[:10])   # 512 channels at 14x14
        self.stages_s4 = nn.Sequential(*feat_children[10:])  # 1024 channels at 7x7

        self.attn_s3 = BIRADSMorphAttention(channels=512, reduction=4)
        self.attn_s4 = BIRADSMorphAttention(channels=1024, reduction=4)

        self.gem_s3 = GeMPool2d(p=2.5)
        self.gem_s4 = GeMPool2d(p=3.0)

        # 512 (s3 GeM) + 1024 (s4 GeM) + 1024 (s4 Avg) = 2560
        in_dim = 512 + 1024 + 1024
        self.neck = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(p=0.20),
        )
        self.linear_head = nn.Linear(512, num_classes)
        self.cosine_weight = nn.Parameter(torch.randn(num_classes, 512) * 0.02)
        self.cosine_scale = nn.Parameter(torch.tensor(14.0))

    def forward_all(self, x: torch.Tensor):
        x_enh = self.despeckler(x)
        f3 = self.stages_s3(x_enh)
        f3_att = self.attn_s3(f3)
        f4 = F.relu(self.stages_s4(f3_att), inplace=False)
        f4_att, attn_map = self.attn_s4.forward_with_maps(f4)

        p3 = self.gem_s3(F.relu(f3_att, inplace=False))
        p4_gem = self.gem_s4(f4_att)
        p4_avg = F.adaptive_avg_pool2d(f4_att, (1, 1)).flatten(1)

        emb = self.neck(torch.cat([p3, p4_gem, p4_avg], dim=1))
        lin_logits = self.linear_head(emb)

        emb_norm = F.normalize(emb, dim=-1)
        w_norm = F.normalize(self.cosine_weight, dim=-1)
        cos_logits = torch.clamp(self.cosine_scale, 4.0, 30.0) * F.linear(emb_norm, w_norm)

        logits = 0.75 * lin_logits + 0.25 * cos_logits
        return logits, emb, f4_att, attn_map

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        _, emb, _, _ = self.forward_all(x)
        return emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self.forward_all(x)
        return logits


class BIRADSDenseWaveBranch(nn.Module):
    """Complementary ConvNeXt-Tiny Wavelet-Morphological Branch for multi-scale boundary & shadow fusion."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.despeckler = HomomorphicWaveletDespeckler(init_tau=0.038)
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.convnext_tiny(weights=weights)
        self.stages_s3 = nn.Sequential(*list(base.features.children())[:6])  # 384 channels
        self.stages_s4 = nn.Sequential(*list(base.features.children())[6:])  # 768 channels
        self.attn3 = BIRADSMorphAttention(channels=384, reduction=4)
        self.attn4 = BIRADSMorphAttention(channels=768, reduction=4)
        self.gem = GeMPool2d(p=2.8)
        self.neck = nn.Sequential(
            nn.Linear(384 + 768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(p=0.20),
        )
        self.head = nn.Linear(512, num_classes)

    def forward_all(self, x: torch.Tensor):
        x_enh = self.despeckler(x)
        f3 = self.attn3(self.stages_s3(x_enh))
        f4 = self.attn4(self.stages_s4(f3))
        p3 = F.adaptive_avg_pool2d(f3, (1, 1)).flatten(1)
        p4 = self.gem(f4)
        emb = self.neck(torch.cat([p3, p4], dim=1))
        logits = self.head(emb)
        return logits, emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_all(x)
        return logits
