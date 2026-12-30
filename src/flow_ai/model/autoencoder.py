"""Compact, mobile-fast asymmetric Autoencoder (VAE) for photorealistic latent compression."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=channels, eps=1e-6)


def _make_divisible(v: float, divisor: int = 8) -> int:
    return max(divisor, int(round(v / divisor)) * divisor)


class ResidualConvBlock(nn.Module):
    """Pre-norm 3x3 residual block suitable for mobile ONNX / ExecuTorch / NPU inference."""

    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        super().__init__()
        out_ch = in_channels if out_channels is None else out_channels
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_ch, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_ch
            else nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=False)
        )
        with torch.no_grad():
            nn.init.normal_(self.conv2.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class LatentAttentionBlock(nn.Module):
    """Compact spatial self-attention at the VAE latent bottleneck for global coherence."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        while num_heads > 1 and channels % num_heads != 0:
            num_heads -= 1
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, self.head_dim, n)
        q = qkv[:, 0].transpose(-2, -1)  # (B, H, N, D)
        k = qkv[:, 1].transpose(-2, -1)  # (B, H, N, D)
        v = qkv[:, 2].transpose(-2, -1)  # (B, H, N, D)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = F.softmax(attn.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, v).transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class FlowAutoencoder(nn.Module):
    """Asymmetric PixelShuffle Autoencoder with per-channel latent normalization.

    - Encoder: lightweight stride-2 Conv2d downsampling -> bottleneck attention -> (mu, logvar)
    - Decoder: wider asymmetric ResidualConvBlocks + PixelShuffle(2) upsampling (zero checkerboard)
    """

    def __init__(
        self,
        latent_channels: int = 16,
        base_channels: int = 48,
        downsample_factor: int = 8,
        decoder_mult: float = 1.25,
    ) -> None:
        super().__init__()
        if downsample_factor not in (2, 4, 8, 16):
            raise ValueError(f"Unsupported downsample_factor: {downsample_factor}")

        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.downsample_factor = downsample_factor
        self.n_stages = int(round(math.log2(downsample_factor)))

        # Encoder channel progression: base -> min(base*4, base * 2^s)
        enc_chs = [
            min(base_channels * 4, base_channels * (2**s)) for s in range(self.n_stages + 1)
        ]
        self.enc_stem = nn.Conv2d(3, enc_chs[0], kernel_size=3, padding=1)
        self.enc_stages = nn.ModuleList()
        for s in range(self.n_stages):
            c_in, c_out = enc_chs[s], enc_chs[s + 1]
            self.enc_stages.append(
                nn.Sequential(
                    ResidualConvBlock(c_in),
                    nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
                )
            )
        enc_top = enc_chs[-1]
        self.enc_mid = nn.Sequential(
            ResidualConvBlock(enc_top),
            LatentAttentionBlock(enc_top),
            ResidualConvBlock(enc_top),
        )
        self.enc_norm = _group_norm(enc_top)
        self.enc_out = nn.Conv2d(enc_top, latent_channels * 2, kernel_size=3, padding=1)

        # Asymmetric decoder channel progression (slightly richer capacity for crisp synthesis)
        dec_base = _make_divisible(base_channels * decoder_mult, 8)
        dec_chs = [min(dec_base * 4, dec_base * (2**s)) for s in range(self.n_stages + 1)]
        dec_top = dec_chs[-1]
        self.dec_in = nn.Conv2d(latent_channels, dec_top, kernel_size=3, padding=1)
        self.dec_mid = nn.Sequential(
            ResidualConvBlock(dec_top),
            LatentAttentionBlock(dec_top),
            ResidualConvBlock(dec_top),
        )
        self.dec_stages = nn.ModuleList()
        for s in range(self.n_stages - 1, -1, -1):
            c_in, c_out = dec_chs[s + 1], dec_chs[s]
            self.dec_stages.append(
                nn.Sequential(
                    ResidualConvBlock(c_in),
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                    ResidualConvBlock(c_out),
                )
            )
        self.dec_tail = ResidualConvBlock(dec_chs[0])
        self.dec_norm = _group_norm(dec_chs[0])
        self.dec_out = nn.Conv2d(dec_chs[0], 3, kernel_size=3, padding=1)

        self.register_buffer("latent_shift", torch.zeros(1, latent_channels, 1, 1))
        self.register_buffer("latent_scale", torch.ones(1, latent_channels, 1, 1))

    def encode_moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_stem(x)
        for stage in self.enc_stages:
            h = stage(h)
        h = self.enc_mid(h)
        moments = self.enc_out(F.silu(self.enc_norm(h)))
        mean, logvar = torch.chunk(moments, 2, dim=1)
        logvar = torch.clamp(logvar, min=-20.0, max=4.0)
        return mean, logvar

    def encode(
        self, x: torch.Tensor, sample: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode_moments(x)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        return z, mean, logvar

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_shift.to(dtype=z.dtype, device=z.device)) * self.latent_scale.to(
            dtype=z.dtype, device=z.device
        )

    def denormalize_latent(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm / self.latent_scale.to(
            dtype=z_norm.dtype, device=z_norm.device
        ).clamp(min=1e-6) + self.latent_shift.to(dtype=z_norm.dtype, device=z_norm.device)

    def encode_normalized(self, x: torch.Tensor, sample: bool = False) -> torch.Tensor:
        z, _, _ = self.encode(x, sample=sample)
        return self.normalize_latent(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_in(z)
        h = self.dec_mid(h)
        for stage in self.dec_stages:
            h = stage(h)
        h = self.dec_tail(h)
        return torch.tanh(self.dec_out(F.silu(self.dec_norm(h))))

    def decode_normalized(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.decode(self.denormalize_latent(z_norm))

    def forward(
        self, x: torch.Tensor, sample: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, mean, logvar = self.encode(x, sample=sample)
        recon = self.decode(z)
        return recon, mean, logvar

    @torch.no_grad()
    def calibrate_latent_stats(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure channel-wise latent mean/std on real photos so Rectified Flow sees unit variance."""
        was_training = self.training
        self.eval()
        try:
            mean, _ = self.encode_moments(images)
            ch_mean = mean.mean(dim=(0, 2, 3), keepdim=True)
            ch_std = mean.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-3)
            self.latent_shift.copy_(ch_mean.to(self.latent_shift.dtype))
            self.latent_scale.copy_((1.0 / ch_std).to(self.latent_scale.dtype))
            return self.latent_shift.clone(), self.latent_scale.clone()
        finally:
            self.train(was_training)


class PatchDiscriminator(nn.Module):
    """Lightweight PatchGAN discriminator for crisp photographic micro-textures."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.net = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1, bias=False),
            _group_norm(c2),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1, bias=False),
            _group_norm(c3),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c3, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _sobel_edges(img: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3)
    c = img.shape[1]
    gx = F.conv2d(img, kx.expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(img, ky.expand(c, 1, 3, 3), padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def _local_structure_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-patch luminance/contrast/structure alignment (SSIM-like without external weights)."""

    def pool(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(t, kernel_size=5, stride=1, padding=2)

    mu_x = pool(recon)
    mu_y = pool(target)
    sigma_x = (pool(recon * recon) - mu_x * mu_x).clamp(min=0.0)
    sigma_y = (pool(target * target) - mu_y * mu_y).clamp(min=0.0)
    sigma_xy = pool(recon * target) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return (1.0 - ssim).clamp(min=0.0, max=2.0).mean()


def _fft_frequency_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalize high-frequency spectral blurring in 2D Fourier amplitude space."""
    r_fft = torch.fft.rfft2(recon.float(), norm="ortho")
    t_fft = torch.fft.rfft2(target.float(), norm="ortho")
    r_mag = torch.log1p(r_fft.abs())
    t_mag = torch.log1p(t_fft.abs())

    # Gently emphasize mid/high spatial frequencies without over-amplifying Nyquist grid noise
    h, w_half = r_mag.shape[-2], r_mag.shape[-1]
    fy = torch.fft.fftfreq(h, device=recon.device).abs().view(1, 1, h, 1)
    fx = torch.linspace(0.0, 0.5, w_half, device=recon.device).view(1, 1, 1, w_half)
    freq_weight = 1.0 + 0.75 * torch.sqrt(fx * fx + fy * fy)
    return (freq_weight * (r_mag - t_mag).abs()).mean()


class AutoencoderLoss(nn.Module):
    """Real-photo reconstruction loss combining Charbonnier, Sobel edge, 2D FFT, SSIM, and KL."""

    def __init__(
        self,
        edge_weight: float = 0.35,
        fft_weight: float = 0.25,
        ssim_weight: float = 0.25,
        kl_weight: float = 1e-5,
    ) -> None:
        super().__init__()
        self.edge_weight = edge_weight
        self.fft_weight = fft_weight
        self.ssim_weight = ssim_weight
        self.kl_weight = kl_weight

    def forward(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mean: torch.Tensor,
        logvar: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        recon_f = recon.float()
        target_f = target.float()

        charbonnier = torch.sqrt((recon_f - target_f).pow(2) + 1e-6).mean()

        edge_full = F.l1_loss(_sobel_edges(recon_f), _sobel_edges(target_f))
        if recon_f.shape[-1] >= 16 and recon_f.shape[-2] >= 16:
            r_half = F.avg_pool2d(recon_f, 2)
            t_half = F.avg_pool2d(target_f, 2)
            edge_half = F.l1_loss(_sobel_edges(r_half), _sobel_edges(t_half))
            edge_loss = 0.65 * edge_full + 0.35 * edge_half
        else:
            edge_loss = edge_full

        fft_loss = _fft_frequency_loss(recon_f, target_f)
        ssim_loss = _local_structure_loss(recon_f, target_f)
        kl_loss = -0.5 * torch.mean(1.0 + logvar.float() - mean.float().pow(2) - logvar.float().exp())

        total = (
            charbonnier
            + self.edge_weight * edge_loss
            + self.fft_weight * fft_loss
            + self.ssim_weight * ssim_loss
            + self.kl_weight * kl_loss
        )
        return {
            "loss": total,
            "pixel_loss": charbonnier,
            "edge_loss": edge_loss,
            "fft_loss": fft_loss,
            "ssim_loss": ssim_loss,
            "kl_loss": kl_loss,
        }


def compute_gan_losses(
    discriminator: PatchDiscriminator,
    real_imgs: torch.Tensor,
    fake_imgs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Hinge discriminator loss and generator adversarial loss."""
    d_real = discriminator(real_imgs.detach())
    d_fake = discriminator(fake_imgs.detach())
    d_loss = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())

    g_fake = discriminator(fake_imgs)
    g_loss = -g_fake.mean()
    return d_loss, g_loss


def compute_vae_diagnostics(recon: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    """Compute PSNR and edge retention metrics for VAE evaluation."""
    mse = float(F.mse_loss(recon.float(), target.float()).item())
    # Images are in [-1, 1], peak-to-peak range = 2.0
    psnr = 10.0 * math.log10(4.0 / max(mse, 1e-10))
    edge_mae = float(F.l1_loss(_sobel_edges(recon.float()), _sobel_edges(target.float())).item())
    return {"mse": round(mse, 6), "psnr_db": round(psnr, 2), "edge_mae": round(edge_mae, 4)}
