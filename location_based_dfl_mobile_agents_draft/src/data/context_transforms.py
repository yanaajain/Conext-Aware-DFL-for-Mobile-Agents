"""Context-to-image transformation analogies for simulated environments.

IMPORTANT:
These transformations are analogies only. MNIST does not contain real road,
rain, fog, traffic, or GPS data. The mappings simulate shifting local data
distributions that stand in for environmental contexts in this draft.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


def _add_vertical_streak_noise(img: torch.Tensor, intensity: float = 0.15) -> torch.Tensor:
    """Add light vertical streak-like noise to mimic rain streaks."""
    noise = torch.randn_like(img) * intensity
    streak = noise * torch.linspace(0.2, 1.0, img.shape[-1]).view(1, 1, -1)
    return torch.clamp(img + streak, 0.0, 1.0)


def _partial_mask(img: torch.Tensor, mask_ratio: float = 0.2) -> torch.Tensor:
    """Mask a random horizontal band to mimic flooding occlusion."""
    _, h, w = img.shape
    band_h = max(1, int(h * mask_ratio))
    start = torch.randint(0, max(1, h - band_h + 1), (1,)).item()
    out = img.clone()
    out[:, start : start + band_h, :] *= 0.2
    return out


class ContextTransform:
    """Callable that applies an environment-specific MNIST transform."""

    def __init__(self, environment: str) -> None:
        self.environment = environment.lower()

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply the mapped transform for the configured environment."""
        env = self.environment

        if env in {"normal_traffic", "dry_visibility", "dry_conditions", "mixed_urban_traffic"}:
            return img

        if env in {"occasional_rain", "frequent_rain", "moderate_rain"}:
            return _add_vertical_streak_noise(img, intensity=0.12)

        if env in {"monsoon", "monsoon_rain", "waterlogging"}:
            noisy = _add_vertical_streak_noise(img, intensity=0.25)
            low_contrast = 0.5 + 0.5 * noisy
            return _partial_mask(low_contrast, mask_ratio=0.25)

        if env in {"fog", "reduced_visibility", "pollution_low_visibility"}:
            blurred = TF.gaussian_blur(img, kernel_size=5, sigma=1.5)
            return torch.clamp(0.4 + 0.6 * blurred, 0.0, 1.0)

        if env in {
            "office_hour_congestion",
            "dense_traffic",
            "slow_moving_traffic",
            "hitech_city_traffic",
        }:
            # Congestion is mainly represented by non-IID partitions and fewer
            # samples; apply mild noise so the transform remains non-identity.
            return torch.clamp(img + 0.03 * torch.randn_like(img), 0.0, 1.0)

        if env in {"narrow_roads", "old_city_narrow_roads"}:
            cropped = TF.center_crop(img, [24, 24])
            return TF.resize(cropped, [28, 28], antialias=True)

        if env in {"frequent_diversions", "urban_road_construction"}:
            angle = float(torch.empty(1).uniform_(-15, 15))
            return TF.affine(
                img,
                angle=angle,
                translate=[2, 2],
                scale=1.0,
                shear=0.0,
                fill=0,
            )

        return img


def get_context_transform(environment: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a callable transform for the given environmental context."""
    return ContextTransform(environment)
