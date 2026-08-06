"""Minimal reimplementation of the JEDi metric (https://github.com/oooolga/JEDi).

JEDi = polynomial-kernel MMD between attentive-pooled V-JEPA ViT-H/16 features of two
sets of videos.
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
import tqdm
from torch import Tensor

from .vision_transformer import AttentivePooler, vit_huge

ENCODER_URL = "https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar"
PROBE_URL = "https://dl.fbaipublicfiles.com/jepa/vith16/ssv2-probe.pth.tar"

# ImageNet statistics, as used by V-JEPA's eval transforms.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _default_model_dir() -> Path:
    return Path(os.environ.get("JEDI_MODEL_DIR", "./checkpoints")).expanduser()


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(dest))
    return dest


def _load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 — training checkpoints carry non-tensor bookkeeping
        return torch.load(path, map_location="cpu", weights_only=False)


def _strip_prefixes(state_dict: dict) -> dict:
    return {
        k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()
    }


class VJEPAFeatures(nn.Module):
    """V-JEPA ViT-H/16 encoder + the SSv2 probe's attentive pooler.

    Maps a batch of videos to the 1280-d vectors that JEDi compares. Frames are expected
    as a (B, T, H, W, C) float tensor with values in [0, 1]; H and W must be multiples of
    16 and T a multiple of 2 (the pretraining grid of 16 frames at 224x224 is resampled
    to whatever shape you pass in, matching the reference implementation).
    """

    mean: Tensor
    std: Tensor

    def __init__(self, encoder=None, pooler=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else vit_huge(
            img_size=224, num_frames=16, tubelet_size=2, uniform_power=True
        )
        self.pooler = pooler if pooler is not None else AttentivePooler(
            embed_dim=self.encoder.embed_dim, num_heads=self.encoder.num_heads
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1))
        self.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, model_dir: str | Path | None = None) -> "VJEPAFeatures":
        """Load the official V-JEPA ViT-H/16 encoder and SSv2 attentive probe.

        Downloads into `model_dir` (default `./checkpoints`, or $JEDI_MODEL_DIR) if
        missing. The encoder checkpoint is a ~10.4 GB training checkpoint; after the
        first load an encoder-only copy (~2.5 GB) is cached alongside it as
        `vith16-encoder.pt`, and the original tarball can then be deleted.
        """
        model_dir = Path(model_dir) if model_dir is not None else _default_model_dir()

        slim_path = model_dir / "vith16-encoder.pt"
        if slim_path.exists():
            encoder_sd = _load(slim_path)
        else:
            full_path = _download(ENCODER_URL, model_dir / "vith16.pth.tar")
            encoder_sd = _strip_prefixes(_load(full_path)["target_encoder"])
            torch.save(encoder_sd, slim_path)

        probe_path = _download(PROBE_URL, model_dir / "ssv2-probe.pth.tar")
        probe_sd = _strip_prefixes(_load(probe_path)["classifier"])
        pooler_sd = {
            k[len("pooler.") :]: v for k, v in probe_sd.items() if k.startswith("pooler.")
        }

        model = cls()
        # pos_embed is regenerated analytically and depends on input size, so ignore
        # whatever the checkpoint carries for it.
        encoder_sd.pop("pos_embed", None)
        missing, unexpected = model.encoder.load_state_dict(encoder_sd, strict=False)
        if unexpected or missing != ["pos_embed"]:
            raise RuntimeError(f"unexpected encoder checkpoint: {missing=}, {unexpected=}")
        model.pooler.load_state_dict(pooler_sd)
        return model

    def forward(self, frames_BTHWC: Tensor) -> Tensor:
        if frames_BTHWC.ndim != 5 or frames_BTHWC.shape[-1] != 3:
            raise ValueError(f"expected (B, T, H, W, 3), got {tuple(frames_BTHWC.shape)}")
        _, T, H, W, _ = frames_BTHWC.shape
        tubelet, patch = self.encoder.tubelet_size, self.encoder.patch_size
        if T % tubelet or H % patch or W % patch:
            raise ValueError(
                f"T must be a multiple of {tubelet} and H, W multiples of {patch}; "
                f"got {(T, H, W)}"
            )

        x = frames_BTHWC.permute(0, 4, 1, 2, 3).to(self.mean.dtype)  # (B, C, T, H, W)
        x = (x - self.mean) / self.std
        return self.pooler(self.encoder(x)).squeeze(1)


@torch.inference_mode()
def extract_features(
    model: VJEPAFeatures,
    frames_BTHWC: Tensor,
    batch_size: int = 4,
    device: torch.device | str | None = None,
    verbose: bool = False,
) -> Tensor:
    """Run `model` over a video tensor in batches, returning (B, 1280) features on CPU."""
    device = device if device is not None else next(model.parameters()).device
    feats = []
    it = range(0, len(frames_BTHWC), batch_size)
    for i in tqdm.tqdm(it, desc="V-JEPA features", disable=not verbose):
        batch = frames_BTHWC[i : i + batch_size].to(device)
        feats.append(model(batch).float().cpu())
    return torch.cat(feats)


def polynomial_mmd2(
    feats1: Tensor,
    feats2: Tensor,
    n_subsets: int = 1,
    subset_size: int | None = None,
    gamma: float | None = None,
    coef0: float = 0.0,
    degree: int = 2,
    seed: int = 0,
    unbiased: bool = False,
    verbose: bool = False,
) -> Tensor:
    """MMD^2 under the polynomial kernel k(x, y) = (gamma <x, y> + coef0)^degree.

    Returns one estimate per subset. With the default `subset_size=None` every feature is
    used and a single estimate is returned; otherwise `n_subsets` estimates are computed
    over random subsets of that size, drawn without replacement from each set.

    Defaults match JEDi's `mmd_poly`: degree 2, coef0 0, gamma 1/dim, biased estimator,
    all features.
    """
    feats1, feats2 = feats1.double(), feats2.double()
    if subset_size is not None:
        if subset_size > len(feats1):
            raise ValueError(f"{subset_size=} is larger than {len(feats1)=}")
        if subset_size > len(feats2):
            raise ValueError(f"{subset_size=} is larger than {len(feats2)=}")
    else:
        n_subsets = 1  # nothing is random, so repeating would just duplicate the estimate
    mmds = torch.zeros(n_subsets, dtype=torch.float64)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    gamma = 1.0 / feats1.shape[1] if gamma is None else gamma
    it = tqdm.trange(n_subsets, desc="MMD") if verbose else range(n_subsets)
    for i in it:
        if subset_size is None:
            x, y = feats1, feats2
        else:
            x = feats1[torch.randperm(len(feats1), generator=rng)[:subset_size]]
            y = feats2[torch.randperm(len(feats2), generator=rng)[:subset_size]]
        n, m = len(x), len(y)
        k_xx = (gamma * (x @ x.T) + coef0) ** degree
        k_yy = (gamma * (y @ y.T) + coef0) ** degree
        k_xy = (gamma * (x @ y.T) + coef0) ** degree

        if unbiased:
            # Sum over j != i
            kt_xx_sum = k_xx.sum() - k_xx.diagonal().sum()
            kt_yy_sum = k_yy.sum() - k_yy.diagonal().sum()
            mmd2 = kt_xx_sum / (n * (n - 1)) + kt_yy_sum / (m * (m - 1)) - 2 * k_xy.mean()
        else:
            mmd2 = k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()

        mmds[i] = mmd2
        if isinstance(it, tqdm.tqdm):
            it.set_postfix({"mean": mmds[: i + 1].mean().item()})

    return mmds


def jedi_distance(feats1: Tensor, feats2: Tensor, **kwargs) -> float:
    """JEDi metric between two sets of V-JEPA features: 100 * polynomial MMD^2."""
    return 100.0 * polynomial_mmd2(feats1, feats2, **kwargs).mean().item()
