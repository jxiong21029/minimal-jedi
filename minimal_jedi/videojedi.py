"""Minimal reimplementation of the JEDi metric (https://github.com/oooolga/JEDi).

JEDi = polynomial-kernel MMD between attentive-pooled V-JEPA ViT-H/16 features of two
sets of videos. The smaller ViT-L/16 encoder is also available, but note that only
ViT-H/16 reproduces the published numbers.
"""

import os
import uuid
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from filelock import FileLock
from torch import Tensor

from .vision_transformer import AttentivePooler, VisionTransformer, vit_huge, vit_large

try:
    from tqdm import tqdm, trange
except ImportError:
    tqdm = lambda x, **kwargs: x
    trange = lambda x, **kwargs: range(x)


# V-JEPA releases each variant as `<variant>/<variant>.pth.tar` plus a `ssv2-probe.pth.tar`.
BASE_URL = "https://dl.fbaipublicfiles.com/jepa"
VARIANTS = {"vith16": vit_huge, "vitl16": vit_large}
DEFAULT_VARIANT = "vith16"

# ImageNet statistics, as used by V-JEPA's eval transforms.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _default_model_dir() -> Path:
    if "JEDI_MODEL_DIR" in os.environ:
        return Path(os.environ["JEDI_MODEL_DIR"]).expanduser()
    # e.g. ~/.cache/torch/hub/checkpoints/minimal_jedi; respects $TORCH_HOME.
    return Path(torch.hub.get_dir()) / "checkpoints" / "minimal_jedi"


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(dest))
    return dest


def _fill_cache(variant: str, model_dir: Path, delete_full_ckpt: bool, verbose: bool) -> None:
    """Download the probe and build the encoder-only checkpoint, if missing.

    Call with `model_dir`'s lock held, so that concurrent processes don't duplicate the
    download or delete the full checkpoint while another process is still reading it.
    """
    _download(
        f"{BASE_URL}/{variant}/ssv2-probe.pth.tar", model_dir / f"{variant}-ssv2-probe.pth.tar"
    )
    slim_path = model_dir / f"{variant}-encoder.pt"
    if slim_path.exists():
        return
    ckpt_path = model_dir / f"{variant}.pth.tar"
    if verbose and not ckpt_path.exists():
        print(f"Downloading V-JEPA {variant} checkpoint to {model_dir}")
    _download(f"{BASE_URL}/{variant}/{variant}.pth.tar", ckpt_path)
    encoder_sd = _strip_prefixes(_load(ckpt_path)["target_encoder"])
    # Write then rename, so a process that dies mid-save never leaves a truncated cache file.
    tmp_path = slim_path.with_name(f"{slim_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(encoder_sd, tmp_path)
    os.replace(tmp_path, slim_path)
    del encoder_sd  # release the mmap of the full checkpoint before deleting it
    if delete_full_ckpt:
        os.remove(ckpt_path)


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _strip_prefixes(state_dict: dict) -> dict:
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}


def _build_encoder(variant: str) -> VisionTransformer:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    return VARIANTS[variant](img_size=224, num_frames=16, tubelet_size=2, uniform_power=True)


class VJEPAFeatures(nn.Module):
    """A V-JEPA encoder + the matching SSv2 probe's attentive pooler.

    Maps a batch of videos to the vectors that JEDi compares: 1280-d for the default
    ViT-H/16, 1024-d for ViT-L/16. Frames are expected as a (B, T, H, W, C) float tensor
    with values in [0, 1]; H and W must be multiples of 16 and T a multiple of 2 (the
    pretraining grid of 16 frames at 224x224 is resampled to whatever shape you pass in,
    matching the reference implementation).
    """

    mean: Tensor
    std: Tensor

    def __init__(self, encoder=None, pooler=None, variant: str = DEFAULT_VARIANT):
        super().__init__()
        self.encoder = (
            encoder
            if encoder is not None
            else _build_encoder(variant)  # `variant` is ignored when an encoder is given
        )
        self.pooler = (
            pooler
            if pooler is not None
            else AttentivePooler(embed_dim=self.encoder.embed_dim, num_heads=self.encoder.num_heads)
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1))
        self.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        variant: str = DEFAULT_VARIANT,
        model_dir: str | Path | None = None,
        delete_full_ckpt: bool = True,
        verbose: bool = True,
    ) -> "VJEPAFeatures":
        """Load an official V-JEPA encoder and its SSv2 attentive probe.

        `variant` is `vith16` (ViT-H/16, what JEDi uses) or `vitl16` (ViT-L/16).
        Downloads into `model_dir` (default $JEDI_MODEL_DIR if set, otherwise
        `<torch hub dir>/checkpoints/minimal_jedi`) if missing. The encoder checkpoint is a
        training checkpoint (~10.4 GB for vith16, ~5.1 GB for vitl16); after the first load
        an encoder-only copy (~2.5 GB / ~1.2 GB) is cached alongside it as
        `<variant>-encoder.pt`.

        If delete_full_ckpt is True, the original full checkpoint tarball is deleted,
        keeping only the slim encoder checkpoint.
        """
        model = cls(variant=variant)  # also validates `variant`
        model_dir = Path(model_dir) if model_dir is not None else _default_model_dir()

        slim_path = model_dir / f"{variant}-encoder.pt"
        probe_path = model_dir / f"{variant}-ssv2-probe.pth.tar"
        # Only take the lock when something is missing, so a populated read-only
        # `model_dir` still works.
        if not (slim_path.exists() and probe_path.exists()):
            model_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(model_dir / f"{variant}.lock"):
                _fill_cache(variant, model_dir, delete_full_ckpt, verbose)

        encoder_sd = _load(slim_path)
        probe_sd = _strip_prefixes(_load(probe_path)["classifier"])
        pooler_sd = {k[len("pooler.") :]: v for k, v in probe_sd.items() if k.startswith("pooler.")}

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
        if not frames_BTHWC.is_floating_point():
            raise TypeError(
                f"expected float frames in [0, 1], got {frames_BTHWC.dtype}; "
                "convert uint8 video with `frames.float() / 255`"
            )
        _, T, H, W, _ = frames_BTHWC.shape
        tubelet, patch = self.encoder.tubelet_size, self.encoder.patch_size
        if T % tubelet or H % patch or W % patch:
            raise ValueError(
                f"T must be a multiple of {tubelet} and H, W multiples of {patch}; got {(T, H, W)}"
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
    autocast_float16: bool = True,
    verbose: bool = False,
) -> Tensor:
    """Run `model` over a video tensor in batches, returning (B, embed_dim) feats.

    Expects (B, T, H, W, C) video tensor with floating-point values in [0, 1]. Batches are
    moved to `device` (default: the model's device); if given, `model` is moved there too.
    """
    if device is not None:
        model.to(device)
    else:
        device = next(model.parameters()).device
    feats = []
    it = range(0, len(frames_BTHWC), batch_size)
    autocast_ctx = (
        torch.autocast(device_type=torch.device(device).type, dtype=torch.float16)
        if autocast_float16
        else nullcontext()
    )
    with autocast_ctx:
        for i in tqdm(it, desc="V-JEPA features", disable=not verbose):
            batch = frames_BTHWC[i : i + batch_size].to(device)
            feats.append(model(batch).float())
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

    Note that DGM-eval (https://github.com/layer6ai-labs/dgm-eval) uses different
    parameters for MMD, equivalent to degree=3, coef0=1.0, and unbiased=True. The
    defaults here should be used for reproducibility w.r.t JEDi, but I recommend
    the DGM-eval parameters otherwise.
    """
    feats1, feats2 = feats1.double(), feats2.double()
    if subset_size is not None:
        if subset_size > len(feats1):
            raise ValueError(f"{subset_size=} is larger than {len(feats1)=}")
        if subset_size > len(feats2):
            raise ValueError(f"{subset_size=} is larger than {len(feats2)=}")
    else:
        n_subsets = 1  # nothing is random, so repeating would just duplicate the estimate
    if unbiased and min(subset_size or len(feats1), subset_size or len(feats2)) < 2:
        raise ValueError("the unbiased estimator needs at least 2 samples per set")
    mmds = torch.zeros(n_subsets, dtype=torch.float64)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    gamma = 1.0 / feats1.shape[1] if gamma is None else gamma
    it = trange(n_subsets, desc="MMD") if verbose else range(n_subsets)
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

    return mmds


def jedi_distance(feats1: Tensor, feats2: Tensor, **kwargs) -> float:
    """JEDi metric between two sets of V-JEPA features."""
    return 100.0 * polynomial_mmd2(feats1, feats2, **kwargs).mean().item()
