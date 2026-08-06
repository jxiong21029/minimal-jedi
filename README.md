# minimal_jedi

A minimal reimplementation of the **JEDi** metric from [Beyond FVD: Enhanced Evaluation
Metrics for Video Generation Quality](https://arxiv.org/abs/2410.05203)
([oooolga/JEDi](https://github.com/oooolga/JEDi)).

JEDi is the polynomial-kernel MMD between attentive-pooled V-JEPA ViT-H/16 features of two
sets of videos (ViT-L/16 is supported too). This package vendors just enough of
[facebookresearch/jepa](https://github.com/facebookresearch/jepa) to run the frozen encoder
and the SSv2 probe's attentive pooler. Dependencies: `torch`, `tqdm` (`torchvision` is
declared but not currently imported).

Unlike the reference implementation there is no video loading or dataloader handling — you
hand it frames directly.

## Usage

```python
import torch
from minimal_jedi import VJEPAFeatures, extract_features, jedi_distance

model = VJEPAFeatures.from_pretrained().to("cuda")

# frames: (B, T, H, W, C) float in [0, 1]; T a multiple of 2, H/W multiples of 16.
real = extract_features(model, real_frames, batch_size=4, verbose=True)   # (B, 1280)
fake = extract_features(model, fake_frames, batch_size=4, verbose=True)

print(jedi_distance(real, fake))
```

`from_pretrained` takes a variant: `"vith16"` (ViT-H/16, 1280-d, the default and what JEDi
itself uses) or `"vitl16"` (ViT-L/16, 1024-d, ~half the parameters and ~half the download).

```python
model = VJEPAFeatures.from_pretrained("vitl16").to("cuda")   # features are (B, 1024)
```

Distances from the two encoders are on different scales and are not comparable; pick one
and use it for both sets. Only `vith16` reproduces the numbers in the paper.

`jedi_distance` returns `100 * polynomial_mmd2(...)`, matching JEDi's `compute_metric()`.
The paper uses 5000 videos per set.

For bootstrap-style error bars, call the MMD directly:

```python
from minimal_jedi import polynomial_mmd2

mmds = polynomial_mmd2(real, fake, n_subsets=50, subset_size=1000)
print(100 * mmds.mean(), 100 * mmds.std())
```

`polynomial_mmd2` also exposes `degree`, `coef0`, `gamma`, and `unbiased`. The defaults
(`degree=2, coef0=0, gamma=1/dim`, biased, all features) reproduce JEDi; setting
`degree=3, coef0=1, unbiased=True` gives the KID-style estimator instead. Everything is
computed in float64 regardless of input dtype, since MMD is a small difference of large
kernel means.

## Checkpoints

`from_pretrained()` downloads into `./checkpoints` (override with the `model_dir` argument
or the `JEDI_MODEL_DIR` environment variable):

| file | size | contents |
| --- | --- | --- |
| `vith16.pth.tar` | **10.4 GB** | full V-JEPA training checkpoint; only `target_encoder` is used |
| `vith16-ssv2-probe.pth.tar` | 226 MB | SSv2 attentive probe; only the `pooler` half is used |
| `vitl16.pth.tar` | **5.1 GB** | as above, for ViT-L/16 |
| `vitl16-ssv2-probe.pth.tar` | 145 MB | as above, for ViT-L/16 |

After the first load, the encoder weights alone (~2.5 GB for `vith16`, ~1.2 GB for
`vitl16`) are cached as `<variant>-encoder.pt` and the training tarball is deleted; later
loads use the slim copy. Loading the tarball needs enough free RAM for a full read if it
cannot be memory-mapped.

## Notes on fidelity to the reference

- **Preprocessing.** Only ImageNet mean/std normalization is applied, as in JEDi's
  `VJEPA.get_feats`. No resizing or cropping: the model's 3D sin-cos position embeddings
  (built for 16 frames at 224×224) are trilinearly resampled to whatever `T, H, W` you
  pass, so e.g. 32×240×320 clips work directly.
- **Aggregation.** JEDi wraps the encoder in `ClipAggregation` with one clip and one view,
  which reduces to a plain encoder forward pass; that wrapper is dropped here.
- **Attentive pooler.** Upstream's `CrossAttention` declares a `proj` linear layer but
  never applies it in `forward`. The released probe was trained that way, so the layer is
  kept (so the checkpoint loads) and likewise left unapplied — applying it changes the
  features.
- **Features.** JEDi uses the *finetuned* path: `classifier.pooler(tokens).squeeze(1)`,
  giving 1280-d vectors. The unfinetuned alternative (mean over tokens) is not implemented.
- **MMD.** JEDi's `mmd_poly` calls sklearn's `polynomial_kernel` with `gamma=None`, which
  defaults to `1/n_features`. Reproduced exactly.

## Verification

`tests/test_minimal_jedi.py` runs without any checkpoint. It checks the MMD against JEDi's
own published reference values and against a direct transcription of their sklearn code,
and covers shape handling, position-embedding interpolation, batching, and checkpoint key
surgery.

The vendored model was separately checked against `facebookresearch/jepa` with random
weights: identical `state_dict` keys and shapes for `vit_huge` and the pooler, bit-identical
position embeddings, and bit-identical forward outputs at both native and interpolated
input sizes. `vit_large` shares that code path and differs only in width/depth; its released
SSv2 probe was checked to carry the same keys and to load into the 1024-d pooler.

```bash
python -m pytest tests -q
```
