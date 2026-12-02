# Minimal JEDi

A minimal reimplementation of the JEDi metric from [Beyond FVD: Enhanced
Evaluation Metrics for Video Generation Quality](https://arxiv.org/abs/2410.05203)
([oooolga/JEDi](https://github.com/oooolga/JEDi)). Depends only on torch (and filelock,
which torch already requires), and optionally tqdm. Tested to match the reference implementation up to floating-point error.

JEDi is the MMD between attention-pooled V-JEPA ViT-H/16 features of two
sets of videos. This package vendors only the components of V-JEPA from
[facebookresearch/jepa](https://github.com/facebookresearch/jepa) used in the encoder
and the SSv2 probe's attention pooler.

## Installation
```
pip install git+https://github.com/jxiong21029/minimal-jedi@v0.3.0
```

## Usage

```python
import torch
from minimal_jedi import VJEPAFeatures, extract_features, jedi_distance

model = VJEPAFeatures.from_pretrained().to("cuda")

# Expects frames: (B, T, H, W, C) float in [0, 1].
# V-JEPA ViT-H/16 was pretrained with T=16, H=224, W=224, but technically runs as long
# as T is a multiple of 2 and H/W are multiples of 16.
real = extract_features(model, real_frames, batch_size=4, verbose=True)  # (B, 1280)
fake = extract_features(model, fake_frames, batch_size=4, verbose=True)

print(jedi_distance(real, fake))
```

`from_pretrained` loads the ViT-H/16 checkpoint by default, following JEDi, but
the smaller ViT-L/16 can be used by passing `variant="vitl16"`. Note that distances from the two
encoders are not comparable. `jedi_distance` returns `100 * polynomial_mmd2(...)`. The
paper uses 5000 videos per set.

`polynomial_mmd2` defaults to `degree=2, coef0=0` with a biased estimator for MMD,
following the original JEDi implementation. Setting `degree=3, coef0=1, unbiased=True`
gives a KID-style estimator instead, which is what appears in e.g.
[DGM-eval](https://github.com/layer6ai-labs/dgm-eval) and is what I recommend for
internal evaluations.

## Checkpoints

`from_pretrained()` downloads into the specified `model_dir` (defaults to
the `JEDI_MODEL_DIR` environment variable, if set, otherwise
`<torch hub dir>/checkpoints/minimal_jedi`, i.e. `~/.cache/torch/hub/checkpoints/minimal_jedi`
unless `TORCH_HOME` is set):

| file | size | contents |
| --- | --- | --- |
| `vith16.pth.tar` | 10.4 GB | full V-JEPA training checkpoint; only `target_encoder` is used |
| `vith16-ssv2-probe.pth.tar` | 226 MB | SSv2 attentive probe; only the `pooler` half is used |
| `vitl16.pth.tar` | 5.1 GB | as above, for ViT-L/16 |
| `vitl16-ssv2-probe.pth.tar` | 145 MB | as above, for ViT-L/16 |

After the first load, the encoder weights alone (~2.5 GB for `vith16`, ~1.2 GB for
`vitl16`) are cached as `<variant>-encoder.pt` and the training tarball is deleted; later
loads use the slim copy.

## License

MIT, except `minimal_jedi/vision_transformer.py`, which is adapted from
[facebookresearch/jepa](https://github.com/facebookresearch/jepa) and is CC BY-NC 4.0. See
[LICENSE](LICENSE).
