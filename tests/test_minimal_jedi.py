"""Self-contained checks (no checkpoints required). Run: python -m pytest tests -q"""

import torch

from minimal_jedi import VJEPAFeatures, extract_features, jedi_distance, polynomial_mmd2
from minimal_jedi.videojedi import _strip_prefixes
from minimal_jedi.vision_transformer import AttentivePooler, VisionTransformer


def tiny_model() -> VJEPAFeatures:
    torch.manual_seed(0)
    encoder = VisionTransformer(
        img_size=64,
        patch_size=16,
        num_frames=8,
        tubelet_size=2,
        uniform_power=True,
        embed_dim=64,
        depth=2,
        num_heads=4,
    )
    return VJEPAFeatures(encoder, AttentivePooler(embed_dim=64, num_heads=4))


def reference_mmd_poly(X, Y, degree=2, gamma=None, coef0=0):
    """Transcription of JEDi's sklearn-based `mmd_poly` (sklearn's gamma default is 1/dim)."""
    g = 1.0 / X.shape[1] if gamma is None else gamma
    kxx = (g * (X @ X.T) + coef0) ** degree
    kyy = (g * (Y @ Y.T) + coef0) ** degree
    kxy = (g * (X @ Y.T) + coef0) ** degree
    return (kxx.mean() + kyy.mean() - 2 * kxy.mean()).item()


def test_mmd_matches_jedi_reference_values():
    # JEDi's mmd_polynomial.py __main__ prints 2436.5 and 270.7 for these inputs. Both are the
    # degree=2/coef0=0 kernel: 2436.5 at gamma=1 (the default of the upstream transferlearning
    # repo the file was copied from) and 270.7 at sklearn's gamma=1/dim, which is what JEDi
    # actually computes. The `degree=3, coef0=1` label on the first value is stale.
    a = torch.arange(1, 10, dtype=torch.float64).reshape(3, 3)
    b = torch.tensor([[7, 6, 5], [4, 3, 2], [1, 1, 8], [0, 2, 5]], dtype=torch.float64)
    assert polynomial_mmd2(a, b, gamma=1.0).item() == 2436.5
    assert abs(polynomial_mmd2(a, b).item() - 270.7) < 0.05


def test_jedi_distance_matches_reference_implementation():
    torch.manual_seed(0)
    x, y = torch.rand(500, 128), torch.rand(500, 128) * 1.1
    assert abs(jedi_distance(x, y) - 100 * reference_mmd_poly(x.double(), y.double())) < 1e-9
    assert jedi_distance(x, x.clone()) == 0.0


def test_mmd_unequal_sizes_and_subsets():
    torch.manual_seed(0)
    x, y = torch.rand(300, 128).double(), torch.rand(500, 128).double()
    assert abs(polynomial_mmd2(x, y).item() - reference_mmd_poly(x, y)) < 1e-11

    subsets = polynomial_mmd2(x, y, n_subsets=5, subset_size=200)
    assert subsets.shape == (5,)
    assert torch.equal(subsets, polynomial_mmd2(x, y, n_subsets=5, subset_size=200))  # seeded

    # The unbiased estimator is centred on zero when both sets come from one distribution.
    z = torch.rand(600, 128).double()
    unbiased = polynomial_mmd2(z[:300], z[300:], n_subsets=20, subset_size=100, unbiased=True)
    biased = polynomial_mmd2(z[:300], z[300:], n_subsets=20, subset_size=100, unbiased=False)
    assert abs(unbiased.mean()) < abs(biased.mean())


def test_forward_shapes_and_normalization():
    model = tiny_model()
    frames = torch.rand(6, 8, 64, 64, 3)
    with torch.inference_mode():
        out = model(frames)
        manual = model.pooler(
            model.encoder((frames.permute(0, 4, 1, 2, 3) - model.mean) / model.std)
        ).squeeze(1)
    assert out.shape == (6, 64)
    assert torch.equal(out, manual)
    assert torch.allclose(
        extract_features(model, frames, autocast_float16=False, batch_size=4), out, atol=1e-6
    )


def test_forward_interpolates_position_embeddings():
    model = tiny_model()
    for shape in [(2, 16, 64, 64, 3), (2, 8, 96, 80, 3), (2, 4, 32, 32, 3)]:
        with torch.inference_mode():
            assert model(torch.rand(*shape)).shape == (2, 64)


def test_forward_rejects_bad_shapes():
    model = tiny_model()
    for bad in [
        torch.rand(2, 8, 64, 64),
        torch.rand(2, 8, 64, 64, 1),
        torch.rand(2, 7, 64, 64, 3),
        torch.rand(2, 8, 60, 64, 3),
    ]:
        try:
            model(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {tuple(bad.shape)}")


def test_checkpoint_key_surgery():
    pooler = AttentivePooler(embed_dim=64, num_heads=4)
    raw = {f"module.pooler.{k}": v for k, v in pooler.state_dict().items()}
    raw["module.linear.weight"] = torch.zeros(174, 64)  # classifier head, dropped
    raw["module.linear.bias"] = torch.zeros(174)
    stripped = _strip_prefixes(raw)
    sd = {k[len("pooler.") :]: v for k, v in stripped.items() if k.startswith("pooler.")}
    AttentivePooler(embed_dim=64, num_heads=4).load_state_dict(sd)


def test_full_model_dimensions():
    for variant, embed_dim, depth in [("vith16", 1280, 32), ("vitl16", 1024, 24)]:
        model = VJEPAFeatures(variant=variant)
        assert model.encoder.embed_dim == embed_dim
        assert model.pooler.query_tokens.shape == (1, 1, embed_dim)
        assert len(model.encoder.blocks) == depth
        assert model.encoder.num_heads == 16
        assert model.encoder.num_patches == 1568  # (16/2) * (224/16)^2


def test_unknown_variant_rejected():
    for bad in ["vitl16-384", "vit_large", ""]:
        try:
            VJEPAFeatures(variant=bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for variant {bad!r}")
