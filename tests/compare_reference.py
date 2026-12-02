"""Compare minimal_jedi against the reference JEDi implementation (needs CUDA, torchvision,
the `videojedi` reference package and its checkpoints). Not a pytest test; run directly:

    python tests/compare_reference.py VIDEO [VIDEO ...] MODEL_DIR
"""

import sys

import torch
import torch.nn.functional as F
from torchvision.io import read_video


def fake_loader(paths, start=0, length=16, channels_last=True):
    for path in paths:
        video_THWC, _, _ = read_video(
            path, start_pts=start / 60, end_pts=(start + length - 1) / 60, pts_unit="sec"
        )
        video_THWC = F.interpolate(video_THWC.movedim(-1, -3), (224, 224)).movedim(-3, -1)
        assert video_THWC.shape == (length, 224, 224, 3)
        video_BTHWC = video_THWC.float().div(255.0).unsqueeze(0)
        if not channels_last:
            yield video_BTHWC.movedim(-1, -3), None
        else:
            yield video_BTHWC, None


def reference_features(paths, model_dir):
    from videojedi import JEDiMetric

    jedi = JEDiMetric(model_dir=model_dir)
    jedi.load_features(
        fake_loader(paths, start=0, channels_last=False),
        fake_loader(paths, start=16, channels_last=False),
    )
    return (
        torch.from_numpy(jedi.train_features).cuda(),
        torch.from_numpy(jedi.test_features).cuda(),
        jedi.compute_metric(),
    )


def minimal_jedi_features(paths, model_dir):
    from minimal_jedi import VJEPAFeatures, extract_features, jedi_distance

    vjepa = VJEPAFeatures.from_pretrained(model_dir=model_dir).cuda()
    train_features = []
    test_features = []
    for batch, _ in fake_loader(paths, start=0, length=32):
        train_feats = extract_features(vjepa, batch[:, :16].cuda())
        test_feats = extract_features(vjepa, batch[:, 16:].cuda())
        train_features.append(train_feats)
        test_features.append(test_feats)
    train_features = torch.cat(train_features, dim=0)
    test_features = torch.cat(test_features, dim=0)
    return train_features, test_features, jedi_distance(train_features, test_features)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Paths to video files")
    parser.add_argument("model_dir", help="Path to the model directory")
    args = parser.parse_args()

    ref_train, _, ref_metric = reference_features(args.paths, args.model_dir)
    our_train, _, our_metric = minimal_jedi_features(args.paths, args.model_dir)

    cos_sim = F.cosine_similarity(ref_train, our_train, dim=1).mean().item()
    feat_error = (ref_train - our_train).abs().max().item()
    metric_error = abs(float(ref_metric) - our_metric)
    print(f"{cos_sim=:.5f}, {feat_error=:.2e}, {metric_error=:.2e}")
    if cos_sim < 0.99 or feat_error > 1e-3 or metric_error > 1e-2:
        sys.exit("FAIL: minimal_jedi does not match the reference implementation")
    print("OK")


if __name__ == "__main__":
    main()
