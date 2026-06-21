from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .activations import ensure_cached_features, load_cached_features
from .metrics import auc_score, g_mean_squared
from .models import build_probe, is_sequence_probe
from .train_probes import lengths_to_mask


def evaluate(args: argparse.Namespace) -> dict[str, float | int | str]:
    artifact = torch.load(args.probe, map_location=args.device, weights_only=False)
    config = artifact["config"]
    feature = config["feature"]
    layer = int(config["layer"])
    if not args.no_extract_missing:
        ensure_cached_features(
            dataset_root=args.dataset_root,
            cache_dir=args.cache_dir,
            split=args.split,
            model_dir=args.model_dir or config.get("model_dir", "qwen-3-32b"),
            model_name=args.model_name or config.get("model_name", "Qwen/Qwen3-32B"),
            layers=[layer],
            features=[feature],
            batch_size=args.activation_batch_size,
            device=args.model_device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )

    cache = load_cached_features(args.cache_dir, args.split, feature, layer)
    x, y, ids = cache.x, cache.y, cache.ids
    mean = artifact["scaler_mean"]
    std = artifact["scaler_std"]
    x = (x - mean) / std

    model = build_probe(
        feature,
        x.shape[-1],
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
        num_heads=int(config.get("num_heads", 10)),
        window_size=int(config.get("window_size", 10)),
    )
    model.load_state_dict(artifact["state_dict"])
    model.to(args.device)
    model.eval()
    scores = []
    with torch.inference_mode():
        mask = None
        if is_sequence_probe(feature):
            if cache.lengths is None:
                raise ValueError(f"{feature} requires sequence activation caches with lengths.")
            mask = lengths_to_mask(cache.lengths, x.shape[1])
        for start in range(0, len(x), args.batch_size):
            batch = torch.from_numpy(x[start : start + args.batch_size].astype(np.float32)).to(args.device)
            batch_mask = None
            if mask is not None:
                batch_mask = torch.from_numpy(mask[start : start + args.batch_size]).to(args.device)
            logits = model(batch, batch_mask) if batch_mask is not None else model(batch)
            scores.append(torch.sigmoid(logits).cpu().numpy())
    scores_np = np.concatenate(scores, axis=0)
    threshold = float(config["threshold"])
    predictions = (scores_np >= threshold).astype(int)
    result = {
        "split": args.split,
        "probe": str(args.probe),
        "feature": feature,
        "layer": layer,
        "threshold": threshold,
        "n_examples": int(len(y)),
        "positive_count": int(y.sum()),
        "predicted_positive_count": int(predictions.sum()),
        "g_mean_squared": g_mean_squared(y, scores_np, threshold),
        "auc": auc_score(y, scores_np),
    }
    if args.predictions_out:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"id": example_id, "label": int(label), "score": float(score), "prediction": int(pred)}
            for example_id, label, score, pred in zip(ids, y, scores_np, predictions, strict=True)
        ]
        args.predictions_out.write_text(json.dumps(rows, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the best task 1 probe on ID or OOD test splits.")
    parser.add_argument("--probe", type=Path, default=Path("artifacts/task1_probes/best_probe.pt"))
    parser.add_argument("--dataset-root", type=Path, default=Path("cot-proxy-tasks/datasets/1"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/task1_activations"))
    parser.add_argument("--split", choices=["test", "ood_test"], default="test")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--activation-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-extract-missing", action="store_true")
    parser.add_argument("--predictions-out", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
