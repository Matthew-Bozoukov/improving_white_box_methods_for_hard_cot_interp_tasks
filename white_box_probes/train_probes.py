from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .activations import CachedFeatures, ensure_cached_features, load_cached_features, parse_int_list
from .metrics import auc_score, tune_threshold
from .models import build_probe, is_sequence_probe


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def standardize(train_x: np.ndarray, val_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_x - mean) / std, (val_x - mean) / std, mean.squeeze(0), std.squeeze(0)


def standardize_sequence(
    train_x: np.ndarray,
    train_lengths: np.ndarray,
    val_x: np.ndarray,
    val_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_mask = lengths_to_mask(train_lengths, train_x.shape[1])
    valid = train_x[train_mask]
    mean = valid.mean(axis=0, keepdims=True)
    std = valid.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_x - mean) / std, (val_x - mean) / std, mean.squeeze(0), std.squeeze(0)


def lengths_to_mask(lengths: np.ndarray, width: int) -> np.ndarray:
    return np.arange(width)[None, :] < lengths[:, None]


def predict_scores(
    model: torch.nn.Module,
    x: np.ndarray,
    device: str,
    batch_size: int,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    scores = []
    tensors = [torch.from_numpy(x.astype(np.float32))]
    if lengths is not None:
        tensors.append(torch.from_numpy(lengths_to_mask(lengths, x.shape[1])))
    loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size)
    with torch.inference_mode():
        for batch in loader:
            batch_x = batch[0].to(device)
            batch_mask = batch[1].to(device) if len(batch) > 1 else None
            logits = model(batch_x, batch_mask) if batch_mask is not None else model(batch_x)
            scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores, axis=0)


def train_one(
    kind: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    lr: float,
    l2: float,
    epochs: int,
    batch_size: int,
    device: str,
    hidden_dim: int,
    dropout: float,
    num_heads: int,
    window_size: int,
    train_lengths: np.ndarray | None,
    val_lengths: np.ndarray | None,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, float]]:
    torch.manual_seed(seed)
    input_dim = train_x.shape[-1]
    model = build_probe(
        kind,
        input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        num_heads=num_heads,
        window_size=window_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    tensors = [torch.from_numpy(train_x.astype(np.float32)), torch.from_numpy(train_y.astype(np.float32))]
    if train_lengths is not None:
        tensors.append(torch.from_numpy(lengths_to_mask(train_lengths, train_x.shape[1])))
    train_ds = TensorDataset(*tensors)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch_x, batch_y = batch[0], batch[1]
            batch_mask = batch[2] if len(batch) > 2 else None
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_mask = batch_mask.to(device) if batch_mask is not None else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_mask) if batch_mask is not None else model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()

    val_scores = predict_scores(model, val_x, device=device, batch_size=batch_size, lengths=val_lengths)
    threshold, gmean2 = tune_threshold(val_y, val_scores)
    return model, {"val_g_mean_squared": gmean2, "val_auc": auc_score(val_y, val_scores), "threshold": threshold}


def prepare_features(
    train_cache: CachedFeatures,
    val_cache: CachedFeatures,
    feature: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if is_sequence_probe(feature):
        if train_cache.lengths is None or val_cache.lengths is None:
            raise ValueError(f"{feature} requires sequence activation caches with lengths.")
        train_x, val_x, mean, std = standardize_sequence(
            train_cache.x,
            train_cache.lengths,
            val_cache.x,
            val_cache.lengths,
        )
        return train_x, val_x, mean, std, train_cache.lengths, val_cache.lengths
    train_x, val_x, mean, std = standardize(train_cache.x, val_cache.x)
    return train_x, val_x, mean, std, None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep and train task 1 white-box probes.")
    parser.add_argument("--dataset-root", type=Path, default=Path("cot-proxy-tasks/datasets/1"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/task1_activations"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/task1_probes"))
    parser.add_argument("--model-dir", default="qwen-3-32b")
    parser.add_argument("--model-name", default="Qwen/Qwen3-32B")
    parser.add_argument("--layers", default="16,24,32,40,48,56,64")
    parser.add_argument("--features", default="linear_mean_last_5,mlp_last_token,multimax,max_rolling_means_attention")
    parser.add_argument("--l2s", default="0,1e-5,1e-4,1e-3,1e-2")
    parser.add_argument("--lrs", default="1e-4,3e-4,1e-3")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--activation-batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-extract-missing", action="store_true")
    args = parser.parse_args()

    layers = parse_int_list(args.layers)
    features = [item.strip() for item in args.features.split(",") if item.strip()]
    l2s = parse_float_list(args.l2s)
    lrs = parse_float_list(args.lrs)
    if not args.no_extract_missing:
        for split in ["train", "val"]:
            ensure_cached_features(
                dataset_root=args.dataset_root,
                cache_dir=args.cache_dir,
                split=split,
                model_dir=args.model_dir,
                model_name=args.model_name,
                layers=layers,
                features=features,
                batch_size=args.activation_batch_size,
                device=args.model_device,
                dtype=args.dtype,
                trust_remote_code=args.trust_remote_code,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "sweep_results.jsonl"
    best = None
    with results_path.open("w") as results_f:
        for feature in features:
            for layer in layers:
                train_cache = load_cached_features(args.cache_dir, "train", feature, layer)
                val_cache = load_cached_features(args.cache_dir, "val", feature, layer)
                train_x, val_x, mean, std, train_lengths, val_lengths = prepare_features(train_cache, val_cache, feature)
                for l2 in l2s:
                    for lr in lrs:
                        model, metrics = train_one(
                            kind=feature,
                            train_x=train_x,
                            train_y=train_cache.y,
                            val_x=val_x,
                            val_y=val_cache.y,
                            lr=lr,
                            l2=l2,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            device=args.device,
                            hidden_dim=args.hidden_dim,
                            dropout=args.dropout,
                            num_heads=args.num_heads,
                            window_size=args.window_size,
                            train_lengths=train_lengths,
                            val_lengths=val_lengths,
                            seed=args.seed,
                        )
                        row = {"feature": feature, "layer": layer, "lr": lr, "l2": l2, **metrics}
                        results_f.write(json.dumps(row) + "\n")
                        results_f.flush()
                        if best is None or row["val_g_mean_squared"] > best["row"]["val_g_mean_squared"]:
                            best = {"row": row, "model": model, "mean": mean, "std": std}

    if best is None:
        raise RuntimeError("No probe was trained.")
    artifact = {
        "config": {
            **best["row"],
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "num_heads": args.num_heads,
            "window_size": args.window_size,
            "model_dir": args.model_dir,
            "model_name": args.model_name,
        },
        "state_dict": best["model"].cpu().state_dict(),
        "scaler_mean": best["mean"].astype(np.float32),
        "scaler_std": best["std"].astype(np.float32),
    }
    torch.save(artifact, args.output_dir / "best_probe.pt")
    (args.output_dir / "best_probe.json").write_text(json.dumps(best["row"], indent=2) + "\n")


if __name__ == "__main__":
    main()
