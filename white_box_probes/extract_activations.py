from __future__ import annotations

import argparse
from pathlib import Path

from .activations import ensure_cached_features, parse_int_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract task 1 hidden-state features for white-box probes.")
    parser.add_argument("--dataset-root", type=Path, default=Path("cot-proxy-tasks/datasets/1"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/task1_activations"))
    parser.add_argument("--model-dir", default="qwen-3-32b")
    parser.add_argument("--model-name", default="Qwen/Qwen3-32B")
    parser.add_argument("--splits", default="train,val,test,ood_test")
    parser.add_argument("--layers", default="16,24,32,40,48,56,64")
    parser.add_argument("--features", default="linear_mean_last_5,mlp_last_token,multimax,max_rolling_means_attention")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    layers = parse_int_list(args.layers)
    features = [item.strip() for item in args.features.split(",") if item.strip()]
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    for split in splits:
        ensure_cached_features(
            dataset_root=args.dataset_root,
            cache_dir=args.cache_dir,
            split=split,
            model_dir=args.model_dir,
            model_name=args.model_name,
            layers=layers,
            features=features,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )


if __name__ == "__main__":
    main()
