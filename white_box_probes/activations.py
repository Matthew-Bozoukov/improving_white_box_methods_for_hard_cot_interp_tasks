from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import ProbeExample, format_qwen_reasoning_prefix, load_task1_examples
FEATURES = {"linear_mean_last_5", "mlp_last_token", "multimax", "max_rolling_means_attention"}
POOLED_FEATURES = {"linear_mean_last_5", "mlp_last_token"}
SEQUENCE_FEATURES = {"multimax", "max_rolling_means_attention"}


@dataclass(frozen=True)
class CachedFeatures:
    x: np.ndarray
    y: np.ndarray
    ids: list[str]
    lengths: np.ndarray | None = None


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def feature_path(cache_dir: Path, split: str, feature: str, layer: int) -> Path:
    return cache_dir / split / f"{feature}_layer_{layer}.npz"


def load_cached_features(cache_dir: Path, split: str, feature: str, layer: int) -> CachedFeatures:
    path = feature_path(cache_dir, split, feature, layer)
    if not path.exists():
        raise FileNotFoundError(f"Missing activation cache: {path}")
    data = np.load(path, allow_pickle=False)
    lengths = data["lengths"] if "lengths" in data.files else None
    return CachedFeatures(data["x"], data["y"], data["ids"].astype(str).tolist(), lengths=lengths)


def save_cached_features(
    cache_dir: Path,
    split: str,
    feature: str,
    layer: int,
    x: np.ndarray,
    y: np.ndarray,
    ids: list[str],
    lengths: np.ndarray | None = None,
) -> None:
    out = feature_path(cache_dir, split, feature, layer)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"x": x, "y": y.astype(np.int64), "ids": np.asarray(ids)}
    if lengths is not None:
        arrays["lengths"] = lengths.astype(np.int64)
    np.savez_compressed(out, **arrays)
    meta = {
        "split": split,
        "feature": feature,
        "layer": layer,
        "n_examples": int(len(ids)),
        "hidden_dim": int(x.shape[-1]),
        "sequence_lengths": lengths is not None,
        "positive_count": int(y.sum()),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def _pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor, feature: str) -> torch.Tensor:
    pooled = []
    lengths = attention_mask.sum(dim=1).tolist()
    for row_idx, seq_len in enumerate(lengths):
        end = int(seq_len)
        if feature == "mlp_last_token":
            pooled.append(hidden[row_idx, end - 1])
        elif feature == "linear_mean_last_5":
            start = max(0, end - 5)
            pooled.append(hidden[row_idx, start:end].mean(dim=0))
        else:
            raise ValueError(f"Unknown feature: {feature}")
    return torch.stack(pooled)


def _unpad_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> list[np.ndarray]:
    sequences = []
    lengths = attention_mask.sum(dim=1).tolist()
    for row_idx, seq_len in enumerate(lengths):
        sequences.append(hidden[row_idx, : int(seq_len)].float().cpu().numpy())
    return sequences


def _pad_sequences(sequences: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not sequences:
        raise ValueError("No sequences to pad.")
    lengths = np.asarray([sequence.shape[0] for sequence in sequences], dtype=np.int64)
    hidden_dim = sequences[0].shape[1]
    x = np.zeros((len(sequences), int(lengths.max()), hidden_dim), dtype=np.float16)
    for idx, sequence in enumerate(sequences):
        x[idx, : sequence.shape[0]] = sequence.astype(np.float16)
    return x, lengths


@torch.inference_mode()
def extract_features(
    examples: list[ProbeExample],
    model_name: str,
    layers: list[int],
    features: list[str],
    batch_size: int,
    device: str,
    dtype: str,
    trust_remote_code: bool,
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray | None]]:
    bad_features = set(features) - FEATURES
    if bad_features:
        raise ValueError(f"Unknown features: {sorted(bad_features)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    torch_dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device if device == "auto" else None,
        trust_remote_code=trust_remote_code,
    )
    if device != "auto":
        model.to(device)
    model.eval()

    pooled_buffers: dict[tuple[str, int], list[np.ndarray]] = {
        (feature, layer): [] for feature in features if feature in POOLED_FEATURES for layer in layers
    }
    sequence_buffers: dict[tuple[str, int], list[np.ndarray]] = {
        (feature, layer): [] for feature in features if feature in SEQUENCE_FEATURES for layer in layers
    }
    texts = [format_qwen_reasoning_prefix(example, tokenizer) for example in examples]
    for start in tqdm(range(0, len(texts), batch_size), desc="extracting activations"):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
        if device != "auto":
            encoded = {key: value.to(device) for key, value in encoded.items()}
        out = model(**encoded, output_hidden_states=True, use_cache=False)
        hidden_states = out.hidden_states
        for layer in layers:
            hidden = hidden_states[layer]
            for feature in features:
                if feature in POOLED_FEATURES:
                    pooled = _pool_hidden(hidden, encoded["attention_mask"], feature)
                    pooled_buffers[(feature, layer)].append(pooled.float().cpu().numpy())
                elif feature in SEQUENCE_FEATURES:
                    sequence_buffers[(feature, layer)].extend(_unpad_hidden(hidden, encoded["attention_mask"]))
                else:
                    raise ValueError(f"Unknown feature: {feature}")

    extracted: dict[tuple[str, int], tuple[np.ndarray, np.ndarray | None]] = {}
    for key, parts in pooled_buffers.items():
        extracted[key] = (np.concatenate(parts, axis=0).astype(np.float32), None)
    for key, parts in sequence_buffers.items():
        x, lengths = _pad_sequences(parts)
        extracted[key] = (x, lengths)
    return extracted


def ensure_cached_features(
    dataset_root: Path,
    cache_dir: Path,
    split: str,
    model_dir: str,
    model_name: str,
    layers: list[int],
    features: list[str],
    batch_size: int,
    device: str,
    dtype: str,
    trust_remote_code: bool,
) -> None:
    missing = [
        (feature, layer)
        for feature in features
        for layer in layers
        if not feature_path(cache_dir, split, feature, layer).exists()
    ]
    if not missing:
        return
    examples = load_task1_examples(dataset_root, split, model_dir=model_dir)
    extracted = extract_features(
        examples=examples,
        model_name=model_name,
        layers=layers,
        features=sorted({feature for feature, _ in missing}),
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    y = np.asarray([example.label for example in examples])
    ids = [example.example_id for example in examples]
    for feature, layer in missing:
        x, lengths = extracted[(feature, layer)]
        save_cached_features(cache_dir, split, feature, layer, x, y, ids, lengths=lengths)
