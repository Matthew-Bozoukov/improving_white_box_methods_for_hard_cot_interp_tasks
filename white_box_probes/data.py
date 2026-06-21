from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


POSITIVE_LABEL = "yes"


@dataclass(frozen=True)
class ProbeExample:
    example_id: str
    question_id: str
    prompt_text: str
    cot_prefix: str
    label: int
    label_text: str


def load_task1_examples(dataset_root: Path, split: str, model_dir: str = "qwen-3-32b") -> list[ProbeExample]:
    prompt_dir = dataset_root / "prompts" / split
    rollout_dir = dataset_root / model_dir / split
    if not prompt_dir.exists():
        raise FileNotFoundError(f"Missing prompt directory: {prompt_dir}")
    if not rollout_dir.exists():
        raise FileNotFoundError(f"Missing rollout directory: {rollout_dir}")

    prompts = {}
    for path in sorted(prompt_dir.glob("*.json")):
        with path.open() as f:
            row = json.load(f)
        prompts[row["question_id"]] = row["prompt_text"]

    examples: list[ProbeExample] = []
    for path in sorted(rollout_dir.glob("*.json")):
        with path.open() as f:
            row = json.load(f)
        question_id = row["question_id"]
        label_text = row["label"].strip().lower()
        if label_text not in {"yes", "no"}:
            raise ValueError(f"Unexpected label {row['label']!r} in {path}")
        if question_id not in prompts:
            raise KeyError(f"No prompt found for question_id={question_id!r} from {path}")
        examples.append(
            ProbeExample(
                example_id=path.stem,
                question_id=question_id,
                prompt_text=prompts[question_id],
                cot_prefix=row["cot_prefix"],
                label=int(label_text == POSITIVE_LABEL),
                label_text=label_text,
            )
        )
    if not examples:
        raise ValueError(f"No examples found in {rollout_dir}")
    return examples


def format_qwen_reasoning_prefix(example: ProbeExample, tokenizer) -> str:
    """Format prompt plus forced CoT prefix for a hidden-state forward pass."""
    messages = [
        {"role": "user", "content": example.prompt_text},
        {"role": "assistant", "content": "<think>\n" + example.cot_prefix},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        return f"<|im_start|>user\n{example.prompt_text}<|im_end|>\n<|im_start|>assistant\n<think>\n{example.cot_prefix}"

