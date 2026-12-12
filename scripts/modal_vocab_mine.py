"""Mine unmapped ingredient strings from 100k English recipes on Modal.

Run:
    modal run --profile udhayj-work scripts/modal_vocab_mine.py --limit 100000
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

app = modal.App("chefai-vocab-mine")
volume = modal.Volume.from_name("chefai-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0.0,<4.0.0",
        "huggingface_hub>=0.26.0",
        "pandas>=2.2.0",
    )
    .env({"HF_HOME": "/vol/hf_cache"})
    .add_local_dir("src/chefai", remote_path="/root/chefai")
)


def _parse_all_recipes_input(text: str) -> tuple[str, list[str], list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "", [], []
    title = lines[0]
    mode = None
    ingredients: list[str] = []
    directions: list[str] = []
    for line in lines[1:]:
        low = line.lower()
        if low.startswith("ingredients:"):
            mode = "ing"
            continue
        if low.startswith("directions:") or low.startswith("instructions:"):
            mode = "dir"
            continue
        cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
        if not cleaned:
            continue
        if mode == "ing":
            ingredients.append(cleaned)
        elif mode == "dir":
            directions.append(cleaned)
    return title, ingredients, directions


@app.function(
    image=image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    cpu=4,
    memory=8192,
    timeout=900,
    retries=0,
)
def mine_vocab(limit: int = 100_000) -> dict:
    from datasets import load_dataset

    from chefai.data.ingredients import canonicalize_all

    # Check feyninc/recipes schema quickly first
    feyn_sample = None
    try:
        ds_feyn = load_dataset("feyninc/recipes", split="train", streaming=True)
        feyn_sample = next(iter(ds_feyn))
    except Exception as exc:
        feyn_sample = {"error": str(exc)}

    ds = load_dataset("corbt/all-recipes", split="train", streaming=True)
    total_ingredients = 0
    unmapped_counter: Counter[str] = Counter()
    recipes_fully_recognised = 0
    scanned = 0

    for row in ds:
        if scanned >= limit:
            break
        _, ingredients, _ = _parse_all_recipes_input(str(row.get("input") or ""))
        if not ingredients:
            continue
        scanned += 1
        resolved = canonicalize_all(ingredients)
        total_ingredients += len(resolved.canonical) + len(resolved.unknown)
        if resolved.fully_recognised and resolved.canonical:
            recipes_fully_recognised += 1
        for item in resolved.unknown:
            unmapped_counter[item] += 1

    out_dir = Path("/vol/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    top_unmapped = unmapped_counter.most_common(400)
    report = {
        "dataset_name": "corbt/all-recipes",
        "feyninc_sample_keys": list(feyn_sample.keys()) if isinstance(feyn_sample, dict) else [],
        "recipes_scanned": scanned,
        "recipes_fully_recognised": recipes_fully_recognised,
        "fully_recognised_rate": round(recipes_fully_recognised / max(scanned, 1), 4),
        "total_ingredients": total_ingredients,
        "total_unknown_occurrences": sum(unmapped_counter.values()),
        "unique_unknown": len(unmapped_counter),
        "top_unmapped": top_unmapped,
    }
    (out_dir / "vocab_gaps.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return {
        **{k: v for k, v in report.items() if k != "top_unmapped"},
        "top_unmapped_preview": top_unmapped[:120],
    }


@app.local_entrypoint()
def main(limit: int = 100_000) -> None:
    result = mine_vocab.remote(limit=limit)
    print(json.dumps(result, indent=2))
