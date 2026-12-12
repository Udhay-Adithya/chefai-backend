"""Train, ONNX-export, benchmark, and publish ChefAI's pantry-feasibility reranker on Modal.

Usage:
    modal run --profile udhayj-work scripts/modal_train_reranker.py --mode smoke
    modal run --profile udhayj-work --detach scripts/modal_train_reranker.py --mode full
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

app = modal.App("chefai-reranker-pipeline")
volume = modal.Volume.from_name("chefai-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")

BASE_MODEL_ID = "cross-encoder/ettin-reranker-150m-v1"
TARGET_HF_REPO = "Udhay-Adithya/chefai-pantry-reranker-150m"

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0.0,<4.0.0",
        "huggingface_hub>=0.26.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "pydantic>=2.8.0",
        "pydantic-settings>=2.4.0",
        "qdrant-client[fastembed]>=1.11.0",
        "fastembed>=0.8.0",
        "onnxruntime>=1.19.0",
        "tokenizers>=0.20.0",
    )
    .env({"HF_HOME": "/vol/hf_cache"})
    .add_local_dir("src/chefai", remote_path="/root/chefai")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.2.0",
        "sentence-transformers>=5.0.0",
        "datasets>=3.0.0,<4.0.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.26.0",
        "onnxruntime>=1.19.0",
        "onnx>=1.17.0",
        "onnxscript>=0.2.0",
        "scipy>=1.14.0",
        "scikit-learn>=1.5.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "pydantic>=2.8.0",
        "pydantic-settings>=2.4.0",
        "qdrant-client[fastembed]>=1.11.0",
        "fastembed>=0.8.0",
        "tokenizers>=0.20.0",
    )
    .env({"HF_HOME": "/vol/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src/chefai", remote_path="/root/chefai")
)


def _extract_hf_token() -> str:
    for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_API_KEY"):
        value = os.environ.get(key)
        if value:
            return value
    raise RuntimeError("Hugging Face token not found in Modal secret 'huggingface'")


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
    image=cpu_image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    cpu=4,
    memory=16384,
    timeout=1800,
    retries=0,
)
def prepare_data(config: dict) -> dict:
    from datasets import load_dataset

    from chefai.data.dietary import analyse, infer_cost_level
    from chefai.data.identity import content_hash
    from chefai.data.ingest import _infer_cook_time, _infer_equipment, _recipe_text
    from chefai.data.ingredients import canonicalize_all, drop_staples
    from chefai.data.models import RecipeDocument
    from chefai.data.vocabulary import SUBSTITUTIONS, VOCABULARY

    num_train = int(config.get("num_train_recipes", 80_000))
    num_val = int(config.get("num_val_recipes", 4_000))
    num_eval = int(config.get("num_eval_corpus", 15_000))
    seed = int(config.get("seed", 42))
    target_total = num_train + num_val + num_eval

    rng = random.Random(seed)
    ds = load_dataset("corbt/all-recipes", split="train", streaming=True)

    recipes: list[dict] = []
    seen_hashes: set[str] = set()
    scanned = 0
    fully_recognised_count = 0

    for row in ds:
        if len(recipes) >= target_total:
            break
        title, raw_ings, directions = _parse_all_recipes_input(str(row.get("input") or ""))
        if not title or len(raw_ings) < 2 or not directions:
            continue
        scanned += 1
        resolved = canonicalize_all(raw_ings)
        if resolved.fully_recognised and resolved.canonical:
            fully_recognised_count += 1
        required = drop_staples(resolved.canonical)
        if len(required) < 2:
            continue

        dir_text = " ".join(directions).lower()
        profile = analyse(resolved.canonical, resolved.fully_recognised)
        doc = RecipeDocument(
            id=f"r_{len(recipes)}",
            title=title,
            ingredients=raw_ings,
            directions=directions[:12],
            text=_recipe_text(title, resolved.canonical or raw_ings, directions),
            canonical_ingredients=resolved.canonical,
            unknown_ingredients=resolved.unknown,
            diet_tags=profile.diet_tags,
            diet_excluded=profile.diet_excluded,
            allergens=profile.allergens,
            allergen_free=profile.allergen_free,
            equipment=_infer_equipment(dir_text),
            cook_time_minutes=_infer_cook_time(dir_text),
            cost_level=infer_cost_level(resolved.canonical),
        )
        chash = content_hash(doc)
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)
        doc.content_hash = chash
        doc_dict = doc.model_dump(mode="json")
        doc_dict["required"] = required
        recipes.append(doc_dict)

    rng.shuffle(recipes)
    eval_recipes = recipes[:num_eval]
    val_recipes = recipes[num_eval : num_eval + num_val]
    train_recipes = recipes[num_eval + num_val : num_eval + num_val + num_train]

    data_dir = Path("/vol/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    def _doc_text(rec: dict) -> str:
        ingredients = ", ".join(rec["canonical_ingredients"] or rec["ingredients"])
        required_text = ", ".join(rec["required"])
        cook_time = rec.get("cook_time_minutes")
        time_part = f" | Cook time: {cook_time}m" if cook_time else ""
        return (
            f"Title: {rec['title']}{time_part} | "
            f"Required: {required_text} | Ingredients: {ingredients}"
        )

    def _build_pairs(subset: list[dict], neg_per_recipe: int = 2) -> list[dict]:
        inv_index: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(subset):
            for ing in rec["required"]:
                inv_index[ing].append(idx)

        all_common = [ing for ing, ids in inv_index.items() if len(ids) >= 5] or list(VOCABULARY)
        pairs: list[dict] = []

        for idx, rec in enumerate(subset):
            req = rec["required"]
            req_set = set(req)
            doc_str = _doc_text(rec)
            cook_time = rec.get("cook_time_minutes")

            # 1. Makeable positive (with 0-4 random pantry distractors)
            distractors = rng.sample(all_common, k=min(rng.randint(0, 4), len(all_common)))
            pos_pantry = list(dict.fromkeys(req + distractors))
            rng.shuffle(pos_pantry)
            time_suffix = (
                f" | Max time: {cook_time + rng.choice([0, 5, 10])}m"
                if cook_time and rng.random() < 0.25
                else ""
            )
            pairs.append(
                {
                    "query": f"Pantry: {', '.join(pos_pantry)}{time_suffix}",
                    "document": doc_str,
                    "label": 1.0 if not rec["unknown_ingredients"] else 0.92,
                    "group_id": idx,
                }
            )

            # 2. Near-makeable partial positive (drop 1-2 required items, maybe substitute)
            if len(req) >= 3:
                drop_n = 1 if len(req) <= 4 else rng.choice([1, 2])
                dropped = rng.sample(req, k=drop_n)
                kept = [x for x in req if x not in dropped]
                sub_credit = 0.0
                for d_item in dropped:
                    subs = SUBSTITUTIONS.get(d_item, ())
                    if subs and rng.random() < 0.5:
                        kept.append(rng.choice(subs))
                        sub_credit += 0.12
                sample_extra = rng.sample(all_common, k=min(2, len(all_common)))
                partial_pantry = list(dict.fromkeys(kept + sample_extra))
                rng.shuffle(partial_pantry)
                cov = len(req_set & set(partial_pantry)) / len(req)
                score = min(0.85, max(0.30, 0.72 * cov + sub_credit - 0.05 * drop_n))
                pairs.append(
                    {
                        "query": f"Pantry: {', '.join(partial_pantry)}",
                        "document": doc_str,
                        "label": round(score, 4),
                        "group_id": idx,
                    }
                )

            # 3. Hard negatives: recipes sharing 1-2 ingredients with pos_pantry but missing many
            pantry_set = set(pos_pantry)
            candidate_ids: list[int] = []
            for ing in pos_pantry[:5]:
                bucket = inv_index.get(ing, [])
                if bucket:
                    candidate_ids.extend(rng.sample(bucket, k=min(4, len(bucket))))

            added_neg = 0
            seen_neg = {idx}
            for neg_idx in candidate_ids:
                if neg_idx in seen_neg:
                    continue
                seen_neg.add(neg_idx)
                neg_rec = subset[neg_idx]
                neg_req = set(neg_rec["required"])
                overlap = len(neg_req & pantry_set)
                missing_cnt = len(neg_req - pantry_set)
                if overlap >= 1 and missing_cnt >= 3:
                    cov = overlap / max(len(neg_req), 1)
                    label = max(0.0, min(0.28, 0.45 * cov - 0.04 * min(missing_cnt, 10)))
                    pairs.append(
                        {
                            "query": f"Pantry: {', '.join(pos_pantry)}{time_suffix}",
                            "document": _doc_text(neg_rec),
                            "label": round(label, 4),
                            "group_id": idx,
                        }
                    )
                    added_neg += 1
                    if added_neg >= neg_per_recipe:
                        break

        return pairs

    train_pairs = _build_pairs(train_recipes, neg_per_recipe=2)
    val_pairs = _build_pairs(val_recipes, neg_per_recipe=3)

    with (data_dir / "eval_corpus.jsonl").open("w") as f:
        for rec in eval_recipes:
            f.write(json.dumps(rec) + "\n")

    with (data_dir / "train_pairs.jsonl").open("w") as f:
        for pair in train_pairs:
            f.write(json.dumps(pair) + "\n")

    with (data_dir / "val_pairs.jsonl").open("w") as f:
        for pair in val_pairs:
            f.write(json.dumps(pair) + "\n")

    summary = {
        "scanned_raw": scanned,
        "fully_recognised_rate": round(fully_recognised_count / max(scanned, 1), 4),
        "train_recipes": len(train_recipes),
        "val_recipes": len(val_recipes),
        "eval_corpus_recipes": len(eval_recipes),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.function(
    image=gpu_image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=0,
)
def train_and_export(config: dict) -> dict:
    import numpy as np
    import onnxruntime as ort
    import torch
    from datasets import Dataset
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from scipy.stats import spearmanr
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    volume.reload()
    smoke = bool(config.get("smoke", False))
    epochs = int(config.get("epochs", 1))
    batch_size = int(config.get("batch_size", 64))
    lr = float(config.get("lr", 2e-5))
    max_length = int(config.get("max_length", 384))
    max_train = int(config.get("max_train_pairs", 256 if smoke else 300_000))
    max_val = int(config.get("max_val_pairs", 128 if smoke else 6_000))

    def _load_jsonl(path: Path, limit: int) -> list[dict]:
        rows: list[dict] = []
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
        return rows

    train_rows = _load_jsonl(Path("/vol/data/train_pairs.jsonl"), max_train)
    val_rows = _load_jsonl(Path("/vol/data/val_pairs.jsonl"), max_val)

    def _to_hf_row(row: dict) -> dict:
        return {"text1": row["query"], "text2": row["document"], "label": float(row["label"])}

    train_ds = Dataset.from_list([_to_hf_row(r) for r in train_rows])
    val_ds = Dataset.from_list([_to_hf_row(r) for r in val_rows])

    def _eval_model(ce_model: CrossEncoder, rows: list[dict]) -> dict:
        pairs = [(r["query"], r["document"]) for r in rows]
        logits = np.asarray(ce_model.predict(pairs, batch_size=64, show_progress_bar=False))
        probs = 1.0 / (1.0 + np.exp(-logits))
        labels = np.array([float(r["label"]) for r in rows])
        mse = float(np.mean((probs - labels) ** 2))
        sp = float(spearmanr(logits, labels).statistic)

        # Grouped NDCG@10 and makeable@1 over val queries
        groups: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for r, pred in zip(rows, logits.tolist(), strict=True):
            groups[int(r["group_id"])].append((float(pred), float(r["label"])))

        ndcgs: list[float] = []
        top1_makeable = 0
        total_groups = 0
        for g_items in groups.values():
            if len(g_items) < 2:
                continue
            total_groups += 1
            by_pred = sorted(g_items, key=lambda x: x[0], reverse=True)
            by_ideal = sorted(g_items, key=lambda x: x[1], reverse=True)
            dcg = sum(lbl / math.log2(i + 2) for i, (_, lbl) in enumerate(by_pred[:10]))
            idcg = sum(lbl / math.log2(i + 2) for i, (_, lbl) in enumerate(by_ideal[:10]))
            if idcg > 0:
                ndcgs.append(dcg / idcg)
            if by_pred[0][1] >= 0.90:
                top1_makeable += 1

        return {
            "mse": round(mse, 5),
            "spearman": round(sp, 5),
            "ndcg_at_10": round(sum(ndcgs) / max(len(ndcgs), 1), 5),
            "top1_makeable": round(top1_makeable / max(total_groups, 1), 5),
            "logits": logits,
        }

    model = CrossEncoder(BASE_MODEL_ID, num_labels=1, max_length=max_length)
    base_metrics = _eval_model(model, val_rows)
    base_summary = {k: v for k, v in base_metrics.items() if k != "logits"}
    print("Base model val metrics:", base_summary)

    out_root = Path("/vol/models/chefai-pantry-reranker-150m" + ("-smoke" if smoke else ""))
    pytorch_dir = out_root / "pytorch"
    onnx_dir = out_root / "onnx"
    pytorch_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    args = CrossEncoderTrainingArguments(
        output_dir=str(out_root / "checkpoints"),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        warmup_steps=0.08,
        weight_decay=0.01,
        bf16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50 if not smoke else 1,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        loss=BinaryCrossEntropyLoss(model),
    )
    t0 = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - t0, 1)

    model.save_pretrained(str(pytorch_dir))
    AutoTokenizer.from_pretrained(BASE_MODEL_ID).save_pretrained(str(pytorch_dir))
    shutil_tok = pytorch_dir / "tokenizer.json"
    if shutil_tok.exists():
        (out_root / "tokenizer.json").write_bytes(shutil_tok.read_bytes())

    ft_metrics = _eval_model(model, val_rows)
    ft_summary = {k: v for k, v in ft_metrics.items() if k != "logits"}
    print("Fine-tuned val metrics:", ft_summary)

    # Export full CrossEncoder pipeline (0..4 modules) to ONNX FP32 + INT8
    class _CrossEncoderOnnxWrapper(torch.nn.Module):
        def __init__(self, ce_mod: CrossEncoder) -> None:
            super().__init__()
            self.ce = ce_mod.cpu().eval()

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            out = self.ce({"input_ids": input_ids, "attention_mask": attention_mask})
            if isinstance(out, dict):
                logits = out.get("scores", out.get("sentence_embedding"))
            else:
                logits = out
            return logits.reshape(-1, 1)

    export_ce = CrossEncoder(
        str(pytorch_dir),
        model_kwargs={"attn_implementation": "eager"},
    )
    wrapper = _CrossEncoderOnnxWrapper(export_ce).eval()
    hf_tok = AutoTokenizer.from_pretrained(str(pytorch_dir))
    dummy = hf_tok(
        ["Pantry: tomato, onion, rice", "Pantry: egg"],
        [
            "Title: Tomato Rice | Required: tomato, onion, rice | Ingredients: tomato, onion, rice",
            "Title: Fried Egg | Required: egg | Ingredients: egg, butter",
        ],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    onnx_fp32_path = onnx_dir / "model.onnx"
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    args_tuple = (dummy["input_ids"], dummy["attention_mask"])

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args_tuple,
            str(onnx_fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )

    onnx_int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
    )

    # Parity check on 128 validation samples
    parity_rows = val_rows[:128]
    tok_fast = Tokenizer.from_file(str(pytorch_dir / "tokenizer.json"))
    tok_fast.enable_truncation(max_length=max_length)
    pad_id = tok_fast.token_to_id("<pad>") or tok_fast.token_to_id("[PAD]") or 0
    tok_fast.enable_padding(pad_id=int(pad_id))

    def _run_onnx(onnx_path: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        encs = tok_fast.encode_batch([(r["query"], r["document"]) for r in parity_rows])
        feeds = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
        }
        return np.asarray(sess.run(None, feeds)[0])[:, 0]

    pt_ref = ft_metrics["logits"][: len(parity_rows)]
    fp32_logits = _run_onnx(onnx_fp32_path)
    int8_logits = _run_onnx(onnx_int8_path)

    fp32_sp = float(spearmanr(pt_ref, fp32_logits).statistic)
    int8_sp = float(spearmanr(pt_ref, int8_logits).statistic)
    fp32_mae = float(np.mean(np.abs(pt_ref - fp32_logits)))
    int8_mae = float(np.mean(np.abs(pt_ref - int8_logits)))

    # Remove INT8 file if quantization hurts ModernBERT accuracy significantly
    keep_int8 = int8_sp >= 0.985
    if not keep_int8 and onnx_int8_path.exists():
        onnx_int8_path.unlink()

    report = {
        "smoke": smoke,
        "base_model": BASE_MODEL_ID,
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "train_seconds": train_seconds,
        "base_val_metrics": base_summary,
        "finetuned_val_metrics": ft_summary,
        "onnx_fp32_spearman_vs_pt": round(fp32_sp, 6),
        "onnx_fp32_mae": round(fp32_mae, 6),
        "onnx_int8_spearman_vs_pt": round(int8_sp, 6),
        "onnx_int8_mae": round(int8_mae, 6),
        "kept_int8": keep_int8,
        "model_dir": str(out_root),
    }
    (out_root / "training_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.function(
    image=gpu_image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=0,
)
def benchmark_qdrant_e2e(config: dict) -> dict:
    from qdrant_client import QdrantClient

    from chefai.api.schemas.search import RecipeSearchRequest
    from chefai.core.config import Settings
    from chefai.data.models import RecipeDocument
    from chefai.eval.metrics import QueryResult, evaluate
    from chefai.repositories.qdrant_repository import QdrantRecipeRepository
    from chefai.services.constraint_service import ConstraintService
    from chefai.services.embedding_service import EmbeddingService
    from chefai.services.rerank_service import RerankService
    from chefai.services.search_service import SearchService

    volume.reload()
    corpus_limit = int(config.get("corpus_limit", 10_000))
    queries_json = config["queries"]
    default_ft_dir = "/vol/models/chefai-pantry-reranker-150m/pytorch"
    ft_model_dir = str(config.get("ft_model_dir", default_ft_dir))

    corpus: list[RecipeDocument] = []
    corpus_reqs: list[list[str]] = []
    with Path("/vol/data/eval_corpus.jsonl").open() as f:
        for line in f:
            raw = json.loads(line)
            req = raw.pop("required", [])
            corpus.append(RecipeDocument(**raw))
            corpus_reqs.append(req)
            if len(corpus) >= corpus_limit:
                break

    # Build 40 held-out labelled queries from eval_corpus (recipes with exact/superset pantry)
    rng_eval = random.Random(123)
    labelled_queries: list[dict] = []
    for idx in rng_eval.sample(range(len(corpus)), k=min(40, len(corpus))):
        rec = corpus[idx]
        req = corpus_reqs[idx]
        if not req:
            continue
        pantry_set = set(req)
        rel_ids = {
            corpus[j].id
            for j, rj in enumerate(corpus_reqs)
            if rj and set(rj).issubset(pantry_set) and not corpus[j].unknown_ingredients
        }
        if not rel_ids:
            rel_ids = {rec.id}
        labelled_queries.append(
            {
                "id": f"heldout_{rec.id}",
                "ingredients": req,
                "constraints": {},
                "relevant_ids": sorted(rel_ids),
            }
        )

    all_queries = list(queries_json) + labelled_queries

    def _build_index(settings: Settings) -> tuple[QdrantRecipeRepository, EmbeddingService]:
        client = QdrantClient(location=":memory:")
        repo = QdrantRecipeRepository(settings, client=client)
        repo.ensure_collection()
        emb = EmbeddingService(settings)

        batch_sz = 128
        for start in range(0, len(corpus), batch_sz):
            batch = corpus[start : start + batch_sz]
            vecs = emb.embed_documents(
                [doc.text for doc in batch],
                [" ".join(doc.canonical_ingredients) for doc in batch],
            )
            repo.upsert_recipes(batch, vecs)
        return repo, emb

    def _run_suite(
        label: str,
        settings: Settings,
        repo: QdrantRecipeRepository,
        emb: EmbeddingService,
    ) -> dict:
        service = SearchService(
            settings=settings,
            embedding_service=emb,
            repository=repo,
            constraint_service=ConstraintService(),
            rerank_service=RerankService(settings),
        )
        results: list[QueryResult] = []
        for q in all_queries:
            req = RecipeSearchRequest(
                ingredients=q["ingredients"],
                constraints=q.get("constraints", {}),
                limit=10,
            )
            t0 = time.perf_counter()
            resp = service.search(req)
            ms = (time.perf_counter() - t0) * 1000
            results.append(
                QueryResult(
                    query_id=q["id"],
                    ingredients=req.ingredients,
                    results=resp.results,
                    relevant_ids=set(q.get("relevant_ids", [])),
                    latency_ms=ms,
                )
            )
        rep = evaluate(results, 10)
        return {
            "label": label,
            "queries": rep.queries,
            "empty_queries": rep.empty_queries,
            "makeable_at_10": round(rep.makeable_at_k, 4),
            "mean_missing": round(rep.mean_missing, 4),
            "recipe_coverage": round(rep.mean_recipe_coverage, 4),
            "pantry_coverage": round(rep.mean_pantry_coverage, 4),
            "unverified_rate": round(rep.unverified_rate, 4),
            "recall_at_10": round(rep.recall_at_k, 4) if rep.recall_at_k is not None else None,
            "mrr": round(rep.mrr, 4) if rep.mrr is not None else None,
            "ndcg_at_10": round(rep.ndcg_at_k, 4) if rep.ndcg_at_k is not None else None,
            "p50_latency_ms": round(rep.p50_latency_ms, 1),
            "p95_latency_ms": round(rep.p95_latency_ms, 1),
        }

    legacy_settings = Settings(
        qdrant_url=":memory:",
        dense_model="BAAI/bge-small-en-v1.5",
        dense_vector_size=384,
        sparse_model="Qdrant/bm25",
        ingredients_sparse_model="Qdrant/bm25",
        rerank_enabled=False,
    )
    legacy_repo, legacy_emb = _build_index(legacy_settings)

    modern_base_settings = Settings(
        qdrant_url=":memory:",
        dense_model="nomic-ai/nomic-embed-text-v1.5",
        dense_vector_size=768,
        sparse_model="Qdrant/minicoil-v1",
        ingredients_sparse_model="Qdrant/bm25",
        rerank_enabled=False,
    )
    modern_repo, modern_emb = _build_index(modern_base_settings)

    benchmarks = [
        _run_suite("1_legacy_bge_small_no_rerank", legacy_settings, legacy_repo, legacy_emb),
        _run_suite(
            "2_upgraded_nomic_minicoil_no_rerank",
            modern_base_settings,
            modern_repo,
            modern_emb,
        ),
        _run_suite(
            "3_upgraded_ms_marco_rerank",
            Settings(
                qdrant_url=":memory:",
                dense_model="nomic-ai/nomic-embed-text-v1.5",
                dense_vector_size=768,
                sparse_model="Qdrant/minicoil-v1",
                ingredients_sparse_model="Qdrant/bm25",
                rerank_enabled=True,
                rerank_model="Xenova/ms-marco-MiniLM-L-6-v2",
            ),
            modern_repo,
            modern_emb,
        ),
        _run_suite(
            "4_upgraded_finetuned_ettin_onnx",
            Settings(
                qdrant_url=":memory:",
                dense_model="nomic-ai/nomic-embed-text-v1.5",
                dense_vector_size=768,
                sparse_model="Qdrant/minicoil-v1",
                ingredients_sparse_model="Qdrant/bm25",
                rerank_enabled=True,
                rerank_model=str(Path(ft_model_dir).parent),
            ),
            modern_repo,
            modern_emb,
        ),
    ]

    out_path = Path("/vol/models/chefai-pantry-reranker-150m/e2e_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(benchmarks, indent=2))
    volume.commit()
    return {"corpus_size": len(corpus), "benchmarks": benchmarks}


@app.function(
    image=cpu_image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    cpu=2,
    memory=4096,
    timeout=900,
    retries=0,
)
def push_to_hf(config: dict) -> dict:
    import shutil

    from huggingface_hub import HfApi

    if not config.get("skip_reload", False):
        volume.reload()
    token = _extract_hf_token()
    repo_id = str(config.get("repo_id", TARGET_HF_REPO))
    model_root = Path(str(config.get("model_root", "/vol/models/chefai-pantry-reranker-150m")))

    training_report = json.loads((model_root / "training_report.json").read_text())
    e2e_path = model_root / "e2e_benchmark.json"
    e2e_benchmarks = json.loads(e2e_path.read_text()) if e2e_path.exists() else []

    staging = model_root / "hf_upload"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(model_root / "pytorch", staging)
    shutil.copytree(model_root / "onnx", staging / "onnx")

    base_m = training_report["base_val_metrics"]
    ft_m = training_report["finetuned_val_metrics"]

    e2e_rows = ""
    for b in e2e_benchmarks:
        recall_str = f"{b['recall_at_10']:.3f}" if b.get("recall_at_10") is not None else "n/a"
        ndcg_str = f"{b['ndcg_at_10']:.3f}" if b.get("ndcg_at_10") is not None else "n/a"
        e2e_rows += (
            f"| {b['label']} | {b['makeable_at_10']:.3f} | {b['mean_missing']:.2f} | "
            f"{b['recipe_coverage']:.3f} | {recall_str} | {ndcg_str} | "
            f"{b['p50_latency_ms']:.0f} ms |\n"
        )

    int8_note = (
        "\n- `onnx/model_quantized.onnx` (INT8 dynamic quantized)"
        if training_report["kept_int8"]
        else ""
    )
    card = (
        f"---\n"
        f"language:\n- en\nlicense: apache-2.0\nlibrary_name: sentence-transformers\n"
        f"tags:\n- cross-encoder\n- reranker\n- modernbert\n- ettin\n"
        f"- recipe-recommendation\n- onnx\n- chefai\n"
        f"base_model: {BASE_MODEL_ID}\ndatasets:\n- corbt/all-recipes\n---\n\n"
        "# ChefAI Pantry Feasibility Reranker (`chefai-pantry-reranker-150m`)\n\n"
        "A domain-tuned **ModernBERT / Ettin (150M)** cross-encoder reranker trained to score "
        "**pantry-to-recipe cookability** rather than generic passage relevance.\n\n"
        "Built for [ChefAI Backend](https://github.com/Udhay-Adithya/chefai-backend), where "
        "generic MS MARCO rerankers fail because they reward ingredient keyword overlap even "
        "when a recipe requires 10 missing ingredients.\n\n"
        f"## Validation Results (Held-out Recipe Pairs, n={training_report['val_pairs']})\n\n"
        "| Model | MSE ↓ | Spearman ↑ | NDCG@10 ↑ | Top-1 Makeable ↑ |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| Base `{BASE_MODEL_ID}` (zero-shot) | {base_m['mse']:.5f} | "
        f"{base_m['spearman']:.5f} | {base_m['ndcg_at_10']:.5f} | "
        f"{base_m['top1_makeable']:.5f} |\n"
        f"| **Fine-tuned `chefai-pantry-reranker-150m`** | **{ft_m['mse']:.5f}** | "
        f"**{ft_m['spearman']:.5f}** | **{ft_m['ndcg_at_10']:.5f}** | "
        f"**{ft_m['top1_makeable']:.5f}** |\n\n"
        "### ONNX Export Parity\n"
        f"- FP32 ONNX Spearman vs PyTorch: `{training_report['onnx_fp32_spearman_vs_pt']}` "
        f"(MAE: `{training_report['onnx_fp32_mae']}`)\n"
        f"- INT8 Quantized ONNX kept: `{training_report['kept_int8']}` "
        f"(Spearman: `{training_report['onnx_int8_spearman_vs_pt']}`)\n\n"
        "## End-to-End Qdrant Retrieval Benchmark (Held-out Corpus)\n\n"
        "| Pipeline | makeable@10 ↑ | mean missing@10 ↓ | recipe coverage@10 ↑ | "
        "recall@10 ↑ | NDCG@10 ↑ | p50 latency |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"{e2e_rows}\n"
        "## Usage (Sentence-Transformers)\n\n"
        "```python\n"
        "from sentence_transformers import CrossEncoder\n\n"
        f'model = CrossEncoder("{repo_id}")\n'
        "scores = model.predict([\n"
        '    ("Pantry: tomato, onion, rice",\n'
        '     "Title: Simple Tomato Rice | Required: tomato, onion, rice | '
        'Ingredients: tomato, onion, rice, salt, olive oil"),\n'
        '    ("Pantry: tomato, onion, rice",\n'
        '     "Title: Lobster Saffron Risotto | Required: tomato, onion, rice, saffron, '
        'lobster, heavy cream, white wine | Ingredients: tomato, onion, rice, saffron, '
        'lobster, heavy cream, white wine"),\n'
        "])\n"
        "print(scores)\n"
        "```\n\n"
        "## ONNX Runtime Files\n"
        f"- `onnx/model.onnx` (FP32){int8_note}\n"
    )
    (staging / "README.md").write_text(card)
    (staging / "training_report.json").write_text(json.dumps(training_report, indent=2))
    if e2e_benchmarks:
        (staging / "e2e_benchmark.json").write_text(json.dumps(e2e_benchmarks, indent=2))

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
    commit = api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned ChefAI ModernBERT/Ettin pantry reranker + ONNX",
    )
    return {"repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}", "commit": str(commit)}


@app.function(
    image=gpu_image,
    volumes={"/vol": volume},
    secrets=[hf_secret],
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=0,
)
def eval_and_push_remote(config: dict) -> dict:
    bench_report = benchmark_qdrant_e2e.local(
        {
            "corpus_limit": config.get("corpus_limit", 3_000),
            "queries": config["queries"],
            "ft_model_dir": config.get(
                "ft_model_dir", "/vol/models/chefai-pantry-reranker-150m/pytorch"
            ),
        }
    )
    hf_res = push_to_hf.local(
        {
            "repo_id": config.get("repo_id", TARGET_HF_REPO),
            "model_root": config.get("model_root", "/vol/models/chefai-pantry-reranker-150m"),
            "skip_reload": True,
        }
    )
    return {"benchmark": bench_report, "huggingface": hf_res}


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    queries_path = Path("src/chefai/eval/queries/pantry_queries.json")
    queries = json.loads(queries_path.read_text())

    if mode == "push_only":
        print("=== Pushing trained model + benchmark card to Hugging Face ===")
        hf_res = push_to_hf.remote(
            {
                "repo_id": TARGET_HF_REPO,
                "model_root": "/vol/models/chefai-pantry-reranker-150m",
            }
        )
        print(json.dumps(hf_res, indent=2))
        return

    if mode == "eval_and_push":
        print("=== Detached Step 3+4: Qdrant benchmark + HF push ===")
        res = eval_and_push_remote.remote(
            {
                "corpus_limit": 3_000,
                "queries": queries,
                "ft_model_dir": "/vol/models/chefai-pantry-reranker-150m/pytorch",
                "repo_id": TARGET_HF_REPO,
                "model_root": "/vol/models/chefai-pantry-reranker-150m",
            }
        )
        print(json.dumps(res, indent=2))
        return

    if mode == "smoke":
        print("=== Step 1: Data smoke (3,000 recipes) ===")
        data_summary = prepare_data.remote(
            {
                "num_train_recipes": 1500,
                "num_val_recipes": 300,
                "num_eval_corpus": 500,
                "seed": 42,
            }
        )
        print(json.dumps(data_summary, indent=2))

        print("=== Step 2: Training & ONNX smoke ===")
        train_report = train_and_export.remote(
            {"smoke": True, "max_train_pairs": 128, "max_val_pairs": 64}
        )
        print(json.dumps(train_report, indent=2))
        return

    if mode == "full":
        print("=== Step 1: Full dataset preparation ===")
        data_summary = prepare_data.remote(
            {
                "num_train_recipes": 80_000,
                "num_val_recipes": 4_000,
                "num_eval_corpus": 10_000,
                "seed": 42,
            }
        )
        print(json.dumps(data_summary, indent=2))

        print("=== Step 2: Full GPU fine-tuning & ONNX export ===")
        train_report = train_and_export.remote(
            {
                "smoke": False,
                "epochs": 1,
                "batch_size": 64,
                "lr": 2e-5,
                "max_train_pairs": 260_000,
                "max_val_pairs": 6_000,
            }
        )
        print(json.dumps(train_report, indent=2))

        print("=== Step 3: End-to-end Qdrant benchmark ===")
        bench_report = benchmark_qdrant_e2e.remote(
            {
                "corpus_limit": 5_000,
                "queries": queries,
                "ft_model_dir": "/vol/models/chefai-pantry-reranker-150m/pytorch",
            }
        )
        print(json.dumps(bench_report, indent=2))

        print("=== Step 4: Push to Hugging Face ===")
        hf_res = push_to_hf.remote(
            {
                "repo_id": TARGET_HF_REPO,
                "model_root": "/vol/models/chefai-pantry-reranker-150m",
            }
        )
        print(json.dumps(hf_res, indent=2))
        return

    raise ValueError(f"Unknown mode: {mode}")
