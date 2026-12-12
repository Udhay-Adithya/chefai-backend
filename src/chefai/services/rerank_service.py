from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from chefai.core.config import Settings, get_settings
from chefai.core.logging import get_logger
from chefai.data.ingredients import drop_staples
from chefai.services.types import SearchCandidate

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

logger = get_logger(__name__)


_ONNX_FILENAMES = (
    "onnx/model_quantized.onnx",
    "onnx/model.onnx",
    "model_quantized.onnx",
    "model.onnx",
)


class _OnnxCrossEncoder:
    """Lightweight ONNX Runtime cross-encoder supporting ModernBERT/Ettin HF repos."""

    def __init__(self, model_name_or_path: str, max_length: int = 512) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        local_dir = Path(model_name_or_path)
        if local_dir.exists():
            tokenizer_path = local_dir / "tokenizer.json"
            model_path = self._pick_local_onnx(local_dir)
        else:
            tokenizer_path = Path(
                hf_hub_download(repo_id=model_name_or_path, filename="tokenizer.json")
            )
            model_path = self._download_onnx(model_name_or_path)

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(pad_id=self._pad_token_id())

        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(model_path), providers=providers)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def _pad_token_id(self) -> int:
        for token in ("<pad>", "[PAD]"):
            token_id = self._tokenizer.token_to_id(token)
            if token_id is not None:
                return int(token_id)
        return 0

    @staticmethod
    def _pick_local_onnx(local_dir: Path) -> Path:
        for rel in _ONNX_FILENAMES:
            candidate = local_dir / rel
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No ONNX model found in {local_dir}")

    @staticmethod
    def _download_onnx(repo_id: str) -> Path:
        from huggingface_hub import hf_hub_download

        last_err: Exception | None = None
        for filename in _ONNX_FILENAMES:
            try:
                return Path(hf_hub_download(repo_id=repo_id, filename=filename))
            except Exception as exc:
                last_err = exc
        raise FileNotFoundError(f"No ONNX model found in HF repo {repo_id}") from last_err

    def rerank(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start : start + batch_size]
            encodings = self._tokenizer.encode_batch([(query, doc) for doc in batch_docs])
            ort_inputs: dict[str, np.ndarray] = {
                "input_ids": np.array([enc.ids for enc in encodings], dtype=np.int64),
                "attention_mask": np.array(
                    [enc.attention_mask for enc in encodings], dtype=np.int64
                ),
            }
            if "token_type_ids" in self._input_names:
                ort_inputs["token_type_ids"] = np.array(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )
            logits = np.asarray(self._session.run(None, ort_inputs)[0])
            if logits.ndim > 1:
                logits = logits[:, 0]
            scores.extend(float(val) for val in logits.tolist())
        return scores


class RerankService:
    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.rerank_model
        self._enabled = settings.rerank_enabled
        self._model: TextCrossEncoder | _OnnxCrossEncoder | None = None

    def rerank(self, query: str, candidates: list[SearchCandidate]) -> list[SearchCandidate]:
        if not candidates or not self._enabled:
            return candidates

        try:
            model = self._get_model()
            documents = [self._candidate_text(candidate) for candidate in candidates]
            raw_scores = list(model.rerank(query, documents))
            for candidate, raw_score in zip(candidates, raw_scores, strict=False):
                candidate.rerank_score = self._extract_score(raw_score)
        except Exception as exc:
            logger.warning("Reranker unavailable; falling back to domain scores: %s", exc)
            for candidate in candidates:
                candidate.rerank_score = None

        return candidates

    def _get_model(self) -> TextCrossEncoder | _OnnxCrossEncoder:
        """Load lazily so a reranker problem cannot stop the API from booting."""
        if self._model is not None:
            return self._model

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        supported = {m["model"] for m in TextCrossEncoder.list_supported_models()}
        if self._model_name in supported:
            self._model = TextCrossEncoder(model_name=self._model_name)
        else:
            self._model = _OnnxCrossEncoder(self._model_name)
        return self._model

    def _candidate_text(self, candidate: SearchCandidate) -> str:
        payload = candidate.payload
        canonical = list(payload.get("canonical_ingredients") or [])
        required = drop_staples(canonical) if canonical else list(payload.get("ingredients") or [])
        ingredients = ", ".join(canonical or payload.get("ingredients") or [])
        required_text = ", ".join(required)
        cook_time = payload.get("cook_time_minutes")
        time_part = f" | Cook time: {cook_time}m" if cook_time else ""
        return (
            f"Title: {payload.get('title', '')}{time_part} | "
            f"Required: {required_text} | Ingredients: {ingredients}"
        )

    def _extract_score(self, raw_score: object) -> float:
        if isinstance(raw_score, int | float):
            return float(raw_score)
        if isinstance(raw_score, dict):
            return float(raw_score.get("score", 0.0))
        return float(getattr(raw_score, "score", 0.0))


@lru_cache
def get_rerank_service() -> RerankService:
    return RerankService(get_settings())
