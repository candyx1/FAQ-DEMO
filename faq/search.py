from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch.nn.functional import normalize as l2_normalize
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from faq.config import DATA_DIR, MAX_LENGTH, MODEL_DIR, TOP_K


def clean(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class FAQ:
    id: str
    category: str
    question: str
    answer: str


def load_catalog(path=DATA_DIR / "faq.json"):
    entries = tuple(FAQ(**row) for row in read_json(path))
    if len(entries) < 2 or len({entry.id for entry in entries}) != len(entries):
        raise ValueError("FAQ IDs must be unique and at least two entries are required.")
    return entries


@dataclass(frozen=True)
class Candidate:
    id: str
    cosine: float
    score: float


@dataclass(frozen=True)
class SearchResult:
    dense_order: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    dense_ms: float
    total_ms: float


@dataclass(frozen=True)
class Thresholds:
    reject_below: float
    clarify_within: float
    dense_floor: float = 1.01

    def route(self, candidates):
        first, second = candidates[:2]
        if first.score < self.reject_below and max(item.cosine for item in candidates) < self.dense_floor:
            return "out"
        if first.score - second.score <= self.clarify_within:
            return "ambiguous"
        return "clear"


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose the CPU device instead.")
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}")
    return device


class FAQEngine:
    def __init__(self, device="auto", *, faq_path=DATA_DIR / "faq.json"):
        self.device = resolve_device(device)
        if self.device == "cpu":
            torch.set_num_threads(4)
        self.catalog = load_catalog(faq_path)
        self.by_id = {entry.id: entry for entry in self.catalog}
        self.questions = [clean(entry.question) for entry in self.catalog]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), dtype=np.float32)
        self.lexical_index = self.vectorizer.fit_transform(self.questions)

        dense_path = MODEL_DIR / "bge-small-zh-v1.5"
        rank_path = MODEL_DIR / "bge-reranker-base"
        for path in (dense_path, rank_path):
            if not (path / "model.safetensors").is_file():
                raise FileNotFoundError(f"Missing weights in {path}. Run python download_models.py first.")
        options = {"local_files_only": True, "use_safetensors": True}
        self.dense_tokenizer = AutoTokenizer.from_pretrained(dense_path, local_files_only=True)
        self.dense_model = AutoModel.from_pretrained(dense_path, **options).to(self.device).eval()
        self.rank_tokenizer = AutoTokenizer.from_pretrained(rank_path, local_files_only=True)
        self.rank_model = AutoModelForSequenceClassification.from_pretrained(rank_path, **options)
        self.rank_model.to(self.device).eval()
        self.dense_index = self.encode(self.questions)

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.dense_tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                                     return_tensors="pt").to(self.device)
        cls = self.dense_model(**tokens).last_hidden_state[:, 0]
        return l2_normalize(cls, p=2, dim=1)

    def lexical_candidates(self, query):
        vector = self.vectorizer.transform([clean(query)])
        scores = (self.lexical_index @ vector.T).toarray().ravel()
        indices = np.argsort(-scores, kind="stable")[:TOP_K]
        return tuple(Candidate(self.catalog[index].id, float(scores[index]), float(scores[index]))
                     for index in indices)

    def lexical(self, query):
        return tuple(item.id for item in self.lexical_candidates(query))

    @torch.inference_mode()
    def rerank(self, query, ids, cosine=None):
        query = clean(query)
        tokens = self.rank_tokenizer(
            [query] * len(ids), [clean(self.by_id[faq_id].question) for faq_id in ids],
            padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        ).to(self.device)
        relevance = torch.sigmoid(self.rank_model(**tokens).logits[:, 0]).cpu().tolist()
        cosine = cosine if cosine is not None else [0.0] * len(ids)
        return tuple(sorted(
            (Candidate(faq_id, float(similarity), score) for faq_id, similarity, score in zip(ids, cosine, relevance)),
            key=lambda item: -item.score,
        ))

    @torch.inference_mode()
    def search(self, query):
        query = clean(query)
        if not query:
            raise ValueError("Enter a non-empty question.")
        start = perf_counter()
        cosine = (self.dense_index @ self.encode([query])[0]).cpu().numpy()
        indices = np.argsort(-cosine, kind="stable")[:TOP_K]
        dense_ms = 1000 * (perf_counter() - start)
        dense_order = tuple(self.catalog[index].id for index in indices)
        candidates = self.rerank(query, dense_order, cosine[indices])
        return SearchResult(dense_order, candidates, dense_ms, 1000 * (perf_counter() - start))
