"""BM25 keyword retrieval with an inverted index, candidate pruning, and persistence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import re

from documind.chunking.base import Chunk
from documind.retrieval.manifest import ChunkManifestStore


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[_./:+-][a-z0-9]+)*", re.IGNORECASE)
_PERSIST_FORMAT_VERSION = 2


def tokenize(text: str) -> list[str]:
    """Split text while retaining common technical identifiers as single terms."""
    return [match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)]


@dataclass(frozen=True, slots=True)
class BM25Result:
    """A canonical source chunk and its BM25 relevance score."""

    chunk: Chunk
    score: float


def _manifest_fingerprint(chunks: list[Chunk]) -> str:
    """Deterministic fingerprint of chunk IDs and lengths for cache validation."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(b":")
        digest.update(str(len(chunk.text)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class BM25SearchIndex:
    """BM25 ranker backed by an inverted posting index and optional disk cache."""

    def __init__(
        self,
        manifest: ChunkManifestStore,
        *,
        cache_path: Path | str | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0")
        self.manifest = manifest
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tokenized: list[list[str]] = []
        self._inverted_index: dict[str, list[tuple[int, int]]] = {}
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._bm25 = None
        self._fingerprint: str = ""
        self.refresh()

    def _build_inverted_index(self) -> None:
        inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths: list[int] = []
        for doc_idx, tokens in enumerate(self._tokenized):
            lengths.append(len(tokens))
            if not tokens:
                continue
            tf_map: dict[str, int] = defaultdict(int)
            for token in tokens:
                tf_map[token] += 1
            for token, tf in tf_map.items():
                inverted[token].append((doc_idx, tf))
        self._inverted_index = dict(inverted)
        self._doc_lengths = lengths
        self._fingerprint = _manifest_fingerprint(self._chunks)

    def _reconstruct_tokenized_from_postings(self, doc_count: int) -> list[list[str]]:
        per_doc: list[list[str]] = [[] for _ in range(doc_count)]
        for term, postings in self._inverted_index.items():
            for doc_idx, tf in postings:
                if 0 <= doc_idx < doc_count and tf > 0:
                    per_doc[doc_idx].extend([term] * tf)
        return per_doc

    def _compute_bm25_stats(self) -> None:
        n_docs = len(self._chunks)
        if n_docs == 0:
            self._avgdl = 0.0
            self._idf = {}
            return
        self._avgdl = sum(self._doc_lengths) / n_docs
        idf_map: dict[str, float] = {}
        for term, postings in self._inverted_index.items():
            df = len(postings)
            # Standard BM25 Okapi IDF floored at 0.0 to avoid negative scores on ultra-common terms.
            raw_idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            idf_map[term] = max(0.0, raw_idf)
        self._idf = idf_map

    def _try_load_cache(self, chunks: list[Chunk]) -> bool:
        if self.cache_path is None or not self.cache_path.is_file():
            return False
        expected_fp = _manifest_fingerprint(chunks)
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        if payload.get("version") != _PERSIST_FORMAT_VERSION:
            return False
        if payload.get("fingerprint") != expected_fp:
            return False
        if payload.get("doc_count") != len(chunks):
            return False

        raw_lengths = payload.get("doc_lengths")
        raw_postings = payload.get("postings")
        if (
            not isinstance(raw_lengths, list)
            or not isinstance(raw_postings, dict)
            or len(raw_lengths) != len(chunks)
        ):
            return False

        self._doc_lengths = [int(length) for length in raw_lengths]
        self._inverted_index = {
            str(term): [(int(doc_idx), int(tf)) for doc_idx, tf in postings]
            for term, postings in raw_postings.items()
        }
        raw_tokens = payload.get("tokenized")
        if isinstance(raw_tokens, list) and len(raw_tokens) == len(chunks):
            self._tokenized = [[str(tok) for tok in doc] for doc in raw_tokens]
        else:
            self._tokenized = self._reconstruct_tokenized_from_postings(len(chunks))
        self._fingerprint = expected_fp
        return True

    def save_cache(self, path: Path | str | None = None) -> Path:
        """Persist the inverted postings and document lengths for fast reloads."""
        target = Path(path) if path is not None else self.cache_path
        if target is None:
            raise ValueError("No cache_path provided for BM25SearchIndex")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _PERSIST_FORMAT_VERSION,
            "fingerprint": self._fingerprint,
            "doc_count": len(self._chunks),
            "doc_lengths": self._doc_lengths,
            "postings": self._inverted_index,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return target

    def refresh(self) -> None:
        """Rebuild or reload the ranker from the canonical JSONL manifest."""
        self._chunks = self.manifest.load()
        self._bm25 = None
        if not self._chunks:
            self._tokenized = []
            self._inverted_index = {}
            self._doc_lengths = []
            self._avgdl = 0.0
            self._idf = {}
            self._fingerprint = ""
            return

        if not self._try_load_cache(self._chunks):
            self._tokenized = [tokenize(chunk.text) for chunk in self._chunks]
            self._build_inverted_index()
            if self.cache_path is not None:
                self.save_cache(self.cache_path)

        self._compute_bm25_stats()
        self._bm25 = True if self._inverted_index else None

    def candidate_indices(self, terms: list[str]) -> list[int]:
        """Return sorted unique document indices appearing in at least one posting list."""
        matched: set[int] = set()
        for term in set(terms):
            for doc_idx, _tf in self._inverted_index.get(term, ()):
                matched.add(doc_idx)
        return sorted(matched)

    def query(self, text: str, n_results: int = 5) -> list[BM25Result]:
        """Return top-k source-linked chunks matching query terms, ranked by BM25."""
        if not text.strip():
            raise ValueError("query text cannot be empty")
        if n_results < 1:
            raise ValueError("n_results must be at least 1")
        terms = tokenize(text)
        if not terms or not self._inverted_index or self._avgdl <= 0.0:
            return []

        scores_by_doc: dict[int, float] = defaultdict(float)
        unique_terms = sorted(set(terms))  # stable float summation order across processes
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl

        for term in unique_terms:
            postings = self._inverted_index.get(term)
            if not postings:
                continue
            idf = self._idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            for doc_idx, tf in postings:
                dl = self._doc_lengths[doc_idx]
                norm = 1.0 - b + b * (dl / avgdl)
                denom = tf + k1 * norm
                if denom > 0.0:
                    scores_by_doc[doc_idx] += idf * ((tf * (k1 + 1.0)) / denom)

        if not scores_by_doc:
            return []

        # Ties are broken by chunk_id before the cut-off, so results do not depend on visit order.
        top_items = heapq.nsmallest(
            n_results,
            scores_by_doc.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].chunk_id),
        )
        return [
            BM25Result(chunk=self._chunks[index], score=score)
            for index, score in top_items
        ]

    @property
    def count(self) -> int:
        """Return the number of canonical chunks in the BM25 corpus."""
        return len(self._chunks)