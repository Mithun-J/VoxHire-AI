"""
Local RAG & Local LLM Engine for VoxHire AI.

Provides:
1. Local semantic + lexical hybrid retrieval (offline HuggingFace DistilBERT embeddings + BM25)
2. Structured resume chunking + curated technical interview rubric knowledge base
3. Auto-bootstrapped local Ollama inference (llama3.1 / mistral / llama3.2)
4. Dynamic resume-grounded question generation, context-aware follow-ups, and rubric-calibrated answer evaluation
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import requests


# ---------------------------------------------------------------------------
# Curated Domain & Rubric Knowledge Base for Technical Interview RAG
# ---------------------------------------------------------------------------
DOMAIN_KNOWLEDGE_BASE: List[Dict[str, str]] = [
    {
        "id": "backend_api",
        "domain": "Backend APIs & Web Services",
        "keywords": "flask fastapi django express node rest api endpoint middleware auth jwt session validation rate limit",
        "probe_angle": "request validation, authentication/session boundaries, error handling, and concurrency under load",
        "rubric": "Strong answers explain schema validation, status codes, idempotency, database session lifecycle, auth checks, and concrete latency or error-rate trade-offs."
    },
    {
        "id": "databases_sql",
        "domain": "Databases & Query Optimization",
        "keywords": "sql postgres postgresql mysql sqlite mongodb orm sqlalchemy index schema query transaction migration join",
        "probe_angle": "schema normalization vs denormalization, indexing strategy, N+1 queries, and transaction isolation",
        "rubric": "Strong answers reference specific tables/relationships, index choices (B-tree/composite), query plan inspection (EXPLAIN), connection pooling, and data consistency."
    },
    {
        "id": "caching_async",
        "domain": "Caching, Queues & Asynchronous Pipelines",
        "keywords": "redis cache celery rabbitmq kafka async worker queue background task webhook websocket",
        "probe_angle": "cache invalidation, TTL strategy, backpressure, retries, and decoupling slow work from request latency",
        "rubric": "Strong answers cover cache hit ratios, invalidation triggers, idempotent retries, dead-letter handling, and measurable p95 latency improvements."
    },
    {
        "id": "ml_modeling",
        "domain": "Machine Learning & Validation",
        "keywords": "machine learning scikit-learn xgboost lightgbm random forest feature engineering cross validation classification regression",
        "probe_angle": "preventing data leakage, feature selection, class imbalance handling, and offline-to-online evaluation metrics",
        "rubric": "Strong answers justify metric choices (F1, ROC-AUC, PR-AUC), describe train/val/test splitting without leakage, hyperparameter tuning, and baseline comparisons."
    },
    {
        "id": "deep_learning_cv",
        "domain": "Deep Learning & Computer Vision",
        "keywords": "pytorch tensorflow keras cnn resnet transformer vision opencv mediapipe image detection landmark classification",
        "probe_angle": "model architecture choices, training regularization, real-time inference latency, and edge-case failure modes",
        "rubric": "Strong answers explain layer/block design, augmentation, overfitting mitigation, FPS/memory constraints, and post-processing or smoothing thresholds."
    },
    {
        "id": "nlp_llm_rag",
        "domain": "NLP, LLMs & RAG Systems",
        "keywords": "nlp llm rag embedding vector faiss chroma langchain transformers bert gpt gemini ollama prompt retrieval chunking",
        "probe_angle": "chunking strategy, retrieval precision/recall, hallucination mitigation, structured output parsing, and inference latency",
        "rubric": "Strong answers detail chunk size/overlap, hybrid dense+lexical retrieval, grounding prompts, schema validation, fallback behavior, and evaluation benchmarks."
    },
    {
        "id": "frontend_ui",
        "domain": "Frontend Architecture & State",
        "keywords": "react javascript typescript html css tailwind nextjs vue state hooks dom accessibility responsive rendering",
        "probe_angle": "state synchronization, race conditions in async fetches, re-render optimization, and accessibility/responsive UX",
        "rubric": "Strong answers cover component boundaries, stale-closure/race-condition prevention, debouncing, error/loading states, and measurable UI responsiveness."
    },
    {
        "id": "devops_cloud",
        "domain": "Cloud, Containers & Deployment",
        "keywords": "docker kubernetes aws gcp azure linux nginx gunicorn ci/cd github actions terraform deployment",
        "probe_angle": "containerization, environment configuration, zero-downtime deployment, health checks, and secret management",
        "rubric": "Strong answers explain multi-stage builds, env isolation, logging/monitoring, rollback strategy, and resource/cost constraints."
    },
    {
        "id": "testing_debugging",
        "domain": "Testing, Reliability & Debugging",
        "keywords": "pytest unittest integration test mock debugging profiling memory leak race condition logging",
        "probe_angle": "reproducing intermittent failures, isolating root causes, boundary-case tests, and regression prevention",
        "rubric": "Strong answers walk through a concrete bug hypothesis, diagnostic tools/logs used, root cause fix, and automated tests added afterward."
    },
    {
        "id": "system_design",
        "domain": "System Design & Scalability",
        "keywords": "architecture distributed scalability throughput bottleneck load balancer sharding microservice monolith",
        "probe_angle": "bottleneck analysis, single points of failure, consistency vs availability trade-offs, and capacity estimation",
        "rubric": "Strong answers state assumptions, identify the primary bottleneck, justify component choices with numbers, and discuss failure recovery."
    },
    {
        "id": "behavioral_ownership",
        "domain": "Engineering Ownership & Collaboration",
        "keywords": "team lead mentor agile sprint deadline conflict stakeholder review code ownership impact",
        "probe_angle": "handling ambiguous requirements, resolving technical disagreements with data, and measurable project outcomes",
        "rubric": "Strong answers follow Situation-Task-Action-Result (STAR), clarify the candidate's individual decisions, and quantify the outcome."
    },
]


# ---------------------------------------------------------------------------
# Text Normalization & Tokenization Utilities
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "that", "this", "these", "those", "it", "its", "i",
    "my", "we", "our", "you", "your", "they", "their", "using", "used", "use",
    "into", "about", "over", "under", "through", "between", "such", "also",
})

_TECH_SECTION_HEADERS = (
    "experience", "work experience", "employment", "internships", "internship",
    "projects", "key projects", "academic projects", "personal projects",
    "technical skills", "skills", "core competencies", "technologies",
    "education", "certifications", "achievements", "publications", "summary",
    "profile", "objective", "leadership", "activities",
)


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9+#._/-]*", (text or "").lower())
    return [t.strip("._/-") for t in tokens if len(t.strip("._/-")) > 1 and t.strip("._/-") not in _STOPWORDS]


def _clean_resume_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"-\n([a-z])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _detect_section(line: str) -> Optional[str]:
    stripped = re.sub(r"[:|\-_=•*#]+", " ", line).strip().lower()
    if not stripped or len(stripped) > 45 or len(stripped.split()) > 5:
        return None
    for header in _TECH_SECTION_HEADERS:
        if stripped == header or stripped.startswith(header + " "):
            if "project" in header:
                return "Projects"
            if "experience" in header or "employment" in header or "intern" in header:
                return "Experience"
            if "skill" in header or "technolog" in header or "competenc" in header:
                return "Skills"
            if "education" in header:
                return "Education"
            if "certif" in header or "achiev" in header or "publicat" in header:
                return "Achievements"
            return header.title()
    return None


@dataclass
class ResumeChunk:
    chunk_id: int
    section: str
    text: str
    tokens: List[str] = field(default_factory=list)


def chunk_resume(resume_text: str, max_chars: int = 440, min_chars: int = 90) -> List[ResumeChunk]:
    """Split a resume into section-aware semantic chunks without shattering project bullets."""
    cleaned = _clean_resume_text(resume_text)
    if not cleaned:
        return []

    lines = [ln.strip() for ln in cleaned.split("\n")]
    current_section = "Overview"
    section_blocks: List[Tuple[str, str]] = []
    buffer: List[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                section_blocks.append((current_section, joined))
            buffer.clear()

    for line in lines:
        if not line:
            flush_buffer()
            continue
        detected = _detect_section(line)
        if detected:
            flush_buffer()
            current_section = detected
            continue
        # Start a new block on strong bullet boundaries when buffer is already sizable
        is_bullet = bool(re.match(r"^(?:[-*•▪◦]|\d+[.)])\s+", line))
        cur_len = sum(len(x) for x in buffer)
        if is_bullet and cur_len >= max_chars * 0.65:
            flush_buffer()
        buffer.append(line)
        if sum(len(x) for x in buffer) >= max_chars:
            flush_buffer()
    flush_buffer()

    # Merge tiny consecutive blocks within the same section
    merged: List[Tuple[str, str]] = []
    for sec, blk in section_blocks:
        if merged and merged[-1][0] == sec and len(merged[-1][1]) < min_chars and (len(merged[-1][1]) + len(blk) + 1) <= max_chars + 120:
            merged[-1] = (sec, f"{merged[-1][1]}\n{blk}")
        elif len(blk) < 40 and merged and merged[-1][0] == sec:
            merged[-1] = (sec, f"{merged[-1][1]}\n{blk}")
        else:
            merged.append((sec, blk))

    # Fallback sliding-window split if resume had no line breaks/paragraphs
    final_chunks: List[ResumeChunk] = []
    for sec, blk in merged:
        if len(blk) <= max_chars + 140:
            formatted = f"[{sec}] {blk}"
            final_chunks.append(ResumeChunk(len(final_chunks), sec, formatted, _tokenize(formatted)))
        else:
            words = blk.split()
            step = 55
            win = 75
            for start in range(0, len(words), step):
                part = " ".join(words[start:start + win]).strip()
                if not part:
                    continue
                formatted = f"[{sec}] {part}"
                final_chunks.append(ResumeChunk(len(final_chunks), sec, formatted, _tokenize(formatted)))
                if start + win >= len(words):
                    break

    return final_chunks[:40]


# ---------------------------------------------------------------------------
# Local Semantic Embedder (Offline HuggingFace DistilBERT + Safe Fallback)
# ---------------------------------------------------------------------------
class LocalSemanticEmbedder:
    """Lazy-loaded offline DistilBERT sentence embedder with L2-normalized mean pooling."""

    def __init__(self, model_name: str = "distilbert-base-uncased") -> None:
        self.model_name = model_name
        self._lock = threading.Lock()
        self._loaded = False
        self._available = False
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: str = "cpu"

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._available
        with self._lock:
            if self._loaded:
                return self._available
            try:
                import sys

                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                try:
                    import torchaudio  # noqa: F401
                except Exception:
                    sys.modules["torchaudio"] = None  # Guard against broken user-site torchaudio .pyd

                import torch
                from transformers import AutoModel, AutoTokenizer

                self._torch = torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True).eval().to(self._device)
                self._available = True
                print(f"✔ RAG local embedder loaded ({self.model_name} on {self._device})")
            except Exception as exc:
                self._available = False
                print(f"⚠️ Local DistilBERT embedder unavailable ({exc}); using BM25 lexical retrieval.")
            finally:
                self._loaded = True
            return self._available

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        if not texts or not self._ensure_loaded():
            return None
        torch = self._torch
        with torch.inference_mode():
            enc = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self._device)
            outputs = self._model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            summed = (outputs.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            return normalized.detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Hybrid BM25 + Dense Vector Index
# ---------------------------------------------------------------------------
class HybridVectorIndex:
    """Combines dense DistilBERT cosine similarity with BM25 lexical matching."""

    def __init__(self, docs: List[str], metadata: List[Dict[str, Any]], embedder: LocalSemanticEmbedder) -> None:
        self.docs = docs
        self.metadata = metadata
        self.embedder = embedder
        self.doc_tokens = [_tokenize(d) for d in docs]
        self.doc_tfs = [Counter(toks) for toks in self.doc_tokens]
        self.avg_dl = (sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)) if self.doc_tokens else 1.0
        self.idf: Dict[str, float] = {}
        n_docs = len(self.doc_tokens)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        self.embeddings = embedder.encode(docs) if docs else None

    def _bm25_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs), dtype=np.float32)
        if not self.docs or not query_tokens:
            return scores
        k1 = 1.5
        b = 0.75
        for i, tf in enumerate(self.doc_tfs):
            dl = max(1, len(self.doc_tokens[i]))
            s = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                f = tf[q]
                idf = self.idf.get(q, 0.0)
                s += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / self.avg_dl))))
            scores[i] = s
        max_s = float(scores.max()) if len(scores) else 0.0
        if max_s > 1e-6:
            scores = scores / max_s
        return scores

    def search(self, query: str, top_k: int = 3, exclude_indices: Optional[set] = None) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        exclude = exclude_indices or set()
        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)

        if self.embeddings is not None:
            q_emb = self.embedder.encode([query])
            if q_emb is not None:
                dense = np.clip((self.embeddings @ q_emb[0]), -1.0, 1.0)
                dense_norm = (dense + 1.0) * 0.5
                combined = 0.65 * dense_norm + 0.35 * bm25
            else:
                combined = bm25
        else:
            combined = bm25

        ranked_indices = np.argsort(-combined)
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            idx_int = int(idx)
            if idx_int in exclude:
                continue
            results.append({
                "index": idx_int,
                "score": float(combined[idx_int]),
                "text": self.docs[idx_int],
                "meta": self.metadata[idx_int],
            })
            if len(results) >= top_k:
                break
        return results


# ---------------------------------------------------------------------------
# Local Ollama LLM Client (with Auto-Start & Model Selection)
# ---------------------------------------------------------------------------
class LocalLLMClient:
    """Manages local Ollama inference on GPU/CPU with automatic daemon startup."""

    PREFERRED_MODELS = (
        "llama3.1:latest",
        "llama3.1",
        "mistral:7b-instruct",
        "mistral:latest",
        "mistral",
        "llama3.2:3b",
    )

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self._lock = threading.Lock()
        self._cached_models: List[str] = []
        self._models_checked_at = 0.0
        self._spawned_process: Optional[subprocess.Popen] = None

    def _find_ollama_exe(self) -> Optional[str]:
        found = shutil.which("ollama")
        if found:
            return found
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        if local_appdata:
            candidate = os.path.join(local_appdata, "Programs", "Ollama", "ollama.exe")
            if os.path.isfile(candidate):
                return candidate
        return None

    def _fetch_tags(self, timeout: float = 1.5) -> List[str]:
        resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return [m.get("name", "") for m in models if m.get("name")]

    def ensure_running(self, auto_start: bool = True) -> List[str]:
        now = time.time()
        if self._cached_models and (now - self._models_checked_at) < 30.0:
            return self._cached_models

        with self._lock:
            try:
                tags = self._fetch_tags(timeout=1.5)
                if tags:
                    self._cached_models = tags
                    self._models_checked_at = time.time()
                    return tags
            except Exception:
                pass

            if not auto_start:
                return []

            exe = self._find_ollama_exe()
            if not exe:
                return []

            try:
                creation_flags = 0
                startupinfo = None
                if os.name == "nt":
                    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    startupinfo.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
                if self._spawned_process is None or self._spawned_process.poll() is not None:
                    self._spawned_process = subprocess.Popen(
                        [exe, "serve"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        startupinfo=startupinfo,
                        creationflags=creation_flags,
                    )
                deadline = time.time() + 15.0
                while time.time() < deadline:
                    try:
                        tags = self._fetch_tags(timeout=1.5)
                        if tags:
                            self._cached_models = tags
                            self._models_checked_at = time.time()
                            print(f"✔ Local Ollama daemon ready ({', '.join(tags)})")
                            return tags
                    except Exception:
                        time.sleep(0.35)
            except Exception as exc:
                print(f"⚠️ Could not auto-start Ollama: {exc}")
            return []

    def select_model(self, preferred: Optional[str] = None) -> Optional[str]:
        available = self.ensure_running(auto_start=True)
        if not available:
            return None
        env_model = preferred or os.getenv("VOXHIRE_LOCAL_MODEL")
        if env_model:
            for m in available:
                if m == env_model or m.split(":")[0] == env_model:
                    return m
        for pref in self.PREFERRED_MODELS:
            for m in available:
                if m == pref or m.split(":")[0] == pref.split(":")[0]:
                    return m
        return available[0]

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        expect_json: bool = False,
        model: Optional[str] = None,
        timeout: float = 90.0,
        num_predict: int = 512,
    ) -> str:
        chosen = self.select_model(preferred=model)
        if not chosen:
            raise RuntimeError("No local Ollama model available.")

        payload: Dict[str, Any] = {
            "model": chosen,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
        }
        if expect_json:
            payload["format"] = "json"

        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=(3.0, timeout))
        resp.raise_for_status()
        content = (resp.json().get("message") or {}).get("content") or ""
        return content.strip()


# ---------------------------------------------------------------------------
# Main RAG Interview Engine
# ---------------------------------------------------------------------------
def _safe_json_extract(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        loaded = json.loads(text)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                loaded = json.loads(match.group())
                return loaded if isinstance(loaded, dict) else {}
            except Exception:
                return {}
        return {}


class InterviewRAGEngine:
    """Coordinates Resume RAG indexing, Domain Knowledge Retrieval, and Local LLM generation/evaluation."""

    def __init__(self) -> None:
        self.embedder = LocalSemanticEmbedder("distilbert-base-uncased")
        self.llm = LocalLLMClient()
        self._domain_index: Optional[HybridVectorIndex] = None
        self._resume_cache: Dict[str, Tuple[List[ResumeChunk], HybridVectorIndex]] = {}
        self._cache_lock = threading.Lock()

    def _get_domain_index(self) -> HybridVectorIndex:
        if self._domain_index is None:
            docs = [
                f"{item['domain']}. Keywords: {item['keywords']}. Focus: {item['probe_angle']}. Rubric: {item['rubric']}"
                for item in DOMAIN_KNOWLEDGE_BASE
            ]
            self._domain_index = HybridVectorIndex(docs, DOMAIN_KNOWLEDGE_BASE, self.embedder)
        return self._domain_index

    def get_resume_index(self, resume_text: str) -> Tuple[List[ResumeChunk], Optional[HybridVectorIndex]]:
        cleaned = _clean_resume_text(resume_text)
        if not cleaned:
            return [], None
        key = hashlib.sha256(cleaned.encode("utf-8", errors="ignore")).hexdigest()[:24]
        with self._cache_lock:
            if key in self._resume_cache:
                return self._resume_cache[key]

        chunks = chunk_resume(cleaned)
        if not chunks:
            return [], None
        docs = [c.text for c in chunks]
        metas = [{"chunk_id": c.chunk_id, "section": c.section} for c in chunks]
        index = HybridVectorIndex(docs, metas, self.embedder)
        with self._cache_lock:
            if len(self._resume_cache) >= 24:
                oldest = next(iter(self._resume_cache))
                del self._resume_cache[oldest]
            self._resume_cache[key] = (chunks, index)
        return chunks, index

    def _retrieve_diverse_resume_facets(self, resume_text: str, count: int = 5) -> List[Dict[str, Any]]:
        chunks, r_index = self.get_resume_index(resume_text)
        if not chunks or r_index is None:
            return []

        facet_queries = [
            "software projects built architecture system design implementation features",
            "work experience internship production impact responsibilities achievements",
            "backend api database sql rest python flask fastapi django server",
            "machine learning deep learning nlp ai model training dataset accuracy",
            "frontend ui react javascript typescript testing docker deployment performance",
        ]

        d_index = self._get_domain_index()
        used_chunk_indices: set = set()
        used_domain_indices: set = set()
        selected: List[Dict[str, Any]] = []

        for q in facet_queries:
            if len(selected) >= count or len(used_chunk_indices) >= len(chunks):
                break
            hits = r_index.search(q, top_k=2, exclude_indices=used_chunk_indices)
            if hits:
                top_hit = hits[0]
                used_chunk_indices.add(top_hit["index"])
                domain_hits = d_index.search(top_hit["text"], top_k=2, exclude_indices=used_domain_indices)
                if not domain_hits:
                    domain_hits = d_index.search(top_hit["text"], top_k=1)
                if domain_hits:
                    used_domain_indices.add(domain_hits[0]["index"])
                selected.append({
                    "chunk": top_hit["text"],
                    "section": top_hit["meta"].get("section", "Resume"),
                    "domain": domain_hits[0]["meta"] if domain_hits else DOMAIN_KNOWLEDGE_BASE[0],
                })

        # Fill remaining slots from untouched chunks first
        for c in chunks:
            if len(selected) >= count:
                break
            if c.chunk_id not in used_chunk_indices:
                used_chunk_indices.add(c.chunk_id)
                domain_hits = d_index.search(c.text, top_k=1, exclude_indices=used_domain_indices) or d_index.search(c.text, top_k=1)
                if domain_hits:
                    used_domain_indices.add(domain_hits[0]["index"])
                selected.append({
                    "chunk": c.text,
                    "section": c.section,
                    "domain": domain_hits[0]["meta"] if domain_hits else DOMAIN_KNOWLEDGE_BASE[0],
                })

        # For very short resumes (< count chunks), cycle chunks round-robin paired with distinct unused domains
        rr_idx = 0
        while len(selected) < count and chunks:
            c = chunks[rr_idx % len(chunks)]
            rr_idx += 1
            domain_hits = d_index.search(c.text, top_k=1, exclude_indices=used_domain_indices) or d_index.search(c.text, top_k=1)
            if domain_hits:
                used_domain_indices.add(domain_hits[0]["index"])
            selected.append({
                "chunk": c.text,
                "section": c.section,
                "domain": domain_hits[0]["meta"] if domain_hits else DOMAIN_KNOWLEDGE_BASE[rr_idx % len(DOMAIN_KNOWLEDGE_BASE)],
            })
        return selected

    def _synthesize_grounded_question(self, facet: Dict[str, Any], idx: int) -> str:
        chunk_body = re.sub(r"^\[[^\]]+\]\s*", "", facet["chunk"]).strip()
        # Extract meaningful phrases/technologies from the actual chunk
        snippet = re.split(r"[.\n;]", chunk_body)[0].strip()
        if len(snippet) > 110:
            snippet = snippet[:107].rsplit(" ", 1)[0].strip()
        domain_meta = facet["domain"]
        angle_parts = [p.strip() for p in domain_meta["probe_angle"].replace(" and ", ", ").split(",") if p.strip()]
        angle = " and ".join(angle_parts[:2]) if angle_parts else domain_meta["probe_angle"]
        templates = [
            f"In your {facet['section'].lower()} work on \"{snippet}\", how did you handle {angle}?",
            f"Looking at \"{snippet}\" on your resume, what key trade-offs did you make around {angle}?",
            f"Walk me through the architecture behind \"{snippet}\"—how did you design it for {angle}?",
            f"When building \"{snippet}\", what bottleneck or edge case came up around {angle}, and how did you verify the fix?",
            f"For \"{snippet}\", how would you scale or improve {angle} under heavier production load?",
        ]
        return templates[idx % len(templates)]

    def _is_too_similar(self, candidate: str, existing: List[str]) -> bool:
        c_toks = set(_tokenize(candidate))
        if len(c_toks) < 4:
            return True
        for q in existing:
            q_toks = set(_tokenize(q))
            if not q_toks:
                continue
            jaccard = len(c_toks & q_toks) / len(c_toks | q_toks)
            if jaccard >= 0.72:
                return True
        return False

    def generate_resume_questions(
        self,
        resume_text: str,
        count: int = 5,
        cloud_fallback_fn: Optional[Callable[[str, float], str]] = None,
    ) -> Tuple[List[str], Optional[str]]:
        """
        Generate `count` dynamic, resume-specific technical questions plus an optional tailored intro project question.
        """
        facets = self._retrieve_diverse_resume_facets(resume_text, count=count)
        if not facets:
            return [], None

        evidence_blocks = []
        for i, f in enumerate(facets, start=1):
            evidence_blocks.append(
                f"Focus Area {i} ({f['section']} — {f['domain']['domain']}):\n"
                f"Resume Evidence: {f['chunk']}\n"
                f"Technical Angle to Probe: {f['domain']['probe_angle']}"
            )
        rag_context = "\n\n".join(evidence_blocks)

        system_msg = (
            "You are VoxHire AI, a senior technical interviewer. "
            "Generate sharp, non-generic technical interview questions strictly grounded in the retrieved resume evidence. "
            "Every question MUST name specific projects, tools, technologies, or systems from its corresponding Focus Area."
        )
        user_msg = (
            f"Using the {len(facets)} retrieved Focus Areas below, generate exactly {count} distinct technical questions "
            f"(one per Focus Area, in 'resume_questions' array of exact length {count}) and 1 tailored opening project challenge question "
            f"('opening_project_question') based on Focus Area 1.\n\n"
            f"Rules:\n"
            f"- Every question in 'resume_questions' must target a different technical angle and name concrete projects or tools from its Focus Area.\n"
            f"- Ask real engineering questions (architecture, trade-offs, failure modes, metrics, edge cases).\n"
            f"- Do NOT ask generic filler questions.\n"
            f"- Keep each question concise (1-2 sentences, ending with '?').\n"
            f"- Output ONLY valid JSON in this exact schema:\n"
            f'{{"opening_project_question": "...", "resume_questions": ["q1", "q2", "q3", "q4", "q5"]}}\n\n'
            f"Retrieved Resume Context:\n{rag_context}"
        )

        raw = ""
        try:
            raw = self.llm.chat(
                [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                temperature=0.5,
                expect_json=True,
                num_predict=650,
            )
        except Exception as local_err:
            print(f"⚠️ Local LLM question generation failed ({local_err})")
            if cloud_fallback_fn is not None:
                try:
                    raw = cloud_fallback_fn(f"{system_msg}\n\n{user_msg}", 0.5)
                except Exception as cloud_err:
                    print(f"⚠️ Cloud fallback failed: {cloud_err}")

        parsed = _safe_json_extract(raw)
        opening_q = parsed.get("opening_project_question")
        if isinstance(opening_q, str):
            opening_q = opening_q.strip()
            if len(opening_q) < 15:
                opening_q = None
        else:
            opening_q = None

        raw_qs = parsed.get("resume_questions") or []
        questions: List[str] = []
        if isinstance(raw_qs, list):
            for q in raw_qs:
                if not isinstance(q, str):
                    continue
                cleaned = q.strip()
                if len(cleaned) < 15:
                    continue
                if not cleaned.endswith("?"):
                    cleaned = cleaned.rstrip(".!") + "?"
                if not self._is_too_similar(cleaned, questions):
                    questions.append(cleaned)
                if len(questions) >= count:
                    break

        # Fill any missing slots directly from retrieved RAG facets (never generic boilerplate)
        for idx, facet in enumerate(facets):
            if len(questions) >= count:
                break
            synthesized = self._synthesize_grounded_question(facet, idx)
            if not self._is_too_similar(synthesized, questions):
                questions.append(synthesized)

        if not opening_q and facets:
            opening_q = self._synthesize_grounded_question(facets[0], 3)

        return questions[:count], opening_q

    def generate_followup(
        self,
        original_question: str,
        candidate_answer: str,
        resume_text: str = "",
        cloud_fallback_fn: Optional[Callable[[str, float], str]] = None,
    ) -> str:
        """Generate a dynamic RAG-grounded follow-up probing the candidate's answer against their resume."""
        answer_clean = (candidate_answer or "").strip()
        query = f"{original_question} {answer_clean}".strip()

        _, r_index = self.get_resume_index(resume_text)
        resume_hits = r_index.search(query, top_k=2) if r_index else []
        domain_hits = self._get_domain_index().search(query, top_k=1)

        evidence_text = "\n".join(h["text"] for h in resume_hits) if resume_hits else "No additional resume context."
        probe_hint = domain_hits[0]["meta"]["probe_angle"] if domain_hits else "technical trade-offs and edge cases"

        if len(answer_clean.split()) < 4:
            if resume_hits:
                snippet = re.sub(r"^\[[^\]]+\]\s*", "", resume_hits[0]["text"]).split("\n")[0][:90].strip()
                return f"Could you walk through a concrete example from \"{snippet}\", specifically covering {probe_hint}?"
            return f"Could you share a specific example and explain the main technical trade-offs around {probe_hint}?"

        system_msg = (
            "You are VoxHire AI, an attentive senior technical interviewer. "
            "Ask ONE sharp, natural follow-up question that probes deeper into what the candidate just said "
            "and cross-references their resume context when relevant."
        )
        user_msg = (
            f"Original Question: {original_question}\n"
            f"Candidate's Answer: {answer_clean}\n"
            f"Relevant Resume Evidence:\n{evidence_text}\n"
            f"Key Engineering Focus: {probe_hint}\n\n"
            f"Ask ONE concise, conversational follow-up question (1-2 sentences) probing a specific claim, "
            f"missing metric, edge case, or architectural trade-off in their answer.\n"
            f"Output ONLY the question text, no JSON, no preamble."
        )

        try:
            resp = self.llm.chat(
                [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                temperature=0.55,
                expect_json=False,
                num_predict=140,
            )
            cleaned = resp.strip().strip('"\'')
            if cleaned.startswith("{"):
                p = _safe_json_extract(cleaned)
                cleaned = str(p.get("question") or p.get("followup_question") or "").strip()
            if len(cleaned) >= 12:
                return cleaned if cleaned.endswith("?") else cleaned.rstrip(".!") + "?"
        except Exception as local_err:
            print(f"⚠️ Local follow-up generation failed ({local_err})")
            if cloud_fallback_fn is not None:
                try:
                    resp = cloud_fallback_fn(f"{system_msg}\n\n{user_msg}", 0.55)
                    cleaned = resp.strip().strip('"\'')
                    if len(cleaned) >= 12:
                        return cleaned
                except Exception:
                    pass

        # Deterministic RAG-grounded fallback
        ans_terms = [t for t in _tokenize(answer_clean) if len(t) >= 4][:3]
        if ans_terms:
            return f"You mentioned {', '.join(ans_terms)}—what specific trade-offs or failure cases did you run into there?"
        return f"Could you walk through the concrete implementation details and {probe_hint} you used there?"

    def _compute_semantic_alignment(self, question: str, answer: str, context_text: str) -> float:
        """Compute local semantic alignment [0, 1] between answer and (question + retrieved context)."""
        a_clean = (answer or "").strip()
        if not a_clean:
            return 0.0

        # Lexical overlap component
        ref_tokens = set(_tokenize(f"{question} {context_text}"))
        ans_tokens = set(_tokenize(a_clean))
        lexical = (len(ref_tokens & ans_tokens) / max(1, min(len(ref_tokens), 12))) if ref_tokens else 0.0
        lexical = min(1.0, lexical)

        # Dense DistilBERT cosine similarity component
        embs = self.embedder.encode([f"{question}\n{context_text[:400]}", a_clean])
        if embs is not None and len(embs) == 2:
            cos_sim = float(np.clip(embs[0] @ embs[1], 0.0, 1.0))
            return round(0.7 * cos_sim + 0.3 * lexical, 4)
        return round(lexical, 4)

    def evaluate_answer(
        self,
        question: str,
        candidate_answer: str,
        resume_text: str = "",
        cloud_fallback_fn: Optional[Callable[[str, float], str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a candidate's spoken answer using RAG-retrieved resume context, domain rubrics,
        local semantic alignment, and local LLM rubric scoring.
        """
        answer_clean = (candidate_answer or "").strip()
        words = [w for w in answer_clean.split() if w]
        word_count = len(words)
        if word_count == 0:
            return {"score": 0.0, "comment": "No answer provided.", "improved_answer": ""}

        query = f"{question} {answer_clean}"
        _, r_index = self.get_resume_index(resume_text)
        resume_hits = r_index.search(query, top_k=2) if r_index else []
        domain_hits = self._get_domain_index().search(query, top_k=2)

        resume_ctx = "\n".join(h["text"] for h in resume_hits) if resume_hits else "None provided."
        rubric_ctx = "\n".join(
            f"- {h['meta']['domain']}: {h['meta']['rubric']}" for h in domain_hits
        )

        alignment = self._compute_semantic_alignment(question, answer_clean, f"{resume_ctx}\n{rubric_ctx}")

        system_msg = (
            "You are VoxHire AI, a strict, fair senior technical interviewer grading a candidate's response. "
            "Use the retrieved resume context and domain rubric to judge accuracy, technical depth, specificity, and relevance."
        )
        user_msg = (
            f"Question: {question}\n"
            f"Candidate Answer ({word_count} words): {answer_clean}\n\n"
            f"Retrieved Resume Context:\n{resume_ctx}\n\n"
            f"Evaluation Rubric Criteria:\n{rubric_ctx}\n\n"
            f"Score strictly on 0-100 using:\n"
            f"- Technical accuracy & correctness (0-35)\n"
            f"- Depth, architecture & concrete metrics/examples (0-30)\n"
            f"- Clarity & structure (0-20)\n"
            f"- Direct relevance to the question & candidate's resume (0-15)\n\n"
            f"Be honest: vague, off-topic, or one-sentence answers must score low (<45). "
            f"Output ONLY valid JSON with exact keys:\n"
            f'{{"score": <number 0-100>, "comment": "<2-3 concise sentences noting strengths and gaps>", '
            f'"improved_answer": "<concise stronger answer grounded in their context>"}}'
        )

        raw = ""
        try:
            raw = self.llm.chat(
                [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                temperature=0.15,
                expect_json=True,
                num_predict=420,
            )
        except Exception as local_err:
            print(f"⚠️ Local LLM evaluation failed ({local_err})")
            if cloud_fallback_fn is not None:
                try:
                    raw = cloud_fallback_fn(f"{system_msg}\n\n{user_msg}", 0.1)
                except Exception:
                    pass

        parsed = _safe_json_extract(raw)
        if parsed and "score" in parsed:
            try:
                llm_score = float(parsed.get("score", 0.0))
            except (TypeError, ValueError):
                llm_score = 0.0

            # Calibrate against local semantic alignment & answer length so off-topic/tiny answers cannot inflate
            if word_count < 5:
                llm_score = min(llm_score, 30.0)
            elif word_count < 15:
                llm_score = min(llm_score, 60.0)
            if alignment < 0.22 and word_count >= 5:
                llm_score = min(llm_score, 48.0)

            final_score = round(max(0.0, min(100.0, llm_score)), 1)
            comment = str(parsed.get("comment") or "").strip()
            improved = str(parsed.get("improved_answer") or "").strip()
            if comment:
                return {
                    "score": final_score,
                    "comment": comment,
                    "improved_answer": improved,
                }

        # Local Semantic + Rubric Fallback (no blind word-count inflation)
        has_metrics = bool(re.search(r"\b\d+(?:\.\d+)?%|\b\d+\s*(?:ms|s|x|gb|mb|k|m)\b", answer_clean.lower()))
        depth_bonus = min(22.0, word_count * 0.45) + (8.0 if has_metrics else 0.0)
        semantic_base = alignment * 68.0
        fallback_score = semantic_base + depth_bonus
        if word_count < 5:
            fallback_score = min(fallback_score, 28.0)
        elif word_count < 15:
            fallback_score = min(fallback_score, 55.0)
        fallback_score = round(max(15.0, min(88.0, fallback_score)), 1)

        top_rubric = domain_hits[0]["meta"]["rubric"] if domain_hits else "Cover core design decisions, metrics, and edge cases."
        return {
            "score": fallback_score,
            "comment": f"Local semantic evaluation (alignment {int(alignment * 100)}%): {top_rubric}",
            "improved_answer": (
                "Structure your answer with the concrete problem context, the exact implementation or architecture you chose, "
                "one quantified result (latency, accuracy, or throughput), and an edge case or trade-off you handled."
            ),
        }


# Global lazy singleton used by app.py
rag_engine = InterviewRAGEngine()
