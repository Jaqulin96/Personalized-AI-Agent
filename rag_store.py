"""
Pluggable Local RAG Database abstraction mirroring the architecture diagram:
    Personal documents -> Local database (DuckDB / ChromaDB / SQLite Hybrid)

Out of the box (zero extra pip installs on Anaconda Python 3.7), it uses
SQLiteHybridStore: persistent SQLite storage + hybrid TF-IDF (word+char)
cosine similarity + BM25 lexical scoring.

If `duckdb` or `chromadb` is installed, you can select DB_BACKEND=duckdb or
DB_BACKEND=chroma without changing any agent code.
"""
import json
import math
import os
import re
import sqlite3
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-zA-Z0-9\+#\.]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "has", "have", "her", "his", "how", "i", "in", "is", "it",
    "many", "me", "my", "of", "on", "or", "she", "tell", "that", "the",
    "their", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "with", "would", "you", "your", "about", "can", "could", "give",
    "list", "show", "please", "mention", "mentioned", "does", "resume",
    "jaqulin", "simran", "candidate", "profile", "say", "says",
}


def _tokenize(text: str) -> List[str]:
    tokens = [t.lower().strip(".") for t in TOKEN_RE.findall(text or "")]
    return [t for t in tokens if t and t not in STOPWORDS and len(t) > 1]


def expand_query(query: str) -> str:
    """Expand common HR / ITAM abbreviations so retrieval matches exact resume wording."""
    q = (query or "").lower()
    extras = []
    map_terms = {
        "email": "jaqie14@gmail.com contact",
        "mail": "email contact",
        "phone": "mobile +91 contact number",
        "mobile": "phone +91 contact number",
        "call": "mobile phone contact",
        "contact": "email mobile location",
        "degree": "education b.e eee anna university 2017",
        "college": "education anna university chennai",
        "university": "education anna university chennai",
        "graduat": "education 2017 anna university",
        "award": "trendsetter iet",
        "salary": "compensation pay ctc expected",
        "ctc": "salary compensation expected",
        "notice period": "joining availability notice",
        "servicenow": "snow sNow cmdb",
        "snow": "servicenow cmdb",
        "windows 10": "win 10 migration",
        "win10": "win 10 migration",
        "windows 11": "win 11 migration",
        "win11": "win 11 migration",
        "current role": "present may'26 dxc lead",
        "latest role": "present may'26 dxc lead",
        "current job": "present may'26 dxc lead",
        "current company": "dxc technologies present",
        "companies": "dxc inspirisys wipro valeo standard chartered",
        "experience": "years synopsis dxc inspirisys wipro",
        "skill": "skills tools inventory governance lifecycle",
        "tool": "skills servicenow bmc remedy sccm altris jira grafana",
        "kpi": "metrics reconciliation active non-active completeness",
        "disposal": "e-waste degauss kill disk cod write-off blancco",
        "certificate": "cod kill disk degauss",
        "location": "chennai countries sites pan india",
        "country": "28 countries 150 sites ams apj emea",
        "countries": "28 countries 150 sites ams apj emea",
        "site": "150 sites 109 locations 3 sites",
        "client": "automotive manufacturing valeo standard chartered",
        "valeo": "inspirisys 10000 altris chennai",
        "scb": "standard chartered bank wipro 50000 bmc remedy",
        "standard chartered": "wipro 50000 bmc remedy 109",
        "dxc": "automotive manufacturing governance reconciliation",
    }
    for key, val in map_terms.items():
        if key in q:
            extras.append(val)
    return (query + " " + " ".join(extras)).strip()


def detect_available_backends() -> Dict[str, bool]:
    """Check which local database backends are installed."""
    available = {"sqlite": True, "duckdb": False, "chroma": False}
    try:
        import duckdb  # noqa: F401
        available["duckdb"] = True
    except ImportError:
        pass
    try:
        import chromadb  # noqa: F401
        available["chroma"] = True
    except ImportError:
        pass
    return available


class _HybridScorer:
    """In-memory hybrid BM25 + Word/Char TF-IDF index built from persisted DB chunks."""

    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.corpus = [
            "%s %s %s" % (c["section"], c["text"], c.get("keywords", "")) for c in chunks
        ]
        self.tokenized_docs = [_tokenize(txt) for txt in self.corpus]
        self.doc_freqs = Counter()
        self.avg_dl = 1.0
        self.word_vec = None
        self.word_mat = None
        self.char_vec = None
        self.char_mat = None
        if chunks:
            self._build()

    def _build(self):
        for toks in self.tokenized_docs:
            for t in set(toks):
                self.doc_freqs[t] += 1
        self.avg_dl = sum(len(t) for t in self.tokenized_docs) / float(len(self.tokenized_docs))
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.word_mat = self.word_vec.fit_transform(self.corpus)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.char_mat = self.char_vec.fit_transform(self.corpus)

    def _bm25_scores(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.tokenized_docs)
        scores = np.zeros(n_docs, dtype=np.float64)
        if not query_tokens or n_docs == 0:
            return scores
        for i, toks in enumerate(self.tokenized_docs):
            dl = len(toks)
            tf_map = Counter(toks)
            s = 0.0
            for qt in query_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / max(self.avg_dl, 1.0))
                s += idf * (tf * (k1 + 1.0)) / denom
            scores[i] = s
        max_s = scores.max()
        if max_s > 0:
            scores = scores / max_s
        return scores

    def search(self, query: str, top_k: int = 6, min_score: float = 0.06) -> List[Dict]:
        if not self.chunks:
            return []
        expanded = expand_query(query)
        q_tokens = _tokenize(expanded)
        raw_q_tokens = _tokenize(query)

        word_sim = cosine_similarity(self.word_vec.transform([expanded]), self.word_mat)[0]
        char_sim = cosine_similarity(self.char_vec.transform([expanded]), self.char_mat)[0]
        bm25_sim = self._bm25_scores(q_tokens)

        # Boost exact raw keyword matches in section header or chunk text
        header_boost = np.zeros(len(self.chunks), dtype=np.float64)
        if raw_q_tokens:
            for i, c in enumerate(self.chunks):
                sec_lower = c["section"].lower()
                txt_lower = c["text"].lower()
                hits = sum(1 for t in raw_q_tokens if t in sec_lower)
                body_hits = sum(1 for t in raw_q_tokens if t in txt_lower)
                header_boost[i] = min(0.25, hits * 0.08 + body_hits * 0.02)

        combined = 0.42 * word_sim + 0.18 * char_sim + 0.40 * bm25_sim + header_boost
        order = np.argsort(-combined)
        results = []
        for idx in order[:top_k]:
            score = float(combined[idx])
            if score < min_score and results:
                continue
            item = dict(self.chunks[idx])
            item["score"] = round(min(score, 1.0), 4)
            item["scores_detail"] = {
                "tfidf_word": round(float(word_sim[idx]), 4),
                "tfidf_char": round(float(char_sim[idx]), 4),
                "bm25": round(float(bm25_sim[idx]), 4),
                "header_boost": round(float(header_boost[idx]), 4),
            }
            results.append(item)
        return results


class SQLiteHybridStore:
    """Persistent local RAG store backed by SQLite + hybrid BM25/TF-IDF search."""

    backend_name = "SQLite Hybrid (BM25 + TF-IDF)"
    backend_id = "sqlite"

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()
        self._scorer = None
        self._chunks_cache = []
        self._reload_index()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    part INTEGER NOT NULL,
                    pages TEXT NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    enriched_text TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def replace_all(self, chunks: List[Dict]):
        with self._connect() as conn:
            conn.execute("DELETE FROM rag_chunks")
            conn.executemany(
                """
                INSERT INTO rag_chunks
                (chunk_id, source, doc_title, section, part, pages, page_start, page_end, text, enriched_text, keywords)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        c["source"],
                        c["doc_title"],
                        c["section"],
                        c["part"],
                        c["pages"],
                        c["page_start"],
                        c["page_end"],
                        c["text"],
                        c["enriched_text"],
                        c.get("keywords", ""),
                    )
                    for c in chunks
                ],
            )
            conn.commit()
        self._reload_index()

    def _reload_index(self):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, source, doc_title, section, part, pages, page_start, page_end, text, enriched_text, keywords FROM rag_chunks ORDER BY source, page_start, chunk_id"
            ).fetchall()
        self._chunks_cache = [dict(r) for r in rows]
        self._scorer = _HybridScorer(self._chunks_cache)

    def query(self, question: str, top_k: int = 6) -> List[Dict]:
        return self._scorer.search(question, top_k=top_k)

    def list_chunks(self) -> List[Dict]:
        return list(self._chunks_cache)

    def list_documents(self) -> List[Dict]:
        grouped = {}
        for c in self._chunks_cache:
            src = c["source"]
            if src not in grouped:
                grouped[src] = {
                    "source": src,
                    "doc_title": c["doc_title"],
                    "chunks": 0,
                    "pages": set(),
                }
            grouped[src]["chunks"] += 1
            for p in range(c["page_start"], c["page_end"] + 1):
                grouped[src]["pages"].add(p)
        result = []
        for item in sorted(grouped.values(), key=lambda x: x["source"]):
            result.append(
                {
                    "source": item["source"],
                    "doc_title": item["doc_title"],
                    "chunks": item["chunks"],
                    "page_count": len(item["pages"]),
                }
            )
        return result

    def stats(self) -> Dict:
        return {
            "backend_id": self.backend_id,
            "backend_name": self.backend_name,
            "db_path": self.db_path,
            "doc_count": len(self.list_documents()),
            "chunk_count": len(self._chunks_cache),
            "available_backends": detect_available_backends(),
        }


class DuckDBStore:
    """Optional DuckDB backend matching the architecture diagram (requires `pip install duckdb`)."""

    backend_name = "DuckDB Hybrid (BM25 + TF-IDF)"
    backend_id = "duckdb"

    def __init__(self, db_path: str):
        import duckdb  # raises ImportError if unavailable

        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._duckdb = duckdb
        self._init_schema()
        self._chunks_cache = []
        self._scorer = None
        self._reload_index()

    def _connect(self):
        return self._duckdb.connect(self.db_path)

    def _init_schema(self):
        con = self._connect()
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id VARCHAR PRIMARY KEY,
                source VARCHAR,
                doc_title VARCHAR,
                section VARCHAR,
                part INTEGER,
                pages VARCHAR,
                page_start INTEGER,
                page_end INTEGER,
                text VARCHAR,
                enriched_text VARCHAR,
                keywords VARCHAR
            )
            """
        )
        con.close()

    def replace_all(self, chunks: List[Dict]):
        con = self._connect()
        con.execute("DELETE FROM rag_chunks")
        for c in chunks:
            con.execute(
                "INSERT INTO rag_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    c["chunk_id"], c["source"], c["doc_title"], c["section"], c["part"],
                    c["pages"], c["page_start"], c["page_end"], c["text"], c["enriched_text"],
                    c.get("keywords", ""),
                ],
            )
        con.close()
        self._reload_index()

    def _reload_index(self):
        con = self._connect()
        rows = con.execute(
            "SELECT chunk_id, source, doc_title, section, part, pages, page_start, page_end, text, enriched_text, keywords FROM rag_chunks ORDER BY source, page_start, chunk_id"
        ).fetchall()
        con.close()
        cols = [
            "chunk_id", "source", "doc_title", "section", "part", "pages",
            "page_start", "page_end", "text", "enriched_text", "keywords",
        ]
        self._chunks_cache = [dict(zip(cols, r)) for r in rows]
        self._scorer = _HybridScorer(self._chunks_cache)

    def query(self, question: str, top_k: int = 6) -> List[Dict]:
        return self._scorer.search(question, top_k=top_k)

    def list_chunks(self) -> List[Dict]:
        return list(self._chunks_cache)

    def list_documents(self) -> List[Dict]:
        grouped = {}
        for c in self._chunks_cache:
            src = c["source"]
            if src not in grouped:
                grouped[src] = {"source": src, "doc_title": c["doc_title"], "chunks": 0, "pages": set()}
            grouped[src]["chunks"] += 1
            for p in range(c["page_start"], c["page_end"] + 1):
                grouped[src]["pages"].add(p)
        return [
            {"source": g["source"], "doc_title": g["doc_title"], "chunks": g["chunks"], "page_count": len(g["pages"])}
            for g in sorted(grouped.values(), key=lambda x: x["source"])
        ]

    def stats(self) -> Dict:
        return {
            "backend_id": self.backend_id,
            "backend_name": self.backend_name,
            "db_path": self.db_path,
            "doc_count": len(self.list_documents()),
            "chunk_count": len(self._chunks_cache),
            "available_backends": detect_available_backends(),
        }


class ChromaDBStore:
    """Optional ChromaDB backend matching the architecture diagram (requires `pip install chromadb`)."""

    backend_name = "ChromaDB Vector Store"
    backend_id = "chroma"

    def __init__(self, persist_dir: str):
        import chromadb  # raises ImportError if unavailable

        self.db_path = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection("personal_documents")
        self._chunks_cache = []
        self._reload_cache()

    def replace_all(self, chunks: List[Dict]):
        existing = self._collection.get()
        if existing and existing.get("ids"):
            self._collection.delete(ids=existing["ids"])
        if chunks:
            self._collection.add(
                ids=[c["chunk_id"] for c in chunks],
                documents=[c["enriched_text"] for c in chunks],
                metadatas=[
                    {
                        "source": c["source"],
                        "doc_title": c["doc_title"],
                        "section": c["section"],
                        "part": int(c["part"]),
                        "pages": c["pages"],
                        "page_start": int(c["page_start"]),
                        "page_end": int(c["page_end"]),
                        "text": c["text"],
                        "keywords": c.get("keywords", ""),
                    }
                    for c in chunks
                ],
            )
        self._reload_cache()

    def _reload_cache(self):
        data = self._collection.get(include=["metadatas", "documents"])
        items = []
        for idx, cid in enumerate(data.get("ids", [])):
            meta = data["metadatas"][idx]
            doc = data["documents"][idx]
            item = dict(meta)
            item["chunk_id"] = cid
            item["enriched_text"] = doc
            items.append(item)
        self._chunks_cache = sorted(items, key=lambda x: (x["source"], x["page_start"], x["chunk_id"]))

    def query(self, question: str, top_k: int = 6) -> List[Dict]:
        if not self._chunks_cache:
            return []
        res = self._collection.query(query_texts=[expand_query(question)], n_results=min(top_k, len(self._chunks_cache)))
        results = []
        ids = res.get("ids", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        docs = res.get("documents", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, meta, doc, dist in zip(ids, metas, docs, dists):
            item = dict(meta)
            item["chunk_id"] = cid
            item["enriched_text"] = doc
            item["score"] = round(max(0.0, 1.0 - float(dist) / 2.0), 4)
            results.append(item)
        return results

    def list_chunks(self) -> List[Dict]:
        return list(self._chunks_cache)

    def list_documents(self) -> List[Dict]:
        grouped = {}
        for c in self._chunks_cache:
            src = c["source"]
            if src not in grouped:
                grouped[src] = {"source": src, "doc_title": c["doc_title"], "chunks": 0, "pages": set()}
            grouped[src]["chunks"] += 1
            for p in range(c["page_start"], c["page_end"] + 1):
                grouped[src]["pages"].add(p)
        return [
            {"source": g["source"], "doc_title": g["doc_title"], "chunks": g["chunks"], "page_count": len(g["pages"])}
            for g in sorted(grouped.values(), key=lambda x: x["source"])
        ]

    def stats(self) -> Dict:
        return {
            "backend_id": self.backend_id,
            "backend_name": self.backend_name,
            "db_path": self.db_path,
            "doc_count": len(self.list_documents()),
            "chunk_count": len(self._chunks_cache),
            "available_backends": detect_available_backends(),
        }


def create_rag_store(backend: str, sqlite_path: str, duckdb_path: str, chroma_dir: str):
    """Instantiate the requested local database backend with safe fallback."""
    avail = detect_available_backends()
    backend = (backend or "auto").lower()

    if backend == "chroma" and avail["chroma"]:
        return ChromaDBStore(chroma_dir)
    if backend == "duckdb" and avail["duckdb"]:
        return DuckDBStore(duckdb_path)
    if backend == "auto":
        if avail["duckdb"]:
            return DuckDBStore(duckdb_path)
        if avail["chroma"]:
            return ChromaDBStore(chroma_dir)
    return SQLiteHybridStore(sqlite_path)
