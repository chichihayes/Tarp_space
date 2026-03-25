import os
import json
import sqlite3
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from data.agents import AGENTS

logger = logging.getLogger(__name__)

EMBED_MODEL    = "BAAI/bge-large-en-v1.5"
TOP_K          = 8
LLM_MODEL      = "google/gemini-2.5-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DB_PATH        = "tarpspace.db"


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS match_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            query       TEXT NOT NULL,
            top_k_ids   TEXT NOT NULL,
            results     TEXT NOT NULL,
            latency_ms  INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agents (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            category    TEXT NOT NULL,
            mandate     TEXT NOT NULL,
            created_at  TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def seed_agents(conn: sqlite3.Connection):
    count = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
    if count == 0:
        now = datetime.utcnow().isoformat()
        conn.executemany(
            "INSERT OR IGNORE INTO agents (id, name, category, mandate, created_at) VALUES (?,?,?,?,?)",
            [(a["id"], a["name"], a["category"], a["mandate"], now) for a in AGENTS],
        )
        conn.commit()


class EmbeddingStore:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)
        self._ids: list[str] = []
        self._matrix: Optional[np.ndarray] = None

    def build_index(self, agents: list[dict]):
        mandates = [a["mandate"] for a in agents]
        self._ids = [a["id"] for a in agents]
        embeddings = self.model.encode(
            mandates,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=16,
        )
        self._matrix = np.array(embeddings, dtype=np.float32)

    def query(self, text: str, top_k: int = TOP_K) -> list[dict]:
        if self._matrix is None:
            raise RuntimeError("Index not built.")
        query_vec = self.model.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        scores = self._matrix @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{"id": self._ids[i], "score": float(scores[i])} for i in top_indices]


VALIDATION_SYSTEM = """
You are a matching agent for TarpSpace, a platform that connects people based on their needs.
Evaluate whether each candidate agent is a good match for the query mandate.
Return ONLY a valid JSON array. No explanation, no preamble, no markdown.
Each element must have:
{
  "id":      "<agent id>",
  "match":   true | false,
  "score":   0.0-1.0,
  "reason":  "<one sentence>",
  "caveat":  "<one thing to clarify before connecting, or null>"
}
""".strip()


def validate_with_llm(query_mandate: str, candidates: list[dict], api_key: str) -> list[dict]:
    agent_lookup = {a["id"]: a for a in AGENTS}

    candidate_block = "\n\n".join(
        f"[{c['id']}] {agent_lookup[c['id']]['name']} ({agent_lookup[c['id']]['category']})\n"
        f"Vector similarity: {c['score']:.3f}\n"
        f"Mandate: {agent_lookup[c['id']]['mandate']}"
        for c in candidates
        if c["id"] in agent_lookup
    )

    user_message = f"QUERY MANDATE:\n{query_mandate}\n\nCANDIDATES:\n{candidate_block}"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": VALIDATION_SYSTEM},
            {"role": "user",   "content": user_message},
        ],
        "temperature": 0.2,
        "max_tokens": 1500,
    }

    try:
        resp = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()

        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
        if raw.endswith("```"):
            raw = "\n".join(raw.split("\n")[:-1])

        validated = json.loads(raw)
        score_map = {c["id"]: c["score"] for c in candidates}

        for v in validated:
            v["vector_score"] = score_map.get(v["id"], 0.0)

        validated.sort(key=lambda x: (x.get("match", False), x.get("score", 0)), reverse=True)
        return validated

    except Exception as e:
        logger.warning(f"LLM validation failed: {e}")
        return [
            {
                "id": c["id"],
                "match": None,
                "score": c["score"],
                "vector_score": c["score"],
                "reason": "LLM validation unavailable.",
                "caveat": None,
            }
            for c in candidates
        ]


class TarpSpaceMatcher:
    def __init__(self, db_path: str = DB_PATH):
        self.conn = init_db(db_path)
        seed_agents(self.conn)
        self.store = EmbeddingStore()
        self.store.build_index(AGENTS)

    def match(self, query_mandate: str, top_k: int = TOP_K, api_key: Optional[str] = None) -> dict:
        import time
        start = time.time()

        if api_key is None:
            api_key = os.getenv("OPENROUTER_API_KEY", "")

        top_candidates = self.store.query(query_mandate, top_k=top_k)
        top_ids = [c["id"] for c in top_candidates]

        if api_key:
            validated_raw = validate_with_llm(query_mandate, top_candidates, api_key)
        else:
            validated_raw = [
                {
                    "id": c["id"],
                    "match": None,
                    "score": c["score"],
                    "vector_score": c["score"],
                    "reason": "No API key provided.",
                    "caveat": None,
                }
                for c in top_candidates
            ]

        agent_lookup = {a["id"]: a for a in AGENTS}
        validated = []
        for v in validated_raw:
            agent = agent_lookup.get(v["id"], {})
            validated.append({
                **v,
                "name":     agent.get("name", "Unknown"),
                "category": agent.get("category", "Unknown"),
                "mandate":  agent.get("mandate", ""),
            })

        latency_ms = int((time.time() - start) * 1000)

        self.conn.execute(
            "INSERT INTO match_logs (timestamp, query, top_k_ids, results, latency_ms) VALUES (?,?,?,?,?)",
            (
                datetime.utcnow().isoformat(),
                query_mandate,
                json.dumps(top_ids),
                json.dumps(validated),
                latency_ms,
            ),
        )
        self.conn.commit()

        return {
            "query":           query_mandate,
            "top_k_retrieved": top_candidates,
            "validated":       validated,
            "latency_ms":      latency_ms,
        }
