import os
import json
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.matcher import TarpSpaceMatcher
from data.agents import AGENTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

app = FastAPI(title="TarpSpace API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_matcher: Optional[TarpSpaceMatcher] = None


@app.on_event("startup")
def startup():
    global _matcher
    _matcher = TarpSpaceMatcher()


def get_matcher() -> TarpSpaceMatcher:
    if _matcher is None:
        raise HTTPException(status_code=503, detail="Matcher not ready.")
    return _matcher


class MatchRequest(BaseModel):
    mandate: str = Field(..., min_length=10)
    top_k: int = Field(default=8, ge=1, le=20)
    api_key: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "agents_loaded": len(AGENTS)}


@app.post("/match")
def match_mandate(req: MatchRequest):
    matcher = get_matcher()
    return matcher.match(
        query_mandate=req.mandate,
        top_k=req.top_k,
        api_key=req.api_key,
    )


@app.get("/agents")
def list_agents(category: Optional[str] = Query(default=None)):
    if category:
        filtered = [a for a in AGENTS if a["category"].lower() == category.lower()]
        return {"count": len(filtered), "agents": filtered}
    return {"count": len(AGENTS), "agents": AGENTS}


@app.get("/agents/{agent_id}")
def get_agent(agent_id: str):
    agent = next((a for a in AGENTS if a["id"] == agent_id), None)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found.")
    return agent


@app.get("/logs")
def get_logs(limit: int = Query(default=20, ge=1, le=100)):
    matcher = get_matcher()
    rows = matcher.conn.execute(
        "SELECT id, timestamp, query, top_k_ids, results, latency_ms FROM match_logs ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return {
        "count": len(rows),
        "logs": [
            {
                "id":         row["id"],
                "timestamp":  row["timestamp"],
                "query":      row["query"],
                "top_k_ids":  json.loads(row["top_k_ids"]),
                "results":    json.loads(row["results"]),
                "latency_ms": row["latency_ms"],
            }
            for row in rows
        ],
    }
