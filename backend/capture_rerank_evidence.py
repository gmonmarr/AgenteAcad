"""Print one read-only Nemotron rerank request and response for documentation.

Run from the host: docker compose exec -T api python capture_rerank_evidence.py > evidence/rerank-example.json
"""

import json

import httpx

from app import RERANK_MODEL, RERANK_URL
from db import connection


QUERY = "How do sheet and skeletal TPMS lattice structures differ?"


def main():
    with connection() as conn:
        rows = conn.execute(
            "SELECT c.id,c.content FROM chunks c JOIN papers p ON p.id=c.paper_id "
            "WHERE p.active=true AND p.status='ready' AND c.content ILIKE %s "
            "ORDER BY c.page_no,c.id LIMIT 6", ("%TPMS%",),
        ).fetchall()
    if not rows:
        raise RuntimeError("No active paper chunks mention TPMS")
    payload = {"model": RERANK_MODEL, "query": QUERY,
               "documents": [row["content"][:6000] for row in rows], "top_n": min(6, len(rows))}
    response = httpx.post(f"{RERANK_URL}/rerank", json=payload, timeout=90)
    response.raise_for_status()
    print(json.dumps({"request": payload, "document_ids": [str(row["id"]) for row in rows],
                      "response": response.json()}, indent=2))


if __name__ == "__main__":
    main()
