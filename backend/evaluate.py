"""Run the 15-question rubric smoke evaluation against the deployed API.

Usage: docker compose exec -T api python evaluate.py > evaluation-results.json
The script uses the configured admin account and removes its test conversations.
Review factual correctness and citation support manually in the JSON report.
"""

import json
import os
import time

import httpx


QUESTIONS = [
    "What is the main aim of this systematic review?",
    "Which publication years did the literature search cover?",
    "Which databases were searched for the review?",
    "What are lattice structures, according to the paper?",
    "Why are lattice structures attractive for aerospace applications?",
    "What additive manufacturing methods are discussed for aerospace lattice structures?",
    "How does topology optimization relate to lattice structure design?",
    "What is the SIMP approach described in the review?",
    "Which lattice unit cell geometries does the review discuss?",
    "What materials are discussed for aerospace lattice structures?",
    "What manufacturing limitations remain for these structures?",
    "What testing or validation challenges does the paper identify?",
    "What future research directions does the review propose?",
    "Does the paper report the 2026 price of a commercial Boeing 787 aircraft?",
    "Does the paper give the current temperature in Monterrey, Mexico?",
]


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=240) as client:
        login = client.post("/api/auth/login", json={
            "email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"],
        })
        login.raise_for_status()
        headers = {"Authorization": f"Bearer {login.json()['token']}"}
        results = []
        conversation_ids = []
        try:
            selected = {int(value) for value in os.environ.get("PAPER_EVAL_NUMBERS", "").split(",") if value}
            for number, question in enumerate(QUESTIONS, start=1):
                if selected and number not in selected:
                    continue
                started = time.monotonic()
                try:
                    response = client.post("/api/ask", headers=headers,
                                           json={"question": question})
                    if not response.is_success:
                        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
                    body = response.json()
                    conversation_ids.append(body["conversation_id"])
                    results.append({
                        "number": number, "question": question, "answer": body["answer"],
                        "citations": body["citations"],
                        "insufficient_evidence": body.get("insufficient_evidence", False),
                        "latency_ms": body["latency_ms"],
                        "elapsed_ms": round((time.monotonic() - started) * 1000),
                        "input_tokens": body["input_tokens"],
                        "output_tokens": body["output_tokens"],
                        "cache_type": body["cache_type"],
                        "has_citation_or_refusal": bool(body["citations"]) or body.get("insufficient_evidence", False),
                        "human_correctness_review": "pending",
                        "human_citation_review": "pending",
                    })
                except Exception as exc:
                    results.append({"number": number, "question": question, "error": str(exc),
                                    "human_correctness_review": "pending"})
        finally:
            for conversation_id in conversation_ids:
                client.delete(f"/api/admin/conversations/{conversation_id}", headers=headers).raise_for_status()
        print(json.dumps({"question_count": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
