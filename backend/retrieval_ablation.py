"""Compare retrieval modes against citations in an evaluation report.

Usage: docker compose exec -T api python retrieval_ablation.py < evaluation-results.json
Citation IDs are provisional relevance labels derived from generated answers. Review
them manually before presenting this as a retrieval-quality comparison.
"""

import json
import sys

from app import SEARCH_INDEX, embed, retrieve, search
from db import connection


def main():
    report = json.load(sys.stdin)
    with connection() as conn:
        paper_ids = [str(row["id"]) for row in conn.execute(
            "SELECT id FROM papers WHERE status='ready' AND active=true"
        )]
    results = []
    for item in report["results"]:
        gold = {citation["evidence_id"] for citation in item.get("citations", [])}
        if not gold:
            continue
        question = item["question"]
        vector = embed(question, "query")
        semantic = search.search(index=SEARCH_INDEX, body={
            "size": 12, "_source": False,
            "query": {"knn": {"embedding": {"vector": vector, "k": 12,
                                        "filter": {"terms": {"paper_id": paper_ids}}}}},
        })["hits"]["hits"]
        lexical = search.search(index=SEARCH_INDEX, body={
            "size": 12, "_source": False,
            "query": {"bool": {"filter": [{"terms": {"paper_id": paper_ids}}],
                               "must": [{"match": {"content": question}}]}},
        })["hits"]["hits"]
        scores = {}
        weighted_scores = {}
        for hits in (semantic, lexical):
            for rank, hit in enumerate(hits, start=1):
                scores[hit["_id"]] = scores.get(hit["_id"], 0) + 1 / (60 + rank)
        for weight, hits in ((2, semantic), (1, lexical)):
            for rank, hit in enumerate(hits, start=1):
                weighted_scores[hit["_id"]] = weighted_scores.get(hit["_id"], 0) + weight / (60 + rank)
        fused = sorted(scores, key=scores.get, reverse=True)
        weighted_fused = sorted(weighted_scores, key=weighted_scores.get, reverse=True)
        reranked = [hit["id"] for hit in retrieve(question, vector, paper_ids)]
        modes = {
            "vector": [hit["_id"] for hit in semantic[:8]],
            "lexical": [hit["_id"] for hit in lexical[:8]],
            "hybrid_rrf": fused[:8],
            "hybrid_rrf_vector_2x": weighted_fused[:8],
            "hybrid_reranked": reranked[:8],
        }
        results.append({"question": question, "relevant_citation_count": len(gold),
                        "found_at_8": {name: len(gold & set(ids)) for name, ids in modes.items()}})
    summary = {name: sum(row["found_at_8"][name] for row in results)
               for name in ("vector", "lexical", "hybrid_rrf", "hybrid_rrf_vector_2x", "hybrid_reranked")}
    print(json.dumps({"labeled_questions": len(results),
                      "total_cited_passages": sum(row["relevant_citation_count"] for row in results),
                      "cited_passages_found_at_8": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
