# Evidence locations and inspection commands

Run these from `/home/llm/paper-analysis-stack` on the deployment host. Source files and saved JSON reports are plain text and can be read with `cat`. Database records, model weights, and live service configuration need the indicated query.

| Evidence | Location | `cat` directly? | Live check |
|---|---|---|---|
| Docling extraction and chunk rules | `backend/worker.py` (`extract`, `split_text`) | Yes | Stored chunks are in PostgreSQL, not a text file: `docker compose exec -T postgres psql -U papers -d papers -c "SELECT page_no,kind,section,left(content,180) FROM chunks ORDER BY page_no LIMIT 20"` |
| OpenSearch k-NN mapping | `backend/worker.py` (`ensure_indexes`) | Source: yes; live index: no | `docker compose exec -T api python -c "import json; from app import search,SEARCH_INDEX; print(json.dumps(search.indices.get(index=SEARCH_INDEX),indent=2))"` |
| Nemotron 3 Embed 1B | `compose.yaml` (`embed` service), `backend/worker.py` (`embed_documents`), `backend/app.py` (`embed`) | Configuration and request code: yes; model weights: no | `docker compose exec -T api python -c "import httpx; print(httpx.get('http://embed:8000/v1/models').text)"` |
| Lexical versus vector retrieval | `backend/app.py` (`retrieve`), `backend/retrieval_ablation.py`, `retrieval-ablation.json` | Yes | `cat retrieval-ablation.json` contains the saved comparison. The API's `retrieve` function shows the two OpenSearch queries, reciprocal-rank fusion, and rerank call. |
| PostgreSQL schema | `backend/db.py` (`SCHEMA`) | Yes | `docker compose exec -T postgres psql -U papers -d papers -c '\d+ answers'` (repeat for `conversations`, `chunks`, and `model_usage`). |
| Nemotron rerank request and response | `backend/app.py` (`retrieve`), `config/nemotron-rerank.jinja`, `evidence/rerank-example.json` | Yes for the saved example; routine live calls are not persisted | Regenerate the example with `docker compose exec -T api python capture_rerank_evidence.py > evidence/rerank-example.json`. The request sends `model`, `query`, `documents`, and `top_n`; `results[].index` selects candidates. |

The admin page provides read-only views of stored Docling chunks, OpenSearch vectors and mapping, live model availability, and PostgreSQL metrics. `model_usage` records new model calls with per-call latency and available token counts. Historical answer-token records are imported from existing `answers`; they have no separate model latency. OpenSearch vector values are indexed data rather than a file that can be opened with `cat`.
