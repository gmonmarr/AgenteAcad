# Course rubric audit

This checklist describes implementation and evidence. It does not claim a score before the live demo and human review.

| Criterion | Current implementation | Evidence still needed |
|---|---|---|
| Q1 survey + Docling | Khan and Riccio's 2024 review in *Progress in Aerospace Sciences*; Docling reprocessed the uploaded 34-page paper into 213 chunks with page and section labels, including tables and figure descriptions. | Inspect representative extracted chunks and quotes in the demo. |
| Hugging Face embeddings + OpenSearch | Nemotron 3 Embed 1B on vLLM; OpenSearch `paper_chunks_v2` has a 2,048-dimensional cosine k-NN field and text field; reciprocal-rank hybrid retrieval, then Nemotron reranking. All 213 current chunks are indexed. | Independently label relevant passages. The saved provisional citation-label comparison found 25/33 vector, 18/33 lexical, 24/33 fusion, and 33/33 after reranking at top eight. Fusion alone did not improve on vector. |
| Pydantic AI + vLLM/Ollama | Pydantic AI agent uses typed `GeneratedAnswer` and a hybrid retrieval tool; Ollama runs Nemotron 3 Nano 4B; vLLM runs the embedding and reranking models. | Inspect whether the agent calls its optional retrieval tool when initial evidence is insufficient. |
| Answer quality | Citation IDs are checked against retrieved evidence; insufficient-evidence state supported. Final functional run returned 15/15 responses with citations or refusals. | Review factual correctness and citation support manually; the JSON report records these judgments as pending. |
| React UI | Login, persistent conversation selection, follow-up context, loading/error states, citation links and quotes. | Demo in browser, including a follow-up and refusal. |
| Protected `/admin` | Admin role enforced by API; `/admin` route opens the answer dashboard; PostgreSQL statistics include counts, average latency, tokens, cache hits and feedback. | Demo with admin and normal user accounts. |
| PostgreSQL + Redis | Normalized users/conversations/answers/papers/chunks; Redis ingestion queue and exact/semantic answer cache. One repeated-question post-reprocessing sample measured 5,674 ms uncached and 4 ms exact-cache. | Repeat across more questions to estimate a latency distribution. |
| Docker + ngrok | Default Compose stack includes ngrok; persistent volumes and private `.env`; healthchecks on PostgreSQL, Redis, Ollama, API and web. One-shot model pulls are in Compose. Public HTTPS health returned 200 in validation. | Start the stack and confirm public HTTPS URL during demo. |
| Documentation + presentation | README contains architecture, host setup, model roles, upgrade and evaluation commands. | Two real team members must make their own Git commits and rehearse the live demo. This directory currently has no Git repository, so contribution history cannot be asserted. |

Optional extra credit already implemented: reranking, multiple papers, Qwen2.5-VL figure descriptions. Streaming and automated answer judging are not implemented. Retrieval coverage above uses generated citations as provisional labels and does not constitute independent quality evaluation.
