# Course demo checklist

## Before the demo

1. On the deployment host, run `cd /home/llm/paper-analysis-stack && docker compose up -d`.
2. Wait for `api` and `web` to show healthy in `docker compose ps`. The `ollama-models` setup job should show `Exited (0)` in `docker compose ps -a ollama-models`.
3. Get the ngrok URL with the command in `README.md`, open it, and check `/api/health` through the public URL.
4. Sign in as admin at `/admin`. Confirm the Khan–Riccio survey is `ready` and Active.
5. Keep `evaluation-results.json`, `retrieval-ablation.json`, `cache-benchmark.json`, the publisher paper page, and the SCImago Q1 page open for evidence.

## Live sequence

1. **Student 1:** Show the article title, publisher's review-article classification, DOI, and 2024 Q1 evidence. Explain Docling's sections, tables, figures, and the 213 indexed chunks.
2. **Student 2:** Explain the architecture: Hugging Face embedding and rerank models on vLLM, OpenSearch vector/keyword fusion, Pydantic AI tool and typed answer, Ollama answer and vision models, PostgreSQL, Redis, React, Docker and ngrok. Explain the 16 GiB GPU constraint.
3. **Student 1:** Ask “Which databases were searched for the review?” Show the page/section citation and source quote. Ask a follow-up in the same conversation to show context retention. Ask a question about a figure or table.
4. **Student 2:** Ask a question outside the paper, such as the current temperature in Monterrey, and show the refusal. Open `/admin` and show question, answer, input/output tokens, average response time, cache hits, and feedback. Show a normal user cannot open admin data.
5. **Both:** Show the 15-question results and explain their limits: 15/15 functional responses, two appropriate refusals, 13 answerable questions, and independent human checking of correctness/citation support still required. Show provisional retrieval coverage and the measured exact-cache latency. Do not claim equal-weight hybrid alone beat vector-only; the reranked hybrid did on the provisional labels.

## Team contribution evidence

Each student must make their own real commits to the course repository and be able to explain the code they changed. This deliverable directory is not yet connected to a Git repository or remote, so arrange that before submission. Do not fabricate contribution history.
