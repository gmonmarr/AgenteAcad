# Paper Analysis Stack

This project is an admin-managed academic paper analysis app. Admins upload PDFs and decide which ready papers are queryable. Users ask questions, receive page/section-linked citations, and rate answers. The protected `/admin` dashboard shows questions and answers, PostgreSQL metrics and graphs, model status and usage, cache type, and feedback.

## Assignment paper and Q1 evidence

The selected paper is **Khan and Riccio (2024), “A systematic review of design for additive manufacturing of aerospace lattice structures: Current trends and future directions,”** *Progress in Aerospace Sciences*, volume 149, article 101021, DOI [10.1016/j.paerosci.2024.101021](https://doi.org/10.1016/j.paerosci.2024.101021). The publisher identifies it as a review article. [SCImago lists *Progress in Aerospace Sciences* as Q1 in Aerospace Engineering for 2024](https://www.scimagojr.com/journalsearch.php?q=12274&tip=sid). The admin should activate this paper for the course demo; other uploaded papers can remain inactive.

## Architecture

### Question answering

```mermaid
flowchart TD
  User[User on React] --> Web[web: nginx and React]
  Ngrok[ngrok public URL] --> Web
  Web --> API[api: FastAPI and Pydantic AI]
  API -->|Auth, active papers, last two Q and A turns| PG[(postgres)]
  API -->|Exact answer lookup| Cache[(redis answer cache)]
  Cache -->|Exact hit| Cached[Return validated cached answer]
  Cache -->|Exact miss| Embed[embed: vLLM Nemotron 3 Embed]
  Embed -->|Query vector for semantic lookup| Cache
  Cache -->|Semantic hit| Cached
  Cache -->|Semantic miss| Search[opensearch: k-NN plus lexical search]
  Search -->|Vector and lexical hits| Fuse[api: reciprocal-rank fusion]
  Fuse --> Rank[rerank: vLLM Llama Nemotron]
  Rank -->|Top chunk IDs| Evidence[api loads evidence from postgres]
  PG --> Evidence
  Evidence --> Answer[ollama: Nemotron 3 Nano via Pydantic AI]
  Answer --> Validate[api validates citation IDs and quotes]
  Validate -->|Eligible answer| Cache
  Validate -->|Q and A, latency, tokens, model usage| PG
  Validate --> Web
  Cached -->|Q and A plus cache-hit metrics| PG
  Cached --> Web
```

### Admin paper ingestion

```mermaid
flowchart LR
  Admin[Admin on React] --> Web[web: nginx and React]
  Web --> API[api: FastAPI]
  API -->|PDF| Files[(paper file volume)]
  API -->|Ingestion job| Queue[(redis queue)]
  Queue --> Worker[worker: Docling layout, Tesseract OCR, tables and chunks]
  Files --> Worker
  Worker -->|Figure images| Ollama[ollama: Qwen2.5-VL and Nemotron Nano]
  Ollama -->|Qwen figure descriptions| Worker
  Worker -->|Text, table, and figure-description chunks| Embed[embed: vLLM Nemotron 3 Embed]
  Embed -->|Document vectors| Worker
  Worker -->|Chunks, sections and model usage| PG[(postgres)]
  Worker -->|Primary text and vector index| OS[(opensearch)]
  Worker -->|Secondary vectors| Qdrant[(qdrant)]
  Pull[ollama-models: one-shot model pull] -.-> Ollama
```

The question diagram shows the sequence orchestrated by FastAPI; stores and model servers do not call each other directly. `worker.py` processes uploads and retries; it is not called for each question. Redis cache hits skip OpenSearch retrieval, reranking, and answer generation. Only the latest two Q&A turns enter the answer prompt because Ollama is configured for a 4,096-token context; earlier questions are also included in the retrieval query, and the Q&A context is included in cache keys.

## Deployment target

- Tested host: Ubuntu 24.04.5, ROCm 7.2.2, RX 7800 XT 16 GiB, 60 GiB RAM.
- Run Docker only on the deployment host (`llm@10.219.201.103` through ZeroTier, or its current LAN address). Docker and GPU device access require the `llm` account to be in `docker` and `render`.
- The host already runs a separate Ollama service on port 11434. This stack's Ollama service is internal to Compose and does not bind that port on the host.
- The web UI publishes TCP port `18080` on all host interfaces, so it can be reached through any routable wired LAN, Wi-Fi, or ZeroTier address. Model and database services have no published host ports.

## What each service does

| Service | Role |
|---|---|
| `api` | FastAPI authentication, paper controls, retrieval, citations, cache, and metrics |
| `worker` | Docling CPU layout/OCR/table extraction, Qwen figure descriptions, indexing |
| `web` | React UI served by nginx; reverse proxy for `/api` |
| `postgres` | Users, sessions, papers, conversations, answers, feedback, and per-model usage metrics |
| `redis` | Ingestion queue and exact/semantic answer cache |
| `qdrant` | Secondary passage vector store written during ingestion; not used by live question answering |
| `opensearch` | Primary 2,048-dimension cosine k-NN and keyword index; hybrid retrieval |
| `embed` | Nemotron 3 Embed 1B BF16 on vLLM ROCm |
| `rerank` | Llama Nemotron Rerank 1B v2 on vLLM ROCm |
| `ollama` | Nemotron 3 Nano 4B answer model and Qwen2.5-VL 7B figure model |
| `ollama-models` | One-shot startup service that pulls or checks the two Ollama models, then exits |
| `ngrok` | Public HTTPS tunnel for `web`, started with the rest of the stack |

Docling is installed as a Python library in the worker image. OCR uses the Tesseract CLI on CPU. Figures extracted by Docling are described through the Ollama Qwen vision model. The worker retains page and section metadata, extracts tables, and chunks text within each page/section. The API fuses the top 12 OpenSearch vector and top 12 keyword matches by reciprocal rank before reranking up to 24 candidates. The Pydantic AI agent uses Ollama for typed answers, can call a hybrid retrieval tool for more evidence, and validates citation IDs against the evidence it saw.

The 16 GiB RX 7800 XT limits model size. vLLM hosts the Hugging Face Nemotron 3 Embed 1B and Nemotron Rerank 1B simultaneously; Ollama hosts quantized Nemotron 3 Nano 4B for answers and loads Qwen2.5-VL 7B for figure description during ingestion. Ollama loads one model at a time and uses a 4,096-token context. The larger Nemotron 30B variant is not used because it does not fit this allocation. Hugging Face model files are cached in the host volume.

## Start the environment

Run these commands **on the deployment host**, never on the computer used to edit this project. The deployed copy is already at `/home/llm/paper-analysis-stack` with a private `.env`, ngrok token, model volume, and downloaded models. For its normal restart, skip setup and run `docker compose up -d` from that directory.

For a fresh install or a replaced host:

1. Copy this entire project directory to `/home/llm/paper-analysis-stack` and sign in as `llm`. Verify `id -nG` includes `docker` and `render`, and that `/dev/kfd` and `/dev/dri/renderD128` are accessible. The [host access instructions](../host-setup.md) cover the no-sudo fix.
2. Create and edit the private configuration. Set `POSTGRES_PASSWORD` and `ADMIN_PASSWORD` to separate long random values, set `ADMIN_EMAIL`, and set `NGROK_AUTHTOKEN` to an authtoken from the ngrok dashboard. Generate a password with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`. Keep `.env` out of source control.

   ```bash
   cd /home/llm/paper-analysis-stack
   cp .env.example .env
   chmod 600 .env
   nano .env
   ```

3. Validate Compose configuration:

   ```bash
   docker compose config --quiet
   ```

4. Build and start all services, including ngrok. Compose creates the named Ollama volume and the one-shot `ollama-models` service pulls both models. The first startup downloads/builds images and models and may take several minutes; vLLM also compiles ROCm kernels.

   ```bash
   docker compose up -d --build
   docker compose ps
   docker compose logs --tail 100 api worker embed rerank ollama
   ```

5. Check the web and API from the host, then open `http://<reachable-host-IP>:18080` from another computer. Use the host's current wired LAN, Wi-Fi, or ZeroTier address as appropriate; `ip -brief address` lists them. The IP may change with DHCP.

   ```bash
   curl -f http://127.0.0.1:18080/
   curl -f http://127.0.0.1:18080/api/health
   ```

6. Sign in with `ADMIN_EMAIL` and `ADMIN_PASSWORD` from `.env`. Create normal users in the admin Users tab. Upload a PDF, wait for `ready`, then switch it to Active before asking questions.

### Upgrade an existing deployment

This revision moves primary retrieval from Qdrant to OpenSearch k-NN. The existing `paper_chunks` keyword index cannot be converted into an approximate k-NN index in place, so a new `paper_chunks_v2` index is used. After deploying the updated code and starting the services, run the one-time backfill; it copies existing vectors from Qdrant and metadata from PostgreSQL without reprocessing PDFs:

```bash
docker compose exec -T worker python backfill_opensearch.py
```

Check that the copied passage count matches the PostgreSQL chunk count before asking questions. Existing Qdrant and PostgreSQL volumes remain in use. Subsequent papers populate both stores automatically.

The selected paper was reprocessed after this upgrade. It is active and ready, with 213 page/section-aware chunks in PostgreSQL and OpenSearch. Before reprocessing, a PostgreSQL dump (`pre-reprocess.sql`), Qdrant snapshot, and OpenSearch backup index (`paper_chunks_v2_pre_section_reprocess`) were made on the deployment host. A future **Retry** temporarily deactivates a paper and repeats Docling, figure description, embedding, and indexing; reactivate it after it reaches `ready`.

If another computer cannot connect while both host checks pass, verify that it can reach the chosen host IP and have a host administrator check the host or network firewall for TCP port `18080`. The `llm` account does not have sudo rights to change firewall rules.

## Paper workflow

1. An admin uploads a PDF. It starts inactive with status `processing`. The Manage papers page polls every ten seconds and shows the current stage and milestone progress. Docling does not report a reliable page-by-page percentage during OCR, so the bar may pause at the OCR stage until extraction completes.
2. The worker extracts and indexes the paper. Status becomes `ready` or `failed`; the admin can retry a failure. Existing ready papers are marked 100% when the schema migration runs.
3. The admin switches a ready paper to Active. Only active paper IDs are sent to OpenSearch retrieval; Qdrant retains secondary vectors but is not queried for answers.
4. The user asks a question. A cached validated answer may be served; otherwise the API embeds, retrieves, reranks, generates, validates citation labels against supplied evidence, and records the request.
5. Turning the paper off changes the corpus epoch used by the cache, preventing stale cited answers from being returned.
6. The admin can permanently delete a finished paper, which removes its PDF, extracted figures, vectors, keyword records, and paper metadata. Existing conversation answers remain for the admin audit log.

Admins can open **Manage papers → View extracted data** to inspect the stored Docling evidence for each paper. The view shows page and section labels, full text chunks, Markdown tables, and figure descriptions, with filters for kind, section, and content. Figure records can open the extracted image, and every chunk links to its PDF page. This view reflects the chunks saved by the worker; the full intermediate Docling document is not retained.

Admins can also open **Manage papers → View embeddings** to inspect indexed OpenSearch passages, the live k-NN mapping, and full vectors. **Answer dashboard** shows live configured models and PostgreSQL-backed answer volume, response latency, conversations, and model usage. Date, user, paper, and cache filters apply to the graphs and recent-answer list. The most recent two question/answer turns from the selected conversation are included in the answer prompt; previous questions also inform retrieval, and both question and answer history is included in cache keys. See `EVIDENCE.md` for source locations, live inspection commands, and which records can be read with `cat`.

The selected conversation is remembered in the browser tab and restored after a reload. Questions continue that conversation until the user chooses **New conversation**. The message area scrolls independently while the question box remains visible. Press **Enter** to send or **Alt+Enter** for a newline. Citations show a short excerpt selected from the stored evidence; the first is expanded and the rest can be opened. Figure excerpts are labeled as generated image descriptions. The PDF link remains the source to check. The latest two question/answer turns help resolve references in follow-up questions, and cache keys include that context. An admin can delete an individual answer from **Answer dashboard** or delete an entire conversation from **All conversations**. Deletion removes the corresponding PostgreSQL records and clears that user's Redis answer cache, including its vector-search entries. Qdrant and OpenSearch contain paper evidence, not conversation content.

The current access rule is global: all normal users can query every active paper. Per-user or per-group paper permissions are a future extension.

## Public tunnel

`docker compose up -d` starts ngrok with the rest of the stack, using `NGROK_AUTHTOKEN` from `.env`. The tunnel forwards to `web:80`; no model or database port is published. The current container does not print its URL in `docker compose logs ngrok`, so read it from the agent's local API or the ngrok dashboard:

```bash
docker compose exec -T api python -c "import httpx; print(*[t['public_url'] for t in httpx.get('http://ngrok:4040/api/tunnels').json()['tunnels']])"
```

`docker compose stop` stops the tunnel with the other services.

## Operations

```bash
docker compose ps
docker compose logs --tail 100 api worker
docker compose stop
docker compose up -d
docker compose up -d --build
docker compose down
```

`docker compose down` keeps named volumes. **Do not run `docker compose down -v` unless intentionally deleting application data and indexes.** Back up the PostgreSQL database, paper file volume, Qdrant storage, and OpenSearch data before upgrades. A PostgreSQL logical dump can be made with `docker compose exec -T postgres pg_dump -U papers papers > papers.sql` from the host directory; save the resulting file in protected storage.

### Manual cache warmup

From `/home/llm/paper-analysis-stack`, run these only when you want to populate the cache:

```bash
python3 generate_question_variations.py
python3 warm_cache.py --start 101
```

The first script calls `nemotron-3-nano:4b` inside the Ollama Compose container to make two small rephrasings of each of the 100 paper questions. It appends the rephrased questions to `cache-warmup-variations.txt` in `original-number<TAB>question` format. Rerunning it resumes incomplete originals; `--start`, `--limit`, and `--variants-per-question` limit the work. Review the TXT for changes in meaning before warming. The second script reads both the original questions and that TXT and sends only the variations when started at 101. Run `python3 warm_cache.py` to send both sets, or `python3 warm_cache.py --dry-run` to preview the queue. A semantic cache hit also stores an exact Redis entry for the new wording. The warmer uses the private `.cache-warmup-credentials.json` account, creates a fresh conversation per question, and warms only that account's cache for the currently active papers. These scripts are not part of Compose startup.

## Rubric evaluation

Run `docker compose exec -T api python evaluate.py > evaluation-results.json` on the deployment host. It asks 15 questions, records answers/citations/latency/tokens, and deletes its test conversations and cache entries afterward. Review factual correctness and whether every citation supports the claim; the script labels those judgments `pending` rather than inventing scores. It includes two questions that the article should refuse. The saved `evaluation-results.json` contains a run with 15/15 API responses and citations or appropriate refusals; it is a functional check, not a human correctness score.

`docker compose exec -T api python retrieval_ablation.py < evaluation-results.json > retrieval-ablation.json` compares retrieval modes. In the saved post-reprocessing run, 13 answerable questions yielded 33 cited passages: vector-only found 25 at top eight, lexical-only 18, equal-weight hybrid 24, vector-weighted hybrid 26, and hybrid followed by Nemotron reranking 33. These are provisional labels taken from the generated citations, so independent manual labels are still needed before claiming an unbiased recall improvement. The equal-weight hybrid alone did not beat vector-only in this check.

`docker compose exec -T api python cache_benchmark.py > cache-benchmark.json` makes two fresh conversations with the same question and removes them. The saved post-reprocessing sample measured 5,674 ms without cache and 4 ms for an exact Redis hit. A single sample is not a latency distribution.

The PostgreSQL schema is defined in `backend/db.py`: users own conversations; conversations own answers; answers store question, response, citations, token counts, latency, cache type, and feedback; papers own chunks with page, section, kind, and content. Redis stores the ingestion queue and a seven-day per-user exact/semantic answer cache. Compare `avg_uncached_ms` and `avg_cached_ms` in `/api/admin/stats` for the measured cache effect. The admin page reads these values from PostgreSQL.

See `RUBRIC.md` for the criterion-by-criterion audit and `DEMO.md` for the live presentation sequence and remaining team contribution evidence.

## Validated behavior and limits

- A synthetic one-page PDF with text and a bar chart was processed by Docling and Qwen. The API returned a cited numerical answer, an exact cache hit, a semantic cache hit for a paraphrase, and a figure-cited answer. Deactivation prevented further use of the paper.
- A normal user was denied admin routes and an inactive PDF, and feedback submission succeeded.
- With both vLLM models resident, a Qwen vision request brought total GPU VRAM to about 14.6 GB of 17.2 GB. Keep the 4,096-token context and single Ollama model/concurrent generation settings until sustained load testing is done.
- The web service is published on all host interfaces; ngrok is part of the default Compose stack.
- The 15-question real-paper functional evaluation is saved; manual factual and citation review, an independent retrieval relevance set, a backup/restore drill, and load testing remain. The answer model is the 4B Nemotron variant because the 30B variant is too large for this 16 GiB GPU in the current stack.
