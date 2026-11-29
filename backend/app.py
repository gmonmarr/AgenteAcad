import hashlib
import json
import os
import re
import time
import uuid
from array import array
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import redis
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from opensearchpy import OpenSearch
from pydantic import BaseModel, Field, ValidationError
from pydantic_ai import Agent, ModelSettings, NativeOutput, RunContext, UsageLimits
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider
from qdrant_client import QdrantClient, models

from db import bump_epoch, connection, corpus_epoch, hash_password, init_db, new_session, record_model_events, session_user, verify_password


PAPER_DIR = Path(os.environ.get("PAPER_DIR", "/data/papers"))
REDIS_URL = os.environ["REDIS_URL"]
QDRANT_URL = os.environ["QDRANT_URL"]
OPENSEARCH_URL = os.environ["OPENSEARCH_URL"]
EMBED_URL = os.environ["EMBED_URL"]
RERANK_URL = os.environ["RERANK_URL"]
OLLAMA_URL = os.environ["OLLAMA_URL"]
EMBED_MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
RERANK_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"
ANSWER_MODEL = "nemotron-3-nano:4b"
CHUNK_COLLECTION = "paper_chunks"
SEARCH_INDEX = "paper_chunks_v2"
CACHE_INDEX = "qa_cache_idx"

cache = redis.Redis.from_url(REDIS_URL, decode_responses=False)
qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
search = OpenSearch(OPENSEARCH_URL)
app = FastAPI(title="Paper Analysis API")


class LoginRequest(BaseModel):
    email: str
    password: str


class UserRequest(BaseModel):
    email: str
    password: str = Field(min_length=12)
    role: str = "user"


class ToggleRequest(BaseModel):
    active: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    conversation_id: uuid.UUID | None = None


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=-1, le=1)


class GeneratedAnswer(BaseModel):
    answer: str
    citations: list[str]
    insufficient_evidence: bool = False


answer_agent = Agent(
    OllamaModel(ANSWER_MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_URL}/v1")),
    deps_type=dict,
    output_type=NativeOutput(GeneratedAnswer),
    instructions=(
        "Answer only from paper evidence. Cite the E-labels that support each claim. "
        "If the evidence cannot answer the question, say so and set insufficient_evidence=true. "
        "Use search_active_papers when the supplied excerpts do not cover a relevant section. "
        "Keep numbers attached to the correct named example when a passage discusses multiple examples. "
        "Give a general answer unless the question requests a specific example. "
        "Never invent evidence labels, numbers, or citations."
    ),
)


@answer_agent.tool
def search_active_papers(ctx: RunContext[dict], query: str) -> str:
    """Search active papers for additional evidence using hybrid retrieval and reranking."""
    paper_ids = ctx.deps["paper_ids"]
    if not paper_ids:
        return "No active papers."
    vector = embed(query[:4000], "query", ctx.deps["usage_events"])
    candidates = retrieve(query[:4000], vector, paper_ids, ctx.deps["usage_events"])
    ids = [uuid.UUID(item["id"]) for item in candidates]
    if not ids:
        return "No additional evidence found."
    with connection() as conn:
        rows = conn.execute(
            "SELECT c.id,c.page_no,c.kind,c.section,c.content,p.id AS paper_id,p.title "
            "FROM chunks c JOIN papers p ON p.id=c.paper_id "
            "WHERE c.id=ANY(%s) AND p.status='ready' AND p.active=true", (ids,),
        ).fetchall()
    by_id = {str(row["id"]): {**row, "id": str(row["id"]),
                              "paper_id": str(row["paper_id"])} for row in rows}
    lines = []
    for item in candidates:
        row = by_id.get(item["id"])
        if row and row["id"] not in {entry["id"] for entry in ctx.deps["evidence"]}:
            ctx.deps["evidence"].append(row)
            label = f"E{len(ctx.deps['evidence'])}"
            lines.append(f"[{label}] {row['title']}, page {row['page_no']}, "
                         f"section {row['section']}, {row['kind']}: {row['content'][:1200]}")
        if len(lines) >= 4:
            break
    return "\n\n".join(lines) or "No additional evidence found."


@app.on_event("startup")
def startup():
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    try:
        cache.execute_command("FT.INFO", CACHE_INDEX)
    except redis.ResponseError:
        cache.execute_command(
            "FT.CREATE", CACHE_INDEX, "ON", "HASH", "PREFIX", 1, "qa:", "SCHEMA",
            "namespace", "TAG", "vector", "VECTOR", "HNSW", 6,
            "TYPE", "FLOAT32", "DIM", 2048, "DISTANCE_METRIC", "COSINE",
        )


def user_from_token(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Login required")
    token = authorization[7:]
    with connection() as conn:
        user = session_user(conn, token)
    if not user:
        raise HTTPException(401, "Session expired")
    return user


def admin_user(user=Depends(user_from_token)):
    if user["role"] != "admin":
        raise HTTPException(403, "Admin access required")
    return user


def clean_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower())


QUOTE_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "from", "this", "that", "what",
    "which", "about", "does", "have", "has", "had", "into", "their", "they", "paper",
    "study", "result", "results", "according", "these", "those", "using", "used",
}


def quote_terms(value: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9]{2,}", value.lower())) - QUOTE_STOPWORDS


def number_terms(value: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", value))


def evidence_quote(content: str, question: str, answer: str, limit: int = 280) -> str:
    """Choose a contiguous excerpt from stored evidence; ellipses mark omitted text."""
    content = content.strip()
    if not content:
        return ""
    candidates = [part.strip() for part in re.split(
        r"(?<=[.!?])\s+|\n+|\bA\s+B\s+S\s+T\s+R\s+A\s+C\s+T\b|\bABSTRACT\b",
        content, flags=re.IGNORECASE,
    ) if part.strip()]
    answer_words = quote_terms(answer)
    question_words = quote_terms(question)
    answer_numbers = number_terms(answer)

    def score(part: str):
        words = quote_terms(part)
        return (30 * len(number_terms(part) & answer_numbers)
                + 3 * len(words & answer_words) + len(words & question_words),
                -abs(len(part) - 160))

    selected = max(candidates, key=score)
    if len(selected) <= limit:
        return selected
    starts = {0}
    for match in re.finditer(r"\b[a-z][a-z0-9]{2,}\b", selected.lower()):
        if match.group() in answer_words | question_words:
            starts.add(max(0, match.start() - 55))
    windows = []
    for proposed in starts:
        start = proposed
        if start and selected[start - 1].isalnum():
            boundary = selected.find(" ", start, min(start + 30, len(selected)))
            if boundary != -1:
                start = boundary + 1
        end = min(len(selected), start + limit)
        if end < len(selected) and selected[end].isalnum():
            boundary = selected.rfind(" ", max(start, end - 30), end)
            if boundary > start:
                end = boundary
        excerpt = selected[start:end].strip()
        words = quote_terms(excerpt)
        windows.append((30 * len(number_terms(excerpt) & answer_numbers)
                        + 3 * len(words & answer_words) + len(words & question_words),
                        len(words & answer_words), -start, start, end, excerpt))
    _score, _answer_overlap, _order, start, end, excerpt = max(windows)
    return ("…" if start else "") + excerpt + ("…" if end < len(selected) else "")


def add_citation_quotes(conn, answers: list[dict]) -> list[dict]:
    evidence_ids = {
        uuid.UUID(citation["evidence_id"])
        for item in answers for citation in item.get("citations", [])
        if citation.get("evidence_id")
    }
    chunks = {}
    if evidence_ids:
        chunks = {
            str(row["id"]): row["content"][:1200]
            for row in conn.execute("SELECT id,content FROM chunks WHERE id=ANY(%s)", (list(evidence_ids),))
        }
    for item in answers:
        for citation in item.get("citations", []):
            if citation.get("evidence_id") in chunks:
                citation["quote"] = evidence_quote(
                    chunks[citation["evidence_id"]], item["question"], item["answer"]
                )
    return answers


def embed(text: str, input_type: str, usage_events: list[dict] | None = None) -> list[float]:
    started = time.monotonic()
    try:
        with httpx.Client(timeout=120) as client:
            response = client.post(
                f"{EMBED_URL}/v2/embed",
                json={"model": EMBED_MODEL, "input_type": input_type, "texts": [text],
                      "embedding_types": ["float"], "truncate": "END"},
            )
            response.raise_for_status()
            vector = response.json()["embeddings"]["float"][0]
        if len(vector) != 2048:
            raise ValueError("Embedding dimension changed")
        if usage_events is not None:
            usage_events.append({"model": EMBED_MODEL, "service": "vllm", "operation": f"{input_type} embedding",
                                 "latency_ms": int((time.monotonic() - started) * 1000)})
        return vector
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(503, f"Embedding service unavailable: {exc}") from exc


def vector_bytes(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def cache_namespace(user_id, epoch: int, generation: int = 0) -> str:
    value = f"{user_id}:{epoch}:{EMBED_MODEL}:{ANSWER_MODEL}"
    if generation:
        value += f":{generation}"
    return hashlib.sha256(value.encode()).hexdigest()


def exact_cache_key(namespace: str, question: str) -> str:
    digest = hashlib.sha256(clean_question(question).encode()).hexdigest()
    return f"qa:{namespace}:{digest}"


def find_cache(namespace: str, question: str, vector: list[float] | None):
    exact = cache.hget(exact_cache_key(namespace, question), "answer")
    if exact:
        return json.loads(exact), "exact"
    if vector is None:
        return None, "none"
    try:
        hits = cache.execute_command(
            "FT.SEARCH", CACHE_INDEX,
            f"@namespace:{{{namespace}}}=>[KNN 1 @vector $vec AS distance]",
            "PARAMS", 2, "vec", vector_bytes(vector),
            "SORTBY", "distance", "RETURN", 2, "answer", "distance",
            "LIMIT", 0, 1, "DIALECT", 2,
        )
        if len(hits) < 3:
            return None, "none"
        fields = dict(zip(hits[2][::2], hits[2][1::2]))
        if float(fields[b"distance"]) <= 0.08:
            return json.loads(fields[b"answer"]), "semantic"
    except (redis.RedisError, KeyError, ValueError, TypeError):
        pass
    return None, "none"


def save_cache(namespace: str, user_id: uuid.UUID, question: str, vector: list[float], answer: dict):
    key = exact_cache_key(namespace, question)
    cache.hset(key, mapping={
        "namespace": namespace,
        "user_id": str(user_id),
        "question": question,
        "vector": vector_bytes(vector),
        "answer": json.dumps(answer),
    })
    cache.expire(key, 7 * 86400)


def purge_user_cache(user_id: uuid.UUID, current_epoch: int) -> int:
    """Remove this user's current and legacy answer hashes, including the vector index entries."""
    owner = str(user_id).encode()
    legacy_namespaces = {
        cache_namespace(user_id, epoch).encode() for epoch in range(1, current_epoch + 1)
    }
    removed = 0
    batch = []
    for key in cache.scan_iter(match="qa:*", count=250):
        key_owner, namespace = cache.hmget(key, "user_id", "namespace")
        if key_owner == owner or namespace in legacy_namespaces:
            batch.append(key)
        if len(batch) >= 250:
            removed += cache.unlink(*batch)
            batch.clear()
    if batch:
        removed += cache.unlink(*batch)
    return removed


def retrieve(question: str, vector: list[float], paper_ids: list[str], usage_events: list[dict] | None = None) -> list[dict]:
    # Rank fusion gives both semantic and exact terminology matches a chance to reach reranking.
    source = ["paper_id", "page_no", "kind", "section", "content"]
    semantic = search.search(index=SEARCH_INDEX, body={
        "size": 12, "_source": source,
        "query": {"knn": {"embedding": {"vector": vector, "k": 12,
                                        "filter": {"terms": {"paper_id": paper_ids}}}}},
    })
    lexical = search.search(index=SEARCH_INDEX, body={
        "size": 12, "_source": source,
        "query": {"bool": {"filter": [{"terms": {"paper_id": paper_ids}}],
                           "must": [{"match": {"content": question}}]}},
    })
    candidates: dict[str, dict] = {}
    for result in (semantic, lexical):
        for rank, hit in enumerate(result["hits"]["hits"], start=1):
            key = str(hit["_id"])
            entry = candidates.setdefault(key, {"id": key, "content": hit["_source"]["content"], "score": 0.0})
            entry["score"] += 1 / (60 + rank)
    choices = sorted(candidates.values(), key=lambda item: item["score"], reverse=True)[:24]
    if not choices:
        return []
    rerank_started = time.monotonic()
    try:
        with httpx.Client(timeout=90) as client:
            response = client.post(f"{RERANK_URL}/rerank", json={
                "model": RERANK_MODEL, "query": question,
                "documents": [c["content"][:6000] for c in choices], "top_n": 8,
            })
            response.raise_for_status()
            ranked = [choices[item["index"]] for item in response.json()["results"]]
        if usage_events is not None:
            usage_events.append({"model": RERANK_MODEL, "service": "vllm", "operation": "rerank",
                                 "items": len(choices), "latency_ms": int((time.monotonic() - rerank_started) * 1000)})
        return ranked[:8]
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        if usage_events is not None:
            usage_events.append({"model": RERANK_MODEL, "service": "vllm", "operation": "rerank",
                                 "status": "fallback", "items": len(choices),
                                 "latency_ms": int((time.monotonic() - rerank_started) * 1000)})
        return choices[:8]


def generate(question: str, evidence: list[dict], prior_turns: list[dict], paper_ids: list[str],
             usage_events: list[dict] | None = None):
    generation_started = time.monotonic()
    evidence = list(evidence)
    labels = {f"E{index + 1}": item["id"] for index, item in enumerate(evidence)}
    evidence_text = "\n\n".join(
        f"[{label}] {item['title']}, page {item['page_no']}, section {item['section']}, {item['kind']}:\n{item['content'][:1200]}"
        for label, item in zip(labels, evidence)
    )
    history = "\n".join(
        f"Earlier question: {turn['question'][:300]}\nEarlier answer: {turn['answer'][:500]}"
        for turn in prior_turns[-2:]
    )
    history_section = f"Conversation so far:\n{history}\n\n" if history else ""
    prompt = (
        "Answer every part of the question using only the evidence below. Give a complete sentence, "
        "including exact numerical values and units whenever the question asks for them. "
        "In the citations array, use only the short evidence labels shown in square brackets, such as E1 or E2. "
        "If the evidence is insufficient, say so and set insufficient_evidence=true. "
        "Before returning, check that your answer includes every requested value. "
        "Do not merge measurements from different examples in one passage. "
        "Do not add a specific example when a general answer is sufficient. "
        "Use earlier turns only to resolve references in the new question; the cited evidence must support the new answer. "
        "Return JSON matching the provided schema. Do not invent IDs.\n\n"
        f"{history_section}"
        f"New question: {question}\n\nEvidence:\n{evidence_text}"
    )
    deps = {"paper_ids": paper_ids, "evidence": evidence, "usage_events": usage_events if usage_events is not None else []}
    result = answer_agent.run_sync(
        prompt, deps=deps,
        model_settings=ModelSettings(temperature=0.1, max_tokens=512, timeout=180),
        usage_limits=UsageLimits(request_limit=4),
    )
    parsed = result.output
    usage = result.usage()
    total_input_tokens = usage.input_tokens or 0
    total_output_tokens = usage.output_tokens or 0
    if re.match(r"^\s*why\b", question, flags=re.IGNORECASE) and not number_terms(question) and number_terms(parsed.answer):
        # A broad 'why' question should not turn a neighboring example's measurements
        # into a general claim about every lattice structure.
        result = answer_agent.run_sync(
            prompt + "\n\nAnswer the general mechanism only. Do not include numerical measurements "
                     "or a named example, because the question did not ask for one.",
            deps=deps,
            model_settings=ModelSettings(temperature=0.1, max_tokens=512, timeout=180),
            usage_limits=UsageLimits(request_limit=4),
        )
        parsed = result.output
        next_usage = result.usage()
        total_input_tokens += next_usage.input_tokens or 0
        total_output_tokens += next_usage.output_tokens or 0
    labels = {f"E{index + 1}": item["id"] for index, item in enumerate(evidence)}
    for _ in range(2):
        invalid = set(parsed.citations) - set(labels)
        missing = not parsed.insufficient_evidence and not parsed.citations
        if not invalid and not missing:
            break
        result = answer_agent.run_sync(
            prompt + "\n\nYour previous response had invalid or missing citation labels. "
                     f"Use only these exact labels: {', '.join(labels)}. "
                     "Every supported answer must cite at least one label. "
                     "Put labels in the citations array, not in the answer text.",
            deps=deps,
            model_settings=ModelSettings(temperature=0, max_tokens=512, timeout=180),
            usage_limits=UsageLimits(request_limit=4),
        )
        parsed = result.output
        next_usage = result.usage()
        total_input_tokens += next_usage.input_tokens or 0
        total_output_tokens += next_usage.output_tokens or 0
        labels = {f"E{index + 1}": item["id"] for index, item in enumerate(evidence)}
    needs_number = bool(re.search(r"\b(value|percent|percentage|rate|how many|how much)\b", question.lower()))
    if needs_number and not parsed.insufficient_evidence and not re.search(r"\d", parsed.answer):
        raise HTTPException(502, "Answer omitted a requested numerical value")
    if set(parsed.citations) - set(labels):
        raise HTTPException(502, "Answer cited evidence that was not supplied")
    if not parsed.insufficient_evidence and not parsed.citations:
        raise HTTPException(502, "Answer has no citations")
    if not parsed.answer.strip():
        raise HTTPException(502, "Answer is empty")
    parsed.answer = re.sub(r"\s*\[E\d+\]", "", parsed.answer).strip()
    parsed.citations = [labels[label] for label in parsed.citations]
    if usage_events is not None:
        usage_events.append({"model": ANSWER_MODEL, "service": "ollama", "operation": "answer",
                             "latency_ms": int((time.monotonic() - generation_started) * 1000),
                             "input_tokens": total_input_tokens, "output_tokens": total_output_tokens})
    return parsed, total_input_tokens, total_output_tokens, evidence


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/auth/login")
def login(request: LoginRequest):
    with connection() as conn:
        user = conn.execute("SELECT * FROM users WHERE email=%s", (request.email.strip().lower(),)).fetchone()
        if not user or not verify_password(request.password, user["password_hash"]):
            raise HTTPException(401, "Invalid credentials")
        token = new_session(conn, user["id"])
    return {"token": token, "user": {"id": user["id"], "email": user["email"], "role": user["role"]}}


@app.get("/api/auth/me")
def me(user=Depends(user_from_token)):
    return user


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None), user=Depends(user_from_token)):
    token_hash = hashlib.sha256(authorization[7:].encode()).hexdigest()
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash=%s", (token_hash,))
    return {"ok": True}


@app.post("/api/admin/users")
def create_user(request: UserRequest, admin=Depends(admin_user)):
    if request.role not in ("user", "admin"):
        raise HTTPException(400, "Invalid role")
    with connection() as conn:
        if conn.execute("SELECT 1 FROM users WHERE email=%s", (request.email.strip().lower(),)).fetchone():
            raise HTTPException(409, "Email already exists")
        user_id = uuid.uuid4()
        conn.execute("INSERT INTO users (id,email,password_hash,role) VALUES (%s,%s,%s,%s)",
                     (user_id, request.email.strip().lower(), hash_password(request.password), request.role))
    return {"id": user_id, "email": request.email.strip().lower(), "role": request.role}


@app.get("/api/admin/users")
def list_users(admin=Depends(admin_user)):
    with connection() as conn:
        return conn.execute("SELECT id,email,role,created_at FROM users ORDER BY created_at DESC").fetchall()


@app.post("/api/admin/papers")
async def upload_paper(title: str = Form(...), file: UploadFile = File(...), admin=Depends(admin_user)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF")
    paper_id = uuid.uuid4()
    target = PAPER_DIR / f"{paper_id}.pdf"
    digest = hashlib.sha256()
    size = 0
    with target.open("wb") as handle:
        while part := await file.read(1024 * 1024):
            size += len(part)
            if size > 50 * 1024 * 1024:
                target.unlink(missing_ok=True)
                raise HTTPException(413, "PDF exceeds 50 MB")
            digest.update(part)
            handle.write(part)
    if size < 5 or target.open("rb").read(5) != b"%PDF-":
        target.unlink(missing_ok=True)
        raise HTTPException(400, "Invalid PDF")
    with connection() as conn:
        conn.execute(
            "INSERT INTO papers (id,title,filename,sha256,status) VALUES (%s,%s,%s,%s,'processing')",
            (paper_id, title.strip()[:300], file.filename[:300], digest.hexdigest()),
        )
    cache.rpush("paper_jobs", str(paper_id))
    return {"id": paper_id, "status": "processing", "active": False}


@app.get("/api/admin/papers")
def admin_papers(admin=Depends(admin_user)):
    with connection() as conn:
        return conn.execute("SELECT * FROM papers ORDER BY created_at DESC").fetchall()


@app.get("/api/admin/papers/{paper_id}/chunks")
def admin_paper_chunks(
    paper_id: uuid.UUID,
    page: int = Query(default=1, ge=1),
    kind: str | None = Query(default=None),
    section: str | None = Query(default=None, max_length=200),
    q: str | None = Query(default=None, max_length=200),
    admin=Depends(admin_user),
):
    if kind and kind not in ("text", "table", "figure"):
        raise HTTPException(422, "Invalid chunk kind")
    filters = ["paper_id=%s"]
    params = [paper_id]
    if kind:
        filters.append("kind=%s")
        params.append(kind)
    if section:
        filters.append("section=%s")
        params.append(section)
    if q:
        filters.append("content ILIKE %s")
        params.append(f"%{q}%")
    where = " AND ".join(filters)
    with connection() as conn:
        paper = conn.execute("SELECT id,title,status,page_count FROM papers WHERE id=%s", (paper_id,)).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")
        groups = conn.execute(
            "SELECT kind,section,count(*) AS count FROM chunks WHERE paper_id=%s "
            "GROUP BY kind,section ORDER BY section,kind", (paper_id,),
        ).fetchall()
        total = conn.execute(f"SELECT count(*) AS count FROM chunks WHERE {where}", params).fetchone()["count"]
        rows = conn.execute(
            "SELECT id,page_no,kind,section,content,image_path IS NOT NULL AS has_image "
            f"FROM chunks WHERE {where} ORDER BY page_no,section,kind,id LIMIT 30 OFFSET %s",
            [*params, (page - 1) * 30],
        ).fetchall()
    return {"paper": paper, "groups": groups, "total": total, "page": page, "page_size": 30, "chunks": rows}


@app.get("/api/admin/papers/{paper_id}/chunks/{chunk_id}/image")
def admin_chunk_image(paper_id: uuid.UUID, chunk_id: uuid.UUID, admin=Depends(admin_user)):
    with connection() as conn:
        chunk = conn.execute(
            "SELECT image_path FROM chunks WHERE paper_id=%s AND id=%s AND kind='figure'",
            (paper_id, chunk_id),
        ).fetchone()
    if not chunk or not chunk["image_path"]:
        raise HTTPException(404, "Figure image not found")
    image_path = Path(chunk["image_path"]).resolve()
    if not image_path.is_relative_to(PAPER_DIR.resolve()) or not image_path.name.startswith(f"{paper_id}-figure-") or not image_path.is_file():
        raise HTTPException(404, "Figure image not found")
    return FileResponse(image_path, media_type="image/png", content_disposition_type="inline")


@app.get("/api/admin/papers/{paper_id}/opensearch")
def admin_paper_opensearch(paper_id: uuid.UUID, page: int = Query(default=1, ge=1, le=1000),
                           kind: str | None = Query(default=None), admin=Depends(admin_user)):
    if kind and kind not in ("text", "table", "figure"):
        raise HTTPException(422, "Invalid chunk kind")
    with connection() as conn:
        paper = conn.execute("SELECT id,title FROM papers WHERE id=%s", (paper_id,)).fetchone()
    if not paper:
        raise HTTPException(404, "Paper not found")
    if not search.indices.exists(index=SEARCH_INDEX):
        return {"paper": paper, "index": SEARCH_INDEX, "total": 0, "page": page,
                "page_size": 10, "knn_enabled": False, "vector_mapping": None, "hits": []}
    definition = search.indices.get(index=SEARCH_INDEX)[SEARCH_INDEX]
    index_settings = definition["settings"]["index"]
    mapping = definition["mappings"]["properties"]["embedding"]
    filters = [{"term": {"paper_id": str(paper_id)}}]
    if kind:
        filters.append({"term": {"kind": kind}})
    result = search.search(index=SEARCH_INDEX, body={
        "from": (page - 1) * 10, "size": 10, "track_total_hits": True,
        "sort": [{"page_no": "asc"}],
        "query": {"bool": {"filter": filters}},
        "_source": ["page_no", "kind", "section", "content", "embedding"],
    })
    hits = []
    for hit in result["hits"]["hits"]:
        source = hit["_source"]
        vector = source.get("embedding", [])
        hits.append({"id": hit["_id"], "page_no": source["page_no"], "kind": source["kind"],
                     "section": source.get("section"), "content_preview": source["content"][:260],
                     "vector_dimension": len(vector), "embedding": vector})
    return {"paper": paper, "index": SEARCH_INDEX, "total": result["hits"]["total"]["value"],
            "page": page, "page_size": 10, "knn_enabled": str(index_settings.get("knn")).lower() == "true",
            "vector_mapping": mapping, "hits": hits}


@app.get("/api/papers")
def active_papers(user=Depends(user_from_token)):
    with connection() as conn:
        return conn.execute("SELECT id,title,page_count FROM papers WHERE status='ready' AND active=true ORDER BY title").fetchall()


@app.post("/api/admin/papers/{paper_id}/active")
def set_paper_active(paper_id: uuid.UUID, request: ToggleRequest, admin=Depends(admin_user)):
    with connection() as conn:
        paper = conn.execute("SELECT status,active FROM papers WHERE id=%s FOR UPDATE", (paper_id,)).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")
        if request.active and paper["status"] != "ready":
            raise HTTPException(409, "Paper is not ready")
        if paper["active"] != request.active:
            conn.execute("UPDATE papers SET active=%s WHERE id=%s", (request.active, paper_id))
            bump_epoch(conn)
    return {"id": paper_id, "active": request.active}


@app.post("/api/admin/papers/{paper_id}/retry")
def retry_paper(paper_id: uuid.UUID, admin=Depends(admin_user)):
    with connection() as conn:
        paper = conn.execute("SELECT id FROM papers WHERE id=%s", (paper_id,)).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")
        conn.execute(
            "UPDATE papers SET status='processing',active=false,error=NULL,stage='queued',"
            "progress_pct=0,processed_chunks=0,total_chunks=NULL WHERE id=%s", (paper_id,)
        )
        bump_epoch(conn)
    cache.rpush("paper_jobs", str(paper_id))
    return {"id": paper_id, "status": "processing"}


@app.delete("/api/admin/papers/{paper_id}")
def delete_paper(paper_id: uuid.UUID, admin=Depends(admin_user)):
    with connection() as conn:
        paper = conn.execute("SELECT id,status FROM papers WHERE id=%s FOR UPDATE", (paper_id,)).fetchone()
        if not paper:
            raise HTTPException(404, "Paper not found")
        if paper["status"] == "processing":
            raise HTTPException(409, "Wait for processing to finish before deleting")
        conn.execute("UPDATE papers SET active=false WHERE id=%s", (paper_id,))
        bump_epoch(conn)
    if CHUNK_COLLECTION in {item.name for item in qdrant.get_collections().collections}:
        qdrant.delete(
            collection_name=CHUNK_COLLECTION,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="paper_id", match=models.MatchValue(value=str(paper_id)))
            ])),
            wait=True,
        )
    if search.indices.exists(index=SEARCH_INDEX):
        search.delete_by_query(index=SEARCH_INDEX, body={"query": {"term": {"paper_id": str(paper_id)}}},
                               conflicts="proceed", refresh=True)
    with connection() as conn:
        conn.execute("DELETE FROM papers WHERE id=%s", (paper_id,))
    for path in PAPER_DIR.glob(f"{paper_id}*"):
        path.unlink(missing_ok=True)
    return {"deleted": str(paper_id)}


@app.get("/api/papers/{paper_id}/file")
def paper_file(paper_id: uuid.UUID, user=Depends(user_from_token)):
    with connection() as conn:
        paper = conn.execute("SELECT title,active,status FROM papers WHERE id=%s", (paper_id,)).fetchone()
    if not paper or (user["role"] != "admin" and not (paper["active"] and paper["status"] == "ready")):
        raise HTTPException(404, "Paper not found")
    path = PAPER_DIR / f"{paper_id}.pdf"
    if not path.exists():
        raise HTTPException(404, "File missing")
    return FileResponse(path, media_type="application/pdf", filename=f"{paper['title']}.pdf",
                        content_disposition_type="inline")


@app.post("/api/ask")
def ask(request: AskRequest, user=Depends(user_from_token)):
    started = time.monotonic()
    usage_events: list[dict] = []
    with connection() as conn:
        epoch = corpus_epoch(conn)
        papers = conn.execute("SELECT id FROM papers WHERE status='ready' AND active=true").fetchall()
        paper_ids = [str(row["id"]) for row in papers]
        if request.conversation_id:
            conversation = conn.execute("SELECT id FROM conversations WHERE id=%s AND user_id=%s",
                                        (request.conversation_id, user["id"])).fetchone()
            if not conversation:
                raise HTTPException(404, "Conversation not found")
            conversation_id = request.conversation_id
            prior_turns = conn.execute(
                "SELECT question,answer FROM answers WHERE conversation_id=%s "
                "ORDER BY created_at DESC LIMIT 2", (conversation_id,)
            ).fetchall()[::-1]
        else:
            conversation_id = uuid.uuid4()
            conn.execute("INSERT INTO conversations (id,user_id) VALUES (%s,%s)",
                         (conversation_id, user["id"]))
            prior_turns = []
    namespace = cache_namespace(user["id"], epoch, user["cache_generation"])
    context = "\n".join(
        f"Q: {turn['question'][:300]}\nA: {turn['answer'][:500]}" for turn in prior_turns
    )
    cache_question = f"{context}\nNew question: {request.question}" if context else request.question
    retrieval_question = " ".join(
        [turn["question"][:400] for turn in prior_turns[-2:]] + [request.question]
    )
    cached, cache_type = find_cache(namespace, cache_question, None)
    vector = None
    if not cached and paper_ids:
        vector = embed(cache_question, "query", usage_events)
        cached, cache_type = find_cache(namespace, cache_question, vector)
    input_tokens = output_tokens = 0
    if cached:
        answer_data = cached
        if cache_type == "semantic" and vector is not None:
            try:
                save_cache(namespace, user["id"], cache_question, vector, answer_data)
            except redis.RedisError:
                pass
    elif not paper_ids:
        answer_data = {"answer": "No papers are currently active.", "citations": [], "insufficient_evidence": True}
    else:
        try:
            candidates = retrieve(retrieval_question, vector, paper_ids, usage_events)
        except Exception as exc:
            raise HTTPException(503, f"Search service unavailable: {exc}") from exc
        ids = [uuid.UUID(item["id"]) for item in candidates]
        with connection() as conn:
            evidence = conn.execute(
                "SELECT c.id,c.page_no,c.kind,c.section,c.content,p.id AS paper_id,p.title "
                "FROM chunks c JOIN papers p ON p.id=c.paper_id "
                "WHERE c.id=ANY(%s) AND p.status='ready' AND p.active=true",
                (ids,),
            ).fetchall() if ids else []
        evidence_by_id = {
            str(row["id"]): {**row, "id": str(row["id"]), "paper_id": str(row["paper_id"])}
            for row in evidence
        }
        evidence = [evidence_by_id[item["id"]] for item in candidates if item["id"] in evidence_by_id][:6]
        if not evidence:
            answer_data = {"answer": "I could not find evidence in the active papers.",
                           "citations": [], "insufficient_evidence": True}
        else:
            try:
                generated, input_tokens, output_tokens, evidence = generate(
                    request.question, evidence, prior_turns, paper_ids, usage_events
                )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(503, f"Answer model unavailable: {exc}") from exc
            evidence_by_id = {row["id"]: row for row in evidence}
            citations = [
                {"evidence_id": cited_id, "paper_id": evidence_by_id[cited_id]["paper_id"],
                 "paper_title": evidence_by_id[cited_id]["title"],
                 "page_no": evidence_by_id[cited_id]["page_no"],
                 "kind": evidence_by_id[cited_id]["kind"],
                 "section": evidence_by_id[cited_id]["section"]}
                for cited_id in dict.fromkeys(generated.citations)
            ]
            answer_data = {"answer": generated.answer, "citations": citations,
                           "insufficient_evidence": generated.insufficient_evidence}
            if not generated.insufficient_evidence:
                try:
                    save_cache(namespace, user["id"], cache_question, vector, answer_data)
                except redis.RedisError:
                    pass
    answer_id = uuid.uuid4()
    latency_ms = int((time.monotonic() - started) * 1000)
    with connection() as conn:
        add_citation_quotes(conn, [{"question": request.question, **answer_data}])
        conn.execute(
            "INSERT INTO answers (id,conversation_id,user_id,question,answer,citations,cache_type,latency_ms,input_tokens,output_tokens) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (answer_id, conversation_id, user["id"], request.question, answer_data["answer"],
             json.dumps(answer_data["citations"]), cache_type, latency_ms, input_tokens, output_tokens),
        )
    record_model_events(usage_events, answer_id=answer_id)
    return {"id": answer_id, "conversation_id": conversation_id, **answer_data,
            "cache_type": cache_type, "latency_ms": latency_ms,
            "input_tokens": input_tokens, "output_tokens": output_tokens}


@app.get("/api/conversations")
def conversations(user=Depends(user_from_token)):
    with connection() as conn:
        return conn.execute(
            "SELECT c.id,c.created_at, "
            "(SELECT question FROM answers a WHERE a.conversation_id=c.id ORDER BY a.created_at LIMIT 1) AS title "
            "FROM conversations c WHERE c.user_id=%s "
            "ORDER BY COALESCE((SELECT max(a.created_at) FROM answers a WHERE a.conversation_id=c.id),c.created_at) DESC LIMIT 100",
            (user["id"],),
        ).fetchall()


@app.get("/api/conversations/{conversation_id}")
def conversation(conversation_id: uuid.UUID, user=Depends(user_from_token)):
    with connection() as conn:
        exists = conn.execute("SELECT 1 FROM conversations WHERE id=%s AND user_id=%s",
                              (conversation_id, user["id"])).fetchone()
        if not exists:
            raise HTTPException(404, "Conversation not found")
        rows = conn.execute("SELECT * FROM answers WHERE conversation_id=%s ORDER BY created_at",
                            (conversation_id,)).fetchall()
        return add_citation_quotes(conn, rows)


@app.post("/api/answers/{answer_id}/feedback")
def feedback(answer_id: uuid.UUID, request: FeedbackRequest, user=Depends(user_from_token)):
    with connection() as conn:
        row = conn.execute("UPDATE answers SET feedback=%s WHERE id=%s AND user_id=%s RETURNING id",
                           (request.rating or None, answer_id, user["id"])).fetchone()
        if not row:
            raise HTTPException(404, "Answer not found")
    return {"id": answer_id, "feedback": request.rating or None}


@app.get("/api/admin/answers")
def admin_answers(days: str = Query(default="all"), user_id: uuid.UUID | None = None,
                  paper_id: uuid.UUID | None = None, cache_type: str | None = None,
                  admin=Depends(admin_user)):
    if days not in ("7", "30", "90", "365", "all"):
        raise HTTPException(422, "Invalid date range")
    if cache_type and cache_type not in ("none", "exact", "semantic"):
        raise HTTPException(422, "Invalid cache type")
    filters = ["true"]
    params = []
    if days != "all":
        filters.append("a.created_at >= %s")
        params.append(datetime.now(timezone.utc) - timedelta(days=int(days)))
    if user_id:
        filters.append("a.user_id = %s")
        params.append(user_id)
    if paper_id:
        filters.append("a.citations @> jsonb_build_array(jsonb_build_object('paper_id', %s::text))")
        params.append(str(paper_id))
    if cache_type:
        filters.append("a.cache_type = %s")
        params.append(cache_type)
    with connection() as conn:
        return conn.execute(
            "SELECT a.id,a.conversation_id,a.question,a.answer,a.citations,a.cache_type,a.latency_ms,a.input_tokens,a.output_tokens,"
            "a.feedback,a.created_at,u.email AS user_email FROM answers a JOIN users u ON u.id=a.user_id "
            f"WHERE {' AND '.join(filters)} ORDER BY a.created_at DESC LIMIT 500", params,
        ).fetchall()


@app.get("/api/admin/stats")
def admin_stats(admin=Depends(admin_user)):
    with connection() as conn:
        return conn.execute(
            "SELECT count(*) AS answer_count, (SELECT count(*) FROM conversations) AS conversation_count, "
            "round(avg(latency_ms))::integer AS avg_latency_ms, "
            "coalesce(sum(input_tokens),0) AS input_tokens, "
            "coalesce(sum(output_tokens),0) AS output_tokens, "
            "count(*) FILTER (WHERE cache_type <> 'none') AS cache_hits, "
            "count(*) FILTER (WHERE feedback=1) AS likes, "
            "count(*) FILTER (WHERE feedback=-1) AS dislikes, "
            "round(avg(latency_ms) FILTER (WHERE cache_type='none'))::integer AS avg_uncached_ms, "
            "round(avg(latency_ms) FILTER (WHERE cache_type<>'none'))::integer AS avg_cached_ms "
            "FROM answers"
        ).fetchone()


@app.get("/api/admin/models")
def admin_models(admin=Depends(admin_user)):
    services = {}
    with httpx.Client(timeout=5) as client:
        for name, url in (("embed", f"{EMBED_URL}/v1/models"),
                          ("rerank", f"{RERANK_URL}/v1/models"),
                          ("ollama-installed", f"{OLLAMA_URL}/api/tags"),
                          ("ollama-loaded", f"{OLLAMA_URL}/api/ps")):
            try:
                response = client.get(url)
                response.raise_for_status()
                payload = response.json()
                models_found = payload.get("data", payload.get("models", []))
                services[name] = {"available": True, "models": [
                    item.get("id") or item.get("name") or item.get("model") for item in models_found
                ]}
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                services[name] = {"available": False, "models": [], "error": str(exc)[:200]}
    configured = [
        ("Query and document embeddings", "vLLM", "embed", EMBED_MODEL),
        ("Passage reranking", "vLLM", "rerank", RERANK_MODEL),
        ("Cited answers", "Ollama", "ollama-installed", ANSWER_MODEL),
        ("Figure descriptions", "Ollama", "ollama-installed", "qwen2.5vl:7b"),
    ]
    models_status = []
    for role, runtime, service, model in configured:
        models_status.append({"role": role, "runtime": runtime, "model": model,
                              "available": model in services[service]["models"],
                              "loaded": model in services["ollama-loaded"]["models"] if runtime == "Ollama" else None})
    return {"checked_at": datetime.now(timezone.utc), "models": models_status, "services": services}


@app.get("/api/admin/metrics")
def admin_metrics(days: str = Query(default="30"), user_id: uuid.UUID | None = None,
                  paper_id: uuid.UUID | None = None, cache_type: str | None = None,
                  admin=Depends(admin_user)):
    if days not in ("7", "30", "90", "365", "all"):
        raise HTTPException(422, "Days must be 7, 30, 90, 365, or all")
    if cache_type and cache_type not in ("none", "exact", "semantic"):
        raise HTTPException(422, "Invalid cache type")
    since = datetime.now(timezone.utc) - timedelta(days=int(days)) if days != "all" else None
    filters = ["true"]
    params = []
    if since:
        filters.append("a.created_at >= %s")
        params.append(since)
    if user_id:
        filters.append("a.user_id = %s")
        params.append(user_id)
    if paper_id:
        filters.append("a.citations @> jsonb_build_array(jsonb_build_object('paper_id', %s::text))")
        params.append(str(paper_id))
    if cache_type:
        filters.append("a.cache_type = %s")
        params.append(cache_type)
    where = " AND ".join(filters)
    usage_filters = ["true"]
    usage_params = []
    if since:
        usage_filters.append("m.created_at >= %s")
        usage_params.append(since)
    if user_id:
        usage_filters.append("a.user_id = %s")
        usage_params.append(user_id)
    if paper_id:
        usage_filters.append("(m.paper_id = %s OR a.citations @> jsonb_build_array(jsonb_build_object('paper_id', %s::text)))")
        usage_params.extend([paper_id, str(paper_id)])
    if cache_type:
        usage_filters.append("a.cache_type = %s")
        usage_params.append(cache_type)
    with connection() as conn:
        summary = conn.execute(
            "SELECT count(*) AS answer_count,count(DISTINCT conversation_id) AS filtered_conversations,"
            "round(avg(latency_ms))::integer AS avg_latency_ms,"
            "round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::integer AS p95_latency_ms,"
            "coalesce(sum(input_tokens),0) AS input_tokens,coalesce(sum(output_tokens),0) AS output_tokens,"
            "count(*) FILTER (WHERE cache_type <> 'none') AS cache_hits,"
            "count(*) FILTER (WHERE feedback=1) AS likes,count(*) FILTER (WHERE feedback=-1) AS dislikes,"
            "round(avg(latency_ms) FILTER (WHERE cache_type='none'))::integer AS avg_uncached_ms,"
            "round(avg(latency_ms) FILTER (WHERE cache_type<>'none'))::integer AS avg_cached_ms "
            f"FROM answers a WHERE {where}", params,
        ).fetchone()
        conversation_filters = ["true"]
        conversation_params = []
        if since:
            conversation_filters.append("created_at >= %s")
            conversation_params.append(since)
        if user_id:
            conversation_filters.append("user_id = %s")
            conversation_params.append(user_id)
        summary["total_conversations"] = conn.execute(
            f"SELECT count(*) AS count FROM conversations WHERE {' AND '.join(conversation_filters)}",
            conversation_params,
        ).fetchone()["count"]
        daily = conn.execute(
            "SELECT date_trunc('day',a.created_at)::date AS day,count(*) AS answers,"
            "count(*) FILTER (WHERE a.cache_type <> 'none') AS cache_hits,"
            "round(avg(a.latency_ms))::integer AS avg_latency_ms,"
            "round(percentile_cont(0.95) WITHIN GROUP (ORDER BY a.latency_ms))::integer AS p95_latency_ms "
            f"FROM answers a WHERE {where} GROUP BY 1 ORDER BY 1", params,
        ).fetchall()
        usage = conn.execute(
            "SELECT m.model_name,m.service,m.operation,count(*) AS calls,coalesce(sum(m.items),0) AS items,"
            "round(avg(m.latency_ms))::integer AS avg_latency_ms,"
            "sum(m.input_tokens) AS input_tokens,sum(m.output_tokens) AS output_tokens,"
            "count(*) FILTER (WHERE m.status='historical') AS historical_calls,"
            "count(*) FILTER (WHERE m.status='fallback') AS fallback_calls "
            "FROM model_usage m LEFT JOIN answers a ON a.id=m.answer_id "
            f"WHERE {' AND '.join(usage_filters)} GROUP BY m.model_name,m.service,m.operation "
            "ORDER BY calls DESC,m.model_name", usage_params,
        ).fetchall()
    return {"summary": summary, "daily": daily, "model_usage": usage,
            "filters": {"days": days, "user_id": user_id, "paper_id": paper_id, "cache_type": cache_type}}


@app.delete("/api/admin/answers/{answer_id}")
def delete_answer(answer_id: uuid.UUID, admin=Depends(admin_user)):
    with connection() as conn:
        row = conn.execute(
            "SELECT user_id,conversation_id FROM answers WHERE id=%s FOR UPDATE", (answer_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Answer not found")
        conn.execute("DELETE FROM answers WHERE id=%s", (answer_id,))
        remaining = conn.execute(
            "SELECT 1 FROM answers WHERE conversation_id=%s LIMIT 1", (row["conversation_id"],)
        ).fetchone()
        if not remaining:
            conn.execute("DELETE FROM conversations WHERE id=%s", (row["conversation_id"],))
        conn.execute("UPDATE users SET cache_generation=cache_generation+1 WHERE id=%s", (row["user_id"],))
        purged = purge_user_cache(row["user_id"], corpus_epoch(conn))
    return {"deleted": str(answer_id), "conversation_deleted": not bool(remaining), "cache_keys_removed": purged}


@app.get("/api/admin/conversations")
def admin_conversations(admin=Depends(admin_user)):
    with connection() as conn:
        return conn.execute(
            "SELECT c.id,c.created_at,u.email AS user_email,"
            "(SELECT question FROM answers a WHERE a.conversation_id=c.id ORDER BY a.created_at LIMIT 1) AS title,"
            "(SELECT count(*) FROM answers a WHERE a.conversation_id=c.id) AS answer_count,"
            "(SELECT max(a.created_at) FROM answers a WHERE a.conversation_id=c.id) AS last_answer_at "
            "FROM conversations c JOIN users u ON u.id=c.user_id "
            "ORDER BY COALESCE((SELECT max(a.created_at) FROM answers a WHERE a.conversation_id=c.id),c.created_at) DESC LIMIT 500"
        ).fetchall()


@app.delete("/api/admin/conversations/{conversation_id}")
def delete_conversation(conversation_id: uuid.UUID, admin=Depends(admin_user)):
    with connection() as conn:
        row = conn.execute(
            "SELECT user_id FROM conversations WHERE id=%s FOR UPDATE", (conversation_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Conversation not found")
        answer_count = conn.execute(
            "SELECT count(*) AS count FROM answers WHERE conversation_id=%s", (conversation_id,)
        ).fetchone()["count"]
        conn.execute("DELETE FROM conversations WHERE id=%s", (conversation_id,))
        conn.execute("UPDATE users SET cache_generation=cache_generation+1 WHERE id=%s", (row["user_id"],))
        purged = purge_user_cache(row["user_id"], corpus_epoch(conn))
    return {"deleted": str(conversation_id), "answers_deleted": answer_count, "cache_keys_removed": purged}
