import base64
import io
import json
import logging
import os
import time
import uuid
from pathlib import Path

import httpx
import redis
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, TableItem
from opensearchpy import OpenSearch
from qdrant_client import QdrantClient, models

from db import bump_epoch, connection, init_db, record_model_events


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper-worker")

PAPER_DIR = Path(os.environ.get("PAPER_DIR", "/data/papers"))
OLLAMA_URL = os.environ["OLLAMA_URL"]
EMBED_URL = os.environ["EMBED_URL"]
EMBED_MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
CHUNK_COLLECTION = "paper_chunks"
SEARCH_INDEX = "paper_chunks_v2"
queue = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
qdrant = QdrantClient(url=os.environ["QDRANT_URL"], timeout=60)
search = OpenSearch(os.environ["OPENSEARCH_URL"])


def set_progress(paper_id: uuid.UUID, stage: str, percent: int,
                 processed_chunks: int | None = None, total_chunks: int | None = None):
    with connection() as conn:
        conn.execute(
            "UPDATE papers SET stage=%s,progress_pct=%s,"
            "processed_chunks=COALESCE(%s,processed_chunks),"
            "total_chunks=COALESCE(%s,total_chunks) WHERE id=%s AND status='processing'",
            (stage, percent, processed_chunks, total_chunks, paper_id),
        )


def ensure_indexes():
    existing = {collection.name for collection in qdrant.get_collections().collections}
    if CHUNK_COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=CHUNK_COLLECTION,
            vectors_config=models.VectorParams(size=2048, distance=models.Distance.COSINE),
        )
        qdrant.create_payload_index(
            collection_name=CHUNK_COLLECTION, field_name="paper_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    if not search.indices.exists(index=SEARCH_INDEX):
        search.indices.create(index=SEARCH_INDEX, body={
            "settings": {"index": {"knn": True, "number_of_shards": 1,
                                    "number_of_replicas": 0}},
            "mappings": {"properties": {
                "paper_id": {"type": "keyword"},
                "page_no": {"type": "integer"},
                "kind": {"type": "keyword"},
                "section": {"type": "keyword"},
                "content": {"type": "text"},
                "embedding": {"type": "knn_vector", "dimension": 2048,
                              "method": {"name": "hnsw", "engine": "faiss",
                                         "space_type": "cosinesimil",
                                         "parameters": {"m": 16, "ef_construction": 128}}},
            }}
        })


def embed_documents(texts: list[str], paper_id: uuid.UUID) -> list[list[float]]:
    started = time.monotonic()
    with httpx.Client(timeout=180) as client:
        response = client.post(f"{EMBED_URL}/v2/embed", json={
            "model": EMBED_MODEL, "input_type": "document", "texts": texts,
            "embedding_types": ["float"], "truncate": "END",
        })
        response.raise_for_status()
        vectors = response.json()["embeddings"]["float"]
    if len(vectors) != len(texts) or any(len(vector) != 2048 for vector in vectors):
        raise RuntimeError("Embedding response has unexpected dimensions")
    record_model_events([{"model": EMBED_MODEL, "service": "vllm", "operation": "document embedding",
                          "items": len(texts), "latency_ms": int((time.monotonic() - started) * 1000)}], paper_id=paper_id)
    return vectors


def describe_picture(image_bytes: bytes, caption: str, paper_id: uuid.UUID) -> str:
    started = time.monotonic()
    encoded = base64.b64encode(image_bytes).decode()
    with httpx.Client(timeout=180) as client:
        response = client.post(f"{OLLAMA_URL}/api/chat", json={
            "model": "qwen2.5vl:7b",
            "messages": [{"role": "user", "content":
                          "Describe this academic paper figure accurately. Explain axes, legends, labels, trends, and numbers only when visible. "
                          f"Caption: {caption}", "images": [encoded]}],
            "stream": False,
            "options": {"num_ctx": 4096, "num_predict": 300, "temperature": 0.1},
        })
        response.raise_for_status()
        result = response.json()
        description = result["message"]["content"].strip()
    if not description:
        raise RuntimeError("Vision model returned an empty figure description")
    record_model_events([{"model": "qwen2.5vl:7b", "service": "ollama", "operation": "figure description",
                          "latency_ms": int((time.monotonic() - started) * 1000),
                          "input_tokens": result.get("prompt_eval_count"),
                          "output_tokens": result.get("eval_count")}], paper_id=paper_id)
    return f"Caption: {caption}\nDescription: {description}"


def split_text(text: str, max_chars: int = 1500) -> list[str]:
    text = " ".join(text.split())
    parts = []
    while text:
        if len(text) <= max_chars:
            parts.append(text)
            break
        cut = text.rfind(" ", 700, max_chars)
        if cut < 700:
            cut = max_chars
        parts.append(text[:cut].strip())
        text = text[max(0, cut - 180):].strip()
    return [part for part in parts if len(part) >= 30]


def extract(pdf_path: Path, paper_id: uuid.UUID) -> tuple[list[dict], int]:
    options = PdfPipelineOptions()
    options.do_ocr = True
    options.ocr_options = TesseractCliOcrOptions(lang=["eng"])
    options.do_table_structure = True
    options.generate_picture_images = True
    options.images_scale = 1.5
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    result = converter.convert(str(pdf_path))
    doc = result.document
    page_count = len(doc.pages)
    items = list(doc.iterate_items())
    set_progress(paper_id, "describing", 55)
    page_text: dict[tuple[int, str], list[str]] = {}
    special: list[dict] = []
    picture_no = 0
    section = "Front matter"
    last_percent = 55
    for index, (item, _level) in enumerate(items, start=1):
        percent = 55 + (19 * index // max(1, len(items)))
        if percent > last_percent:
            set_progress(paper_id, "describing", percent)
            last_percent = percent
        page_no = item.prov[0].page_no if getattr(item, "prov", None) else 1
        label = str(getattr(item, "label", "")).lower()
        if "section_header" in label or label.endswith(".title"):
            heading = getattr(item, "text", "").strip()
            if heading:
                section = heading[:200]
        if isinstance(item, TableItem):
            content = item.export_to_markdown(doc=doc).strip()
            if content:
                special.append({"id": uuid.uuid4(), "paper_id": paper_id,
                                "page_no": page_no, "kind": "table", "section": section,
                                "content": content[:8000],
                                "image_path": None})
        elif isinstance(item, PictureItem):
            picture = item.get_image(doc)
            if picture is None:
                continue
            picture_no += 1
            image_path = PAPER_DIR / f"{paper_id}-figure-{picture_no}.png"
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
            image_path.write_bytes(image_bytes)
            caption = item.caption_text(doc) or f"Figure {picture_no}"
            content = describe_picture(image_bytes, caption, paper_id)
            special.append({"id": uuid.uuid4(), "paper_id": paper_id,
                            "page_no": page_no, "kind": "figure", "section": section,
                            "content": content,
                            "image_path": str(image_path)})
        else:
            text = getattr(item, "text", None)
            if text and text.strip():
                page_text.setdefault((page_no, section), []).append(text.strip())
    chunks = []
    for (page_no, section), texts in page_text.items():
        for part in split_text("\n".join(texts)):
            chunks.append({"id": uuid.uuid4(), "paper_id": paper_id,
                           "page_no": page_no, "kind": "text", "section": section,
                           "content": part,
                           "image_path": None})
    chunks.extend(special)
    if not chunks:
        raise RuntimeError("Docling extracted no usable text or figures")
    return chunks, page_count


def remove_old_index(paper_id: uuid.UUID):
    qdrant.delete(
        collection_name=CHUNK_COLLECTION,
        points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="paper_id", match=models.MatchValue(value=str(paper_id)))
        ])),
        wait=True,
    )
    search.delete_by_query(index=SEARCH_INDEX, body={"query": {"term": {"paper_id": str(paper_id)}}},
                           conflicts="proceed", refresh=True)
    with connection() as conn:
        conn.execute("DELETE FROM chunks WHERE paper_id=%s", (paper_id,))


def process(paper_id: uuid.UUID):
    with connection() as conn:
        paper = conn.execute("SELECT status FROM papers WHERE id=%s", (paper_id,)).fetchone()
    if not paper or paper["status"] != "processing":
        return
    log.info("Processing %s", paper_id)
    set_progress(paper_id, "preparing", 5)
    ensure_indexes()
    remove_old_index(paper_id)
    set_progress(paper_id, "extracting", 10)
    chunks, page_count = extract(PAPER_DIR / f"{paper_id}.pdf", paper_id)
    set_progress(paper_id, "indexing", 75, 0, len(chunks))
    for start in range(0, len(chunks), 8):
        batch = chunks[start:start + 8]
        vectors = embed_documents([chunk["content"] for chunk in batch], paper_id)
        qdrant.upsert(collection_name=CHUNK_COLLECTION, points=[
            models.PointStruct(
                id=str(chunk["id"]), vector=vector,
                payload={"paper_id": str(paper_id), "page_no": chunk["page_no"],
                         "kind": chunk["kind"], "content": chunk["content"]},
            ) for chunk, vector in zip(batch, vectors)
        ], wait=True)
        for chunk, vector in zip(batch, vectors):
            search.index(index=SEARCH_INDEX, id=str(chunk["id"]), body={
                "paper_id": str(paper_id), "page_no": chunk["page_no"],
                "kind": chunk["kind"], "section": chunk["section"],
                "content": chunk["content"], "embedding": vector,
            })
        with connection() as conn:
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks (id,paper_id,page_no,kind,section,content,image_path) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    [(chunk["id"], paper_id, chunk["page_no"], chunk["kind"],
                      chunk["section"], chunk["content"], chunk["image_path"]) for chunk in batch],
                )
        indexed = min(start + 8, len(chunks))
        set_progress(paper_id, "indexing", 75 + 23 * indexed // len(chunks), indexed, len(chunks))
        log.info("Indexed %s/%s chunks for %s", min(start + 8, len(chunks)), len(chunks), paper_id)
    search.indices.refresh(index=SEARCH_INDEX)
    with connection() as conn:
        conn.execute(
            "UPDATE papers SET status='ready',stage='ready',progress_pct=100,"
            "page_count=%s,error=NULL,processed_at=now() WHERE id=%s",
            (page_count, paper_id),
        )
        bump_epoch(conn)
    log.info("Ready %s: %s pages, %s chunks", paper_id, page_count, len(chunks))


def main():
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            init_db()
            with connection() as conn:
                pending = conn.execute("SELECT id FROM papers WHERE status='processing'").fetchall()
            for row in pending:
                queue.rpush("paper_jobs", str(row["id"]))
            break
        except Exception:
            log.exception("Waiting for PostgreSQL")
            time.sleep(5)
    while True:
        try:
            item = queue.brpop("paper_jobs", timeout=5)
            if not item:
                continue
            paper_id = uuid.UUID(item[1])
            try:
                process(paper_id)
            except Exception as exc:
                log.exception("Failed paper %s", paper_id)
                with connection() as conn:
                    conn.execute("UPDATE papers SET status='failed',stage='failed',active=false,error=%s WHERE id=%s",
                                 (str(exc)[:2000], paper_id))
                    bump_epoch(conn)
        except Exception:
            log.exception("Worker loop failed; retrying")
            time.sleep(5)


if __name__ == "__main__":
    main()
