"""Copy previously ingested passage vectors into the OpenSearch k-NN index.

Run once after upgrading: docker compose exec -T worker python backfill_opensearch.py
The source PDFs and Qdrant collection are left untouched.
"""

from opensearchpy.helpers import bulk
from uuid import UUID

from db import connection, init_db
from worker import CHUNK_COLLECTION, SEARCH_INDEX, ensure_indexes, qdrant, search


def main():
    init_db()
    ensure_indexes()
    offset = None
    copied = 0
    while True:
        points, offset = qdrant.scroll(
            collection_name=CHUNK_COLLECTION, limit=32, offset=offset,
            with_payload=False, with_vectors=True,
        )
        if not points:
            break
        ids = [UUID(str(point.id)) for point in points]
        with connection() as conn:
            rows = conn.execute(
                "SELECT id,paper_id,page_no,kind,section,content FROM chunks WHERE id=ANY(%s)",
                (ids,),
            ).fetchall()
        by_id = {str(row["id"]): row for row in rows}
        actions = []
        for point in points:
            row = by_id.get(str(point.id))
            if row is None:
                continue
            actions.append({
                "_op_type": "index", "_index": SEARCH_INDEX, "_id": str(point.id),
                "_source": {"paper_id": str(row["paper_id"]), "page_no": row["page_no"],
                            "kind": row["kind"], "section": row["section"],
                            "content": row["content"], "embedding": point.vector},
            })
        if actions:
            bulk(search, actions, raise_on_error=True)
            copied += len(actions)
            print(f"Copied {copied} passages", flush=True)
        if offset is None:
            break
    search.indices.refresh(index=SEARCH_INDEX)
    print(f"OpenSearch backfill complete: {copied} passages", flush=True)


if __name__ == "__main__":
    main()
