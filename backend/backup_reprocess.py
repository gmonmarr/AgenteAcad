"""Keep a small index snapshot before reprocessing the active course paper."""

import os

import httpx


BACKUP_INDEX = "paper_chunks_v2_pre_section_reprocess"


def main():
    with httpx.Client(timeout=120) as client:
        qdrant = client.post(f"{os.environ['QDRANT_URL']}/collections/paper_chunks/snapshots")
        qdrant.raise_for_status()
        search = os.environ["OPENSEARCH_URL"]
        if not client.head(f"{search}/{BACKUP_INDEX}").is_success:
            copied = client.post(f"{search}/_reindex?refresh=true", json={
                "source": {"index": "paper_chunks_v2"},
                "dest": {"index": BACKUP_INDEX},
            })
            copied.raise_for_status()
            print("OpenSearch backup copied", copied.json().get("created"), flush=True)
        count = client.get(f"{search}/{BACKUP_INDEX}/_count")
        count.raise_for_status()
        print("OpenSearch backup count", count.json()["count"], flush=True)
        print("Qdrant snapshot", qdrant.json()["result"]["name"], flush=True)


if __name__ == "__main__":
    main()
