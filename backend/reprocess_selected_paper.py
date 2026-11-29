"""Re-ingest the selected course paper and restore its active flag on success.

Run only during maintenance: docker compose exec -T api python reprocess_selected_paper.py
"""

import os
import time

import httpx


TITLE = "A systematic review of design for additive manufacturing of aerospace lattice structures: Current trends and future directions"


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30) as client:
        login = client.post("/api/auth/login", json={
            "email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"],
        })
        login.raise_for_status()
        headers = {"Authorization": f"Bearer {login.json()['token']}"}
        papers = client.get("/api/admin/papers", headers=headers).json()
        matches = [paper for paper in papers if paper["title"] == TITLE]
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one selected paper, found {len(matches)}")
        paper = matches[0]
        was_active = paper["active"]
        response = client.post(f"/api/admin/papers/{paper['id']}/retry", headers=headers)
        response.raise_for_status()
        print(f"Reprocessing {paper['id']} ({paper['page_count']} pages); previously active={was_active}", flush=True)
        last = None
        for _ in range(360):
            time.sleep(5)
            current = next(p for p in client.get("/api/admin/papers", headers=headers).json()
                           if p["id"] == paper["id"])
            state = (current["status"], current["stage"], current["progress_pct"],
                     current["processed_chunks"], current["total_chunks"])
            if state != last:
                print(state, flush=True)
                last = state
            if current["status"] == "failed":
                raise RuntimeError(f"Reprocessing failed: {current['error']}")
            if current["status"] == "ready":
                if was_active:
                    active = client.post(f"/api/admin/papers/{paper['id']}/active",
                                         headers=headers, json={"active": True})
                    active.raise_for_status()
                print(f"Ready; active restored={was_active}", flush=True)
                return
        raise TimeoutError("Paper did not complete within 30 minutes; inspect worker logs")


if __name__ == "__main__":
    main()
