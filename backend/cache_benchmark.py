"""Measure a fresh answer followed by an exact Redis cache hit; clean test chats."""

import json
import os

import httpx


QUESTION = "Which databases were searched for the review?"


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=240) as client:
        login = client.post("/api/auth/login", json={
            "email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"],
        })
        login.raise_for_status()
        headers = {"Authorization": f"Bearer {login.json()['token']}"}
        replies = []
        try:
            for _ in range(2):
                response = client.post("/api/ask", headers=headers, json={"question": QUESTION})
                response.raise_for_status()
                replies.append(response.json())
        finally:
            for reply in replies:
                client.delete(f"/api/admin/conversations/{reply['conversation_id']}",
                              headers=headers).raise_for_status()
        print(json.dumps({"question": QUESTION,
                          "first": {"cache_type": replies[0]["cache_type"],
                                    "latency_ms": replies[0]["latency_ms"]},
                          "second": {"cache_type": replies[1]["cache_type"],
                                     "latency_ms": replies[1]["latency_ms"]}}, indent=2))


if __name__ == "__main__":
    main()
