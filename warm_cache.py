#!/usr/bin/env python3
"""Manually warm one user's answer cache with the paper question list.

Run from the deployment host after `docker compose up -d`:
    python3 warm_cache.py

Use --base-url when calling the API from another computer. Each question starts
a new conversation because follow-up context is part of the cache key.
Credentials are read from the private .cache-warmup-credentials.json file.
If cache-warmup-variations.txt exists, its questions are included after the
original 100. Use --start 101 to send only the variations.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


QUESTIONS_FILE = Path(__file__).with_name("cache-warmup-questions.md")
CREDENTIALS_FILE = Path(__file__).with_name(".cache-warmup-credentials.json")
VARIATIONS_FILE = Path(__file__).with_name("cache-warmup-variations.txt")


def load_original_questions() -> list[str]:
    matches = re.findall(r"(?m)^(\d+)\. (.+)$", QUESTIONS_FILE.read_text(encoding="utf-8"))
    numbers = [int(number) for number, _ in matches]
    if numbers != list(range(1, 101)):
        raise ValueError(f"Expected questions numbered 1-100 in {QUESTIONS_FILE}")
    return [question for _, question in matches]


def load_questions() -> list[str]:
    questions = load_original_questions()
    if not VARIATIONS_FILE.exists():
        return questions
    seen = {" ".join(question.split()).casefold() for question in questions}
    for line_number, line in enumerate(VARIATIONS_FILE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        source, separator, question = line.partition("\t")
        if not separator or not source.isdecimal() or not 1 <= int(source) <= 100:
            raise ValueError(f"Invalid variation at {VARIATIONS_FILE}:{line_number}; expected N<TAB>question")
        question = " ".join(question.split())
        if not question.endswith("?"):
            raise ValueError(f"Variation is not a question at {VARIATIONS_FILE}:{line_number}")
        key = question.casefold()
        if key not in seen:
            seen.add(key)
            questions.append(question)
    return questions


def post(base_url: str, path: str, payload: dict, token: str | None = None) -> dict:
    headers = {"Content-Type": "application/json", "ngrok-skip-browser-warning": "true"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        f"{base_url}{path}", data=json.dumps(payload).encode("utf-8"),
        headers=headers, method="POST",
    )
    try:
        with urlopen(request, timeout=240) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("detail", exc.reason)
        except (ValueError, OSError):
            detail = exc.reason
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection failed: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080",
                        help="Web/API address, default: http://127.0.0.1:18080")
    parser.add_argument("--start", type=int, default=1, help="First question number; variations follow the original 100")
    parser.add_argument("--limit", type=int, help="Maximum questions to send; default: all remaining")
    parser.add_argument("--dry-run", action="store_true", help="List selected questions without API calls")
    args = parser.parse_args()

    if args.start < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--start and --limit must be positive")
    try:
        questions = load_questions()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot load questions: {exc}\n")
    if args.start > len(questions):
        parser.error(f"--start must be 1-{len(questions)}")
    selected = list(enumerate(questions, start=1))[args.start - 1:]
    if args.limit is not None:
        selected = selected[:args.limit]
    if args.dry_run:
        for number, question in selected:
            print(f"{number:3}. {question}")
        return 0

    base_url = args.base_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        parser.error("--base-url must start with http:// or https://")
    try:
        credentials = json.loads(CREDENTIALS_FILE.read_text(encoding="utf-8"))
        email = credentials["email"]
        password = credentials["password"]
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot read {CREDENTIALS_FILE.name}: {exc}\n")
    try:
        token = post(base_url, "/api/auth/login", {"email": email, "password": password})["token"]
    except RuntimeError as exc:
        parser.exit(1, f"Login failed: {exc}\n")
    del password

    eligible = refused = errors = 0
    for number, question in selected:
        try:
            answer = post(base_url, "/api/ask", {"question": question}, token)
            if answer.get("answer") == "No papers are currently active.":
                print("No active papers; stopping without sending the remaining questions.", file=sys.stderr)
                return 1
            if answer.get("insufficient_evidence"):
                refused += 1
                status = "NO EVIDENCE"
            else:
                eligible += 1
                status = answer.get("cache_type", "generated").upper()
            print(f"{number:3}/{len(questions)}  {status:11}  {answer.get('latency_ms', '?'):>6} ms  {question}", flush=True)
        except RuntimeError as exc:
            errors += 1
            print(f"{number:3}/{len(questions)}  ERROR        {question}: {exc}", file=sys.stderr, flush=True)

    print(f"Done: {eligible} cache-eligible answers, {refused} without evidence, {errors} errors.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
