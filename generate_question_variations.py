#!/usr/bin/env python3
"""Manually ask the Compose Ollama container to rephrase cache-warmup questions.

Run on the deployment host after `docker compose up -d`:
    python3 generate_question_variations.py

Results are appended to cache-warmup-variations.txt as N<TAB>question. An
interrupted run can be repeated; completed questions are skipped.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from warm_cache import VARIATIONS_FILE, load_original_questions


MODEL = "nemotron-3-nano:4b"
PROJECT_DIR = Path(__file__).resolve().parent


def existing_variations(originals: list[str]) -> tuple[dict[int, list[str]], set[str]]:
    by_source: dict[int, list[str]] = {number: [] for number in range(1, len(originals) + 1)}
    seen = {" ".join(question.split()).casefold() for question in originals}
    if not VARIATIONS_FILE.exists():
        return by_source, seen
    for line_number, line in enumerate(VARIATIONS_FILE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        source, separator, question = line.partition("\t")
        if not separator or not source.isdecimal() or not 1 <= int(source) <= len(originals):
            raise ValueError(f"Invalid line {line_number} in {VARIATIONS_FILE.name}")
        question = " ".join(question.split())
        if not question.endswith("?"):
            raise ValueError(f"Line {line_number} is not a question in {VARIATIONS_FILE.name}")
        key = question.casefold()
        if key not in seen:
            by_source[int(source)].append(question)
            seen.add(key)
    return by_source, seen


def generate(question: str, count: int) -> list[str]:
    prompt = (
        "Rewrite the following academic-paper question into "
        f"{count} short, natural question variations. Keep the exact meaning, "
        "specific entities, numbers, actors (for example, authors), and requested answer. "
        "Change only the wording; do not substitute one actor for another. "
        "Do not answer the question or add any new facts. "
        'Return only a JSON object with a "variations" array of strings. '
        f"Each string must end with a question mark.\n\nOriginal question: {question}"
    )
    command = [
        "docker", "compose", "exec", "-T", "ollama", "ollama", "run",
        "--format", "json", "--think=false", "--keepalive", "5m",
        "--nowordwrap", MODEL, prompt,
    ]
    result = subprocess.run(command, cwd=PROJECT_DIR, stdin=subprocess.DEVNULL,
                            text=True, capture_output=True, timeout=240, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Ollama exited with code {result.returncode}")
    try:
        payload = json.loads(result.stdout)
        variations = payload["variations"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Ollama did not return the expected JSON: {result.stdout[:300]!r}") from exc
    if not isinstance(variations, list) or not all(isinstance(value, str) for value in variations):
        raise RuntimeError("Ollama's variations field must be a list of strings")
    return [" ".join(value.split()) for value in variations]


def valid_variation(original: str, question: str, seen: set[str]) -> bool:
    if not question.endswith("?") or question.casefold() in seen:
        return False
    if re.search(r"\bauthors?\b", original, re.IGNORECASE) and not re.search(r"\bauthors?\b", question, re.IGNORECASE):
        return False
    if set(re.findall(r"\d+(?:\.\d+)?", original)) != set(re.findall(r"\d+(?:\.\d+)?", question)):
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants-per-question", type=int, default=2, help="Variations per original; default: 2")
    parser.add_argument("--start", type=int, default=1, help="First original question number; default: 1")
    parser.add_argument("--limit", type=int, help="Number of originals to process; default: all remaining")
    args = parser.parse_args()
    if args.variants_per_question < 1 or args.start < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--variants-per-question, --start, and --limit must be positive")

    try:
        originals = load_original_questions()
        by_source, seen = existing_variations(originals)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot load questions: {exc}\n")
    if args.start > len(originals):
        parser.error(f"--start must be 1-{len(originals)}")
    selected = list(enumerate(originals, 1))[args.start - 1:]
    if args.limit is not None:
        selected = selected[:args.limit]

    added = 0
    for number, original in selected:
        needed = args.variants_per_question - len(by_source[number])
        if needed <= 0:
            print(f"{number:3}/{len(originals)}  already complete", flush=True)
            continue
        for attempt in range(1, 4):
            try:
                candidates = generate(original, needed)
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                print(f"{number:3}/{len(originals)}  attempt {attempt}: {exc}", file=sys.stderr, flush=True)
                continue
            accepted = []
            for question in candidates:
                key = question.casefold()
                if valid_variation(original, question, seen):
                    accepted.append(question)
                    seen.add(key)
                    if len(accepted) == needed:
                        break
            if accepted:
                with VARIATIONS_FILE.open("a", encoding="utf-8") as output:
                    for question in accepted:
                        output.write(f"{number}\t{question}\n")
                        print(f"{number:3}/{len(originals)}  {question}", flush=True)
                    output.flush()
                by_source[number].extend(accepted)
                added += len(accepted)
            needed -= len(accepted)
            if needed == 0:
                break
        if needed:
            print(f"Stopped at original {number}: {needed} variation(s) still needed. Rerun to resume.", file=sys.stderr)
            return 1
    print(f"Done: added {added} variations to {VARIATIONS_FILE.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
