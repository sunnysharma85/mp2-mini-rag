"""Write the five Q&A pairs (2 predefined + 3 of mine) to mp2_qa_pairs.md.

The validate command only prints which story was cited. This script records
the full answer, the retrieved chunks with their similarity scores, and which
expected facts appear in the answer, so the Q&A pairs can be reviewed.

Usage:
    python mp2_qa_pairs.py      (run `python mp2_rag.py ingest` first)
"""
from __future__ import annotations

import json
from pathlib import Path

from mp2_rag import DATA_DIR, answer

OUTPUT_FILE = Path(__file__).parent / "mp2_qa_pairs.md"
QUESTION_FILES = ["predefined_questions.jsonl", "learner_questions.jsonl"]


def load_questions() -> list[dict]:
    """Read the predefined and learner questions, in that order."""
    questions = []
    for name in QUESTION_FILES:
        text = (DATA_DIR / name).read_text(encoding="utf-8")
        questions += [json.loads(line) for line in text.splitlines() if line.strip()]
    return questions


def format_pair(q: dict, result: dict) -> str:
    """One Markdown section: question, answer, retrieved chunks, fact check."""
    ans_lower = result["answer"].lower()
    facts = q.get("expected_facts", [])
    found = [f for f in facts if f.lower() in ans_lower]
    missing = [f for f in facts if f.lower() not in ans_lower]
    cited = {c["source"] for c in result["citations"]}

    lines = [
        f"## {q['id']}",
        "",
        f"**Question:** {q['question']}",
        "",
        "**Answer:**",
        "",
        result["answer"],
        "",
        "**Retrieved chunks (top 3):**",
        "",
    ]
    for c in result["citations"]:
        lines.append(f"- {c['title']} — {c['section']} (score {c['score']})")
    lines += [
        "",
        f"**Expected source:** {q['expected_source']} — "
        f"{'matched' if q['expected_source'] in cited else 'NOT matched'}",
        f"**Expected facts found in answer:** {len(found)}/{len(facts)}"
        + (f" (missing: {', '.join(missing)})" if missing else ""),
        f"**Latency:** {result['latency_ms']} ms",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    sections = ["# MP2 · Q&A pairs", ""]
    for q in load_questions():
        print(f"Answering {q['id']}…")
        sections.append(format_pair(q, answer(q["question"], k=3)))
    OUTPUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
