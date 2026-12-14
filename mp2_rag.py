"""MP2 · Mini-RAG over five Sherlock Holmes story summaries.

Pipeline:
    corpus/*.txt  ->  chunks  ->  embeddings  ->  Qdrant
                                                    |
                            question  ->  retrieve  ->  answer + citations

Usage:
    python mp2_rag.py ingest    # load, chunk, embed and store the corpus (run once)
    python mp2_rag.py ask       # interactive Q&A
    python mp2_rag.py validate  # run the predefined + my own questions

Credentials come from a .env file next to this script, loaded with
python-dotenv so it also works on Windows (no `source .env` needed).
Only OPENAI_API_KEY is required. QDRANT_URL / QDRANT_API_KEY are optional:
without them, Qdrant runs in local mode and stores data in ./qdrant_data.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

# The Windows console and redirected output default to cp1252, which can't
# print the ✓/✗ marks used by the validation harness.
sys.stdout.reconfigure(encoding="utf-8")

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
MAX_HEADER_LEN    = 60    # longest line still treated as a section header

QDRANT_LOCAL_PATH = Path(__file__).parent / "qdrant_data"

openai = OpenAI()
# Use Qdrant Cloud/Docker if QDRANT_URL is set; otherwise fall back to Qdrant's
# local mode, which stores the collection in a folder next to this script.
# (Not ":memory:" — ingest and validate are separate runs, so data must persist.)
if os.environ.get("QDRANT_URL"):
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ.get("QDRANT_API_KEY"))
else:
    qdrant = QdrantClient(path=str(QDRANT_LOCAL_PATH))
atexit.register(qdrant.close)   # close cleanly so local mode doesn't warn on exit


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in corpus_dir.

    Returns one dict per file: source (filename), title (first non-empty
    line) and text (full content).
    """
    docs = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title = next(line.strip() for line in text.splitlines() if line.strip())
        docs.append({"source": path.name, "title": title, "text": text})
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def is_section_header(paragraph: str) -> bool:
    """A header is a short single line with no sentence-ending punctuation,
    e.g. "The Death of Julia Stoner"."""
    return (
        "\n" not in paragraph
        and len(paragraph) <= MAX_HEADER_LEN
        and not paragraph.endswith((".", "!", "?", '"', ":"))
    )


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences on ., ! or ? followed by a space."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def pack_sentences(sentences: list[str]) -> list[str]:
    """Group sentences into chunks of up to TARGET_CHUNK_SIZE characters.

    Each new chunk starts with the last ~CHUNK_OVERLAP characters of the
    previous one (cut at a word boundary), so a fact that sits on a chunk
    boundary still appears whole in at least one chunk.
    """
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > TARGET_CHUNK_SIZE:
            chunks.append(current)
            tail = current[-CHUNK_OVERLAP:]
            current = tail[tail.find(" ") + 1:] if " " in tail else tail
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a story into chunks that stay inside one section.

    Paragraphs are separated by blank lines. Short header lines start a new
    section; the paragraphs under a header are split into sentences and
    packed into ~500-character chunks. Chunks never cross a section
    boundary, so each chunk's section label is accurate for citations.
    """
    paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
    sections: list[tuple[str, list[str]]] = []
    section = "Introduction"
    for para in paragraphs[1:]:              # paragraphs[0] is the title
        if is_section_header(para):
            section = para
            sections.append((section, []))
        else:
            if not sections or sections[-1][0] != section:
                sections.append((section, []))
            sections[-1][1].append(para)

    chunks = []
    for section, paras in sections:
        sentences = [s for p in paras for s in split_sentences(p)]
        for text in pack_sentences(sentences):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": text,
            })
    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts in one API call; vectors come back in input order."""
    response = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Drop the collection if it exists and create it empty.

    (recreate_collection, used in the starter, is deprecated in current
    qdrant-client releases, so this does the same thing in two steps.)
    """
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert it into Qdrant with its metadata as payload.

    The embedded text is prefixed with the story title and section, so a
    chunk that never names its story (e.g. "He whistled to call it home")
    is still placed near questions about that story.
    """
    texts = [f"{c['title']} — {c['section']}\n{c['text']}" for c in chunks]
    vectors = embed_texts(texts)
    points = [
        PointStruct(id=chunk_id(chunk), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, vectors)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    stored = qdrant.count(collection_name=COLLECTION_NAME).count
    print(f"  {stored} points stored in '{COLLECTION_NAME}'")


def chunk_id(chunk: dict[str, Any]) -> str:
    """Stable ID from the chunk's content, so re-ingesting overwrites a chunk
    instead of adding a duplicate (random uuid4 IDs let duplicates pile up)."""
    key = f"{chunk['source']}|{chunk['section']}|{chunk['text']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Return the k chunks closest to the query, each with its similarity score."""
    query_vector = embed_texts([query])[0]
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True,
    ).points
    return [{**hit.payload, "score": round(hit.score, 3)} for hit in hits]


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Join retrieved chunks into one block, each labelled with its source."""
    return "\n\n".join(
        f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks
    )


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """Retrieve, call the LLM with the excerpts, and return answer + citations."""
    start = time.perf_counter()
    chunks = retrieve(question, k=k)
    user_message = f"Question: {question}\n\nExcerpts:\n\n{format_context(chunks)}"
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    citations = [
        {"source": c["source"], "title": c["title"], "section": c["section"], "score": c["score"]}
        for c in chunks
    ]
    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "citations": citations,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
