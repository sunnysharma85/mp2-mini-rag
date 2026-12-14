# MP2 · Mini-RAG over Sherlock Holmes stories

A small retrieval-augmented Q&A script: it chunks five Sherlock Holmes story summaries, embeds them with OpenAI `text-embedding-3-small`, stores them in Qdrant, and answers questions with `gpt-4o-mini`, citing the story and section. Built with `openai` and `qdrant-client` directly (no LangChain/LlamaIndex).

## Files

| File | What |
|---|---|
| `mp2_rag.py` | The pipeline (ingest / ask / validate) |
| `corpus/` | The five story summaries supplied with the project |
| `data/predefined_questions.jsonl` | The two given validation questions |
| `data/learner_questions.jsonl` | My three questions |
| `mp2_validation.txt` | Output of `python mp2_rag.py validate` |
| `mp2_qa_pairs.py` | Writes the five Q&A pairs with full answers and retrieved chunks |
| `mp2_qa_pairs.md` | Its output |
| `mp2_reflection.md` | Reflection |

## Run it (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your OpenAI key in .env

python mp2_rag.py ingest    # build the Qdrant collection (once)
python mp2_rag.py ask       # interactive questions
python mp2_rag.py validate  # run all five questions
python mp2_qa_pairs.py      # write full answers to mp2_qa_pairs.md
```

On Mac/Linux use `source .venv/bin/activate` and `cp` instead of `copy`.

**Qdrant:** no setup needed by default. If `QDRANT_URL` isn't set, the script uses Qdrant's local mode and saves the collection in `qdrant_data/`. To use Qdrant Cloud or Docker instead, set `QDRANT_URL` (and `QDRANT_API_KEY` for Cloud) in `.env`.

## Design notes

- **Chunking:** paragraphs are split into sentences and packed into chunks of up to 500 characters with ~80 characters of overlap. Short header lines (e.g. "The Death of Julia Stoner") start a new section, and chunks never cross a section, so each citation names the right section. 82 chunks in total.
- **Embedding:** each chunk is embedded with its story title and section in front, so chunks that never name their story still land near questions about it.
- **Retrieval:** top-3 by cosine similarity (`query_points`; the older `search` method is removed in current `qdrant-client`).
- **Answering:** temperature 0; each excerpt is labelled `[Source: <title> — <section>]` and the model is told to answer only from the excerpts and cite them.
