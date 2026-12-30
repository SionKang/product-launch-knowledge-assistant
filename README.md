# Product Launch Knowledge Assistant

A small portfolio project that answers questions about a fictional product launch using approved reference documents. It demonstrates semantic retrieval, evidence-grounded responses, structured output, and a repeatable evaluation.

All product names, launch dates, statuses, and documents in this repository are synthetic examples. They do not describe a real company or product.

## What it does

1. Loads the approved documents from `knowledge_docs.json` and excludes drafts.
2. Uses Ollama's `embeddinggemma` model to create embeddings and stores them in a local SQLite database.
3. Retrieves the closest documents for a question and asks `qwen3:4b` to return a structured answer with source IDs.
4. Checks response structure and citation provenance. The evaluator runs five cases covering launch readiness, product claims, campaign approval, and unsupported price or inventory questions.

## Requirements

- Python 3
- [Ollama](https://ollama.com/download), running locally
- The Ollama models `qwen3:4b` and `embeddinggemma`

Install the Python dependency and pull the models:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull embeddinggemma
```

## Run the evaluation

```bash
python3 eval_runner.py
```

The evaluator prints each check and exits with a nonzero status if any case fails.

## Ask a question interactively

```bash
python3 launch_assistant.py
```

The first run builds or refreshes `launch_knowledge.db` from approved documents. The database is local and ignored by Git.

## Project files

- `launch_assistant.py` — indexing, retrieval, answer generation, and validation
- `knowledge_docs.json` — synthetic reference documents
- `eval_cases.json` — benchmark questions and expected behavior
- `eval_runner.py` — repeatable evaluator
- `PROJECT_SCOPE.md` — project purpose and boundaries

This is a local portfolio prototype. It does not connect to company systems, learn from feedback, or establish that model-generated answers are correct beyond the checks defined in the evaluator.
