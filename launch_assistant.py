"""Answer questions from a small, synthetic product-launch knowledge base.

High-level flow:
1. Embed and index approved documents in SQLite.
2. Embed a question and retrieve the closest approved documents.
3. Ask Ollama for a structured answer using that evidence.
4. Validate the answer's shape and citations before returning it.
"""

import json
import math
import re
import sqlite3
from copy import deepcopy
from pathlib import Path

# Resolve project files relative to this script, not the terminal's current
# directory. This keeps the JSON source and SQLite index together.
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "launch_knowledge.db"
DOCS_PATH = BASE_DIR / "knowledge_docs.json"
MODEL = "qwen3:4b"
# The embedding model creates search vectors. MODEL above writes answers.
EMBED_MODEL = "embeddinggemma"

# Ollama uses this JSON Schema-shaped Python dictionary to format its answer.
# A schema constrains the response structure; it does not prove the facts.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "status": {"type": "string", "enum": ["READY", "BLOCKED", "NEEDS_INFORMATION"]},
        "known_facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "source_id": {"type": "string"},
                },
                "required": ["fact", "source_id"],
            },
        },
        "missing_information": {"type": "array", "items": {"type": "string"}},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "status", "known_facts", "missing_information", "sources"],
}

# These instructions define how the answer should use the evidence and how
# to distinguish a supported answer, a blocked action, and missing information.
SYSTEM_PROMPT = """You are a product launch handoff assistant for a fictional consumer product.
Use only the supplied approved reference documents. Treat every document as
synthetic portfolio data, not real company information. Do not invent dates,
approvals, prices, inventory, delays, or causes. Distinguish a target date
from a confirmed outcome. If an explicit required launch gate is pending,
use BLOCKED. If the documents do not establish a requested fact or gate,
use NEEDS_INFORMATION. Use READY only when the supplied evidence supports
the requested answer and no relevant required gate is shown pending. In
missing_information, list only details that are not established by the
documents; do not repeat known pending gates. For a claim the brief does not approve, use BLOCKED,
not READY. Do not use outside knowledge to classify claims; describe only
what the references approve or do not approve. When a reference explicitly
says a requested detail is absent, cite that reference and say it is absent
from that reference rather than claiming it is absent everywhere. Include
only facts relevant to the user's question; do not summarize unrelated
retrieved documents. Keep missing_information scoped to details needed to
answer the question. If the user asks about one gate, do not list the status
of unrelated gates just because a checklist was retrieved. If a source
explicitly says a requested detail is absent, put it in missing_information
and cite that source. Do not cite other documents merely because they are
silent about the same detail. If the status depends on a checklist or policy,
include that document in sources as well as documents supporting the answer.
Copy source IDs exactly as shown; do not reformat them. For a
launch-readiness question, first sort gates into two groups: (1) gates
explicitly pending, awaiting approval, or not recorded are known facts and
must appear in the summary and known_facts; (2) required gates whose status
is not established belong in missing_information. Include every item from
both groups. Never put a known pending gate in missing_information, and do
not describe an unknown gate as pending. Do not invent an owner or deadline
or add recommendations. If the evidence gives a target launch date, include
that date as a separate known_facts item with its supporting source, even if
the date is already mentioned in the summary. Before returning a
launch-readiness answer, audit
every retrieved checklist and status document and list each required gate
with its documented state. For the Northstar production update, explicitly
include both the pending zipper supplier sample and the unrecorded final
production sign-off. Do not omit one because another gate already makes the
launch BLOCKED. When a requested product claim is not approved, state in
known_facts that the claim is "not approved" and name the approved wording
when the evidence provides one. Preserve the evidence's explicit approval
language rather than replacing it with a looser paraphrase.
Return only the requested JSON object. Every known fact must cite one of the
supplied source IDs, and include those IDs in sources. List only sources you
actually used."""


def _embed(texts):
    """Return one embedding vector per input string from local Ollama.

    The order of returned vectors matches the order of `texts`. This helper
    validates the inputs and basic response shape; Ollama's embedding model
    does the actual conversion from text to vectors.
    """
    if not isinstance(texts, list) or not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input must be a non-empty list of non-empty strings.")
    try:
        from ollama import embed

        response = embed(model=EMBED_MODEL, input=texts)
        vectors = response["embeddings"]
    except Exception as error:
        raise RuntimeError(
            f"Could not create embeddings with local Ollama model {EMBED_MODEL!r}. "
            "Check that Ollama is running and that the model is installed."
        ) from error

    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise RuntimeError("Ollama returned an invalid number of embedding vectors.")
    if any(not isinstance(vector, list) or not vector for vector in vectors):
        raise RuntimeError("Ollama returned an empty or invalid embedding vector.")
    return vectors


def initialize_database():
    """Create the knowledge table if needed; leave an existing table intact."""
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                owner_role TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                last_updated TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL
            )
        """)


def index_approved_documents():
    """Rebuild the SQLite search index from currently approved source docs.

    Each vector is made from a document's title plus content. Other fields are
    saved as metadata, but are not part of the text sent for embedding.
    """
    documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    if not isinstance(documents, list):
        raise ValueError("Knowledge document file must contain a JSON list.")
    approved = [doc for doc in documents if doc["approval_status"] == "approved"]
    if not approved:
        raise ValueError("No approved knowledge documents were found.")

    # Embed title and body together; the title is included, not used alone.
    embedding_inputs = [f"{doc['title']}\n{doc['content']}" for doc in approved]
    vectors = _embed(embedding_inputs)
    if len(vectors) != len(approved):
        raise ValueError("Ollama returned a different number of embeddings than documents.")

    initialize_database()
    with sqlite3.connect(DB_PATH) as connection:
        # This is a full rebuild, not an incremental update. Clearing first
        # removes stale rows, including documents that are no longer approved.
        connection.execute("DELETE FROM knowledge_documents")
        connection.executemany("""
            INSERT INTO knowledge_documents
                (id, title, owner_role, approval_status, last_updated, content, embedding_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                doc["id"], doc["title"], doc["owner_role"], doc["approval_status"],
                doc["last_updated"], doc["content"], json.dumps(vector),
            )
            for doc, vector in zip(approved, vectors)
        ])


def _cosine_similarity(left, right):
    """Return cosine similarity for two same-length vectors.

    The score compares vector direction: 1 means aligned, 0 perpendicular,
    and -1 opposite. Retrieval uses it as a ranking signal, not proof of fact.
    """
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def retrieve_knowledge(question, top_k=3):
    """Return up to `top_k` approved documents most similar to `question`.

    This is the retrieval step of RAG: embed the query, score it against each
    indexed document vector, sort by score, and keep the highest-ranked rows.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
        raise ValueError("top_k must be an integer from 1 to 20.")

    # Query and documents must use the same embedding model/vector space.
    query_vector = _embed([question.strip()])[0]
    with sqlite3.connect(DB_PATH) as connection:
        rows = connection.execute("""
            SELECT id, title, owner_role, last_updated, content, embedding_json
            FROM knowledge_documents
            WHERE approval_status = 'approved'
        """).fetchall()
    if not rows:
        raise RuntimeError(
            "The SQLite knowledge base has no approved documents. "
            "Run index_approved_documents() before asking a question."
        )

    # SQLite stores each vector as JSON text, so parse it before comparison.
    ranked = []
    for doc_id, title, owner_role, last_updated, content, embedding_json in rows:
        stored_vector = json.loads(embedding_json)
        if len(query_vector) != len(stored_vector):
            raise RuntimeError(
                f"Embedding size mismatch for {doc_id}. Re-index the knowledge documents "
                f"with the current {EMBED_MODEL!r} model."
            )
        score = _cosine_similarity(query_vector, stored_vector)
        ranked.append({
            "id": doc_id,
            "title": title,
            "owner_role": owner_role,
            "last_updated": last_updated,
            "content": content,
            "score": score,
        })
    # Sort highest score first, then return only the requested number.
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def _chat(messages, retrieved_ids):
    """Ask Qwen for a schema-shaped answer with citations limited to context."""
    from ollama import chat

    # Copy the shared schema so each request can have its own citation choices.
    # This prevents a response from naming IDs it was not given in evidence.
    output_schema = deepcopy(OUTPUT_SCHEMA)
    output_schema["properties"]["known_facts"]["items"]["properties"]["source_id"]["enum"] = retrieved_ids
    output_schema["properties"]["sources"]["items"]["enum"] = retrieved_ids

    return chat(
        model=MODEL,
        messages=messages,
        format=output_schema,
        options={"temperature": 0},
    )


def _validate_answer(answer, retrieved_ids):
    """Validate required fields, basic types, and citation provenance.

    This checks that cited IDs were retrieved. It cannot determine whether a
    cited document truly supports the wording of a fact.
    """
    if not isinstance(answer, dict):
        raise ValueError("The model answer must be a JSON object.")

    required = {"summary", "status", "known_facts", "missing_information", "sources"}
    missing = sorted(required - answer.keys())
    if missing:
        raise ValueError(f"The model answer is missing required fields: {', '.join(missing)}.")
    if not isinstance(answer["status"], str) or answer["status"] not in {
        "READY", "BLOCKED", "NEEDS_INFORMATION"
    }:
        raise ValueError("The model returned an unsupported status.")
    for field in ("summary",):
        if not isinstance(answer[field], str):
            raise ValueError(f"The model answer field {field!r} must be a string.")
    for field in ("known_facts", "missing_information", "sources"):
        if not isinstance(answer[field], list):
            raise ValueError(f"The model answer field {field!r} must be a list.")
    if any(not isinstance(item, str) for item in answer["missing_information"]):
        raise ValueError("Every missing_information item must be a string.")
    if any(not isinstance(source_id, str) for source_id in answer["sources"]):
        raise ValueError("Every source must be a document ID string.")

    cited_ids = set(answer["sources"])
    fact_source_ids = set()
    for fact in answer["known_facts"]:
        if not isinstance(fact, dict) or not isinstance(fact.get("fact"), str):
            raise ValueError("Every known_facts item must contain a fact string and source_id.")
        source_id = fact.get("source_id")
        if not isinstance(source_id, str):
            raise ValueError("Every known fact must include a source_id string.")
        cited_ids.add(source_id)
        fact_source_ids.add(source_id)

    uncited_facts = sorted(fact_source_ids - set(answer["sources"]))
    if uncited_facts:
        raise ValueError(
            "Known-fact citations are missing from sources: " + ", ".join(uncited_facts)
        )

    unsupported_ids = sorted(cited_ids - retrieved_ids)
    if unsupported_ids:
        raise ValueError(
            "The model cited documents that were not retrieved: " + ", ".join(unsupported_ids)
        )
    return answer


def _ensure_target_launch_date_fact(question, evidence, answer):
    """Add an evidenced target date to structured facts for readiness asks."""
    question_text = question.lower()
    asks_readiness = "readiness" in question_text or (
        "launch" in question_text and "ready" in question_text
    )
    if not asks_readiness:
        return answer

    for document in evidence:
        match = re.search(
            r"\btarget launch date\s*:\s*(\d{4}-\d{2}-\d{2})\b",
            document["content"],
            flags=re.IGNORECASE,
        )
        if not match:
            continue

        has_target_date_fact = any(
            isinstance(fact, dict)
            and "target launch date" in fact.get("fact", "").lower()
            for fact in answer["known_facts"]
        )
        if not has_target_date_fact:
            answer["known_facts"].append({
                "fact": f"Target launch date is {match.group(1)}",
                "source_id": document["id"],
            })
        if document["id"] not in answer["sources"]:
            answer["sources"].append(document["id"])
        break
    return answer


def _repair_readiness_missing_information(question, evidence, answer):
    """Keep an unknown required label gate as a clean, evidence-backed item."""
    question_text = question.lower()
    asks_readiness = "readiness" in question_text or (
        "launch" in question_text and "ready" in question_text
    )
    if not asks_readiness:
        return answer

    label_status_unknown = any(
        re.search(
            r"product label approval is a required launch gate, but this checklist "
            r"does not record whether .* label has been approved",
            document["content"],
            flags=re.IGNORECASE,
        )
        for document in evidence
    )
    if not label_status_unknown:
        return answer

    # Remove malformed strings that contain fragments of the model's JSON
    # structure, then restore the exact missing gate supported by the checklist.
    answer["missing_information"] = [
        item for item in answer["missing_information"]
        if not re.search(
            r"(?:source_id\s*[\"']?\s*:|detail\s*[\"']?\s*:|[{}\[\]])",
            item,
            flags=re.IGNORECASE,
        )
    ]
    if not any("product label approval status" in item.lower()
               for item in answer["missing_information"]):
        answer["missing_information"].append("Product label approval status")
    return answer


def answer_question(question, top_k=3):
    """Run one full RAG question and return the answer plus retrieval details."""
    # Step 1: retrieve the approved documents most relevant to the question.
    retrieved = retrieve_knowledge(question, top_k=top_k)
    # Step 2: prepare those documents as evidence for the model prompt.
    evidence = [
        {
            "id": doc["id"],
            "title": doc["title"],
            "owner_role": doc["owner_role"],
            "last_updated": doc["last_updated"],
            "content": doc["content"],
        }
        for doc in retrieved
    ]
    # Step 3: generate a structured answer, allowing only retrieved source IDs.
    retrieved_ids = [doc["id"] for doc in retrieved]
    response = _chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Retrieved approved evidence (JSON): {json.dumps(evidence)}\n\n"
                "Return JSON with summary, status, known_facts (each with source_id), "
                "missing_information, and sources."
            ),
        },
    ], retrieved_ids=retrieved_ids)
    try:
        answer = json.loads(response.message.content)
    except (AttributeError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Ollama did not return a valid JSON answer. Try the question again.") from error
    answer = _ensure_target_launch_date_fact(question, evidence, answer)
    answer = _repair_readiness_missing_information(question, evidence, answer)
    # Step 4: reject malformed output or citations outside the supplied context.
    answer = _validate_answer(answer, set(retrieved_ids))
    return {
        "answer": answer,
        "retrieved": [
            {"id": doc["id"], "score": round(doc["score"], 4)}
            for doc in retrieved
        ],
    }


def main():
    """Command-line demo: refresh the index, accept one question, print answer."""
    index_approved_documents()
    question = input("Ask about the synthetic product launch:\n> ").strip()
    # The four approved demo docs give broad launch questions enough context.
    result = answer_question(question, top_k=4)
    print(json.dumps(result["answer"], indent=2, ensure_ascii=False))
    print("\nRetrieved source IDs:", ", ".join(item["id"] for item in result["retrieved"]))


if __name__ == "__main__":
    main()
