# Product Launch Knowledge Assistant

## Purpose

A small portfolio project for practicing AI-agent fundamentals: semantic retrieval, evidence-grounded answers, local persistence, and repeatable evaluation.

## First workflow

Given a question about the fictional Northstar 20L Daypack launch, retrieve relevant approved references and return a concise answer with its status, supporting source IDs, and missing information. The system must distinguish a target date from a confirmed outcome and must not invent product, production, or marketing facts.

## Synthetic data notice

All product names, dates, statuses, and documents in this project are fictional portfolio examples.

## Evaluation statuses

- `READY`: approved references support the requested answer and no required gate is shown as pending.
- `BLOCKED`: a reference explicitly shows that a required approval or launch gate is pending.
- `NEEDS_INFORMATION`: the available references do not establish the requested fact or gate status.

## Current implementation status

The local prototype stores approved-document embeddings in SQLite, retrieves relevant documents by cosine similarity, and asks a local Ollama model for a JSON answer that cites retrieved source IDs. It validates question and `top_k` inputs, reports an empty approved-document index clearly, checks answer fields and status, and rejects citations outside the retrieved context. A five-case evaluator checks source retrieval and exclusion, status, structured facts, forbidden claims, missing-information relevance, and citation validity and relevance.

The documents are synthetic. The system does not learn from feedback, maintain user memory, call company systems, or measure production cost or autonomy.
