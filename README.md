# GlowSuite Assistant — AI Customer Support Agent

A confidence-gated AI support agent built as a portfolio demo for [HireSupportAI](https://hiresupportai.com). It answers customer queries from a company's own knowledge base and automatically escalates anything it isn't confident about — instead of guessing.

This demo uses a fictional salon/spa SaaS company ("GlowSuite") and a sample knowledge base, showing the same architecture used for real HireSupportAI client builds, retrained on each client's actual documentation and support history.

**Live demo:** *[add your Netlify link here]*
**API:** *[add your Render link here]*

---

## Why this exists

Most support chatbots either hallucinate answers with false confidence, or escalate everything and add no real value. This agent is built around one core decision: **judge the retrieved context before answering, and escalate when the context genuinely doesn't support a confident reply.** A wrong auto-reply costs more trust than an unnecessary human handoff — so the system is deliberately biased toward escalating when in doubt.

## How it works

```mermaid
flowchart TD
    Start([User message]) --> Intent[intent_node<br/>question or chitchat?]
    Intent -->|chitchat| Chit[chit_chat_node<br/>canned reply]
    Intent -->|question| Retrieve[retrieval_node<br/>ChromaDB similarity search]
    Retrieve --> Judge[escalation_node<br/>structured LLM judgment:<br/>action, confidence, reasoning]
    Judge -->|confident match| Answer[answer_node<br/>generates grounded reply]
    Judge -->|weak/no match| Escalate[escalate_node<br/>hands off to human]
    Chit --> End([Response])
    Answer --> End
    Escalate --> End
```

1. **Intent classification** — filters out greetings/chitchat before wasting a retrieval + judgment call on non-questions.
2. **Retrieval** — pulls relevant chunks from the company's knowledge base via ChromaDB.
3. **Escalation judgment** — a structured-output LLM call grades whether the retrieved context actually answers the question, returning `action` (`answer`/`escalate`), `confidence`, and its `reasoning`. This node never answers the question itself — its only job is to grade the context.
4. **Answer or escalate** — confident matches get a grounded, context-only reply; everything else hands off with the conversation context preserved (in production, this posts to the client's helpdesk API with full context attached, so the human agent never starts from zero).

Conversation memory persists per session via LangGraph's `MemorySaver`, keyed by `thread_id`.

## Tech stack

| Layer | Tool |
|---|---|
| Orchestration | LangGraph (`StateGraph`) |
| LLM | Groq — `llama-3.3-70b-versatile` |
| Embeddings | Cohere — `embed-english-v3.0` |
| Vector store | ChromaDB |
| Backend | FastAPI (async) |
| Frontend | Vanilla HTML/CSS/JS chat widget |
| Backend hosting | Render |
| Frontend hosting | Netlify |

## Project structure

```
├── state.py            # Shared graph state schema
├── ingest.py            # Builds the vectorstore from company_data.txt (idempotent — wipes and rebuilds on every run)
├── classify_node.py     # Question vs. chitchat classification
├── retrieval_node.py    # ChromaDB retrieval + answer generation
├── escalation_node.py   # Structured confidence/escalation judgment
├── graph.py              # LangGraph wiring
├── api.py                 # FastAPI app + endpoints
├── company_data.txt     # Sample knowledge base (fictional company)
└── requirements.txt
```

## Running locally

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
COHERE_API_KEY=your_key_here
```

```bash
uvicorn api:app --reload
```

Visit `http://127.0.0.1:8000/docs` to test the `/chat` endpoint directly.

## Notable implementation details

- **Vectorstore rebuilds fresh on every startup.** Render's filesystem is ephemeral, so the store is deleted and rebuilt from `company_data.txt` on boot rather than relying on persisted disk state — this also fixed a real local bug where stale, duplicated embeddings from repeated test runs were degrading retrieval accuracy.
- **`pysqlite3` swap for ChromaDB on Render** — Render's Linux environment ships an older SQLite version than ChromaDB requires; `sys.modules['sqlite3']` is swapped for `pysqlite3` at import time to work around it.
- **Explicit UTF-8 encoding** on document loading — without it, Windows defaults to `cp1252`, which corrupts special characters (₹, em-dashes) silently.
- **Chunk size tuned to 400/50** (from an initial 1000/200) after discovering larger chunks were diluting topic-specific embeddings, causing some in-scope questions to be misrouted to escalation.
- **Defense-in-depth prompting** — even the answer-generation node is instructed to refuse to guess if context is thin, as a second safety net beyond the escalation gate.

## What this is not

This is a demo built on sample data to showcase the architecture — not a finished product for any specific company. Real client deployments are retrained on the client's actual documentation, FAQs, and support history, with the escalation path wired to their real helpdesk (e.g. Freshdesk) instead of a mock reply.

---

Built by [Wali Khan](https://github.com/dev-wali552) — [HireSupportAI](https://hiresupportai.com)
