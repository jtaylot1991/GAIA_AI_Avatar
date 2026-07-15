# GAIA AI Avatar

GAIA is a local-first AI education prototype from 4Core Labs. It pairs a textbook-grounded retrieval system with original fantasy teachers who explain real subjects in distinct teaching styles.

The first public demo is **Thrain Ironfist**, an original dwarf blacksmith who teaches materials science, metallurgy, engineering, and trade skills.

## What works today

- Local retrieval-augmented answers from a Chroma vector database
- Ollama-powered local responses
- Avatar creation from a learner-profile questionnaire
- Persistent short-term conversation context and long-term learning preferences
- A local browser interface for creating and chatting with a teacher
- Original concept artwork and modeling brief for Thrain

## Project direction

GAIA is being built in layers:

1. Local knowledge base
2. Character personality and teaching style
3. Individual identity and user-controlled memory
4. Voice and animated on-screen avatar

This public repository contains code and approved demonstration assets only. It deliberately excludes the private textbook library, vector database, local model files, and learner-memory database.

## Run a local demo

Requirements: Python 3.10+, Ollama, a local embedding model, and a GAIA-compatible Chroma database.

```bash
pip install -r requirements.txt
ollama serve
python gaia_server.py
```

Open `http://localhost:8000`.

The server reads configuration from environment variables when needed:

| Variable | Purpose |
| --- | --- |
| `GAIA_DB_PATH` | Chroma database location |
| `GAIA_MEMORY_DB_PATH` | Local SQLite memory location |
| `GAIA_EMBEDDING_MODEL` | Sentence-transformers model name |
| `GAIA_OLLAMA_MODEL` | Ollama model name |

## Privacy

GAIA is designed to run locally. Saved learner preferences and conversation memory stay in the local SQLite database. The interface includes controls to inspect individual memories, forget them, or erase an avatar and its local data.

## Status

Early prototype. This is an active build, not a finished product.
