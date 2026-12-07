# Architecture

## System map

- The vanilla JavaScript client sends chat requests to FastAPI and consumes server-sent events from `POST /api/chat`. The API resolves user identity and scopes workspace data. [Client](docchat/static/app.js) · [API](docchat/server.py) · [Authentication](docchat/ragchat/auth.py)
- The composer is the workspace entry point for document, project, spreadsheet, memory, task, and note management. These controls call the corresponding existing API routes. [Workspace design](docchat/DESIGN.md)
- The agent selects tools through a registry, gathers observations, and verifies document-grounded answers before streaming. Conversation memory uses a rolling summary, facts, and current task context. [Agent](docchat/ragchat/agent.py) · [Tool registry](docchat/ragchat/registry.py) · [Memory](docchat/ragchat/memory.py)

## Important flows

- Document ingest parses, chunks, embeds, and stores content. Retrieval combines cosine similarity and SQLite FTS5 BM25 using Reciprocal Rank Fusion. [Ingest](docchat/ragchat/ingest.py) · [Retrieval](docchat/ragchat/retrieval.py) · [Store](docchat/ragchat/store.py)
- Project imports index code files from uploaded archives and provide a sync path for updating the index. [Projects](docchat/ragchat/projects.py) · [API](docchat/server.py)

## Boundaries and integrations

- The model layer uses local FastEmbed for embeddings and Groq for chat, speech transcription, and speech synthesis. Web search uses Tavily with a DuckDuckGo fallback. [Model client](docchat/ragchat/llm.py) · [Web search](docchat/ragchat/websearch.py)
- Docker builds pre-cache the embedding model and declare `/app/data` as a volume for persistence. [Dockerfile](docchat/Dockerfile)
