# Decisions

## Accepted

- **Local retrieval storage.** The developer guide records SQLite, FTS5, and cosine similarity as the chosen design to keep local setup free of extra services. [Design rationale](docchat/README.md#deliberate-trade-offs-why-not-just-what)
- **Agent orchestration.** The developer guide records the in-process agent loop as the chosen design for a bounded workflow that can be tested with a scripted model. [Design rationale](docchat/README.md#deliberate-trade-offs-why-not-just-what) · [Agent tests](docchat/tests/test_agent.py)
