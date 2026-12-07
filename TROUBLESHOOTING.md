# Troubleshooting

## Known issues

### Upload reports HTTP 503

The upload handler returns 503 when local embedding initialization fails. Inspect `embedding.state` in `/api/state` and the error detail from the upload. Check that the embedding cache is accessible and allow the initial model download when the cache is empty. Confirm recovery by retrying the upload after the embedding state reports ready. [Upload and state handlers](docchat/server.py) · [Embedding initialization](docchat/ragchat/llm.py) · [Developer notes](docchat/README.md#notes--limits)

### First response finishes but Send still shows Stop

The draft name used to require a second request after the streaming turn. A stalled name request could keep the composer busy. The chat endpoint now saves the title when it creates the conversation. Verify that a named draft appears under its chosen name after the first response and that a follow-up keeps that title. [Chat endpoint](docchat/server.py) · [Integration coverage](docchat/tests/integration/test_projects_api.py)
