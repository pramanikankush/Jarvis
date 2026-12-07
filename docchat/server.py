"""FastAPI server: agent chat (SSE), documents, spreadsheets, voice, memory,
config. Serves the web UI. Every external capability fails with a clear
message instead of crashing (spec: failure handling).
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

import envfile

envfile.load_env()  # MUST run before ragchat imports (llm.py reads env at import time)

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from ragchat import agent as agent_mod  # noqa: E402
from ragchat import auth, ingest, llm, parsing, projects, signing, store, usagetrack, websearch  # noqa: E402
# NOTE: ragchat.spreadsheet (pandas + matplotlib, ~94 MB resident) is imported
# lazily inside the two sheet endpoints and the agent's spreadsheet tool — the
# chat/upload paths never need it, and on a 512 MB instance that memory decides
# whether a request survives.

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("jarvis.server")


def env_number(name: str, default: float) -> float:
    """A numeric environment variable, with a warning instead of a crash on a
    typo: a bad value must never stop the app from starting (that would be a 503
    for every endpoint). Unset or blank falls back to `default`."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("%s=%r is not a number — using %s", name, raw, default)
        return default


ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT, "static")
CONFIG_PATH = os.path.join(store.DATA_DIR, "config.json")
SHEETS_DIR = os.path.join(store.DATA_DIR, "sheets")
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_SHEET_BYTES = 20 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_PROJECT_BYTES = 100 * 1024 * 1024
# Free-demo chat limit: guests and Clerk users may keep at most this many
# chats. 0 = unlimited. The local workspace (owner) is never limited, so
# pre-existing local workflows are unaffected. Set DEMO_MAX_CHATS=0 to disable.
DEMO_MAX_CHATS = int(env_number("DEMO_MAX_CHATS", 3))

DB = store.Store()
_config = {"groq_key": "", "model": llm.DEFAULT_MODEL, "tts_voice": llm.TTS_VOICE,
           "tavily_key": "", "images_enabled": True}


def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        for k in ("groq_key", "model", "tts_voice", "tavily_key"):
            if k in saved and saved[k]:
                _config[k] = saved[k]
        if "images_enabled" in saved:
            _config["images_enabled"] = bool(saved["images_enabled"])
    except (FileNotFoundError, ValueError):
        pass
    # Groq decommissions model IDs over time (llama-3.3/3.1 died 2026-08-16);
    # a stale saved model must never be able to select a dead model.
    _config["model"] = llm.migrate_model(_config["model"])
    env_key = os.environ.get("GROQ_API_KEY")
    if env_key:  # environment variable always wins (docker/CI friendly)
        _config["groq_key"] = env_key
    # Tavily: the env var (TAVILY_API_KEY) wins over the UI-saved key. We hand
    # the saved key to websearch as a fallback — never write to os.environ,
    # so a UI clear can actually take effect.
    env_tavily = os.environ.get("TAVILY_API_KEY")
    if env_tavily:
        _config["tavily_key"] = env_tavily
    websearch.set_configured_key(_config.get("tavily_key") or "")
    if _config["tts_voice"] not in llm.TTS_VOICES:
        _config["tts_voice"] = llm.TTS_VOICE


def save_config() -> None:
    os.makedirs(store.DATA_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_config, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


load_config()

# The embedding model costs ~200 MB resident (measured); warming it up trades
# first-request latency against memory, so on a small host (Render's free tier
# has 512 MB) we leave it to the first upload/search instead of holding that
# memory for the whole life of the container.
WARM_MIN_MB = env_number("DOCCHAT_WARM_MIN_MB", 700)

# Inside a container /proc/meminfo reports the *host's* RAM, so a 512 MB plan
# looks like it has GBs free. Read the cgroup budget (v2 first, then v1) and
# take whichever headroom is smaller.
CGROUP_LIMIT_PATHS = ("/sys/fs/cgroup/memory.max",
                      "/sys/fs/cgroup/memory/memory.limit_in_bytes")
CGROUP_USED_PATHS = ("/sys/fs/cgroup/memory.current",
                     "/sys/fs/cgroup/memory/memory.usage_in_bytes")
_UNLIMITED_BYTES = 1 << 62  # cgroup v1 signals "no limit" with a huge number


def read_bytes(paths: tuple[str, ...]) -> int | None:
    """First parsable byte value in `paths`; None when unreadable or unlimited."""
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
        except OSError:
            continue
        if raw in ("", "max"):
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        return value if value < _UNLIMITED_BYTES else None
    return None


def host_free_memory_mb() -> float | None:
    """Free RAM from /proc/meminfo in MB, or None when unavailable."""
    try:
        values: dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                values[key.strip()] = float(rest.strip().split()[0]) / 1024.0  # kB -> MB
        return values.get("MemAvailable") or values.get("MemFree")
    except (OSError, ValueError, IndexError):
        return None


def available_memory_mb() -> float | None:
    """Headroom for this process in MB: the container's cgroup budget when
    there is one, else the host's free memory. None when neither is readable
    (Windows/macOS — treated as a roomy dev machine)."""
    candidates: list[float] = []
    limit = read_bytes(CGROUP_LIMIT_PATHS)
    if limit is not None:
        used = read_bytes(CGROUP_USED_PATHS) or 0
        candidates.append(max(0.0, (limit - used) / 1048576.0))
    free = host_free_memory_mb()
    if free is not None:
        candidates.append(free)
    return min(candidates) if candidates else None


def warm_up_enabled() -> bool:
    """Whether to load the embedding model at startup. An explicit
    DOCCHAT_WARM_EMBEDDINGS wins; otherwise warm only when the host has
    headroom (unknown -> a dev machine, so warm)."""
    flag = os.environ.get("DOCCHAT_WARM_EMBEDDINGS", "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on"):
        return True
    free = available_memory_mb()
    return True if free is None else free >= WARM_MIN_MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the local embedding model in the background at startup.

    The one-time ~100 MB download used to happen inside a user's first upload,
    where it stalled for 40 s+ and surfaced as an HTTP 503 on attachments
    (pdf/docx included — the trigger is the model, not the file type). Doing it
    here makes the first upload fast and lets /api/state report the real state.
    Skipped on memory-constrained hosts (DOCCHAT_WARM_EMBEDDINGS=0 disables it
    anywhere, DOCCHAT_WARM_MIN_MB tunes the free-memory threshold).
    """
    warm = None
    if warm_up_enabled():
        log.info("warming the local embedding model in the background (cache: %s)",
                 llm.embed_cache_dir())
        warm = asyncio.create_task(asyncio.to_thread(llm.warm_embeddings))
    else:
        free = available_memory_mb()
        log.info("embedding warm-up skipped (%s, DOCCHAT_WARM_EMBEDDINGS=%r) — the model "
                 "loads on the first upload or document search",
                 "free memory unknown" if free is None else f"{free:.0f} MB free",
                 os.environ.get("DOCCHAT_WARM_EMBEDDINGS", ""))
    try:
        yield
    finally:
        if warm and not warm.done():
            warm.cancel()


app = FastAPI(title="Jarvis", lifespan=lifespan)

# Public API surface: health probes and the config/state snapshot used by the
# landing page. Every other /api route requires identity in AUTH_MODE=required.
PUBLIC_API_PATHS = {"/api/health", "/api/state"}


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    """Resolve identity once per request and fail closed in required mode.

    `resolve_user` may do a network JWKS fetch, so it runs in a worker thread."""
    path = request.url.path
    if path.startswith("/api/") and path not in PUBLIC_API_PATHS and not path.startswith("/api/auth/"):
        try:
            request.state.user = await asyncio.to_thread(
                auth.resolve_user,
                request.headers.get("Authorization", ""),
                request.headers.get("X-Guest-Id", ""),
            )
        except auth.AuthError as e:
            return JSONResponse(status_code=401, content={
                "detail": str(e), "code": "unauthorized",
            })
    elif path == "/api/state":
        try:
            request.state.user = await asyncio.to_thread(
                auth.resolve_user,
                request.headers.get("Authorization", ""),
                request.headers.get("X-Guest-Id", ""),
            )
        except auth.AuthError:
            request.state.user = None
    return await call_next(request)


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def sse_error(message: str) -> str:
    return sse({"type": "error", "message": message})


async def json_body(request: Request) -> dict:
    """Parse a JSON request body; return 400 with a useful message instead of
    letting a malformed/undecodable body crash the endpoint with a raw 500."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON request body.")
    return body if isinstance(body, dict) else {}


async def read_upload(up, max_bytes: int) -> bytes:
    """Read an UploadFile in bounded chunks; refuse oversized bodies before
    they are fully materialized in memory."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await up.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(413, f"File too large (max {max_bytes // (1024 * 1024)} MB)")
        chunks.append(chunk)
    return b"".join(chunks)


def get_key() -> str:
    key = _config.get("groq_key") or ""
    if not key:
        raise HTTPException(400, "No Groq API key configured — open Settings and paste your key.")
    return key


def embed_503(e: Exception) -> HTTPException:
    """503 for an upload whose local embedding model could not start.

    Embedding is a local dependency of every upload (there is no cloud
    fallback), so this is the one failure the user must be able to act on: the
    message names the underlying error, the model, and where it is cached.
    """
    return HTTPException(
        503,
        f"Embedding model unavailable — {str(e).strip().rstrip('.')}. Uploads are "
        f"indexed locally with {llm.EMBED_MODEL}, which is downloaded once "
        f"(~100 MB, needs internet) and then cached in {llm.embed_cache_dir()}.",
    )


def chat_limit_reached(db, uid: str, limit: int = DEMO_MAX_CHATS) -> bool:
    """True when a *new* chat must be refused for this user. The free-demo cap
    applies only to non-local identities (uid != "" — the owner's workspace is
    never limited) and only when the user already holds `limit` chats.
    Existing chats always keep working (they are not "new")."""
    return limit > 0 and bool(uid) and len(db.list_sessions()) >= limit


def identity(request: Request) -> auth.User:
    """Return the identity resolved by the auth middleware.

    A missing identity on a public route raises AuthError; /api/state catches
    it and returns only the non-user-specific snapshot.
    """
    if hasattr(request.state, "user"):
        user = request.state.user
        if user is None:
            raise auth.AuthError("Authentication required.")
        return user
    return auth.resolve_user(
        authorization=request.headers.get("Authorization", ""),
        guest_id=request.headers.get("X-Guest-Id", ""),
    )


def scoped(request: Request):
    """The current user's store view — every query is scoped to their data."""
    return DB.for_user(identity(request).uid)


def sheet_path(sid: int, uid: str = "") -> str | None:
    s = DB.for_user(uid).get_sheet(sid)
    if not s:
        return None
    ext = ".xlsx" if s["kind"] == "xlsx" else ".csv"
    return os.path.join(SHEETS_DIR, f"{sid}{ext}")


def sheet_filepath(sid: int, ext: str) -> str:
    return os.path.join(SHEETS_DIR, f"{sid}{ext}")


# ---------------- identity & state ----------------
@app.get("/api/health")
async def health():
    """Unauthenticated liveness probe. Never returns keys or user data."""
    return {"ok": True, "embedding": llm.embed_state()}


@app.get("/api/me")
async def api_me(request: Request):
    """The current identity: uid (stable workspace key), source, name.
    Frontend uses this to render the right account chip / headers."""
    return {"me": identity(request).to_dict(), "clerk_enabled": auth.clerk_enabled()}


def _public_state() -> dict:
    """The non-user-specific part of /api/state, safe without credentials."""
    return {
        "key_set": bool(_config["groq_key"]),
        "tavily_set": bool(_config.get("tavily_key")),
        "embedding": llm.embed_state(),
        "model": _config.get("model") or llm.DEFAULT_MODEL,
        "tts_voice": _config.get("tts_voice") or llm.TTS_VOICE,
        "voices": llm.TTS_VOICES,
        "usage": usagetrack.report(_config.get("model") or llm.DEFAULT_MODEL),
        "me": None,
        "clerk_enabled": auth.clerk_enabled(),
        "clerk_pk": auth.CLERK_PUBLISHABLE_KEY if auth.clerk_enabled() else "",
        "clerk_domain": auth.publishable_domain() if auth.clerk_enabled() else "",
        "images_enabled": _config.get("images_enabled", True),
        "demo_max_chats": 0,
        "auth_required": True,
    }


@app.get("/api/state")
async def api_state(request: Request):
    try:
        user = identity(request)
    except auth.AuthError:
        return _public_state()
    db = DB.for_user(user.uid)
    return {
        "key_set": bool(_config["groq_key"]),
        "tavily_set": bool(_config.get("tavily_key")),
        "embedding": llm.embed_state(),
        "model": _config.get("model") or llm.DEFAULT_MODEL,
        "tts_voice": _config.get("tts_voice") or llm.TTS_VOICE,
        "voices": llm.TTS_VOICES,
        "usage": usagetrack.report(_config.get("model") or llm.DEFAULT_MODEL),
        "me": user.to_dict(),
        "clerk_enabled": auth.clerk_enabled(),
        "clerk_pk": auth.CLERK_PUBLISHABLE_KEY if auth.clerk_enabled() else "",
        "clerk_domain": auth.publishable_domain() if auth.clerk_enabled() else "",
        "docs": db.list_docs(),
        "sessions": db.list_sessions(),
        "sheets": db.list_sheets(),
        "projects": db.list_projects(),
        "memory_count": len(db.list_memory()),
        "open_tasks": len(db.list_tasks(include_done=False)),
        "note_count": len(db.list_notes()),
        "images_enabled": _config.get("images_enabled", True),
        "demo_max_chats": DEMO_MAX_CHATS if user.uid else 0,
        "auth_required": auth.auth_mode() == "required",
    }


@app.get("/api/config")
async def get_config(request: Request):
    return {
        "key_set": bool(_config["groq_key"]),
        "tavily_set": bool(_config.get("tavily_key")),
        "model": _config.get("model") or llm.DEFAULT_MODEL,
        "tts_voice": _config.get("tts_voice") or llm.TTS_VOICE,
        "voices": llm.TTS_VOICES,
        "usage": usagetrack.report(_config.get("model") or llm.DEFAULT_MODEL),
        "me": identity(request).to_dict(),
        "clerk_enabled": auth.clerk_enabled(),
        "clerk_pk": auth.CLERK_PUBLISHABLE_KEY if auth.clerk_enabled() else "",
    }


@app.post("/api/config")
async def post_config(request: Request):
    user = identity(request)
    if not user.is_owner:
        raise HTTPException(403, "Only the workspace owner can change global settings.")
    body = await json_body(request)
    if "groq_key" in body:
        _config["groq_key"] = (body.get("groq_key") or "").strip()
    if "tavily_key" in body:
        _config["tavily_key"] = (body.get("tavily_key") or "").strip()
    if body.get("model"):
        _config["model"] = llm.migrate_model(str(body["model"]).strip())
    if "images_enabled" in body:
        _config["images_enabled"] = bool(body["images_enabled"])
    if body.get("tts_voice") in llm.TTS_VOICES:
        _config["tts_voice"] = str(body["tts_voice"]).strip()
    save_config()
    load_config()  # re-applies env overrides (GROQ_API_KEY / TAVILY_API_KEY) on top of file
    return {"ok": True, "key_set": bool(_config["groq_key"]), "model": _config["model"],
            "tts_voice": _config["tts_voice"], "tavily_set": bool(_config.get("tavily_key")),
            "images_enabled": bool(_config.get("images_enabled", True))}


@app.get("/api/models")
async def models():
    key = _config.get("groq_key")
    if key:
        live = await llm.groq_models(key)
        if live:
            return {"models": live}
    return {"models": llm.DEFAULT_GROQ_MODELS}


# ---------------- documents ----------------
@app.post("/api/docs")
async def upload_doc(request: Request):
    db = scoped(request)
    form = await request.form()
    up = form.get("file")
    if not up or not up.filename:
        raise HTTPException(400, "No file received")
    name = os.path.basename(str(up.filename).replace("\\", "/"))
    if not name:
        raise HTTPException(400, "Empty filename")
    data = await read_upload(up, MAX_FILE_BYTES)
    try:
        doc, _chunks = await ingest.ingest_doc(db, name, data)
    except ingest.EmbedError as e:
        raise embed_503(e)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        # Any other failure (corrupt file tripping a parser, DB error, …)
        # must be a JSON error, never a raw 500: bare 500s surface as
        # opaque HTTP 502s behind hosting proxies.
        log.exception("document upload failed: %s", name)
        raise HTTPException(500, f"Could not process '{name}': {e}")
    return JSONResponse({"ok": True, "doc": doc, "docs": db.list_docs()})


@app.delete("/api/docs/{doc_id}")
async def delete_doc(doc_id: int, request: Request):
    db = scoped(request)
    if not db.delete_doc(doc_id):
        raise HTTPException(404, "Document not found")
    return {"ok": True, "docs": db.list_docs()}


@app.post("/api/attach")
async def attach_doc(request: Request):
    """Attach a document to the current chat message: same ingestion pipeline
    as the sidebar upload (parse -> chunk -> embed -> store), so the file is
    immediately searchable by the agent — plus parse stats for the UI chip."""
    db = scoped(request)
    form = await request.form()
    up = form.get("file")
    if not up or not up.filename:
        raise HTTPException(400, "No file received")
    name = os.path.basename(str(up.filename).replace("\\", "/"))
    if not name:
        raise HTTPException(400, "Empty filename")
    data = await read_upload(up, MAX_FILE_BYTES)
    if not data:
        raise HTTPException(400, "The attached file is empty")
    try:
        doc, chunk_count = await ingest.ingest_doc(db, name, data)
    except ingest.EmbedError as e:
        raise embed_503(e)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        # See /api/docs: never a raw 500 (proxies turn those into HTTP 502s).
        log.exception("attachment upload failed: %s", name)
        raise HTTPException(500, f"Could not process '{name}': {e}")
    stats = parsing.doc_stats(doc["name"])
    return JSONResponse({"ok": True, "doc": doc, "chunks": chunk_count,
                         "stats": stats, "docs": db.list_docs()})


# ---------------- projects ----------------
@app.get("/api/projects")
async def list_projects(request: Request):
    return {"projects": scoped(request).list_projects()}


@app.post("/api/projects")
async def create_project(request: Request):
    """Import a project from a .zip/.tar archive and index its source files."""
    db = scoped(request)
    form = await request.form()
    up = form.get("file")
    if not up or not up.filename:
        raise HTTPException(400, "No project archive received")
    filename = os.path.basename(str(up.filename).replace("\\", "/"))
    if not filename:
        raise HTTPException(400, "Empty filename")
    name = (str(form.get("name") or os.path.splitext(filename)[0]).strip() or "Project")[:120]
    data = await read_upload(up, MAX_PROJECT_BYTES)
    if not data:
        raise HTTPException(400, "The project archive is empty")
    try:
        result = await asyncio.to_thread(
            projects.create_from_archive, db, name, filename, data, llm.embed_texts)
    except projects.ProjectEmbedError as e:
        raise embed_503(e)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("project import failed: %s", filename)
        raise HTTPException(500, f"Could not import project: {e}")
    return JSONResponse({"ok": True, **result, "projects": db.list_projects()})


@app.get("/api/projects/{pid}")
async def get_project(pid: str, request: Request):
    db = scoped(request)
    project = db.get_project(pid)
    if not project:
        raise HTTPException(404, "Project not found")
    return {
        "project": project,
        "instruction": db.active_instruction(pid),
        "file_count": len(db.list_project_files(pid)),
        "chunks": db.project_total_chunks(pid),
    }


@app.patch("/api/projects/{pid}")
async def patch_project(pid: str, request: Request):
    db = scoped(request)
    if not db.get_project(pid):
        raise HTTPException(404, "Project not found")
    body = await json_body(request)
    name = (body.get("name") or "").strip()
    updated = db.update_project(pid, name=name[:120] if name else None)
    return {"ok": True, "project": updated}


@app.delete("/api/projects/{pid}")
async def delete_project(pid: str, request: Request):
    db = scoped(request)
    if not await asyncio.to_thread(projects.delete_project, db, pid):
        raise HTTPException(404, "Project not found")
    return {"ok": True, "projects": db.list_projects()}


@app.post("/api/projects/{pid}/sync")
async def sync_project(pid: str, request: Request):
    db = scoped(request)
    try:
        result = await asyncio.to_thread(projects.sync_project, db, pid, llm.embed_texts)
    except projects.ProjectEmbedError as e:
        raise embed_503(e)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("project sync failed: %s", pid)
        raise HTTPException(500, f"Could not sync project: {e}")
    return {"ok": True, **result}


@app.get("/api/projects/{pid}/files")
async def project_files(pid: str, request: Request):
    db = scoped(request)
    if not db.get_project(pid):
        raise HTTPException(404, "Project not found")
    return {"files": db.list_project_files(pid)}


@app.get("/api/projects/{pid}/instructions")
async def get_project_instructions(pid: str, request: Request):
    db = scoped(request)
    if not db.get_project(pid):
        raise HTTPException(404, "Project not found")
    return {"instruction": db.active_instruction(pid), "versions": db.list_instructions(pid)}


@app.put("/api/projects/{pid}/instructions")
async def put_project_instructions(pid: str, request: Request):
    db = scoped(request)
    if not db.get_project(pid):
        raise HTTPException(404, "Project not found")
    body = await json_body(request)
    content = (body.get("content") or "").strip()
    if not content:
        raise HTTPException(400, "Instruction text is empty")
    row = db.add_instruction(pid, content[:20_000], created_by=identity(request).uid)
    return {"ok": True, "instruction": row}


# ---------------- spreadsheets ----------------
def sheet_module():
    """ragchat.spreadsheet on demand — pandas + matplotlib are ~94 MB resident
    and only the sheet endpoints need them. A missing optional stack is reported
    as a clear message rather than a crash (spec: failure handling)."""
    try:
        from ragchat import spreadsheet

        return spreadsheet
    except ImportError as e:
        raise HTTPException(
            400, f"Spreadsheet support is unavailable ({e}). Run: pip install -r requirements.txt"
        ) from e


@app.post("/api/sheets")
async def upload_sheet(request: Request):
    spreadsheet = sheet_module()
    db = scoped(request)
    form = await request.form()
    up = form.get("file")
    if not up or not up.filename:
        raise HTTPException(400, "No file received")
    name = os.path.basename(str(up.filename).replace("\\", "/"))
    ext = os.path.splitext(name)[1].lower()
    if ext not in spreadsheet.ALLOWED_KINDS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: .csv, .xlsx")
    data = await read_upload(up, MAX_SHEET_BYTES)
    if ext == ".xlsx":
        try:
            parsing.check_zip_safety(data)
        except ValueError as e:
            raise HTTPException(400, str(e))
    os.makedirs(SHEETS_DIR, exist_ok=True)
    row = db.add_sheet(name, ext.lstrip("."), 0, 0)
    path = sheet_filepath(row["id"], ext)
    with open(path, "wb") as f:
        f.write(data)
    # validate it actually parses — explain instead of crashing (spec)
    try:
        df = await asyncio.to_thread(spreadsheet.load_sheet, path, ext)
        info = await asyncio.to_thread(spreadsheet.sheet_info, df)
        db.update_sheet_rows(row["id"], info["rows"], info["cols"])
        row = db.get_sheet(row["id"])
    except Exception as e:
        db.delete_sheet(row["id"])
        os.unlink(path)
        raise HTTPException(400, f"Could not parse spreadsheet: {e}")
    return {"ok": True, "sheet": row, "sheets": db.list_sheets()}


@app.get("/api/sheets")
async def list_sheets(request: Request):
    return {"sheets": scoped(request).list_sheets()}


@app.delete("/api/sheets/{sid}")
async def delete_sheet(sid: int, request: Request):
    db = scoped(request)
    if not db.delete_sheet(sid):
        raise HTTPException(404, "Spreadsheet not found")
    for ext in (".csv", ".xlsx"):
        p = sheet_filepath(sid, ext)
        if os.path.exists(p):
            os.unlink(p)
    return {"ok": True, "sheets": db.list_sheets()}


@app.get("/api/sheets/{sid}/chart")
async def sheet_chart(sid: int, request: Request, type: str = "bar", column: str = "", group: str = "", token: str = ""):
    # charts are embedded via <img src>, which cannot send auth headers. A
    # short-lived HMAC token binds the sheet id to its owner; the old `uid`
    # query parameter let any caller impersonate another workspace.
    user = identity(request)
    uid = user.uid
    if token:
        signed = signing.verify_chart(token)
        if not signed or signed.get("sid") != sid:
            raise HTTPException(403, "Invalid or expired chart link")
        uid = signed.get("uid") or ""
    path = sheet_path(sid, uid)
    if not path:
        raise HTTPException(404, "Spreadsheet not found")
    if type not in ("bar", "line", "hist", "box"):
        raise HTTPException(400, f"Unknown chart type '{type}' (bar|line|hist|box)")
    spreadsheet = sheet_module()
    try:
        df = await asyncio.to_thread(spreadsheet.load_sheet, path, os.path.splitext(path)[1].lower())
        if type != "box" and not column:
            raise ValueError("'column' is required for this chart type")
        png = await asyncio.to_thread(spreadsheet.chart, df, type, column, group or None)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "no-cache"})


# ---------------- voice ----------------
@app.post("/api/stt")
async def stt(request: Request):
    key = get_key()
    form = await request.form()
    up = form.get("file")
    if not up or not up.filename:
        raise HTTPException(400, "No audio file received")
    data = await read_upload(up, MAX_AUDIO_BYTES)
    if not data:
        raise HTTPException(400, "Empty audio")
    try:
        text = await llm.groq_stt(key, data, str(up.filename))
    except Exception as e:
        raise HTTPException(502, f"Speech-to-text failed: {e}")
    return {"text": text}


@app.post("/api/tts")
async def tts(request: Request):
    key = get_key()
    body = await json_body(request)
    text = (body.get("text") or "").strip()
    voice = body.get("voice") or _config.get("tts_voice") or llm.TTS_VOICE
    if not text:
        raise HTTPException(400, "No text to speak")
    try:
        audio = await llm.groq_tts(key, text, voice)
    except Exception as e:
        raise HTTPException(502, f"Text-to-speech failed: {e}")
    return Response(content=audio, media_type="audio/wav")


# ---------------- tasks / notes (everyday toolkit) ----------------
@app.get("/api/tasks")
async def get_tasks(request: Request):
    return {"tasks": scoped(request).list_tasks()}


@app.post("/api/tasks")
async def post_task(request: Request):
    db = scoped(request)
    body = await json_body(request)
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Empty task text")
    due = (str(body.get("due") or "").strip() or None)
    row = db.add_task(text, due)
    if not row.get("id"):
        raise HTTPException(400, "Could not add task")
    return {"ok": True, "task": row, "tasks": db.list_tasks()}


@app.patch("/api/tasks/{tid}")
async def patch_task(tid: int, request: Request):
    db = scoped(request)
    body = await json_body(request)
    done = bool(body.get("done", True))
    if not db.set_task_done(tid, done):
        raise HTTPException(404, "Task not found")
    return {"ok": True, "tasks": db.list_tasks()}


@app.delete("/api/tasks/{tid}")
async def delete_task(tid: int, request: Request):
    db = scoped(request)
    if not db.delete_task(tid):
        raise HTTPException(404, "Task not found")
    return {"ok": True, "tasks": db.list_tasks()}


@app.get("/api/notes")
async def get_notes(request: Request, q: str = ""):
    return {"notes": scoped(request).list_notes(q)}


@app.post("/api/notes")
async def post_note(request: Request):
    db = scoped(request)
    body = await json_body(request)
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Empty note text")
    row = db.add_note(text)
    if not row.get("id"):
        raise HTTPException(400, "Could not add note")
    return {"ok": True, "note": row, "notes": db.list_notes()}


@app.delete("/api/notes/{nid}")
async def delete_note(nid: int, request: Request):
    db = scoped(request)
    if not db.delete_note(nid):
        raise HTTPException(404, "Note not found")
    return {"ok": True, "notes": db.list_notes()}


# ---------------- memory ----------------
@app.get("/api/memory")
async def get_memory(request: Request):
    return {"memory": scoped(request).list_memory()}


@app.post("/api/memory")
async def add_memory(request: Request):
    db = scoped(request)
    body = await json_body(request)
    fact = (body.get("fact") or "").strip()
    if not fact:
        raise HTTPException(400, "Empty fact")
    kind = (body.get("kind") or "fact").strip().lower()
    if kind not in ("preference", "personal", "project", "goal", "other", "fact"):
        kind = "fact"
    row = db.add_memory(fact, kind)
    if row is None:
        return {"ok": True, "duplicate": True, "memory": db.list_memory()}
    return {"ok": True, "memory": db.list_memory()}


@app.delete("/api/memory/{mid}")
async def delete_memory(mid: int, request: Request):
    db = scoped(request)
    if not db.delete_memory(mid):
        raise HTTPException(404, "Memory not found")
    return {"ok": True, "memory": db.list_memory()}


# ---------------- sessions ----------------
@app.post("/api/sessions")
async def new_session(request: Request):
    db = scoped(request)
    u = identity(request)
    if chat_limit_reached(db, u.uid):
        raise HTTPException(
            429,
            f"Free demo limited to {DEMO_MAX_CHATS} chats — delete an old chat to start a new one.",
        )
    return db.create_session("New chat")


@app.get("/api/sessions")
async def list_sessions(request: Request, q: str = ""):
    db = scoped(request)
    sessions = db.search_sessions(q) if q.strip() else db.list_sessions()
    return {"sessions": sessions}


@app.patch("/api/sessions/{sid}")
async def patch_session(sid: str, request: Request):
    db = scoped(request)
    body = await json_body(request)
    if not db.get_session(sid):
        raise HTTPException(404, "Session not found")
    title = (body.get("title") or "").strip()
    if title:
        db.set_title(sid, title[:200])
    if "pinned" in body:
        db.set_pinned(sid, bool(body["pinned"]))
    return {"ok": True, "session": db.get_session(sid)}


@app.delete("/api/sessions/{sid}")
async def delete_session(sid: str, request: Request):
    if not scoped(request).delete_session(sid):
        raise HTTPException(404, "Session not found")
    return {"ok": True}


@app.get("/api/sessions/{sid}/messages")
async def session_messages(sid: str, request: Request):
    db = scoped(request)
    if not db.get_session(sid):
        raise HTTPException(404, "Session not found")
    return {"messages": db.messages(sid)}


@app.get("/api/sessions/{sid}/export")
async def export_session(sid: str, request: Request):
    db = scoped(request)
    data = db.export_session(sid)
    if not data:
        raise HTTPException(404, "Session not found")
    filename = f"jarvis-chat-{sid[:8]}.json"
    return Response(
        content=json.dumps(data, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------- chat (agent, streaming SSE) ----------------
@app.post("/api/chat")
async def chat(request: Request):
    body = await json_body(request)
    question = (body.get("message") or "").strip()
    if not question:
        raise HTTPException(400, "Empty question")
    sid = body.get("session_id") or None
    requested_title = body.get("title")
    title = requested_title.strip()[:200] if isinstance(requested_title, str) else ""
    project_id = (body.get("project_id") or "").strip() or None
    attachments = ingest.resolve_attachments(DB.for_user(identity(request).uid), body.get("attachments"))
    user = identity(request)
    db = DB.for_user(user.uid)

    async def gen():
        try:
            session = db.get_session(sid) if sid else None
            if session:
                session_id = sid
                history = [m for m in db.messages(sid) if m["role"] in ("user", "assistant")][-20:]
            else:
                # free-demo cap: a new chat needs a free slot (existing chats
                # keep working); the owner's local workspace is never limited
                if chat_limit_reached(db, user.uid):
                    yield sse_error(
                        f"Free demo limited to {DEMO_MAX_CHATS} chats — "
                        "delete an old chat to start a new one."
                    )
                    yield sse({"type": "done", "answer": "", "sources": []})
                    return
                session = db.create_session(title or question[:70])
                session_id = session["id"]
                history = []

            if project_id and not db.get_project(project_id):
                yield sse_error("Project not found — pick another project and try again.")
                yield sse({"type": "done", "answer": "", "sources": []})
                return
            if project_id:
                db.set_session_project(session_id, project_id)
            active_pid = project_id or (db.get_session(session_id) or {}).get("project_id") or ""
            project_block = ""
            if active_pid:
                proj = db.get_project(active_pid)
                if proj:
                    project_block = projects.format_project_block(
                        proj, db.active_instruction(active_pid),
                        len(db.list_project_files(active_pid)),
                    )

            key = _config.get("groq_key")
            if not key:
                yield sse_error("No Groq API key configured — open Settings (gear icon, bottom-left) and paste your key.")
                yield sse({"type": "done", "answer": "", "sources": []})
                return

            db.add_message(session_id, "user", question)
            yield sse({"type": "start", "session_id": session_id, "title": session["title"]})

            a = agent_mod.Agent(
                key=key,
                model=_config.get("model") or llm.DEFAULT_MODEL,
                store=db,
                embed_fn=llm.embed_query,
                get_sheet_path=lambda s: sheet_path(s, user.uid),
                is_disconnected=lambda: request.is_disconnected(),
                uid=user.uid,
                images_enabled=bool(_config.get("images_enabled", True)),
                project_block=project_block,
                project_id=active_pid,
            )
            answer, sources = "", []
            saw_done = False
            async for evt in a.run(question, history, session_id,
                                   attachments=attachments):
                if evt["type"] == "done":
                    saw_done = True
                    answer, sources = evt.get("answer", ""), evt.get("sources") or []
                    yield sse({"type": "done", "answer": answer, "sources": sources,
                               "session_id": session_id, "verdict": evt.get("verdict")})
                elif evt["type"] == "tool":
                    yield sse({"type": "tool", "tool": evt["tool"], "args": evt.get("args") or {}})
                elif evt["type"] == "chart":
                    yield sse({"type": "chart", "url": evt["url"]})
                elif evt["type"] == "image":
                    yield sse({"type": "image", "url": evt["url"]})
                elif evt["type"] == "plan":
                    yield sse({"type": "plan", "plan": evt["plan"], "step": evt.get("step", 0)})
                elif evt["type"] == "sources":
                    yield sse({"type": "sources", "sources": evt["sources"]})
                elif evt["type"] == "status":
                    yield sse({"type": "status", "label": evt.get("label", "")})
                elif evt["type"] == "memory":
                    yield sse({"type": "memory", "message": evt.get("message", "")})
                elif evt["type"] == "error":
                    yield sse_error(evt.get("message", "Unknown error"))
                elif evt["type"] == "token":
                    yield sse({"type": "token", "text": evt["text"]})

            # guaranteed terminal state: the agent returned without a done event
            # (e.g. spurious disconnect) -> emit one so the UI can never hang
            if not saw_done:
                yield sse({"type": "done", "answer": answer, "sources": sources,
                           "session_id": session_id})

            if answer.strip():
                kept = [{**s, "text": (s.get("text") or "")[:500]} for s in sources]
                db.add_message(session_id, "assistant", answer, kept)
        except Exception as e:
            log.exception("chat failed")
            yield sse_error(f"Chat error: {e}")
            yield sse({"type": "done", "answer": "", "sources": []})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------- static UI ----------------
@app.get("/")
async def landing():
    """Marketing entry page; the app itself lives at /app (Try now opens it)."""
    return FileResponse(os.path.join(STATIC_DIR, "landing.html"))


@app.get("/app")
async def app_index():
    """Serve the chat workspace at /app, leaving the root URL for the landing page."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/sign-in")
async def sign_in_page():
    """Standalone Clerk sign-in page. The app/landing open Clerk's modal by
    default; when the modal cannot mount (some browsers), Clerk redirects to
    signInUrl/signUpUrl — we serve our own page so auth never hits Clerk's
    hosted pages (which can 404 for some instances)."""
    return FileResponse(os.path.join(STATIC_DIR, "signin.html"))


@app.get("/sign-up")
async def sign_up_page():
    """Standalone Clerk sign-up page (see sign-in for rationale)."""
    return FileResponse(os.path.join(STATIC_DIR, "signin.html"))


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
