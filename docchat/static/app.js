/* Jarvis frontend — vanilla JS + SSE streaming. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const inputEl = $("#input");
const sendBtn = $("#btn-send");
const micBtn = $("#btn-mic");
const scrollEl = $("#chat-scroll");
const emptyEl = $("#empty-state");

const state = {
  docs: [],
  sheets: [],
  projects: [],
  project: null,   // active project id for the next chat turn
  sessions: [],
  memory: [],
  tasks: [],
  notes: [],
  images: true,
  current: null, // session id
  activeTitle: "",
  draftTitle: "",
  loadingChat: false,
  streaming: false,
  abort: null,
  keySet: false,
  tavilySet: false,
  model: "",
  demoMaxChats: 0,
  voice: "troy",
  ttsEnabled: localStorage.getItem("jarvis_tts") === "1",
  recording: false,
  abortReason: null, // "user" (Stop pressed) | "timeout" (watchdog) | null
  pendingFiles: [],  // files staged with 📎, uploaded on send
  uploading: false,  // attachments are being indexed before the message sends
};

// hard ceiling for a single request; a hung backend becomes a visible error
const REQUEST_TIMEOUT_MS = 120000;

/* ---------------- toasts ---------------- */
function toast(msg, kind = "") {
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), 4500);
}

/* ---------------- identity + api helpers ---------------- */
const GUEST_KEY = "jarvis_guest_id";

function guestId() {
  let g = "";
  try { g = localStorage.getItem(GUEST_KEY) || ""; } catch (_) {}
  if (!g) {
    // crypto.randomUUID where available, else a random fallback (never sent raw)
    g = (crypto.randomUUID ? crypto.randomUUID() :
      "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
        const r = Math.random() * 16 | 0;
        return (c === "x" ? r : (r & 0x3 | 0x8)).toString(16);
      }));
    try { localStorage.setItem(GUEST_KEY, g); } catch (_) {}
  }
  return g;
}

// Clerk session token (set after sign-in; null when signed out / not configured)
let clerkToken = null;

async function authHeaders(extra = {}) {
  const h = { ...extra };
  if (clerkToken) {
    h["Authorization"] = "Bearer " + clerkToken;
  } else {
    h["X-Guest-Id"] = guestId();  // guest workspace unless a Clerk session exists
  }
  return h;
}

async function api(url, opts = {}) {
  const headers = await authHeaders(opts.headers || {});
  const res = await fetch(url, { ...opts, headers });
  let data = {};
  try { data = await res.json(); } catch (_) {}
  if (res.status === 401) {
    const err = new Error(data.detail || "Sign in required");
    err.code = "unauthorized";
    throw err;
  }
  if (!res.ok) throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  return data;
}

function mdRender(text) {
  try {
    if (window.marked && window.DOMPurify) {
      return window.DOMPurify.sanitize(window.marked.parse(text, { breaks: true, gfm: true }));
    }
  } catch (_) {}
  const esc = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return esc.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
}

/* ---------------- docs sidebar ---------------- */
const DOC_ICON_SVG = '<svg width="14" height="16" viewBox="0 0 14 16" fill="none" aria-hidden="true"><path d="M2.5 1h6l3 3v10a.5.5 0 0 1-.5.5h-8a.5.5 0 0 1-.5-.5V1.5a.5.5 0 0 1 .5-.5z" stroke="currentColor" stroke-width="1.3"/><path d="M8.5 1v3h3" stroke="currentColor" stroke-width="1.3"/></svg>';
const SHEET_ICON_SVG = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><rect x="1" y="1" width="12" height="12" rx="2" stroke="currentColor" stroke-width="1.3"/><path d="M1 5h12M5 5v8M9.5 5v8" stroke="currentColor" stroke-width="1.1"/></svg>';
const AVATAR_SVG = '<svg width="14" height="14" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 2v16M2 10h16" stroke="currentColor" stroke-width="3" stroke-linecap="round"/><path d="M5 5l10 10M15 5l-10 10" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" opacity=".5"/></svg>';
const docIcon = () => DOC_ICON_SVG;

function fmtSize(n) {
  if (n >= 1024 * 1024) return (n / 1048576).toFixed(1) + " MB";
  if (n >= 1024) return Math.round(n / 1024) + " KB";
  return n + " B";
}

function renderDocs() {
  const list = $("#docs-list");
  list.innerHTML = "";
  if (!state.docs.length) {
    list.innerHTML = '<li class="doc-item muted-note">No documents yet — add files above.</li>';
    return;
  }
  for (const d of state.docs) {
    const li = document.createElement("li");
    li.className = "doc-item";
    const icon = document.createElement("span");
    icon.className = "doc-icon";
    icon.innerHTML = docIcon(d.name);
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "doc-name";
    nm.textContent = d.name;
    nm.title = d.name;
    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.textContent = `${fmtSize(d.size)} · ${d.chunks} chunks`;
    main.append(nm, meta);
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Delete document";
    del.onclick = async () => {
      if (!confirm(`Delete "${d.name}" from memory?`)) return;
      try {
        await api(`/api/docs/${d.id}`, { method: "DELETE" });
        state.docs = state.docs.filter((x) => x.id !== d.id);
        renderDocs();
        updateStat();
        toast("Document deleted.", "ok");
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(icon, main, del);
    list.appendChild(li);
  }
}

/* ---------------- sheets sidebar ---------------- */
function renderSheets() {
  const list = $("#sheets-list");
  list.innerHTML = "";
  if (!state.sheets.length) {
    list.innerHTML = '<li class="doc-item muted-note">No spreadsheets — upload .csv / .xlsx.</li>';
    return;
  }
  for (const s of state.sheets) {
    const li = document.createElement("li");
    li.className = "doc-item";
    const icon = document.createElement("span");
    icon.className = "doc-icon";
    icon.innerHTML = SHEET_ICON_SVG;
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "doc-name";
    nm.textContent = s.name;
    nm.title = s.name;
    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.textContent = `${s.rows.toLocaleString()} rows × ${s.cols} cols`;
    main.append(nm, meta);
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Delete spreadsheet";
    del.onclick = async () => {
      if (!confirm(`Delete spreadsheet "${s.name}"?`)) return;
      try {
        await api(`/api/sheets/${s.id}`, { method: "DELETE" });
        state.sheets = state.sheets.filter((x) => x.id !== s.id);
        renderSheets();
        updateStat();
        toast("Spreadsheet deleted.", "ok");
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(icon, main, del);
    list.appendChild(li);
  }
}

async function uploadSheet(file) {
  const fd = new FormData();
  fd.append("file", file);
  try {
    const data = await api("/api/sheets", { method: "POST", body: fd });
    state.sheets = data.sheets;
    renderSheets();
    updateStat();
    toast(`Indexed spreadsheet ✓ (${data.sheet.rows} rows)`, "ok");
  } catch (err) {
    toast(`Sheet ${file.name}: ${err.message}`, "err");
  }
}

/* ---------------- memory sidebar ---------------- */
function renderMemory() {
  const list = $("#memory-list");
  list.innerHTML = "";
  if (!state.memory.length) {
    list.innerHTML = '<li class="doc-item muted-note">No facts remembered yet. I store useful things you tell me.</li>';
    return;
  }
  for (const m of state.memory.slice(0, 30)) {
    const li = document.createElement("li");
    li.className = "doc-item mem-item";
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "mem-fact";
    nm.textContent = m.fact;
    nm.title = m.fact;
    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.textContent = `(${m.kind})`;
    main.append(nm, meta);
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Forget fact";
    del.onclick = async () => {
      try {
        await api(`/api/memory/${m.id}`, { method: "DELETE" });
        await loadMemory();
        toast("Fact forgotten.", "ok");
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(main, del);
    list.appendChild(li);
  }
}

async function loadMemory() {
  state.memory = (await api("/api/memory")).memory;
  renderMemory();
}

async function addMemoryFact() {
  const fact = $("#mem-input").value.trim();
  if (!fact) return;
  try {
    const r = await api("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fact }),
    });
    $("#mem-input").value = "";
    await loadMemory();
    toast(r.duplicate ? "Already remembered." : "Fact saved to memory.", "ok");
  } catch (err) { toast(err.message, "err"); }
}

/* ---------------- tasks + notes sidebar (everyday toolkit) ---------------- */
function renderTasks() {
  const list = $("#tasks-list");
  list.innerHTML = "";
  const open = state.tasks.filter((t) => !t.done);
  const done = state.tasks.filter((t) => t.done);
  const ordered = [...open, ...done];
  if (!ordered.length) {
    list.innerHTML = '<li class="doc-item muted-note">No tasks yet — type above or just ask me.</li>';
    return;
  }
  for (const t of ordered) {
    const li = document.createElement("li");
    li.className = "doc-item task-item" + (t.done ? " done" : "");
    const check = document.createElement("input");
    check.type = "checkbox";
    check.className = "task-check";
    check.checked = t.done;
    check.title = t.done ? "Mark as open" : "Mark as done";
    check.onchange = async () => {
      try {
        const r = await api(`/api/tasks/${t.id}`, {
          method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ done: !t.done }),
        });
        state.tasks = r.tasks;
        renderTasks();
      } catch (err) { toast(err.message, "err"); check.checked = t.done; }
    };
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "doc-name mem-fact";
    nm.textContent = t.text;
    nm.title = t.text;
    main.appendChild(nm);
    if (t.due) {
      const due = document.createElement("div");
      due.className = "doc-meta task-due";
      due.textContent = "due: " + t.due;
      main.appendChild(due);
    }
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Delete task";
    del.onclick = async () => {
      try {
        const r = await api(`/api/tasks/${t.id}`, { method: "DELETE" });
        state.tasks = r.tasks;
        renderTasks();
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(check, main, del);
    list.appendChild(li);
  }
}

async function loadTasks() {
  state.tasks = (await api("/api/tasks")).tasks;
  renderTasks();
}

async function addTaskFromInput() {
  const text = $("#task-input").value.trim();
  if (!text) return;
  try {
    const r = await api("/api/tasks", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    $("#task-input").value = "";
    state.tasks = r.tasks;
    renderTasks();
    toast("Task added.", "ok");
  } catch (err) { toast(err.message, "err"); }
}

function renderNotes() {
  const list = $("#notes-list");
  list.innerHTML = "";
  if (!state.notes.length) {
    list.innerHTML = '<li class="doc-item muted-note">No notes yet — type above or say "note that…".</li>';
    return;
  }
  for (const n of state.notes.slice(0, 30)) {
    const li = document.createElement("li");
    li.className = "doc-item mem-item";
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "mem-fact";
    nm.textContent = n.text;
    nm.title = n.text;
    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.textContent = (n.created_at || "").slice(0, 10);
    main.append(nm, meta);
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Delete note";
    del.onclick = async () => {
      try {
        const r = await api(`/api/notes/${n.id}`, { method: "DELETE" });
        state.notes = r.notes;
        renderNotes();
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(main, del);
    list.appendChild(li);
  }
}

async function loadNotes() {
  state.notes = (await api("/api/notes")).notes;
  renderNotes();
}

async function addNoteFromInput() {
  const text = $("#note-input").value.trim();
  if (!text) return;
  try {
    const r = await api("/api/notes", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    $("#note-input").value = "";
    state.notes = r.notes;
    renderNotes();
    toast("Note saved.", "ok");
  } catch (err) { toast(err.message, "err"); }
}

/* ---------------- projects sidebar ---------------- */
function renderProjectChip() {
  const chip = $("#project-chip");
  if (!chip) return;
  const project = state.projects.find((p) => p.id === state.project);
  if (!project) {
    chip.classList.add("hidden");
    chip.replaceChildren();
    return;
  }
  chip.classList.remove("hidden");
  const label = document.createElement("span");
  label.textContent = `Project: ${project.name}`;
  const clear = document.createElement("button");
  clear.className = "project-clear";
  clear.innerHTML = workspaceIcon("close");
  clear.title = "Clear project";
  clear.onclick = () => selectProject(null);
  chip.replaceChildren(label, clear);
}

function renderProjects() {
  const list = $("#projects-list");
  if (!list) return;
  list.innerHTML = "";
  if (!state.projects.length) {
    list.innerHTML = '<li class="doc-item muted-note">No projects — import a .zip archive.</li>';
    renderProjectChip();
    return;
  }
  for (const p of state.projects) {
    const li = document.createElement("li");
    li.className = "doc-item" + (p.id === state.project ? " active" : "");
    li.role = "button";
    li.tabIndex = 0;
    const icon = document.createElement("span");
    icon.className = "doc-icon";
    icon.innerHTML = "<svg width=\"14\" height=\"14\" viewBox=\"0 0 14 14\" fill=\"none\" aria-hidden=\"true\"><path d=\"M1.5 3.5h4l1.3 1.6h5.7v7.4H1.5z\" stroke=\"currentColor\" stroke-width=\"1.2\" stroke-linejoin=\"round\"/><path d=\"M1.5 5.1h11\" stroke=\"currentColor\" stroke-width=\"1.1\"/></svg>";
    const main = document.createElement("div");
    main.className = "doc-main";
    const nm = document.createElement("div");
    nm.className = "doc-name";
    nm.textContent = p.name;
    nm.title = p.name;
    const meta = document.createElement("div");
    meta.className = "doc-meta project-status" + (p.status === "error" ? " error" : "");
    meta.textContent = p.status === "ready" ? "Ready" : p.status;
    main.append(nm, meta);
    const del = document.createElement("button");
    del.className = "doc-del";
    del.innerHTML = workspaceIcon("close");
    del.title = "Delete project";
    del.onclick = async (e) => {
      e.stopPropagation();
      if (p.id === state.project && chatIsBusy()) return;
      if (!confirm(`Delete project "${p.name}" and its index?`)) return;
      try {
        await api(`/api/projects/${p.id}`, { method: "DELETE" });
        state.projects = state.projects.filter((x) => x.id !== p.id);
        if (state.project === p.id) state.project = null;
        renderProjects();
        renderProjectChip();
        toast("Project deleted.", "ok");
      } catch (err) { toast(err.message, "err"); }
    };
    li.append(icon, main, del);
    li.onclick = () => selectProject(p.id);
    li.onkeydown = (e) => {
      if (e.target === li && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        selectProject(p.id);
      }
    };
    list.appendChild(li);
  }
  renderProjectChip();
}

async function loadProjects() {
  state.projects = (await api("/api/projects")).projects || [];
  renderProjects();
}

function selectProject(pid) {
  if (chatIsBusy()) return;
  state.project = pid || null;
  if (state.current) {
    // A project switch starts a fresh conversation; the demo cap is enforced
    // server-side when the first message creates a session.
    state.current = null;
    state.activeTitle = "";
    $("#chat").innerHTML = "";
    emptyEl.classList.remove("hidden");
  }
  renderProjects();
  renderProjectChip();
  renderSessions();
  if (toolPanel.open && !$("[data-tool-panel='projects']").hidden) toolPanel.close();
  if (!toolPanel.open) inputEl.focus();
}

async function uploadProject(file) {
  const status = $("#project-status");
  status.classList.remove("hidden");
  status.textContent = `Indexing ${file.name}…`;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("name", file.name.replace(/\.(zip|tar|tar\.gz|tgz)$/i, ""));
  try {
    const headers = await authHeaders();
    const res = await fetch("/api/projects", { method: "POST", headers, body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    state.projects = data.projects || [];
    renderProjects();
    selectProject(data.project.id);
    toast(`Project ready: ${data.project.name} (${data.stats.files} files, ${data.stats.chunks} chunks)`, "ok");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    status.classList.add("hidden");
    status.textContent = "";
    $("#project-input").value = "";
  }
}

/* ---------------- sessions sidebar ---------------- */
function relTime(ts) {
  const diff = (Date.now() - new Date(ts.replace(" ", "T") + "Z")) / 1000;
  if (diff < 60) return "now";
  if (diff < 3600) return Math.round(diff / 60) + "m";
  if (diff < 86400) return Math.round(diff / 3600) + "h";
  return Math.round(diff / 86400) + "d";
}

const PIN_SVG = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M6 1.2l2.3 3.6.7.2v1H3v-1l.7-.2L6 1.2zM4.8 6.5V10M7.2 6.5V10" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" stroke-linecap="round"/></svg>';

function renderChatLimit() {
  const el = $("#chat-limit");
  if (state.demoMaxChats > 0) {
    el.classList.remove("hidden");
    el.textContent = `${state.sessions.length}/${state.demoMaxChats}`;
    el.classList.toggle("full", state.sessions.length >= state.demoMaxChats);
  } else {
    el.classList.add("hidden");
  }
}

function renderChatTitle() {
  const title = (state.current ? state.activeTitle : state.draftTitle) || "New chat";
  $("#chat-title").textContent = title;
  $("#btn-chat-title").setAttribute("aria-label", `Rename chat: ${title}`);
}

function renderSessions() {
  const list = $("#sessions-list");
  list.innerHTML = "";
  renderChatLimit();
  const q = ($("#chat-search").value || "").trim().toLowerCase();
  const sessions = state.sessions.filter((s) => !q || s.title.toLowerCase().includes(q));
  renderChatTitle();
  if (!sessions.length) {
    const item = document.createElement("li");
    item.className = "session-empty";
    item.textContent = q ? "No matching chats" : "No chats yet";
    list.append(item);
  }
  for (const s of sessions) {
    const item = document.createElement("li");
    item.className = "session-item" + (s.id === state.current ? " active" : "") + (s.pinned ? " pinned" : "");
    const main = document.createElement("button");
    main.type = "button";
    main.className = "sess-main";
    if (s.id === state.current) main.setAttribute("aria-current", "true");
    const title = document.createElement("span");
    title.className = "sess-title";
    title.textContent = title.title = s.title;
    const time = document.createElement("span");
    time.className = "sess-time";
    if (s.pinned) time.innerHTML = PIN_SVG;
    time.append(relTime(s.updated_at));
    main.append(title, time);
    main.onclick = () => openSession(s.id);
    main.ondblclick = () => openChatDialog(s, true);

    const actions = document.createElement("button");
    actions.type = "button";
    actions.className = "sess-btn";
    actions.dataset.chatId = s.id;
    actions.setAttribute("aria-haspopup", "dialog");
    actions.title = "Actions for " + s.title;
    actions.innerHTML = workspaceIcon("more");
    actions.onclick = () => openChatDialog(s);
    item.append(main, actions);
    list.append(item);
  }
}

async function loadSessions() {
  state.sessions = (await api("/api/sessions")).sessions;
  renderSessions();
}

function setDemoChats(n) {
  state.demoMaxChats = Number.isFinite(n) && n > 0 ? n : 0;
  renderChatLimit();
}

function newChat() {
  if (chatIsBusy()) return;
  // free-demo cap: guests/Clerk users get a limited number of chats
  if (state.demoMaxChats > 0 && state.sessions.length >= state.demoMaxChats) {
    toast(`Free demo limited to ${state.demoMaxChats} chats — delete an old chat to start a new one.`, "err");
    return;
  }
  state.current = null;
  state.activeTitle = "";
  state.draftTitle = "";
  state.pendingFiles = [];
  inputEl.value = "";
  autoResize();
  renderAttachChips();
  $("#chat").innerHTML = "";
  emptyEl.classList.remove("hidden");
  renderSessions();
  renderProjectChip();
  if (historyIsOpen()) setHistoryOpen(false, false);
  inputEl.focus();
}

async function openSession(id) {
  if (chatIsBusy()) return;
  const session = state.sessions.find((s) => s.id === id);
  if (!session) return;
  state.loadingChat = true;
  let data;
  try {
    data = await api(`/api/sessions/${id}/messages`);
  } catch (err) {
    toast(err.message, "err");
    return;
  } finally {
    state.loadingChat = false;
  }
  state.current = id;
  state.activeTitle = session.title;
  state.draftTitle = "";
  state.project = (session && session.project_id) || null;
  renderProjects();
  emptyEl.classList.add("hidden");
  const chat = $("#chat");
  chat.innerHTML = "";
  for (const m of data.messages) {
    if (m.role === "user") appendUserBubble(m.content);
    else if (m.content) {
      const message = appendAssistant(m.content);
      renderSources(message, m.sources || []);
    }
  }
  renderSessions();
  if (historyIsOpen()) setHistoryOpen(false);
  scrollToBottom(true);
}

/* ---------------- chat rendering ---------------- */
function appendUserBubble(text, attachments = []) {
  const msg = document.createElement("div");
  msg.className = "msg user";
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  msg.appendChild(b);
  appendUserAttachChips(msg, attachments);
  $("#chat").appendChild(msg);
}

const TOOL_LABELS = {
  search_documents: "Searching your documents…",
  calculate: "Calculating…",
  web_search: "Searching the web…",
  analyze_spreadsheet: "Analyzing spreadsheet…",
  run_python: "Running data analysis…",
  memory: "Updating memory…",
  time: "Checking the time…",
  summarize_url: "Reading the page…",
  generate_image: "Generating image…",
  tasks: "Updating your tasks…",
  notes: "Updating your notes…",
  quiz_me: "Creating your quiz…",
  convert: "Converting…",
};

function appendAssistant(text = "", sources = []) {
  const msg = document.createElement("div");
  msg.className = "msg assistant";
  const av = document.createElement("div");
  av.className = "avatar";
  av.innerHTML = AVATAR_SVG;
  const content = document.createElement("div");
  content.className = "content";
  const activity = document.createElement("div");
  activity.className = "activity hidden";
  content.appendChild(activity);
  const body = document.createElement("div");
  body.className = "md";
  content.appendChild(body);
  msg.append(av, content);
  $("#chat").appendChild(msg);
  setAssistantText(msg, text, sources, false);
  return msg;
}

function setAssistantText(msg, text, sources, streaming) {
  const body = msg.querySelector(".md");
  body.innerHTML = mdRender(text) + (streaming ? '<span class="caret">▍</span>' : "");
  scrollToBottom();
}

function addActivity(msg, html) {
  const act = msg.querySelector(".activity");
  act.classList.remove("hidden");
  // a new phase starting marks the previous ones complete (staged checklist)
  msg.querySelectorAll(".act-chip.busy").forEach((c) => {
    c.classList.remove("busy");
    c.classList.add("done");
  });
  const chip = document.createElement("div");
  chip.className = "act-chip busy";  // spinner shows while the phase runs
  chip.innerHTML = html;
  act.appendChild(chip);
  scrollToBottom();
}

/* plan checklist: "Jarvis's plan" — steps tick off as the agent works */
function addPlanBox(msg, plan, step = 0) {
  let box = msg.querySelector(".plan-box");
  if (!box) {
    box = document.createElement("div");
    box.className = "plan-box";
    box.innerHTML = '<div class="plan-head">Jarvis\u2019s plan</div><ol></ol>';
    const content = msg.querySelector(".content");
    content.insertBefore(box, content.firstChild);
  }
  const ol = box.querySelector("ol");
  ol.innerHTML = "";
  (plan || []).forEach((p, i) => {
    const li = document.createElement("li");
    li.textContent = p;
    if (i < step) li.className = "done";
    else if (i === step) li.className = "active";
    ol.appendChild(li);
  });
  scrollToBottom();
}

function addImage(msg, url) {
  addActivity(msg, `<img class="gen-image" src="${url}" alt="generated image">`);
}

function downloadFile(blob, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}

function addDownloadBtn(msg, text) {
  const content = msg.querySelector(".content");
  if (!content || content.querySelector(".dl-btn")) return;
  const btn = document.createElement("button");
  btn.className = "dl-btn";
  btn.textContent = "Save as Markdown";
  btn.title = "Download this answer as a .md file";
  btn.onclick = () => {
    const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
    downloadFile(blob, "jarvis-answer.md");
  };
  content.appendChild(btn);
}

function renderSources(msg, sources) {
  if (!sources || !sources.length) return;
  const content = msg.querySelector(".content");
  const wrap = document.createElement("div");
  wrap.className = "sources";
  const head = document.createElement("div");
  head.className = "sources-head";
  head.textContent = "Sources";
  wrap.appendChild(head);
  sources.forEach((s, i) => {
    const det = document.createElement("details");
    det.className = "source-chip";
    const sum = document.createElement("summary");
    const num = document.createElement("span");
    num.className = "src-num";
    num.textContent = i + 1;
    const label = document.createElement("span");
    label.textContent = s.doc_name + (s.page ? ` — page ${s.page}` : "");
    const toggle = document.createElement("span");
    toggle.className = "src-toggle";
    toggle.textContent = "view";
    sum.append(num, label, toggle);
    const ex = document.createElement("div");
    ex.className = "src-excerpt";
    ex.textContent = (s.text || "").slice(0, 600) + (s.score !== undefined ? `\n\n[similarity ${s.score}]` : "");
    det.append(sum, ex);
    wrap.appendChild(det);
  });
  content.appendChild(wrap);
}

function scrollToBottom(force = false) {
  const near = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 140;
  if (force || near) scrollEl.scrollTop = scrollEl.scrollHeight;
}

/* ---------------- streaming chat ---------------- */
async function sendMessage(text, attachments = []) {
  if (chatIsBusy()) return;
  emptyEl.classList.add("hidden");
  appendUserBubble(text, attachments);
  inputEl.value = "";
  autoResize();

  state.streaming = true;
  state.abort = new AbortController();
  state.abortReason = null;
  sendBtn.classList.add("stop");
  sendBtn.title = "Stop";
  sendBtn.setAttribute("aria-label", "Stop response");

  const assistantMsg = appendAssistant("", []);
  let buf = "";
  let answer = "";
  let sources = [];
  let gotError = false;   // terminal state: an error event was rendered
  let gotDone = false;    // terminal state: a done event was received
  let watchdog = null;

  // watchdog: a hung backend (no terminal event) must become a visible error
  watchdog = setTimeout(() => {
    if (!state.streaming) return;
    gotError = true;
    state.abortReason = "timeout";
    setAssistantError(assistantMsg, "The request timed out — the model took too long to respond. Please try again.");
    state.abort.abort();
  }, REQUEST_TIMEOUT_MS);

  try {
    const headers = await authHeaders({ "Content-Type": "application/json" });
    const res = await fetch("/api/chat", {
      method: "POST",
      headers,
      body: JSON.stringify({ session_id: state.current, message: text, attachments,
                             project_id: state.project, title: !state.current ? state.draftTitle || undefined : undefined }),
      signal: state.abort.signal,
    });
    if (res.status === 401) {
      gotError = true;
      setAssistantError(assistantMsg, "Please sign in to continue.");
      toast("Please sign in to continue.", "err");
      return;
    }
    if (!res.ok || !res.body) {
      let detail = `HTTP ${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          let evt;
          try { evt = JSON.parse(line.slice(6)); } catch (_) { continue; }
          if (evt.type === "start" && evt.session_id && !state.current) {
            state.current = evt.session_id;
            state.activeTitle = evt.title || state.draftTitle || Array.from(text).slice(0, 70).join("");
            state.draftTitle = "";
            renderChatTitle();
          } else if (evt.type === "token") {
            answer += evt.text;
            setAssistantText(assistantMsg, answer, [], true);
          } else if (evt.type === "tool") {
            const label = TOOL_LABELS[evt.tool] || `Tool: ${evt.tool}…`;
            addActivity(assistantMsg, label);
          } else if (evt.type === "status") {
            addActivity(assistantMsg, evt.label || "Working…");
          } else if (evt.type === "chart") {
            addActivity(assistantMsg, `<img class="chart" src="${evt.url}" alt="chart">`);
          } else if (evt.type === "image") {
            addImage(assistantMsg, evt.url);
          } else if (evt.type === "plan") {
            addPlanBox(assistantMsg, evt.plan || [], evt.step || 0);
          } else if (evt.type === "sources") {
            sources = evt.sources || [];
          } else if (evt.type === "memory") {
            loadMemory().catch(() => {});
          } else if (evt.type === "error") {
            gotError = true;
            setAssistantError(assistantMsg, evt.message);
          } else if (evt.type === "done") {
            gotDone = true;
            sources = evt.sources || [];
            if (evt.answer) answer = evt.answer;
          }
        }
      }
    }
    // stream closed without a terminal event -> the connection died mid-flight
    if (!gotDone && !gotError) {
      gotError = true;
      setAssistantError(assistantMsg,
        "The response was interrupted before it completed. Please try again.");
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      gotError = true;
      setAssistantError(assistantMsg, err.message);
    } else if (state.abortReason !== "timeout" && !gotError) {
      // deliberate user stop: finalize silently, keep whatever streamed so far
    } else {
      gotError = true;  // timeout error already rendered by the watchdog
    }
  } finally {
    if (watchdog) clearTimeout(watchdog);
    state.streaming = false;
    sendBtn.classList.remove("stop");
    sendBtn.title = "Send";
    sendBtn.setAttribute("aria-label", "Send message");
    // every chip reaches a settled state: spinner off, completed check
    assistantMsg.querySelectorAll(".act-chip.busy").forEach((c) => {
      c.classList.remove("busy");
      c.classList.add("done");
    });
    // never wipe an error that is already displayed
    if (!gotError) {
      setAssistantText(assistantMsg, answer, [], false);
      if (answer.trim()) {
        renderSources(assistantMsg, sources);
        addDownloadBtn(assistantMsg, answer);
      }
      if (answer.trim() && state.ttsEnabled) speak(answer);
    }
    if (state.current) loadSessions().catch(() => {});
    refreshQuota();  // token meter updates after every turn
    scrollToBottom(true);
  }
}

function setAssistantError(msg, message) {
  const body = msg.querySelector(".md");
  body.innerHTML = `<p style="color:var(--error)">${String(message).replace(/</g, "&lt;")}</p>`;
}

/* ---------------- voice: STT + TTS ---------------- */
let mediaRecorder = null;
let micChunks = [];
let audioEl = null;

async function toggleMic() {
  if (state.recording) { stopRecording(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    toast("Voice input not supported in this browser.", "err");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    micChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data.size) micChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      if (!micChunks.length) return;
      micBtn.classList.remove("rec");
      const blob = new Blob(micChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      micChunks = [];
      await transcribe(blob);
    };
    mediaRecorder.start();
    state.recording = true;
    micBtn.classList.add("rec");
    micBtn.title = "Stop recording";
    micBtn.setAttribute("aria-label", "Stop recording");
    toast("Recording… click the mic button to stop.", "ok");
  } catch (err) {
    toast("Microphone unavailable: " + err.message, "err");
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
  state.recording = false;
  micBtn.classList.remove("rec");
  micBtn.title = "Voice input";
  micBtn.setAttribute("aria-label", "Voice input");
}

async function transcribe(blob) {
  micBtn.classList.add("processing");
  micBtn.title = "Transcribing…";
  micBtn.setAttribute("aria-label", "Transcribing audio");
  const fd = new FormData();
  fd.append("file", blob, "voice.webm");
  try {
    const data = await api("/api/stt", { method: "POST", body: fd });
    const text = (data.text || "").trim();
    if (!text) { toast("Could not hear anything — try again.", "err"); return; }
    sendMessage(text.slice(0, 4000));
  } catch (err) {
    toast("Speech-to-text: " + err.message, "err");
  } finally {
    micBtn.classList.remove("processing");
    micBtn.title = "Voice input";
    micBtn.setAttribute("aria-label", "Voice input");
  }
}

function cleanForTTS(text) {
  return text
    .replace(/\[\d+\]/g, "")
    .replace(/[#*_`>|]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 1500);
}

async function speak(text) {
  const clean = cleanForTTS(text);
  if (!clean) return;
  try {
    const headers = await authHeaders({ "Content-Type": "application/json" });
    const res = await fetch("/api/tts", {
      method: "POST",
      headers,
      body: JSON.stringify({ text: clean, voice: state.voice }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
    const blob = await res.blob();
    if (!audioEl) audioEl = new Audio();
    audioEl.src = URL.createObjectURL(blob);
    audioEl.play().catch(() => {});
    return;
  } catch (err) {
    // graceful fallback: browser's built-in speech synthesis
    if ("speechSynthesis" in window) {
      const u = new SpeechSynthesisUtterance(clean);
      speechSynthesis.speak(u);
    } else {
      toast("Voice reply unavailable: " + err.message, "err");
    }
  }
}

/* ---------------- uploads ---------------- */
async function uploadFiles(files) {
  if (!files || !files.length) return;
  const note = $("#indexing-note");
  note.classList.remove("hidden");
  note.textContent = "Indexing files…";
  let ok = 0;
  for (const file of files) {
    if (file.size > 50 * 1024 * 1024) {
      toast(`${file.name}: too large (max 50 MB)`, "err");
      continue;
    }
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await api("/api/docs", { method: "POST", body: fd });
      ok++;
      state.docs = data.docs;
      renderDocs();
      updateStat();
    } catch (err) {
      toast(`${file.name}: ${err.message}`, "err");
    }
  }
  note.classList.add("hidden");
  if (ok) toast(`Indexed ${ok} file${ok > 1 ? "s" : ""} ✓`, "ok");
}

/* ---------------- chat attachments (📎) ---------------- */
const ATTACH_EXTS = [".pdf", ".docx", ".pptx", ".odt", ".rtf", ".html", ".htm", ".json", ".txt", ".md", ".markdown", ".csv", ".log", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"];
const attachChipsEl = $("#attach-chips");

function workspaceIcon(name) {
  return `<svg class="ui-icon" aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

function fileChip(name) {
  const chip = document.createElement("span");
  chip.className = "attach-chip";
  chip.title = name;
  chip.innerHTML = workspaceIcon("file");
  const label = document.createElement("span");
  label.className = "attach-name";
  label.textContent = name;
  chip.append(label);
  return chip;
}

function stageAttachFiles(files) {
  if (state.uploading) return;
  for (const f of files) {
    const ext = "." + (f.name.split(".").pop() || "").toLowerCase();
    if (!ATTACH_EXTS.includes(ext)) {
      toast(`${f.name}: unsupported type — ${ATTACH_EXTS.join(", ")} only`, "err");
      continue;
    }
    if (f.size > 50 * 1024 * 1024) {
      toast(`${f.name}: too large (max 50 MB)`, "err");
      continue;
    }
    if (state.pendingFiles.some((p) => p.name === f.name && p.size === f.size)) continue;
    state.pendingFiles.push(f);
  }
  renderAttachChips();
}

function renderAttachChips() {
  attachChipsEl.innerHTML = "";
  attachChipsEl.classList.toggle("hidden", state.pendingFiles.length === 0);
  state.pendingFiles.forEach((f, i) => {
    const chip = fileChip(f.name);
    const size = document.createElement("small");
    size.textContent = fmtSize(f.size);
    chip.append(size);
    const x = document.createElement("button");
    x.className = "attach-x";
    x.title = `Remove ${f.name}`;
    x.setAttribute("aria-label", x.title);
    x.innerHTML = workspaceIcon("close");
    x.addEventListener("click", () => {
      if (state.uploading) return;
      state.pendingFiles.splice(i, 1);
      renderAttachChips();
      const buttons = attachChipsEl.querySelectorAll(".attach-x");
      (buttons[Math.min(i, buttons.length - 1)] || $("#btn-tools")).focus();
    });
    chip.appendChild(x);
    attachChipsEl.appendChild(chip);
  });
}

async function uploadAttachments() {
  // Upload the staged 📎 files; returns prompt-ready attachment rows. Files
  // that fail to index are reported but never block the message from sending.
  const out = [];
  if (!state.pendingFiles.length) return out;
  const note = $("#attachment-status");
  note.classList.remove("hidden");
  note.textContent = "Reading attachment…";
  for (const file of state.pendingFiles) {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await api("/api/attach", { method: "POST", body: fd });
      out.push({ id: data.doc.id, name: data.doc.name });
      state.docs = data.docs;
      renderDocs();
      updateStat();
    } catch (err) {
      toast(`${file.name}: ${err.message}`, "err");
    }
  }
  note.classList.add("hidden");
  state.pendingFiles = [];
  renderAttachChips();
  return out;
}

function appendUserAttachChips(msgEl, attachments) {
  if (!attachments || !attachments.length) return;
  const wrap = document.createElement("div");
  wrap.className = "msg-att-chips";
  for (const a of attachments) {
    const chip = fileChip(a.name || "File");
    chip.classList.add("sent");
    wrap.appendChild(chip);
  }
  msgEl.appendChild(wrap);
}

function updateStat() {
  const chunks = state.docs.reduce((a, d) => a + d.chunks, 0);
  const parts = [];
  if (state.docs.length) parts.push(`${state.docs.length} document${state.docs.length !== 1 ? "s" : ""} (${chunks.toLocaleString()} chunks)`);
  if (state.sheets.length) parts.push(`${state.sheets.length} sheet${state.sheets.length > 1 ? "s" : ""}`);
  const stat = $("#stat-line");
  stat.textContent = parts.join(", ");
  stat.classList.toggle("hidden", !parts.length);
}

/* ---------------- settings modal ---------------- */
function openSettings() {
  settingsDialog.showModal();
  moveToasts();
  $("#key-input").value = "";
  refreshSettings();
}

function refreshSettings() {
  api("/api/config").then((c) => {
    state.keySet = c.key_set;
    state.tavilySet = !!c.tavily_set;
    state.model = c.model;
    state.voice = c.tts_voice || "troy";
    renderQuota(c.usage || null);
    $("#key-input").placeholder = state.keySet ? "••••••  saved (type to replace)" : "gsk_…";
    $("#key-status").textContent = state.keySet ? "✓ Key saved." : "";
    $("#key-status").className = "key-status";
    $("#tavily-input").placeholder = state.tavilySet ? "••••••  saved (type to replace)" : "tvly_…";
    $("#tavily-status").textContent = state.tavilySet ? "✓ Tavily key saved — web search will use it." : "";
    $("#tts-toggle").checked = state.ttsEnabled;
    $("#img-toggle").checked = state.images;
    const vsel = $("#voice-select");
    vsel.innerHTML = "";
    for (const v of c.voices || ["troy", "austin", "hannah", "jessica", "sam", "leo", "mia"]) {
      const o = document.createElement("option");
      o.value = o.textContent = v;
      o.selected = v === state.voice;
      vsel.appendChild(o);
    }
    api("/api/models").then((m) => {
      const sel = $("#model-select");
      sel.innerHTML = "";
      for (const id of m.models) {
        const o = document.createElement("option");
        o.value = o.textContent = id;
        o.selected = id === c.model;
        sel.appendChild(o);
      }
    }).catch(() => {});
  }).catch(() => {});
}

function closeSettings() {
  settingsDialog.close();
  const key = $("#key-input").value.trim();
  if (key) saveKey(key).catch((e) => toast(e.message, "err"));
  const tv = $("#tavily-input").value.trim();
  if (tv) saveTavily(tv).catch((e) => toast(e.message, "err"));
}

async function saveTavily(key) {
  const r = await api("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tavily_key: key }),
  });
  state.tavilySet = !!r.tavily_set;
  const st = $("#tavily-status");
  st.className = "key-status";
  st.textContent = r.tavily_set ? "✓ Tavily key saved — web search will use it." : "";
  return r;
}

async function saveKey(key) {
  const r = await api("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ groq_key: key || null }),
  });
  state.keySet = r.key_set;
  if (r.key_set) $("#key-banner").classList.add("hidden");
  return r;
}

/* ---------------- identity / account (Clerk + guest) ---------------- */
const identityBtn = $("#btn-identity");
const accountBtn = $("#btn-account");
const identityAvatar = $("#identity-avatar");
const identityMeta = $("#identity-meta");
let clerkEnabled = false;
let clerk = null;

function userInitial(me) {
  const name = (me.name || me.email || "").trim();
  return name ? name[0].toUpperCase() : "?";
}

function setIdentityUI(me, enabled) {
  clerkEnabled = enabled;
  if (me.source === "clerk") {
    // signed-in: avatar initial + name + profile + sign out (sign-up hidden)
    identityAvatar.classList.remove("hidden");
    identityAvatar.textContent = userInitial(me);
    identityMeta.textContent = me.name || me.email || "Signed in";
    identityMeta.title = me.email || me.name || "";
    identityBtn.textContent = "Sign out";
    identityBtn.title = "Sign out";
    identityBtn.classList.remove("hidden");
    accountBtn.classList.remove("hidden");
    accountBtn.title = "Profile — manage your account";
  } else if (me.source === "guest") {
    identityAvatar.classList.add("hidden");
    identityMeta.textContent = "Guest workspace";
    identityBtn.textContent = "Sign in";
    identityBtn.title = "Sign in";
    identityBtn.classList.remove("hidden");
    accountBtn.classList.add("hidden");
  } else if (me.source === "required") {
    identityAvatar.classList.add("hidden");
    identityMeta.textContent = "Sign in required";
    identityBtn.textContent = enabled ? "Sign in" : "";
    identityBtn.title = "Sign in";
    identityBtn.classList.toggle("hidden", !enabled);
    accountBtn.classList.add("hidden");
  } else {
    identityAvatar.classList.add("hidden");
    identityMeta.textContent = "Local workspace";
    identityBtn.textContent = enabled ? "Sign in" : "";
    identityBtn.classList.toggle("hidden", !enabled);
    accountBtn.classList.add("hidden");
  }
}

async function refreshIdentity() {
  try {
    const r = await api("/api/me");
    setIdentityUI(r.me, !!r.clerk_enabled);
  } catch (_) {}
}

async function initClerk() {
  // Clerk runs client-side via its browser SDK (vanilla JS, no bundler).
  // Modern script-tag integration (clerk.com/docs/js-frontend/getting-started):
  //  1. load the UI bundle and clerk-js from the app's FAPI domain,
  //  2. clerk-js self-initializes with the data-clerk-publishable-key attr,
  //  3. Clerk.load({ ui }) exposes window.Clerk ready for use.
  // Gated: when no publishable key is configured the app stays guest/local.
  const domain = window.__CLERK_DOMAIN__ || "";
  if (!clerkEnabled || clerk || !domain) return;
  try {
    // 1) UI bundle (prebuilt components) from the FAPI domain
    if (!window.__internal_ClerkUICtor) {
      await new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = `https://${domain}/npm/@clerk/ui@1/dist/ui.browser.js`;
        s.async = true;
        s.crossOrigin = "anonymous";
        s.onload = resolve;
        s.onerror = () => reject(new Error("Failed to load Clerk UI bundle"));
        document.head.appendChild(s);
      });
    }
    // 2) clerk-js from the FAPI domain; the publishable-key attribute
    //    makes the global Clerk instance self-configure
    if (!window.Clerk) {
      await new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = `https://${domain}/npm/@clerk/clerk-js@6/dist/clerk.browser.js`;
        s.async = true;
        s.crossOrigin = "anonymous";
        s.setAttribute("data-clerk-publishable-key", clerkPk());
        s.onload = resolve;
        s.onerror = () => reject(new Error("Failed to load Clerk SDK"));
        document.head.appendChild(s);
      });
    }
    if (!window.Clerk) return;
    clerk = window.Clerk;
    await clerk.load({
      ui: { ClerkUI: window.__internal_ClerkUICtor },
      // redirect fallback stays on our server (modal is the primary path);
      // Clerk's hosted pages can 404 for some instances
      signInUrl: "/sign-in",
      signUpUrl: "/sign-up",
    });
    if (clerk.session) clerkToken = await clerk.session.getToken();
    refreshIdentity();
    // keep the token fresh when the session changes (sign in / sign out)
    clerk.addListener(async (payload) => {
      clerkToken = payload.session ? await payload.session.getToken() : null;
      refreshIdentity();
      // a signed-out user falls back to the guest workspace for this device
      if (!clerkToken) reloadWorkspace();
    });
  } catch (err) {
    console.warn("Clerk init failed:", err);
    toast("Clerk sign-in unavailable — using guest workspace.", "err");
  }
}

function clerkPk() {
  // publishable key comes from /api/state (safe: it is public by design)
  return window.__CLERK_PK__ || "";
}

async function onIdentityClick() {
  if (!clerkEnabled) return;
  if (clerk && clerk.user) {
    await clerk.signOut();
    clerkToken = null;
    reloadWorkspace();
    return;
  }
  try {
    await initClerk();
    if (clerk && clerk.openSignIn) clerk.openSignIn();
  } catch (err) {
    toast(err.message, "err");
  }
}

function reloadWorkspace() {
  // switch workspace -> refetch everything (docs, chats, memory are per-user)
  Promise.all([
    api("/api/state").then((st) => {
      state.docs = st.docs; state.sessions = st.sessions; state.sheets = st.sheets;
      setDemoChats(st.demo_max_chats);
      renderDocs(); renderSheets(); renderSessions(); updateStat();
    }),
    loadMemory(),
    loadTasks(),
    loadNotes(),
    refreshIdentity(),
  ]).catch(() => {});
}

/* ---------------- resizable sidebar ---------------- */
const SIDEBAR_KEY = "jarvis_sidebar_w";
const SIDEBAR_MIN = 240, SIDEBAR_MAX = 340, SIDEBAR_DEFAULT = 256;
const resizer = $("#sidebar-resizer");
let sidebarDrag = null;

function sidebarWidth() {
  const v = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sidebar-w"));
  return Number.isFinite(v) && v > 0 ? v : SIDEBAR_DEFAULT;
}

function setSidebarWidth(w) {
  w = Math.round(Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, w)));
  document.documentElement.style.setProperty("--sidebar-w", w + "px");
  resizer.setAttribute("aria-valuenow", String(w));
  try { localStorage.setItem(SIDEBAR_KEY, String(w)); } catch (_) {}
}

function onResizeMove(e) {
  if (!sidebarDrag) return;
  setSidebarWidth(sidebarDrag.startW + (e.clientX - sidebarDrag.startX));
}

function onResizeUp() {
  sidebarDrag = null;
  document.body.classList.remove("resizing");
  document.removeEventListener("mousemove", onResizeMove);
  document.removeEventListener("mouseup", onResizeUp);
}

resizer.addEventListener("mousedown", (e) => {
  e.preventDefault();  // no text selection while dragging
  sidebarDrag = { startX: e.clientX, startW: sidebarWidth() };
  document.body.classList.add("resizing");
  document.addEventListener("mousemove", onResizeMove);
  document.addEventListener("mouseup", onResizeUp);
});

// keyboard: ArrowLeft/ArrowRight when the divider is focused (Shift = larger step)
resizer.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 40 : 10;
  if (e.key === "ArrowLeft") { e.preventDefault(); setSidebarWidth(sidebarWidth() - step); }
  else if (e.key === "ArrowRight") { e.preventDefault(); setSidebarWidth(sidebarWidth() + step); }
});

// restore the user's persisted width
const _savedW = parseInt(localStorage.getItem(SIDEBAR_KEY) || "", 10);
if (Number.isFinite(_savedW)) setSidebarWidth(_savedW);

/* ---------------- init ---------------- */
async function init() {
  const st = await api("/api/state");
  if (st.auth_required && !st.me) {
    // Hosted mode without a session: render the sign-in affordance and stop
    // before touching any user-scoped data (the public state has none).
    state.docs = []; state.sessions = []; state.sheets = []; state.projects = [];
    renderDocs(); renderSheets(); renderProjects(); renderSessions(); updateStat();
    setIdentityUI({ source: "required" }, !!st.clerk_enabled);
    if (st.clerk_pk) window.__CLERK_PK__ = st.clerk_pk;
    if (st.clerk_domain) window.__CLERK_DOMAIN__ = st.clerk_domain;
    $("#key-banner").classList.add("hidden");
    toast("Sign in to use this workspace.", "err");
    if (st.clerk_enabled) initClerk().catch(() => {});
    return;
  }
  state.docs = st.docs;
  state.sessions = st.sessions;
  state.sheets = st.sheets;
  state.projects = st.projects || [];
  state.keySet = st.key_set;
  state.tavilySet = !!st.tavily_set;
  state.model = st.model;
  state.voice = st.tts_voice || state.voice;
  state.images = st.images_enabled !== false;
  setDemoChats(st.demo_max_chats);
  renderDocs();
  renderSheets();
  renderProjects();
  renderSessions();
  updateStat();
  renderQuota(st.usage || null);
  // A dead local embedding model breaks every upload with HTTP 503, so surface
  // it at startup instead of only after a failed attachment.
  const embedState = String((st.embedding && st.embedding.state) || "");
  if (embedState.startsWith("error")) {
    toast(`Document indexing is unavailable: ${embedState.replace(/^error:\s*/, "")}`, "err");
  }
  loadMemory().catch(() => {});
  loadTasks().catch(() => {});
  loadNotes().catch(() => {});
  $("#key-banner").classList.toggle("hidden", st.key_set);
  $("#tts-toggle").checked = state.ttsEnabled;
  if (st.clerk_pk) window.__CLERK_PK__ = st.clerk_pk;
  if (st.clerk_domain) window.__CLERK_DOMAIN__ = st.clerk_domain;
  setIdentityUI(st.me || { source: "local" }, !!st.clerk_enabled);
  if (st.clerk_enabled) initClerk().catch(() => {});
}

/* ---------------- Groq daily token usage meter ---------------- */
function fmtTokens(n) {
  if (n == null) return "—";
  return n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "k" : String(n);
}

function renderQuota(usage) {
  const settings = $("#quota-settings");
  const visible = !!(usage && usage.used > 0);
  settings.classList.toggle("hidden", !visible);
  if (!visible) return;

  const used = usage.used, limit = usage.limit;
  const pct = usage.pct;
  const fillCls = pct == null ? "" : pct >= 90 ? "danger" : pct >= 75 ? "warn" : "";

  $("#quota-settings-fill").className = "quota-fill" + (fillCls ? " " + fillCls : "");
  const width = pct == null ? 100 : Math.min(pct, 100);
  $("#quota-settings-fill").style.width = width + "%";

  const summary = limit
    ? `${fmtTokens(used)} / ${fmtTokens(limit)} tokens used today`
    : `${fmtTokens(used)} tokens used today`;
  $("#quota-settings-text").textContent = summary;
  $("#quota-settings-pct").textContent = pct == null ? "" : `${pct}%`;
}

async function refreshQuota() {
  try {
    const c = await api("/api/config");
    renderQuota(c.usage || null);
  } catch (_) {}
}

/* ---------------- chat workspace controls ---------------- */
const toolsButton = $("#btn-tools");
const toolsMenu = $("#tools-menu");
const toolPanel = $("#tool-panel");
const settingsDialog = $("#modal-settings");
const chatDialog = $("#chat-dialog");
const chatNameInput = $("#chat-name-input");
const chatNameForm = $("#chat-name-form");
let chatDialogSession = null;
let chatDialogPending = false;
let chatDialogTrigger = null;
const toolSections = document.querySelectorAll("[data-tool-panel]");
const toolTitles = {
  documents: "Document library", projects: "Projects", spreadsheets: "Spreadsheets",
  memory: "Memory", tasks: "Tasks", notes: "Notes", prompts: "More prompts",
};
const toastRegion = $("#toasts");
const sidebar = $("#sidebar");
const historyButton = $("#btn-history");
const mobile = window.matchMedia("(max-width: 767px)");

function moveToasts() {
  const parent = document.querySelector("dialog[open]") || document.body;
  if (toastRegion.parentElement !== parent) parent.append(toastRegion);
}

function chatIsBusy() {
  if (state.loadingChat) toast("Wait for the selected chat to open.", "err");
  else if (state.uploading) toast("Wait for the attachments to finish uploading.", "err");
  else if (state.streaming) toast("Wait for the response to finish or stop it first.", "err");
  else return false;
  return true;
}

async function updateChat(id, changes) {
  return api(`/api/sessions/${id}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
  });
}

function openChatDialog(session, rename = false) {
  if (chatIsBusy()) return;
  chatDialogSession = session;
  if (!chatDialog.open) chatDialogTrigger = document.activeElement;
  $("#chat-dialog-title").textContent = rename ? "Rename chat" : "Chat actions";
  $("#chat-actions").hidden = rename;
  chatNameForm.hidden = !rename;
  chatNameInput.value = session?.title || state.draftTitle;
  chatNameInput.setCustomValidity("");
  $("#chat-name-hint").hidden = !!session;
  $("[data-chat-action='pin']").textContent = session?.pinned ? "Unpin chat" : "Pin chat";
  if (!chatDialog.open) chatDialog.showModal();
  moveToasts();
  if (rename) {
    chatNameInput.focus();
    chatNameInput.select();
  } else {
    $("[data-chat-action='rename']").focus();
  }
}

async function finishChatAction(action) {
  if (chatDialogPending) return;
  chatDialogPending = true;
  chatDialog.setAttribute("aria-busy", "true");
  try {
    await action();
    chatDialog.close();
  } catch (err) {
    toast(err.message, "err");
  } finally {
    chatDialogPending = false;
    chatDialog.removeAttribute("aria-busy");
  }
}

$("#btn-chat-title").addEventListener("click", () => {
  const active = state.current ? { id: state.current, title: state.activeTitle } : null;
  openChatDialog(active, true);
});
$("#btn-close-chat-dialog").addEventListener("click", () => {
  if (!chatDialogPending) chatDialog.close();
});
chatDialog.addEventListener("cancel", (event) => { if (chatDialogPending) event.preventDefault(); });
chatDialog.addEventListener("close", () => {
  moveToasts();
  if (chatDialogTrigger?.isConnected) chatDialogTrigger.focus();
  else if (chatDialogSession) {
    const action = [...document.querySelectorAll(".sess-btn")].find((b) => b.dataset.chatId === chatDialogSession.id);
    (action || (historyIsOpen() ? $("#btn-new") : $("#btn-chat-title"))).focus();
  }
});
chatNameInput.addEventListener("input", () => chatNameInput.setCustomValidity(""));
chatNameForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const title = chatNameInput.value.trim();
  if (!title) {
    chatNameInput.setCustomValidity("Enter a chat name.");
    chatNameInput.reportValidity();
    return;
  }
  finishChatAction(async () => {
    if (chatDialogSession) {
      const { session } = await updateChat(chatDialogSession.id, { title });
      if (state.current === session.id) state.activeTitle = session.title;
      state.sessions = state.sessions.map((item) => item.id === session.id ? { ...item, ...session } : item);
      renderSessions();
    } else {
      state.draftTitle = title;
      renderChatTitle();
    }
  });
});

$("#chat-actions").addEventListener("click", (event) => {
  const action = event.target.closest("[data-chat-action]")?.dataset.chatAction;
  const session = chatDialogSession;
  if (!action || !session || chatDialogPending) return;
  if (action === "rename") {
    openChatDialog(session, true);
    return;
  }
  if (action === "delete" && !confirm("Delete this chat?")) return;
  finishChatAction(async () => {
    if (action === "pin") {
      await updateChat(session.id, { pinned: !session.pinned });
      await loadSessions();
    } else if (action === "export") {
      const conversation = await api(`/api/sessions/${session.id}/export`);
      const blob = new Blob([JSON.stringify(conversation, null, 2)], { type: "application/json" });
      downloadFile(blob, `jarvis-chat-${session.id.slice(0, 8)}.json`);
    } else if (action === "delete") {
      await api(`/api/sessions/${session.id}`, { method: "DELETE" });
      state.sessions = state.sessions.filter((s) => s.id !== session.id);
      if (state.current === session.id) {
        chatDialogTrigger = inputEl;
        newChat();
      } else renderSessions();
      toast("Chat deleted.", "ok");
    }
  });
});

function positionToolsMenu() {
  if (toolsMenu.hidden) return;
  const trigger = toolsButton.getBoundingClientRect();
  const viewport = window.visualViewport;
  const top = viewport?.offsetTop || 0;
  const height = viewport?.height || window.innerHeight;
  const above = trigger.top - top - 18;
  const below = top + height - trigger.bottom - 18;
  const opensDown = above < toolsMenu.scrollHeight && below > above;
  toolsMenu.classList.toggle("opens-down", opensDown);
  toolsMenu.style.setProperty("--tools-space", `${Math.max(0, opensDown ? below : above)}px`);
}

function setToolsOpen(open, restoreFocus = false) {
  toolsMenu.hidden = !open;
  toolsButton.setAttribute("aria-expanded", String(open));
  if (open) {
    positionToolsMenu();
    $("#btn-attach").focus({ preventScroll: true });
  } else if (restoreFocus) {
    toolsButton.focus({ preventScroll: true });
  }
}

function openTool(name) {
  setToolsOpen(false, true);
  $("#tool-panel-title").textContent = toolTitles[name];
  for (const section of toolSections) section.hidden = section.dataset.toolPanel !== name;
  if (!toolPanel.open) toolPanel.showModal();
  toolPanel.querySelector(".tool-panel-body").scrollTop = 0;
  moveToasts();
}

function historyIsOpen() {
  return sidebar.classList.contains("is-open");
}

function setHistoryOpen(open, restoreFocus = true) {
  sidebar.classList.toggle("is-open", open);
  historyButton.setAttribute("aria-expanded", String(open));
  $("#history-backdrop").hidden = !open;
  $("main").inert = open;
  if (open) {
    setToolsOpen(false);
    $("#btn-close-history").focus();
  } else if (restoreFocus && mobile.matches) {
    historyButton.focus();
  }
}

function updateWorkspaceViewport() {
  const viewport = window.visualViewport;
  const height = mobile.matches && viewport?.scale === 1 ? `${viewport.height}px` : "";
  document.documentElement.style.setProperty("--workspace-height", height);
  positionToolsMenu();
}

toolsButton.addEventListener("click", () => setToolsOpen(toolsMenu.hidden));
document.querySelectorAll("[data-open-tool]").forEach((button) => {
  button.addEventListener("click", () => openTool(button.dataset.openTool));
});
function dismissToolsOutside(event) {
  if (!toolsMenu.hidden && !event.target.closest(".tools-anchor")) setToolsOpen(false);
}
document.addEventListener("pointerdown", dismissToolsOutside);
document.addEventListener("focusin", dismissToolsOutside);
$("#btn-close-tool").addEventListener("click", () => toolPanel.close());
toolPanel.addEventListener("click", (e) => { if (e.target === toolPanel) toolPanel.close(); });
toolPanel.addEventListener("close", moveToasts);
settingsDialog.addEventListener("close", moveToasts);
settingsDialog.addEventListener("cancel", (e) => { e.preventDefault(); closeSettings(); });
historyButton.addEventListener("click", () => setHistoryOpen(!historyIsOpen()));
$("#btn-close-history").addEventListener("click", () => setHistoryOpen(false));
$("#history-backdrop").addEventListener("click", () => setHistoryOpen(false));
mobile.addEventListener("change", () => {
  if (!mobile.matches && historyIsOpen()) setHistoryOpen(false, false);
  updateWorkspaceViewport();
});
window.visualViewport?.addEventListener("resize", updateWorkspaceViewport);
window.addEventListener("resize", updateWorkspaceViewport);
updateWorkspaceViewport();

document.addEventListener("keydown", (e) => {
  if (toolPanel.open || settingsDialog.open || chatDialog.open) return;
  if (e.key === "Escape" && !toolsMenu.hidden) {
    e.preventDefault();
    setToolsOpen(false, true);
  } else if (e.key === "Escape" && historyIsOpen()) {
    e.preventDefault();
    setHistoryOpen(false);
  }
});

/* ---------------- events ---------------- */
sendBtn.addEventListener("click", async () => {
  if (state.streaming) { state.abortReason = "user"; state.abort.abort(); return; }
  if (chatIsBusy()) return;
  const text = inputEl.value.trim().slice(0, 4000);
  const hasPending = state.pendingFiles.length > 0;
  if (!text && !hasPending) return;
  state.uploading = true;
  inputEl.readOnly = hasPending;
  $("#btn-attach").disabled = hasPending;
  let atts = [];
  try {
    atts = await uploadAttachments();
  } finally {
    state.uploading = false;
    inputEl.readOnly = false;
    $("#btn-attach").disabled = false;
  }
  // attachment-only send: give the agent something to analyze
  const message = text || (atts.length ? `Please read and summarize the attached file${atts.length > 1 ? "s" : ""}.` : "");
  if (message) sendMessage(message, atts);
});

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendBtn.click();
  }
});

function autoResize() {
  inputEl.style.height = "auto";
  const border = inputEl.offsetHeight - inputEl.clientHeight;
  inputEl.style.height = Math.min(inputEl.scrollHeight + border, 180) + "px";
}
inputEl.addEventListener("input", autoResize);

micBtn.addEventListener("click", toggleMic);

// Chat attachments and library documents keep separate upload flows.
$("#btn-attach").addEventListener("click", () => {
  setToolsOpen(false, true);
  $("#attach-input").click();
});
$("#attach-input").addEventListener("change", (e) => {
  stageAttachFiles([...e.target.files]);
  e.target.value = "";
});

// doc upload
const dropzone = $("#dropzone");
dropzone.addEventListener("click", () => $("#file-input").click());
$("#btn-add").addEventListener("click", () => {
  setToolsOpen(false, true);
  $("#file-input").click();
});
$("#file-input").addEventListener("change", (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  if (!files.length) return;
  if (!toolPanel.open) openTool("documents");
  uploadFiles(files);
});
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));

// project import
$("#btn-add-project").addEventListener("click", () => $("#project-input").click());
$("#project-input").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) uploadProject(file);
});

// sheet upload
$("#btn-add-sheet").addEventListener("click", () => $("#sheet-input").click());
$("#sheet-input").addEventListener("change", (e) => {
  for (const f of [...e.target.files]) uploadSheet(f);
  e.target.value = "";
});

// sidebar
$("#btn-new").addEventListener("click", newChat);
$("#btn-settings").addEventListener("click", openSettings);
$("#btn-account").addEventListener("click", () => { if (clerk) clerk.openUserProfile(); });
$("#btn-identity").addEventListener("click", onIdentityClick);
$("#btn-key-banner").addEventListener("click", () => { openSettings(); $("#key-input").focus(); });
$("#btn-close-settings").addEventListener("click", closeSettings);
$("#btn-refresh-memory").addEventListener("click", () => loadMemory().catch(() => {}));
$("#chat-search").addEventListener("input", renderSessions);
$("#btn-mem-add").addEventListener("click", addMemoryFact);
$("#mem-input").addEventListener("keydown", (e) => { if (e.key === "Enter") addMemoryFact(); });

// tasks + notes
$("#btn-task-add").addEventListener("click", addTaskFromInput);
$("#task-input").addEventListener("keydown", (e) => { if (e.key === "Enter") addTaskFromInput(); });
$("#btn-note-add").addEventListener("click", addNoteFromInput);
$("#note-input").addEventListener("keydown", (e) => { if (e.key === "Enter") addNoteFromInput(); });

$("#img-toggle").addEventListener("change", async (e) => {
  try {
    const r = await api("/api/config", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ images_enabled: e.target.checked }),
    });
    state.images = !!r.images_enabled;
    const st = $("#img-status");
    st.className = "key-status";
    st.textContent = state.images ? "✓ Image tool enabled." : "Image tool disabled.";
  } catch (err) { toast(err.message, "err"); }
});

// settings modal
$("#btn-save-key").addEventListener("click", async () => {
  try {
    const r = await saveKey($("#key-input").value.trim());
    const st = $("#key-status");
    st.className = "key-status";
    st.textContent = r.key_set ? "✓ Key saved." : "Key removed.";
    refreshSettings();
  } catch (err) { toast(err.message, "err"); }
});
$("#model-select").addEventListener("change", async (e) => {
  try {
    const r = await api("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: e.target.value }),
    });
    state.model = r.model;
    const st = $("#model-status");
    st.className = "key-status";
    st.textContent = "✓ Model saved: " + r.model;
    refreshQuota();  // per-model limits differ, so the meter changes
  } catch (err) { toast(err.message, "err"); }
});
$("#voice-select").addEventListener("change", async (e) => {
  state.voice = e.target.value;
  try {
    const r = await api("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tts_voice: e.target.value }),
    });
    const st = $("#voice-status");
    st.className = "key-status";
    st.textContent = "✓ Voice set: " + r.tts_voice;
  } catch (err) { toast(err.message, "err"); }
});
$("#tts-toggle").addEventListener("change", (e) => {
  state.ttsEnabled = e.target.checked;
  localStorage.setItem("jarvis_tts", state.ttsEnabled ? "1" : "0");
});
$("#btn-test").addEventListener("click", async () => {
  const st = $("#model-status");
  st.className = "key-status";
  st.textContent = "Testing…";
  try {
    const m = await api("/api/models");
    st.textContent = `✓ Connection OK — ${m.models.length} models available.`;
    refreshSettings();
  } catch (err) {
    st.className = "key-status err";
    st.textContent = "✗ " + err.message;
  }
});
$("#btn-clear-key").addEventListener("click", async () => {
  $("#key-input").value = "";
  try {
    await saveKey(null);
    $("#key-banner").classList.remove("hidden");
    $("#key-status").className = "key-status";
    $("#key-status").textContent = "Key removed.";
    refreshSettings();
  } catch (err) { toast(err.message, "err"); }
});
$("#modal-settings").addEventListener("click", (e) => {
  if (e.target.id === "modal-settings") closeSettings();
});

// suggestion chips
document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => {
    if (toolPanel.open) toolPanel.close();
    sendMessage(chip.dataset.q);
  }));

init().catch((err) => toast("Startup error: " + err.message, "err"));
