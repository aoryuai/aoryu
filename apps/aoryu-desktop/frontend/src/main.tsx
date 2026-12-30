import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import "./styles.css";

/* ============================== tipos ============================== */

type Role = "user" | "assistant" | "system";

interface Msg {
  id: string;
  role: Role;
  content: string;
  reasoning?: string;
  error?: string;
  model?: string;
  tokensIn?: number;
  tokensOut?: number;
  durationMs?: number;
}

type Mode = "Build" | "Plan" | "Debug" | "Review";

interface Session {
  id: string;
  title: string;
  messages: Msg[];
  createdAt: number;
  updatedAt: number;
  mode: Mode;
  model: string;
}

interface TermLine {
  text: string;
  kind: "in" | "out" | "err" | "sys";
}

interface TermTab {
  id: string;
  label: string;
  lines: TermLine[];
  cwd: string;
  busy: boolean;
}

interface CtxFile {
  name: string;
  content: string;
}

interface DaemonStatus {
  base: string;
  healthy: boolean;
}

interface InstallInfo {
  home: string;
  created: boolean;
  config_path: string;
  models_dir: string;
  install_dir: string;
  has_aoryu: boolean;
  has_engine: boolean;
  has_gui: boolean;
  has_desktop: boolean;
}

const LS_KEY = "aoryu-desktop-sessions-v1";
const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const now = () => Date.now();

function relTime(ts: number): string {
  const s = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (s < 60) return "agora";
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h} h`;
  const d = Math.floor(h / 24);
  if (d < 30) return `${d} d`;
  return new Date(ts).toLocaleDateString("pt-BR");
}

function welcomeSession(): Session {
  const id = uid();
  return {
    id,
    title: "Boas-vindas ao AORYU Desktop",
    createdAt: now(),
    updatedAt: now(),
    mode: "Build",
    model: "",
    messages: [
      {
        id: uid(),
        role: "assistant",
        content:
          "Bem-vindo ao **AORYU Desktop** — sessões, chat com streaming real e terminal lado a lado, no mesmo espírito do OpenCode Desktop.\n\n" +
          "O chat fala com o **daemon AORYU** local (`POST /api/chat/stream`, NDJSON) usando o provedor/modelo padrão da sua configuração. Se ainda não houver provedor configurado, o erro aparece aqui mesmo — configure em Providers ou carregue um modelo local.\n\n" +
          "No terminal da direita você pode rodar comandos reais da máquina (shell do sistema), como `cargo test`, `git status` ou `ls`. Use `/` no composer para comandos rápidos e `@` para anexar arquivos do workspace.",
      },
      {
        id: uid(),
        role: "user",
        content: "O que você pode fazer nesta janela?",
      },
      {
        id: uid(),
        role: "assistant",
        content:
          "Três coisas, ao mesmo tempo:\n\n" +
          "1. **Sessões persistentes** na barra lateral — crie, busque, renomeie pelo primeiro envio e continue de onde parou (salvas localmente e sincronizáveis com `/api/chats`).\n" +
          "2. **Chat com streaming** — respostas e raciocínio chegam em tempo real, com modelo e modo (Build, Plan, Debug, Review) por sessão.\n" +
          "3. **Terminal real** — cada aba roda no shell do sistema, no diretório do workspace.\n\n" +
          "Digite `/help` no composer para ver os comandos disponíveis.",
      },
    ],
  };
}

function loadSessions(): Session[] {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Session[];
      if (Array.isArray(parsed) && parsed.length) return parsed;
    }
  } catch {
    /* ignora */
  }
  return [welcomeSession()];
}

/* ========================= markdown simples ======================== */

function renderInline(text: string): React.ReactNode[] {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean);
  return parts.map((p, i) => {
    if (p.startsWith("`") && p.endsWith("`")) return <code key={i} className="ic">{p.slice(1, -1)}</code>;
    if (p.startsWith("**") && p.endsWith("**")) return <strong key={i}>{p.slice(2, -2)}</strong>;
    if (p.startsWith("*") && p.endsWith("*")) return <em key={i}>{p.slice(1, -1)}</em>;
    return <React.Fragment key={i}>{p}</React.Fragment>;
  });
}

function Markdown({ text }: { text: string }) {
  const blocks: React.ReactNode[] = [];
  const lines = text.split("\n");
  let i = 0;
  let key = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const lang = line.slice(3).trim();
      const buf: string[] = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) {
        buf.push(lines[i]);
        i++;
      }
      i++;
      blocks.push(
        <div className="codeblock" key={key++}>
          {lang && <div className="codeblock-lang">{lang}</div>}
          <pre>{buf.join("\n")}</pre>
        </div>,
      );
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i++;
      }
      blocks.push(
        <ul key={key++}>
          {items.map((it, j) => (
            <li key={j}>{renderInline(it)}</li>
          ))}
        </ul>,
      );
      continue;
    }
    if (/^#{1,4}\s+/.test(line)) {
      const level = line.match(/^#+/)![0].length;
      blocks.push(
        <div key={key++} className={`md-h md-h${Math.min(level, 4)}`}>
          {renderInline(line.replace(/^#{1,4}\s+/, ""))}
        </div>,
      );
      i++;
      continue;
    }
    if (line.trim() === "") {
      i++;
      continue;
    }
    const buf = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].startsWith("```") &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^#{1,4}\s+/.test(lines[i])
    ) {
      buf.push(lines[i]);
      i++;
    }
    blocks.push(<p key={key++}>{renderInline(buf.join("\n"))}</p>);
  }
  return <div className="md">{blocks}</div>;
}

/* ============================ App principal ============================ */

const MODES: Mode[] = ["Build", "Plan", "Debug", "Review"];
const EFFORTS = ["Low", "Medium", "High", "X-High"];
const SLASH: { cmd: string; desc: string }[] = [
  { cmd: "/new", desc: "Nova sessão" },
  { cmd: "/clear", desc: "Limpar mensagens desta sessão" },
  { cmd: "/terminal", desc: "Mostrar/ocultar terminal" },
  { cmd: "/plan", desc: "Modo Plan" },
  { cmd: "/build", desc: "Modo Build" },
  { cmd: "/debug", desc: "Modo Debug" },
  { cmd: "/review", desc: "Modo Review" },
  { cmd: "/help", desc: "Comandos disponíveis" },
];

export default function App() {
  const [sessions, setSessions] = useState<Session[]>(loadSessions);
  const [activeId, setActiveId] = useState<string>(() => {
    try {
      return localStorage.getItem(LS_KEY + ":active") || "";
    } catch {
      return "";
    }
  });
  const [search, setSearch] = useState("");
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [daemon, setDaemon] = useState<DaemonStatus>({ base: "http://127.0.0.1:8089", healthy: false });
  const [install, setInstall] = useState<InstallInfo | null>(null);
  const [showWelcome, setShowWelcome] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [defaultModel, setDefaultModel] = useState("");
  const [defaultProvider, setDefaultProvider] = useState("");
  const [effort, setEffort] = useState("High");
  const [showTerminal, setShowTerminal] = useState(true);
  const [termWidth, setTermWidth] = useState(430);
  const [terms, setTerms] = useState<TermTab[]>([
    { id: uid(), label: "Terminal 1", lines: [{ text: "AORYU shell — comandos reais do sistema. Enter executa.", kind: "sys" }], cwd: "", busy: false },
  ]);
  const [activeTerm, setActiveTerm] = useState(0);
  const [termInput, setTermInput] = useState("");
  const [contexts, setContexts] = useState<CtxFile[]>([]);
  const [files, setFiles] = useState<string[]>([]);
  const [showSlash, setShowSlash] = useState(false);
  const [showAt, setShowAt] = useState(false);
  const [atFilter, setAtFilter] = useState("");

  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const draggingRef = useRef(false);

  const active: Session = useMemo(
    () => sessions.find((s) => s.id === activeId) || sessions[0],
    [sessions, activeId],
  );

  /* persistência */
  useEffect(() => {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify(sessions));
      if (active) localStorage.setItem(LS_KEY + ":active", active.id);
    } catch {
      /* storage cheio/negado */
    }
  }, [sessions, active]);

  useEffect(() => {
    if (!activeId && sessions[0]) setActiveId(sessions[0].id);
  }, [sessions, activeId]);

  /* auto-scroll do chat */
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [active?.messages.length, active?.messages[active.messages.length - 1]?.content]);

  /* daemon + modelos */
  const refreshDaemon = useCallback(async () => {
    try {
      const st = await invoke<DaemonStatus>("daemon_status");
      setDaemon(st);
      return st;
    } catch {
      const base = "http://127.0.0.1:8089";
      try {
        const r = await fetch(`${base}/health`, { signal: AbortSignal.timeout(1500) });
        const st = { base, healthy: r.ok };
        setDaemon(st);
        return st;
      } catch {
        const st = { base, healthy: false };
        setDaemon(st);
        return st;
      }
    }
  }, []);

  const refreshModels = useCallback(async (base: string) => {
    const found = new Set<string>();
    const collect = (v: unknown) => {
      if (Array.isArray(v)) {
        for (const it of v) {
          if (typeof it === "string") found.add(it);
          else if (it && typeof it === "object") {
            const o = it as Record<string, unknown>;
            const id = [o.id, o.modelId, o.apiModelId, o.name, o.model].find((x) => typeof x === "string" && x) as string | undefined;
            if (id) found.add(id);
          }
        }
      } else if (v && typeof v === "object") {
        const o = v as Record<string, unknown>;
        collect(o.models ?? o.data ?? o.items);
      }
    };
    for (const path of ["/api/models", "/v1/models"]) {
      try {
        const r = await fetch(`${base}${path}`, { signal: AbortSignal.timeout(4000) });
        if (r.ok) collect(await r.json());
      } catch {
        /* daemon indisponível */
      }
    }
    try {
      const r = await fetch(`${base}/api/monitor`, { signal: AbortSignal.timeout(4000) });
      if (r.ok) {
        const m = (await r.json()) as Record<string, unknown>;
        if (typeof m.default_model === "string") setDefaultModel(m.default_model);
        if (typeof m.default_provider === "string") setDefaultProvider(m.default_provider);
      }
    } catch {
      /* ignora */
    }
    setModels([...found]);
  }, []);

  useEffect(() => {
    let stop = false;
    (async () => {
      const st = await refreshDaemon();
      if (!stop) {
        if (!st.healthy) {
          try {
            await invoke("ensure_daemon_cmd");
          } catch {
            /* sem Tauri */
          }
          await refreshDaemon();
        }
        await refreshModels(st.base);
      }
    })();
    const iv = setInterval(refreshDaemon, 8000);
    return () => {
      stop = true;
      clearInterval(iv);
    };
  }, [refreshDaemon, refreshModels]);

  /* cwd inicial do terminal + lista de arquivos (@) */
  useEffect(() => {
    (async () => {
      try {
        const cwd = await invoke<string>("current_dir_cmd");
        setTerms((t) => t.map((x, i) => (i === 0 ? { ...x, cwd } : x)));
        const list = await invoke<string[]>("list_files");
        setFiles(list);
        try {
          const info = await invoke<InstallInfo>("install_info");
          setInstall(info);
          if (info.created) setShowWelcome(true);
        } catch {
          /* fora do Tauri */
        }
      } catch {
        /* fora do Tauri */
      }
    })();
  }, []);

  /* ------------------------------ sessões ------------------------------ */
  const patchSession = useCallback((id: string, fn: (s: Session) => Session) => {
    setSessions((prev) => prev.map((s) => (s.id === id ? { ...fn(s), updatedAt: now() } : s)));
  }, []);

  const newSession = useCallback(() => {
    const s: Session = {
      id: uid(),
      title: "Nova sessão",
      messages: [],
      createdAt: now(),
      updatedAt: now(),
      mode: "Build",
      model: "",
    };
    setSessions((prev) => [s, ...prev]);
    setActiveId(s.id);
    setDraft("");
    setContexts([]);
    requestAnimationFrame(() => composerRef.current?.focus());
  }, []);

  const deleteSession = (id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (!next.length) return [welcomeSession()];
      if (id === activeId) setActiveId(next[0].id);
      return next;
    });
  };

  const filteredSessions = useMemo(() => {
    const q = search.trim().toLowerCase();
    const sorted = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
    if (!q) return sorted;
    return sorted.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.messages.some((m) => m.content.toLowerCase().includes(q)),
    );
  }, [sessions, search]);

  /* ------------------------------- chat -------------------------------- */
  const send = async (rawText?: string) => {
    const text = (rawText ?? draft).trim();
    if (!text || streaming || !active) return;

    if (text.startsWith("/")) {
      handleSlash(text);
      setDraft("");
      return;
    }

    const sessionId = active.id;
    const userMsg: Msg = { id: uid(), role: "user", content: text };
    const assistantMsg: Msg = { id: uid(), role: "assistant", content: "" };
    const history = active.messages
      .filter((m) => !m.error && m.content.trim())
      .slice(-30)
      .map((m) => ({ role: m.role, content: m.content }));

    patchSession(sessionId, (s) => ({
      ...s,
      title: s.title === "Nova sessão" || s.title.startsWith("Boas-vindas") ? text.slice(0, 42) : s.title,
      messages: [...s.messages, userMsg, assistantMsg],
    }));
    setDraft("");
    const ctxSnapshot = contexts;
    setContexts([]);
    setStreaming(true);

    const modeNote =
      active.mode === "Plan"
        ? "(Modo Plan: apresente um plano passo a passo antes de executar.)\n"
        : active.mode === "Debug"
          ? "(Modo Debug: foque em diagnosticar com hipóteses e evidências.)\n"
          : active.mode === "Review"
            ? "(Modo Review: revise com foco em bugs, segurança e legibilidade.)\n"
            : "";
    const ctxText = ctxSnapshot
      .map((c) => `\n\n--- Contexto anexado: ${c.name} ---\n${c.content.slice(0, 60000)}`)
      .join("");
    const payload = {
      message: modeNote + text + ctxText,
      history,
      model: active.model || undefined,
      mode: active.mode,
      effort,
    };

    const patchAssistant = (fn: (m: Msg) => Msg) =>
      patchSession(sessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) => (m.id === assistantMsg.id ? fn(m) : m)),
      }));

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const res = await fetch(`${daemon.base}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) {
        let detail = `HTTP ${res.status}`;
        try {
          const j = (await res.json()) as Record<string, unknown>;
          if (typeof j.error === "string") detail = j.error;
        } catch {
          /* corpo não-JSON */
        }
        throw new Error(
          res.status === 401
            ? "Daemon recusou (401): configure o token do daemon ou desative-o na config local."
            : `Daemon respondeu ${detail}. Verifique provedor/modelo em Providers e se o daemon está rodando.`,
        );
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          let frame: Record<string, unknown>;
          try {
            frame = JSON.parse(line) as Record<string, unknown>;
          } catch {
            continue;
          }
          const type = String(frame.type ?? "");
          if (type === "delta") {
            const t = String(frame.text ?? "");
            if (t) patchAssistant((m) => ({ ...m, content: m.content + t }));
          } else if (type === "reasoning") {
            const t = String(frame.text ?? "");
            if (t) patchAssistant((m) => ({ ...m, reasoning: (m.reasoning ?? "") + t }));
          } else if (type === "start") {
            patchAssistant((m) => ({ ...m, model: String(frame.model ?? m.model ?? "") }));
          } else if (type === "done") {
            patchAssistant((m) => ({
              ...m,
              tokensIn: Number(frame.tokensIn ?? 0) || undefined,
              tokensOut: Number(frame.tokensOut ?? 0) || undefined,
              durationMs: Number(frame.durationMs ?? 0) || undefined,
              model: String(frame.model ?? m.model ?? ""),
            }));
          } else if (type === "error") {
            patchAssistant((m) => ({ ...m, error: String(frame.message ?? "erro no stream") }));
          }
        }
      }
    } catch (e) {
      const msg = e instanceof DOMException && e.name === "AbortError" ? "" : e instanceof Error ? e.message : String(e);
      if (msg) patchAssistant((m) => ({ ...m, error: m.error ?? msg, content: m.content || "" }));
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const stop = () => {
    abortRef.current?.abort();
    fetch(`${daemon.base}/api/chat/stop`, { method: "POST" }).catch(() => undefined);
  };

  const handleSlash = (text: string) => {
    const [cmd, ...rest] = text.split(/\s+/);
    const arg = rest.join(" ");
    const lower = cmd.toLowerCase();
    if (lower === "/new") return newSession();
    if (lower === "/clear") {
      patchSession(active.id, (s) => ({ ...s, messages: [] }));
      return;
    }
    if (lower === "/terminal") return setShowTerminal((v) => !v);
    if (lower === "/plan" || lower === "/build" || lower === "/debug" || lower === "/review") {
      const mode = (lower.slice(1).charAt(0).toUpperCase() + lower.slice(2)) as Mode;
      patchSession(active.id, (s) => ({ ...s, mode }));
      return;
    }
    if (lower === "/model" && arg) {
      patchSession(active.id, (s) => ({ ...s, model: arg }));
      return;
    }
    patchSession(active.id, (s) => ({
      ...s,
      messages: [
        ...s.messages,
        {
          id: uid(),
          role: "system",
          content:
            "Comandos disponíveis:\n" +
            SLASH.map((x) => `- \`${x.cmd}\` — ${x.desc}`).join("\n") +
            "\n- `/model <nome>` — define o modelo desta sessão\n- `@` no texto — anexa arquivo do workspace como contexto",
        },
      ],
    }));
  };

  /* ----------------------------- terminal ------------------------------ */
  const term = terms[activeTerm] || terms[0];

  const runTerm = async (command: string) => {
    const cmd = command.trim();
    if (!cmd || !term || term.busy) return;
    const tabId = term.id;
    setTerms((prev) =>
      prev.map((t) =>
        t.id === tabId
          ? { ...t, busy: true, lines: [...t.lines, { text: `$ ${cmd}`, kind: "in" as const }] }
          : t,
      ),
    );
    setTermInput("");
    try {
      const res = await invoke<{ code: number | null; stdout: string; stderr: string }>("run_shell", {
        command: cmd,
        cwd: term.cwd || undefined,
      });
      const out: TermLine[] = [];
      if (res.stdout) out.push({ text: res.stdout.replace(/\n$/, ""), kind: "out" });
      if (res.stderr) out.push({ text: res.stderr.replace(/\n$/, ""), kind: "err" });
      out.push({ text: `[exit ${res.code ?? "?"}]`, kind: "sys" });
      setTerms((prev) => prev.map((t) => (t.id === tabId ? { ...t, busy: false, lines: [...t.lines, ...out] } : t)));
    } catch (e) {
      setTerms((prev) =>
        prev.map((t) =>
          t.id === tabId
            ? { ...t, busy: false, lines: [...t.lines, { text: String(e), kind: "err" as const }] }
            : t,
        ),
      );
    }
  };

  const newTermTab = () => {
    const t: TermTab = {
      id: uid(),
      label: `Terminal ${terms.length + 1}`,
      lines: [{ text: "Nova aba de terminal.", kind: "sys" }],
      cwd: term?.cwd || "",
      busy: false,
    };
    setTerms((prev) => [...prev, t]);
    setActiveTerm(terms.length);
  };

  /* ------------------------------ anexos ------------------------------- */
  const onAttachFiles = async (list: FileList | null) => {
    if (!list) return;
    for (const f of Array.from(list)) {
      try {
        const content = await f.text();
        setContexts((prev) => [...prev, { name: f.name, content: content.slice(0, 60000) }]);
      } catch {
        setContexts((prev) => [...prev, { name: f.name, content: "(arquivo binário — apenas o nome foi anexado)" }]);
      }
    }
  };

  const attachWorkspaceFile = async (path: string) => {
    try {
      const content = await invoke<string>("read_workspace_file", { path });
      setContexts((prev) => [...prev, { name: path, content }]);
    } catch (e) {
      setContexts((prev) => [...prev, { name: path, content: `(erro ao ler: ${String(e)})` }]);
    }
    setShowAt(false);
    setDraft((d) => d.replace(/@\S*$/, ""));
    composerRef.current?.focus();
  };

  /* ------------------------------ composer ----------------------------- */
  const onDraftChange = (v: string) => {
    setDraft(v);
    const last = v.split(/\s+/).pop() ?? "";
    setShowSlash(v.trimStart().startsWith("/") && !v.includes("\n"));
    if (last.startsWith("@")) {
      setShowAt(true);
      setAtFilter(last.slice(1).toLowerCase());
    } else {
      setShowAt(false);
    }
  };

  const atFiles = useMemo(
    () => files.filter((f) => f.toLowerCase().includes(atFilter)).slice(0, 12),
    [files, atFilter],
  );

  const onComposerKey = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void send();
    }
    if (e.key === "Escape") {
      setShowSlash(false);
      setShowAt(false);
    }
  };

  /* divider drag */
  const onDividerDown = (e: React.MouseEvent) => {
    e.preventDefault();
    draggingRef.current = true;
    const startX = e.clientX;
    const startW = termWidth;
    const move = (ev: MouseEvent) => {
      if (!draggingRef.current) return;
      setTermWidth(Math.min(680, Math.max(280, startW + (startX - ev.clientX))));
    };
    const up = () => {
      draggingRef.current = false;
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  const modelValue = active?.model || defaultModel;
  const termOutRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = termOutRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [term?.lines.length]);

  if (!active) return <div className="boot">Iniciando o AORYU…</div>;

  const welcomeModal = showWelcome && install && (
    <div className="welcome-overlay" onClick={() => setShowWelcome(false)}>
      <div className="welcome-card" onClick={(e) => e.stopPropagation()}>
        <div className="welcome-mark sm">A</div>
        <h2>Bem-vindo ao AORYU</h2>
        <p className="welcome-desc">
          Instalação concluída. Toda a configuração foi criada automaticamente — você não precisa
          montar nada na mão. Na próxima abertura, tudo continua exatamente daqui.
        </p>
        <div className="install-rows">
          <div className="install-row">
            <span>Pasta de configuração</span>
            <code title={install.home}>{install.home}</code>
          </div>
          <div className="install-row">
            <span>Arquivo de configuração</span>
            <code title={install.config_path}>{install.config_path}</code>
          </div>
          <div className="install-row">
            <span>Pasta de modelos</span>
            <code title={install.models_dir}>{install.models_dir}</code>
          </div>
          <div className="install-row">
            <span>Pasta de instalação</span>
            <code title={install.install_dir}>{install.install_dir}</code>
          </div>
        </div>
        <div className="bin-checks">
          <span className={install.has_desktop ? "bin-ok" : "bin-miss"}>Desktop {install.has_desktop ? "✓" : "—"}</span>
          <span className={install.has_aoryu ? "bin-ok" : "bin-miss"}>CLI/daemon {install.has_aoryu ? "✓" : "—"}</span>
          <span className={install.has_engine ? "bin-ok" : "bin-miss"}>Engine {install.has_engine ? "✓" : "—"}</span>
          <span className={install.has_gui ? "bin-ok" : "bin-miss"}>GUI Rust {install.has_gui ? "✓" : "—"}</span>
        </div>
        <p className="welcome-next">
          Próximo passo: coloque um modelo <code>.gguf</code> na pasta de modelos (ou configure um
          provedor com chave) e envie a primeira mensagem — o daemon sobe sozinho.
        </p>
        <button className="send-btn wide" onClick={() => setShowWelcome(false)}>Começar a usar</button>
      </div>
    </div>
  );

  return (
    <div className="app">
      {welcomeModal}
      {/* ============================ SIDEBAR ============================ */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">A</div>
          <div className="brand-text">
            <span className="brand-name">AORYU</span>
            <span className="brand-sub">Blue Dragon Engine</span>
          </div>
        </div>

        <button className="side-item" onClick={() => setSearch("")}>
          <span className="side-ico">⌂</span> Home
        </button>
        <label className="side-search">
          <span className="side-ico">⌕</span>
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Buscar sessões"
          />
        </label>
        <button className="new-session" onClick={newSession}>
          <span className="plus">+</span> Nova sessão
          <kbd>Ctrl+N</kbd>
        </button>

        <div className="side-label">SESSÕES</div>
        <div className="session-list">
          {filteredSessions.map((s) => (
            <div
              key={s.id}
              className={`session-item ${s.id === active.id ? "active" : ""}`}
              onClick={() => setActiveId(s.id)}
              title={s.title}
            >
              <div className="session-main">
                <span className="session-title">{s.title}</span>
                <span className="session-meta">
                  {s.mode} · {relTime(s.updatedAt)}
                </span>
              </div>
              <span className="session-count">{s.messages.filter((m) => m.role === "user").length}</span>
              <button
                className="session-del"
                title="Excluir sessão"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteSession(s.id);
                }}
              >
                ×
              </button>
            </div>
          ))}
          {filteredSessions.length === 0 && <div className="empty">Nenhuma sessão encontrada.</div>}
        </div>

        <div className="side-footer">
          <div className="status-row">
            <span className={`dot ${daemon.healthy ? "on" : "off"}`} />
            <span className="status-text">
              {daemon.healthy ? `daemon · ${daemon.base.replace("http://", "")}` : "daemon offline"}
            </span>
            <button className="mini-btn" title="Reconectar / subir daemon" onClick={() => void refreshDaemon()}>
              ↻
            </button>
          </div>
          {install && (
            <button className="install-link" onClick={() => setShowWelcome(true)}>
              Instalação · {install.install_dir.split(/[\\/]/).pop() || "AORYU"}
            </button>
          )}
          <div className="status-sub">
            {defaultProvider && defaultModel
              ? `${defaultProvider} · ${defaultModel}`
              : daemon.healthy
                ? "daemon ativo"
                : "inicie com: aoryu daemon start"}
          </div>
        </div>
      </aside>

      {/* ============================= CHAT ============================== */}
      <main className="chatcol">
        <header className="chat-head">
          <div className="chat-head-left">
            <span className="head-dot" />
            <span className="head-title" title={active.title}>{active.title}</span>
            <span className="head-count">{active.messages.length} msgs</span>
          </div>
          <div className="chat-head-right">
            <button
              className={`chip-toggle ${showTerminal ? "on" : ""}`}
              onClick={() => setShowTerminal((v) => !v)}
              title="Alternar terminal lateral"
            >
              ▤ Terminal
            </button>
          </div>
        </header>

        <div className="messages" ref={scrollRef}>
          {active.messages.length === 0 && (
            <div className="welcome">
              <div className="welcome-mark">A</div>
              <h1>Nova sessão</h1>
              <p>Pergunte qualquer coisa ao AORYU. As respostas chegam em streaming do daemon local.</p>
              <div className="welcome-chips">
                {["Explique este repositório", "Crie um plano de implementação", "Revise o último commit", "Ajude a depurar um erro"].map((q) => (
                  <button key={q} className="wchip" onClick={() => void send(q)}>{q}</button>
                ))}
              </div>
            </div>
          )}

          {active.messages.map((m) => {
            if (m.role === "system") {
              return (
                <div key={m.id} className="sysmsg">
                  <Markdown text={m.content} />
                </div>
              );
            }
            if (m.role === "user") {
              return (
                <div key={m.id} className="msg user">
                  <div className="avatar user-av">Você</div>
                  <div className="bubble user-bubble">
                    <Markdown text={m.content} />
                  </div>
                </div>
              );
            }
            return (
              <div key={m.id} className="msg assistant">
                <div className="avatar asst-av">A</div>
                <div className="asst-body">
                  {m.reasoning && (
                    <details className="reasoning">
                      <summary>Raciocínio</summary>
                      <div className="reasoning-text">{m.reasoning}</div>
                    </details>
                  )}
                  {m.content ? (
                    <Markdown text={m.content} />
                  ) : streaming && !m.error ? (
                    <span className="typing"><span /><span /><span /></span>
                  ) : null}
                  {m.error && <div className="msg-error">⚠ {m.error}</div>}
                  {(m.tokensOut || m.durationMs) && (
                    <div className="msg-meta">
                      {m.model && <span>{m.model}</span>}
                      {typeof m.tokensIn === "number" && <span>↓ {m.tokensIn} tok</span>}
                      {typeof m.tokensOut === "number" && <span>↑ {m.tokensOut} tok</span>}
                      {typeof m.durationMs === "number" && <span>{(m.durationMs / 1000).toFixed(1)}s</span>}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* composer */}
        <div className="composer-wrap">
          {contexts.length > 0 && (
            <div className="ctx-row">
              {contexts.map((c, i) => (
                <span key={i} className="ctx-chip" title={c.content.slice(0, 200)}>
                  📎 {c.name}
                  <button onClick={() => setContexts((prev) => prev.filter((_, j) => j !== i))}>×</button>
                </span>
              ))}
            </div>
          )}
          <div className="composer">
            {showSlash && (
              <div className="slash-menu">
                {SLASH.filter((s) => s.cmd.startsWith(draft.trim().toLowerCase().split(/\s+/)[0])).map((s) => (
                  <button
                    key={s.cmd}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      setDraft(s.cmd + " ");
                      setShowSlash(false);
                      composerRef.current?.focus();
                    }}
                  >
                    <code>{s.cmd}</code>
                    <span>{s.desc}</span>
                  </button>
                ))}
              </div>
            )}
            {showAt && (
              <div className="slash-menu">
                {atFiles.length === 0 && <div className="slash-empty">Nenhum arquivo no workspace.</div>}
                {atFiles.map((f) => (
                  <button key={f} onMouseDown={(e) => { e.preventDefault(); void attachWorkspaceFile(f); }}>
                    <code>@{f}</code>
                  </button>
                ))}
              </div>
            )}
            <textarea
              ref={composerRef}
              value={draft}
              rows={2}
              placeholder="Pergunte qualquer coisa, / para comandos, @ para contexto…"
              onChange={(e) => onDraftChange(e.target.value)}
              onKeyDown={onComposerKey}
            />
            <div className="composer-bar">
              <div className="composer-left">
                <input ref={fileInputRef} type="file" multiple hidden onChange={(e) => void onAttachFiles(e.target.files)} />
                <button className="icon-btn" title="Anexar arquivo" onClick={() => fileInputRef.current?.click()}>📎</button>
                <select
                  className="mode-select"
                  value={active.mode}
                  onChange={(e) =>
                    patchSession(active.id, (s) => ({ ...s, mode: e.target.value as Mode }))
                  }
                  title="Modo do agente"
                >
                  {MODES.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
                <select
                  className="model-select"
                  value={modelValue}
                  onChange={(e) =>
                    patchSession(active.id, (s) => ({ ...s, model: e.target.value }))
                  }
                  title="Modelo (vazio = padrão do daemon)"
                >
                  <option value="">{defaultModel ? `${defaultProvider ? defaultProvider + " · " : ""}${defaultModel}` : "Modelo padrão"}</option>
                  {models.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
                <select className="effort-select" value={effort} onChange={(e) => setEffort(e.target.value)} title="Esforço">
                  {EFFORTS.map((x) => (
                    <option key={x} value={x}>{x}</option>
                  ))}
                </select>
              </div>
              {streaming ? (
                <button className="send-btn stop" onClick={stop} title="Interromper geração">■ Parar</button>
              ) : (
                <button className="send-btn" onClick={() => void send()} disabled={!draft.trim()} title="Enviar (Enter)">
                  Enviar ↑
                </button>
              )}
            </div>
          </div>
          <div className="composer-hint">Enter envia · Shift+Enter quebra linha · / comandos · @ arquivos do workspace</div>
        </div>
      </main>

      {/* =========================== TERMINAL ============================ */}
      {showTerminal && (
        <div className="term-wrap">
          <div className="divider" onMouseDown={onDividerDown} title="Arraste para redimensionar" />
          <section className="terminal" style={{ width: termWidth }}>
            <div className="term-tabs">
              {terms.map((t, i) => (
                <button
                  key={t.id}
                  className={`term-tab ${i === activeTerm ? "active" : ""}`}
                  onClick={() => setActiveTerm(i)}
                >
                  {t.label}
                  {t.busy && <span className="term-busy">●</span>}
                </button>
              ))}
              <button className="term-new" onClick={newTermTab} title="Nova aba de terminal">+</button>
              <span className="term-cwd" title={term?.cwd}>{term?.cwd || "…"}</span>
            </div>

            <div className="term-out" ref={termOutRef}>
              {term?.lines.map((l, i) => (
                <div key={i} className={`term-line ${l.kind}`}>{l.text || " "}</div>
              ))}
              {term?.busy && <div className="term-line sys">executando…</div>}
            </div>

            <div className="term-presets">
              {["ls", "git status --short", "cargo --version", "aoryu --version"].map((c) => (
                <button key={c} onClick={() => void runTerm(c)} disabled={term?.busy}>{c}</button>
              ))}
            </div>

            <form
              className="term-input"
              onSubmit={(e) => {
                e.preventDefault();
                void runTerm(termInput);
              }}
            >
              <span className="term-prompt">$</span>
              <input
                value={termInput}
                onChange={(e) => setTermInput(e.target.value)}
                placeholder="comando… (Enter executa)"
                spellCheck={false}
                autoComplete="off"
              />
            </form>
          </section>
        </div>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
