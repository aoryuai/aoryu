//! `aoryu connect [ferramenta]`: setup de apps externos (OpenCode, Codex CLI,
//! Claude Code, Cline, omp, pi, Hermes, OpenClaw) apontando para o daemon
//! AORYU como servidor OpenAI/Anthropic-compatível.
//!
//! Portado de `aoryu connect` (`terminal/aoryu_cli/launch/harness.py` do
//! Aoryu, MIT): mesmos arquivos/ambientes testados, com provedor, chave e
//! nomes adaptados ao AORYU (`aoryu`, `AORYU_API_KEY`, placeholder
//! `aoryu-local`). Saída human-readable por padrão; `--output json` para
//! scripts; `--check` envia um prompt e uma tool call como o app faria.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::Write as _;
use std::path::PathBuf;

pub const PLACEHOLDER_KEY: &str = "aoryu-local";
pub const OUTPUT_CAP: u64 = 4096;
pub const TESTED_CONTEXT: u64 = 32768;
pub const COMPACT_AT: u64 = 15000;

#[derive(Clone, Debug)]
pub struct Target {
    /// Raiz do servidor, sem /v1 (apps Anthropic adicionam /v1/messages).
    pub url: String,
    pub key: String,
    pub model: String,
    pub context: u64,
}

impl Target {
    pub fn base(&self) -> String {
        format!("{}/v1", self.url.trim_end_matches('/'))
    }
    pub fn input_limit(&self) -> u64 {
        self.context.saturating_sub(OUTPUT_CAP).max(1024)
    }
    pub fn output_cap(&self) -> u64 {
        OUTPUT_CAP.max(self.context / 8)
    }
    pub fn compact_at(&self) -> u64 {
        let tested_limit = TESTED_CONTEXT - OUTPUT_CAP;
        COMPACT_AT.max(self.input_limit() * COMPACT_AT / tested_limit)
    }
}

pub struct FileSpec {
    pub path: String,
    pub kind: &'static str, // json | toml | yaml | text
    pub text: String,
    pub merge: bool,
}

pub struct Harness {
    pub id: &'static str,
    pub title: &'static str,
    pub speaks: &'static str,
    pub files: Vec<FileSpec>,
    pub env: Vec<(String, String)>,
    pub limits: Vec<String>,
    pub run: &'static str,
    pub install: &'static str,
    pub built_in: bool,
    pub aliases: &'static [&'static str],
}

fn j(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

fn display_name(t: &Target) -> String {
    format!("{} (AORYU, local)", t.model)
}

fn opencode_file(t: &Target) -> String {
    j(&json!({
        "$schema": "https://opencode.ai/config.json",
        "model": format!("aoryu/{}", t.model),
        "compaction": {"auto": true, "buffer": (t.input_limit() - t.compact_at()).max(1024)},
        "share": "disabled",
        "providers": {"aoryu": {
            "package": "@opencode/ai/providers/openai-compatible",
            "name": "AORYU (local)",
            "settings": {"baseURL": t.base(), "apiKey": t.key},
            "models": {t.model.clone(): {
                "name": display_name(t),
                "type": "chat",
                "capabilities": {
                    "tools": true,
                    "input": ["text"],
                    "output": ["text"],
                    "reasoning": {"supported": true, "effort": ["low", "medium", "high"], "toggle": true},
                },
                "compatibility": {"reasoningField": "reasoning_content"},
                "variants": [
                    {"id": "low", "settings": {"reasoningEffort": "low"}, "body": {"reasoning_budget_tokens": 2048}},
                    {"id": "none", "body": {"reasoning_effort": "none"}},
                ],
                "limit": {"context": t.context, "input": t.input_limit(), "output": t.output_cap()},
            }},
        }},
    }))
}

fn codex_file(t: &Target) -> String {
    format!(
        "model = \"{model}\"\nmodel_provider = \"aoryu\"\nmodel_context_window = {ctx}\n\
         model_auto_compact_token_limit = {compact}\nmodel_reasoning_summary = \"auto\"\napproval_policy = \"never\"\n\
         sandbox_mode = \"workspace-write\"\ncheck_for_update_on_startup = false\n\n[model_providers.aoryu]\n\
         name = \"AORYU (local)\"\nbase_url = \"{base}\"\nwire_api = \"responses\"\nenv_key = \"AORYU_API_KEY\"\n\
         stream_idle_timeout_ms = 600000\n\n[model_providers.aoryu.capabilities]\nremote_compaction = \"unsupported\"\n",
        model = t.model, ctx = t.context, compact = t.compact_at(), base = t.base()
    )
}

fn cline_file(t: &Target) -> String {
    j(&json!({
        "apiProvider": "openai", "openAiBaseUrl": t.base(), "openAiApiKey": t.key, "openAiModelId": t.model,
        "openAiModelInfo": {"maxTokens": t.output_cap(), "contextWindow": t.context, "supportsImages": false,
                            "supportsPromptCache": true, "inputPrice": 0, "outputPrice": 0},
    }))
}

fn claude_env(t: &Target) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = [
        (
            "ANTHROPIC_BASE_URL",
            t.url.trim_end_matches('/').to_string(),
        ),
        ("ANTHROPIC_AUTH_TOKEN", t.key.clone()),
        ("ANTHROPIC_MODEL", t.model.clone()),
        ("ANTHROPIC_SMALL_FAST_MODEL", t.model.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", t.model.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", t.model.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", t.model.clone()),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".into()),
        ("DISABLE_AUTOUPDATER", "1".into()),
        ("DISABLE_TELEMETRY", "1".into()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", t.context.to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", t.output_cap().to_string()),
    ]
    .iter()
    .map(|(k, v)| (k.to_string(), v.clone()))
    .collect();
    if t.context <= 40960 {
        env.push(("CLAUDE_CODE_SIMPLE".into(), "1".into()));
    }
    env
}

fn claude_file(t: &Target) -> String {
    let env_obj: serde_json::Map<String, Value> = claude_env(t)
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();
    j(&json!({"env": env_obj}))
}

fn omp_models(t: &Target) -> String {
    format!(
        "providers:\n  aoryu:\n    baseUrl: {base}\n    api: openai-completions\n    auth: none\n    compat:\n\
         supportsDeveloperRole: false\n    models:\n      - id: {model}\n        name: {name}\n\
         reasoning: true\n        input: [text]\n        contextWindow: {ctx}\n        maxTokens: {out}\n\
         thinking:\n          mode: effort\n          efforts: [minimal, low, medium, high]\n          defaultLevel: medium\n\
         cost: {{input: 0, output: 0, cacheRead: 0, cacheWrite: 0}}\n",
        base = t.base(), model = t.model, name = display_name(t), ctx = t.context, out = t.output_cap()
    )
}

fn omp_config(t: &Target) -> String {
    format!(
        "modelRoles:\n  default: aoryu/{model}\ndefaultThinkingLevel: medium\ncompaction:\n  enabled: true\n\
         thresholdTokens: {compact}\n  keepRecentTokens: 4000\n  methodOrder:\n    - soft\n  idleEnabled: false\nsetupVersion: 2\n",
        model = t.model, compact = t.compact_at()
    )
}

fn pi_models(t: &Target) -> String {
    j(&json!({"providers": {"aoryu": {
        "baseUrl": t.base(), "api": "openai-completions", "apiKey": t.key,
        "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": false},
        "models": [{"id": t.model, "name": display_name(t), "reasoning": true, "input": ["text"],
                    "contextWindow": t.context, "maxTokens": t.output_cap(),
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}}}))
}

fn pi_settings(t: &Target) -> String {
    j(&json!({
        "defaultProvider": "aoryu", "defaultModel": t.model, "defaultThinkingLevel": "medium",
        "compaction": {"enabled": true, "reserveTokens": (t.context - t.compact_at()).max(1024), "keepRecentTokens": 4000},
    }))
}

fn hermes_file(t: &Target) -> String {
    format!(
        "model:\n  default: {model}\n  provider: lmstudio\n  base_url: {base}\n  context_length: {ctx}\n\
         compression:\n  enabled: true\n  threshold_tokens: {compact}\nauxiliary:\n  compression:\n    context_length: 65536\n",
        model = t.model, base = t.base(), ctx = t.context, compact = t.compact_at()
    )
}

fn openclaw_file(t: &Target) -> String {
    j(&json!({
        "models": {"mode": "merge", "providers": {"aoryu": {
            "baseUrl": t.base(), "apiKey": t.key, "api": "openai-completions",
            "models": [{"id": t.model, "name": format!("{} (AORYU)", t.model), "contextWindow": t.context,
                        "contextTokens": (t.context as f64 * 23192.0 / 32768.0) as u64, "maxTokens": t.output_cap(),
                        "reasoning": true, "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}}},
        "agents": {"defaults": {"model": {"primary": format!("aoryu/{}", t.model)},
                                "compaction": {"enabled": true, "notifyUser": true, "keepRecentTokens": 4000}}},
    }))
}

/// Os oito harnesses (portado de `HARNESSES` do Aoryu, com marca AORYU).
pub fn harnesses(t: &Target) -> Vec<Harness> {
    vec![
        Harness {
            id: "opencode", title: "OpenCode", speaks: "chat + tools",
            files: vec![FileSpec { path: "~/.config/opencode/opencode.json".into(), kind: "json", text: opencode_file(t), merge: true }],
            env: vec![],
            limits: vec![
                format!("O setup precisa de limit.input ({}); sem ele o OpenCode nunca compacta a conversa.", t.input_limit()),
                "A primeira partida baixa um plug-in do npm (internet uma vez; pode passar de um minuto)".into(),
                "Em script/ssh: opencode run \"...\" < /dev/null (senão ele espera entrada do terminal)".into(),
            ],
            run: "opencode run \"sua tarefa\"", install: "npm i -g opencode-ai", built_in: false, aliases: &[],
        },
        Harness {
            id: "codex", title: "Codex CLI", speaks: "responses + tools",
            files: vec![FileSpec { path: "~/.codex/config.toml".into(), kind: "toml", text: codex_file(t), merge: false }],
            env: vec![("AORYU_API_KEY".into(), t.key.clone())],
            limits: vec![
                "O Codex imprime \"Model metadata ... not found\" a cada partida: inofensivo, ele não conhece o modelo.".into(),
                "Ele não envia sem AORYU_API_KEY definida; qualquer texto serve quando o servidor não exige chave.".into(),
                "Onde o sandbox não sobe (sem bubblewrap), use --dangerously-bypass-approvals-and-sandbox só numa pasta descartável.".into(),
            ],
            run: "codex exec --skip-git-repo-check \"sua tarefa\"", install: "npm i -g @openai/codex", built_in: false, aliases: &[],
        },
        Harness {
            id: "claude-code", title: "Claude Code", speaks: "messages + tools",
            files: vec![FileSpec { path: "~/.claude/settings.json".into(), kind: "json", text: claude_file(t), merge: true }],
            env: claude_env(t),
            limits: {
                let mut v = vec![
                    format!("ANTHROPIC_BASE_URL é {} SEM /v1: o Claude Code adiciona /v1/messages (com /v1 no fim vira /v1/v1/messages).", t.url),
                    format!("Defina CLAUDE_CODE_MAX_CONTEXT_TOKENS={} e CLAUDE_CODE_MAX_OUTPUT_TOKENS={}: sem isso ele assume janela de 100K e nunca (ou sempre) compacta.", t.context, t.output_cap()),
                    "Nenhum login Anthropic é usado; o token é só conferido pelo seu daemon.".into(),
                    "O aviso [claude-code:unrecognized_model] no stderr é inofensivo.".into(),
                ];
                if t.context <= 40960 {
                    v.push("Com janela de 32K o prompt completo (20 tools) não cabe: o setup liga CLAUDE_CODE_SIMPLE=1 (3 tools).".into());
                }
                v
            },
            run: "claude -p \"sua tarefa\"", install: "npm i -g @anthropic-ai/claude-code", built_in: false, aliases: &["claude"],
        },
        Harness {
            id: "cline", title: "Cline", speaks: "chat + tools",
            files: vec![FileSpec { path: "~/.cline/aoryu-provider.json".into(), kind: "json", text: cline_file(t), merge: true }],
            env: vec![],
            limits: vec![
                format!("No Cline, escolha 'OpenAI Compatible', Base URL {} e Model ID {}.", t.base(), t.model),
                format!("Context Window Size = {} e Max Output Tokens = {}.", t.context, t.output_cap()),
            ],
            run: "", install: "Instale o Cline no VS Code (saoudrizwan.claude-dev)", built_in: false, aliases: &[],
        },
        Harness {
            id: "omp", title: "oh-my-pi (omp)", speaks: "chat + tools",
            files: vec![
                FileSpec { path: "~/.omp/agent/models.yml".into(), kind: "yaml", text: omp_models(t), merge: false },
                FileSpec { path: "~/.omp/agent/config.yml".into(), kind: "yaml", text: omp_config(t), merge: false },
            ],
            env: vec![],
            limits: vec!["Uma requisição pequena de título/resumo pode vir vazia se o modelo gastar os tokens pensando; omp segue em frente.".into()],
            run: "omp -p \"sua tarefa\"", install: "curl -fsSL https://omp.sh/install | sh", built_in: false, aliases: &["oh-my-pi"],
        },
        Harness {
            id: "pi", title: "pi (pi.dev)", speaks: "chat + tools",
            files: vec![
                FileSpec { path: "~/.pi/agent/models.json".into(), kind: "json", text: pi_models(t), merge: true },
                FileSpec { path: "~/.pi/agent/settings.json".into(), kind: "json", text: pi_settings(t), merge: true },
            ],
            env: vec![("PI_SKIP_VERSION_CHECK".into(), "1".into())],
            limits: vec![format!("O pi compacta ao cruzar ~{}K tokens antes de resumir.", t.compact_at() / 1000)],
            run: "pi -p \"sua tarefa\"", install: "npm install -g @earendil-works/pi-coding-agent", built_in: false, aliases: &[],
        },
        Harness {
            id: "hermes", title: "Hermes Agent", speaks: "chat + tools",
            files: vec![FileSpec { path: "~/.hermes/config.yaml".into(), kind: "yaml", text: hermes_file(t), merge: false }],
            env: vec![("OPENAI_API_KEY".into(), t.key.clone())],
            limits: {
                let mut v = vec![
                    "Hermes recusa janela < 64K salvo como provider lmstudio com context_length explícito (é o que o setup faz); o summariser usa 65536.".into(),
                ];
                if t.context < 65536 {
                    v.insert(0, format!("AVISO: Hermes foi feito para 64K+. Com {}K ele só funciona pelo workaround acima.", t.context / 1024));
                }
                v
            },
            run: "hermes chat -Q --yolo -q \"sua tarefa\"", install: "Pypi: hermes-agent", built_in: false, aliases: &["hermes-agent"],
        },
        Harness {
            id: "openclaw", title: "OpenClaw", speaks: "chat + tools",
            files: vec![FileSpec { path: "~/.openclaw/openclaw.json".into(), kind: "json", text: openclaw_file(t), merge: true }],
            env: vec![],
            limits: vec![
                "OpenClaw precisa de Node 24.16+ (versões antigas instalam um placeholder vazio 0.0.1).".into(),
                "Dê uma pasta descartável ao agente embutido: ele escreve notas no workspace.".into(),
            ],
            run: "openclaw agent --local --agent main --session-id demo --thinking low -m \"sua tarefa\"",
            install: "npm install -g openclaw (Node 24.16+)", built_in: false, aliases: &[],
        },
        Harness {
            id: "deepseek-harness", title: "DeepSeek Harness", speaks: "o próprio AORYU",
            files: vec![], env: vec![],
            limits: vec!["No AORYU o harness é o agente embutido: nada a escrever. Use `aoryu chat` (REPL) ou a TUI `aoryu`.".into()],
            run: "aoryu chat", install: "", built_in: true, aliases: &["deepseek", "dsh"],
        },
    ]
}

pub fn find_harness(name: &str) -> Option<usize> {
    let key = name.trim().to_ascii_lowercase();
    // Compara contra um Target vazio só pelos ids/aliases (arquivos gerados depois).
    let dummy = Target {
        url: String::new(),
        key: String::new(),
        model: String::new(),
        context: TESTED_CONTEXT,
    };
    harnesses(&dummy).iter().position(|h| {
        h.id == key || h.aliases.contains(&key.as_str()) || h.title.to_ascii_lowercase() == key
    })
}

/// Distância de Levenshtein para sugerir o nome mais próximo (como o Aoryu).
pub fn closest_name(name: &str, candidates: &[&str]) -> Option<String> {
    fn dist(a: &[char], b: &[char]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut cur = vec![0usize; b.len() + 1];
        for i in 1..=a.len() {
            cur[0] = i;
            for j in 1..=b.len() {
                let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
                cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }
    let a: Vec<char> = name.trim().to_ascii_lowercase().chars().collect();
    let mut best: Option<(usize, &str)> = None;
    for c in candidates {
        let d = dist(&a, &c.chars().collect::<Vec<_>>());
        if best.map(|(bd, _)| d < bd).unwrap_or(true) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c.to_string())
}

/// Raiz do servidor: remove /v1 final colado pelo usuário.
pub fn server_root(url: &str) -> String {
    let root = url.trim().trim_end_matches('/');
    if root.to_ascii_lowercase().ends_with("/v1") {
        root[..root.len() - 3].trim_end_matches('/').to_string()
    } else {
        root.to_string()
    }
}

pub fn parse_context(s: &str) -> Option<u64> {
    let t = s.trim().to_ascii_lowercase();
    if let Ok(n) = t.parse::<u64>() {
        return Some(n);
    }
    if let Some(n) = t.strip_suffix('k') {
        return n.parse::<f64>().ok().map(|v| (v * 1024.0) as u64);
    }
    if let Some(n) = t.strip_suffix('m') {
        return n.parse::<f64>().ok().map(|v| (v * 1024.0 * 1024.0) as u64);
    }
    None
}

fn expand(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(path)
}

fn deep_merge(old: &mut Value, new: &Value) {
    match (old, new) {
        (Value::Object(o), Value::Object(n)) => {
            for (k, v) in n {
                match o.get_mut(k) {
                    Some(existing) => deep_merge(existing, v),
                    None => {
                        o.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (slot, new) => *slot = new.clone(),
    }
}

/// Escreve um arquivo do setup: backup `.aoryu-bak-<data>` antes, merge JSON
/// profundo quando `merge`. Retorna (path, backup, ação).
pub fn write_file(spec: &FileSpec) -> Result<(PathBuf, Option<PathBuf>, String)> {
    let path = expand(&spec.path);
    let existed = path.is_file();
    let mut text = spec.text.clone();
    if existed && spec.merge && spec.kind == "json" {
        if let Ok(old_text) = std::fs::read_to_string(&path) {
            if let (Ok(mut old), Ok(new)) = (
                serde_json::from_str::<Value>(&old_text),
                serde_json::from_str::<Value>(&text),
            ) {
                deep_merge(&mut old, &new);
                text = serde_json::to_string_pretty(&old).unwrap_or(text);
            }
        }
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    let backup = if existed {
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let bak = path.with_file_name(format!(
            "{}.aoryu-bak-{}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            stamp
        ));
        std::fs::copy(&path, &bak).context("falha ao fazer backup")?;
        Some(bak)
    } else {
        None
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, &text)?;
    let action = if existed && spec.merge {
        "merged"
    } else if existed {
        "replaced"
    } else {
        "created"
    };
    Ok((path, backup, action.to_string()))
}

pub fn mask_key(text: &str, key: &str) -> String {
    if key.is_empty() || key == PLACEHOLDER_KEY {
        return text.to_string();
    }
    let head: String = key.chars().take(10).collect();
    text.replace(key, &format!("{head}••••••••"))
}

pub struct CheckResult {
    pub name: String,
    pub ok: bool,
    pub detail: String,
    pub seconds: f64,
}

/// --check: um prompt e uma tool call contra {url}/v1/chat/completions.
pub async fn run_checks(t: &Target, client: &reqwest::Client) -> Vec<CheckResult> {
    let mut out = Vec::new();
    let url = format!("{}/v1/chat/completions", t.url.trim_end_matches('/'));
    let auth = |r: reqwest::RequestBuilder| r.bearer_auth(&t.key);

    let t0 = std::time::Instant::now();
    // 512: modelo com thinking gasta o orçamento raciocinando; com 32 volta vazio.
    let chat_body = json!({"model": t.model, "messages": [{"role": "user", "content": "Responda exatamente: OK"}], "max_tokens": 512, "stream": false});
    let chat_res = auth(client.post(&url)).json(&chat_body).send().await;
    out.push(match chat_res {
        Ok(r) => {
            let secs = t0.elapsed().as_secs_f64();
            match r.text().await {
                Ok(body) => {
                    let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                    let text = v["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let ok = !text.is_empty();
                    CheckResult {
                        name: "chat".into(),
                        ok,
                        detail: if ok {
                            format!("respondeu: {}", truncate(&text, 80))
                        } else {
                            format!("sem texto na resposta: {}", truncate(&body, 160))
                        },
                        seconds: secs,
                    }
                }
                Err(e) => CheckResult {
                    name: "chat".into(),
                    ok: false,
                    detail: format!("falha lendo resposta: {e}"),
                    seconds: secs,
                },
            }
        }
        Err(e) => CheckResult {
            name: "chat".into(),
            ok: false,
            detail: format!("servidor inalcançável em {url}: {e}"),
            seconds: t0.elapsed().as_secs_f64(),
        },
    });

    let t0 = std::time::Instant::now();
    let tool_body = json!({
        "model": t.model,
        "messages": [{"role": "user", "content": "Qual é o tempo em Paris? Use a ferramenta get_weather."}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Obtém o tempo atual de uma cidade",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
        "max_tokens": 256, "stream": false,
    });
    let tool_res = auth(client.post(&url)).json(&tool_body).send().await;
    out.push(match tool_res {
        Ok(r) => {
            let secs = t0.elapsed().as_secs_f64();
            match r.text().await {
                Ok(body) => {
                    let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                    let tc = &v["choices"][0]["message"]["tool_calls"];
                    let finish = v["choices"][0]["finish_reason"].as_str().unwrap_or("");
                    if tc.as_array().map(|a| !a.is_empty()).unwrap_or(false)
                        && tc.to_string().contains("Paris")
                    {
                        CheckResult {
                            name: "tool_call".into(),
                            ok: true,
                            detail: format!("chamou get_weather com {tc} (finish={finish})"),
                            seconds: secs,
                        }
                    } else {
                        let text = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                        CheckResult {
                            name: "tool_call".into(),
                            ok: false,
                            detail: format!(
                                "não chamou a ferramenta (finish={finish}); respondeu em texto: {}",
                                truncate(text, 120)
                            ),
                            seconds: secs,
                        }
                    }
                }
                Err(e) => CheckResult {
                    name: "tool_call".into(),
                    ok: false,
                    detail: format!("falha lendo resposta: {e}"),
                    seconds: secs,
                },
            }
        }
        Err(e) => CheckResult {
            name: "tool_call".into(),
            ok: false,
            detail: format!("servidor inalcançável: {e}"),
            seconds: t0.elapsed().as_secs_f64(),
        },
    });
    out
}

fn truncate(s: &str, n: usize) -> String {
    let one: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if one.chars().count() > n {
        format!("{}…", one.chars().take(n).collect::<String>())
    } else {
        one
    }
}

pub async fn cmd_connect(opts: ConnectOpts) -> Result<()> {
    let cfg = crate::load_config()?;
    let url = server_root(
        &opts
            .url
            .unwrap_or_else(|| format!("http://{}:{}", cfg.daemon.host, cfg.daemon.port)),
    );
    let key_env_name = opts
        .key_env
        .clone()
        .unwrap_or_else(|| "AORYU_API_KEY".into());
    let key = opts
        .key
        .clone()
        .or_else(|| std::env::var(&key_env_name).ok().filter(|v| !v.is_empty()))
        .or_else(|| cfg.daemon.token.clone().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| PLACEHOLDER_KEY.to_string());
    let model = opts
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| {
            if cfg.models.default_model.is_empty() {
                "aoryu".into()
            } else {
                cfg.models.default_model.clone()
            }
        });
    let context = opts
        .context
        .and_then(|c| parse_context(&c))
        .unwrap_or(TESTED_CONTEXT);
    let target = Target {
        url: url.clone(),
        key: key.clone(),
        model: model.clone(),
        context,
    };

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(180))
        .build()
        .unwrap_or_default();
    let checked_server = client
        .get(format!("{url}/health"))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
        || client
            .get(format!("{url}/v1/models"))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);

    let Some(tool_name) = opts.tool.clone().filter(|s| !s.trim().is_empty()) else {
        // Sem ferramenta: lista os harnesses (como `aoryu connect`).
        let hs = harnesses(&target);
        if opts.output_json {
            let arr: Vec<Value> = hs.iter().map(|h| json!({"id": h.id, "title": h.title, "speaks": h.speaks,
                "status": if h.built_in { "embutido no AORYU" } else { "setup pronto" }, "run": h.run, "install": h.install})).collect();
            println!("{}", serde_json::to_string_pretty(&json!({"harnesses": arr, "url": url, "model": model, "context": context, "checked_server": checked_server})).unwrap_or_default());
        } else {
            println!(
                "Conecte um app externo ao AORYU em {url} (modelo {model}, contexto {}):",
                context
            );
            for h in &hs {
                let st = if h.built_in {
                    "embutido no AORYU"
                } else {
                    h.speaks
                };
                println!("  {:<18} {:<22} {}", h.id, h.title, st);
            }
            println!("\nUso: aoryu connect <ferramenta> [--write|--check]  (ex.: aoryu connect opencode --write)");
            for h in &hs {
                if !h.install.is_empty() {
                    println!("  instalar {}: {}", h.title, h.install);
                }
            }
        }
        return Ok(());
    };

    let Some(idx) = find_harness(&tool_name) else {
        let ids: Vec<&str> = harnesses(&target).iter().map(|h| h.id).collect();
        let hint = closest_name(&tool_name, &ids)
            .map(|c| format!(" Você quis dizer '{c}'?"))
            .unwrap_or_default();
        println!(
            "Ferramenta desconhecida: '{tool_name}'.{hint}\nDisponíveis: {}",
            ids.join(", ")
        );
        std::process::exit(2);
    };
    let harness = &harnesses(&target)[idx];

    let checks = if opts.check {
        Some(run_checks(&target, &client).await)
    } else {
        None
    };

    let files_json: Vec<Value> = harness
        .files
        .iter()
        .map(|f| {
            json!({
                "path": f.path, "kind": f.kind, "merge": f.merge,
                "text": if opts.show_key { f.text.clone() } else { mask_key(&f.text, &key) },
            })
        })
        .collect();
    let env_json: serde_json::Map<String, Value> = harness
        .env
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                Value::String(if opts.show_key {
                    v.clone()
                } else {
                    mask_key(v, &key)
                }),
            )
        })
        .collect();

    if opts.write && !harness.built_in {
        if !opts.yes {
            print!(
                "Escrever {} arquivo(s) do setup de {}? [s/N] ",
                harness.files.len(),
                harness.title
            );
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            if !matches!(
                line.trim().to_ascii_lowercase().as_str(),
                "s" | "sim" | "y" | "yes"
            ) {
                println!("cancelado.");
                return Ok(());
            }
        }
        for f in &harness.files {
            match write_file(f) {
                Ok((path, bak, action)) => println!(
                    "{action}: {} {}",
                    path.display(),
                    bak.map(|b| format!("(backup: {})", b.display()))
                        .unwrap_or_default()
                ),
                Err(e) => println!("ERRO escrevendo {}: {e}", f.path),
            }
        }
    }

    if opts.output_json {
        let mut obj = json!({
            "harness": harness.id, "title": harness.title, "speaks": harness.speaks,
            "status": if harness.built_in { "embutido no AORYU" } else { "setup pronto" },
            "url": url, "base_url": target.base(), "model": model, "context": context,
            "checked_server": checked_server,
            "files": files_json, "env": env_json,
            "limits": harness.limits, "run": harness.run, "install": harness.install,
        });
        if let Some(cs) = &checks {
            obj["checks"] = json!(cs.iter().map(|c| json!({"name": c.name, "ok": c.ok, "detail": c.detail, "seconds": c.seconds})).collect::<Vec<_>>());
            let ok_all = cs.iter().all(|c| c.ok);
            obj["ok"] = json!(ok_all);
            if !ok_all {
                obj["error"] = if checked_server {
                    json!("uma das verificações falhou (ver checks)")
                } else {
                    json!("servidor não respondeu nas verificações")
                };
            }
            println!("{}", serde_json::to_string_pretty(&obj).unwrap_or_default());
            if !ok_all {
                std::process::exit(1);
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&obj).unwrap_or_default());
        }
        return Ok(());
    }

    // Saída humana.
    println!(
        "{} — {} ({})",
        harness.title,
        harness.speaks,
        if harness.built_in {
            "embutido no AORYU"
        } else {
            "setup pronto"
        }
    );
    println!(
        "Servidor: {url}  (base OpenAI/Anthropic: {})",
        target.base()
    );
    println!("Modelo: {model}  Contexto: {context}");
    if !checked_server {
        println!("AVISO: nenhum servidor respondeu em {url} (provedor de health/models). Suba com `aoryu daemon start` ou `aoryu launch`.");
    }
    for f in &harness.files {
        println!(
            "\n--- {} ({}{}) ---",
            f.path,
            f.kind,
            if f.merge {
                ", merge em JSON existente"
            } else {
                ""
            }
        );
        println!(
            "{}",
            if opts.show_key {
                f.text.clone()
            } else {
                mask_key(&f.text, &key)
            }
        );
    }
    if !harness.env.is_empty() {
        println!("\n--- ambiente ---");
        for (k, v) in &harness.env {
            println!(
                "export {k}={}",
                if opts.show_key {
                    v.clone()
                } else {
                    mask_key(v, &key)
                }
            );
        }
    }
    if !harness.limits.is_empty() {
        println!("\nLimites conhecidos:");
        for l in &harness.limits {
            println!("  - {l}");
        }
    }
    if !harness.run.is_empty() {
        println!("\nRodar: {}", harness.run);
    }
    if !harness.install.is_empty() {
        println!("Instalar: {}", harness.install);
    }
    if opts.write {
        println!("\nArquivos escritos acima (com backup .aoryu-bak-* quando já existiam).");
    } else if !harness.built_in {
        println!(
            "\nPara escrever os arquivos: aoryu connect {} --write",
            harness.id
        );
    }
    if let Some(cs) = &checks {
        println!("\nVerificação contra {url}:");
        let mut all_ok = true;
        for c in cs {
            all_ok &= c.ok;
            println!(
                "  [{}] {:<10} ({:.1}s) {}",
                if c.ok { "OK" } else { "FALHOU" },
                c.name,
                c.seconds,
                c.detail
            );
        }
        if !all_ok {
            std::process::exit(1);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct ConnectOpts {
    pub tool: Option<String>,
    pub url: Option<String>,
    pub key: Option<String>,
    pub key_env: Option<String>,
    pub model: Option<String>,
    pub context: Option<String>,
    pub write: bool,
    pub yes: bool,
    pub show_key: bool,
    pub check: bool,
    pub output_json: bool,
}
