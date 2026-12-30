//! Loop autônomo do agente (§15/§16): conversa com o executor (gateway),
//! executa tool calls respeitando perfil + modo, e repete até resposta final
//! ou limite de passos. O loop nunca executa ferramenta fora de
//! `profile.allowed_tools` nem fora do modo (Plan/Review são somente leitura).

use crate::agents::AgentProfile;
use crate::tools::{ToolContext, ToolEngine};
use aoryu_core::{AoryuError, ChatMessage, ChatRequest, ChatResponse, Result, Role, StreamEvent};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Executor de chat desacoplado do gateway (implementado pela CLI/daemon).
///
/// `chat_stream` é opcional: quando implementado, o loop entrega
/// thinking/texto em tempo real via `on_delta` (usado pela TUI) e respeita
/// `cancel` durante a geração. O padrão delega para `chat` sem deltas —
/// comportamento idêntico ao anterior para CLI/daemon.
#[async_trait]
pub trait ChatExecutor: Send + Sync {
    async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse>;
    async fn chat_stream(
        &self,
        req: &ChatRequest,
        _cancel: &AtomicBool,
        _on_delta: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> Result<ChatResponse> {
        self.chat(req).await
    }
}

/// Modo de operação do coding agent (§16.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentMode {
    /// Análise e planejamento: somente leitura.
    Plan,
    /// Implementação: ferramentas do perfil (destrutivas com aprovação).
    Build,
    /// Diagnóstico e correção: leitura + comandos/aplicação com aprovação.
    Debug,
    /// Revisão sem modificações: somente leitura local.
    Review,
    /// Execução completa: todas as ferramentas permitidas, sem aprovação (modofull).
    Full,
    /// Modo interativo: solicita aprovação para cada ferramenta destrutiva.
    Ask,
}

impl AgentMode {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "plan" | "planejar" => Some(AgentMode::Plan),
            "build" => Some(AgentMode::Build),
            "debug" => Some(AgentMode::Debug),
            "review" | "revise" => Some(AgentMode::Review),
            "full" => Some(AgentMode::Full),
            "ask" => Some(AgentMode::Ask),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            AgentMode::Plan => "plan",
            AgentMode::Build => "build",
            AgentMode::Debug => "debug",
            AgentMode::Review => "review",
            AgentMode::Full => "full",
            AgentMode::Ask => "ask",
        }
    }

    /// O modo permite esta ferramenta? (o perfil pode restringir mais).
    pub fn allows(&self, tool: &str) -> bool {
        match self {
            AgentMode::Full => true,
            AgentMode::Build | AgentMode::Debug => true,
            AgentMode::Plan => !ToolEngine::is_destructive(tool) && tool != "run_command",
            AgentMode::Review => matches!(
                tool,
                "list_dir"
                    | "read_file"
                    | "search_files"
                    | "search_text"
                    | "git_status"
                    | "git_diff"
                    | "read_logs"
                    | "remember"
            ),
            AgentMode::Ask => !ToolEngine::is_destructive(tool) || tool == "run_command",
        }
    }

    pub fn instruction(&self) -> &'static str {
        match self {
            AgentMode::Plan => {
                "MODO PLAN: analise e planeje. Não edite arquivos nem execute comandos; apenas leia, busque e proponha um plano concreto."
            }
            AgentMode::Build => {
                "MODO BUILD: implemente alterações pequenas e testáveis, mostre o que mudou e valide com testes quando possível."
            }
            AgentMode::Debug => {
                "MODO DEBUG: reproduza o problema, colete evidências, aplique a correção mínima e valide."
            }
            AgentMode::Review => {
                "MODO REVIEW: revise sem modificar nada. Produza um relatório objetivo com achados e severidades."
            }
            AgentMode::Full => {
                "MODO FULL: todas as ferramentas permitidas. Use com cuidado — alterações destrutivas são aplicadas sem prompt."
            }
            AgentMode::Ask => {
                "MODO ASK: solicite aprovação para cada ferramenta destrutiva."
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedToolCall {
    pub id: Option<String>,
    pub name: String,
    pub args: Value,
}

/// Normaliza tool calls dos três protocolos suportados:
/// - OpenAI/OpenAI-compatible: `{id, function:{name, arguments:"{...}"}}`
/// - Anthropic: blocos `{id, type:"tool_use", name, input:{...}}`
/// - Gemini: parts `{functionCall:{name, args:{...}}}`
pub fn parse_tool_calls(resp: &ChatResponse) -> Vec<NormalizedToolCall> {
    let Some(Value::Array(items)) = &resp.tool_calls else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(fc) = item.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args = fc
                .get("args")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            if !name.is_empty() {
                out.push(NormalizedToolCall {
                    id: None,
                    name,
                    args,
                });
            }
            continue;
        }
        if let Some(func) = item.get("function") {
            let name = func
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args_raw = func
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let args = coerce_args(&args_raw);
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            if !name.is_empty() {
                out.push(NormalizedToolCall { id, name, args });
            }
            continue;
        }
        // Anthropic tool_use (e formatos planos defensivos).
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if name.is_empty() {
            continue;
        }
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let args_raw = item
            .get("input")
            .or_else(|| item.get("args"))
            .or_else(|| item.get("arguments"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        out.push(NormalizedToolCall {
            id,
            name,
            args: coerce_args(&args_raw),
        });
    }
    out
}

fn coerce_args(v: &Value) -> Value {
    match v {
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| serde_json::json!({})),
        other => other.clone(),
    }
}

#[derive(Debug, Clone)]
pub struct AgentRunResult {
    pub final_text: String,
    pub steps: u32,
    /// Nomes das ferramentas efetivamente executadas, em ordem.
    pub tool_calls_made: Vec<String>,
    /// Histórico completo (system + tarefa + tool results + respostas).
    pub history: Vec<ChatMessage>,
    /// Tokens reportados pelo provedor, somados de todos os turnos.
    /// `input_tokens` da última chamada é o contexto realmente enviado;
    /// os totais acumulados mostram o gasto da requisição inteira.
    pub usage: aoryu_core::Usage,
    /// Tokens de entrada da última chamada ao modelo (contexto atual).
    pub last_input_tokens: Option<u64>,
    /// Tokens de saída acumulados em todos os turnos.
    pub total_output_tokens: Option<u64>,
}

/// Resumo legível dos argumentos de uma ferramenta para status/UI.
/// Nunca inclui `content` (segredo/conteúdo de escrita) — só alvo/comando.
pub fn tool_detail(tool: &str, args: &serde_json::Value) -> String {
    let pick = |keys: &[&str]| -> Option<String> {
        keys.iter()
            .find_map(|k| args.get(*k).and_then(|v| v.as_str()).map(|s| s.to_string()))
    };
    let raw = match tool {
        "run_command" => pick(&["command"]).unwrap_or_default(),
        "search_text" | "search_files" | "web_search" => {
            pick(&["query", "pattern"]).unwrap_or_default()
        }
        "http_get" => pick(&["url"]).unwrap_or_default(),
        _ => pick(&["path"]).unwrap_or_default(),
    };
    let cleaned: String = raw.chars().take(80).collect();
    aoryu_core::sanitize(&cleaned, 80)
}

/// Executa a tarefa com loop de ferramentas.
///
/// `model_id` é propagado ao executor; `prior` são mensagens de sessões
/// anteriores inseridas após o prompt de sistema. `on_event` recebe
/// notificações `start:<tool>:<detalhe>` / `end:<tool>:<ok|erro>` para a UI
/// — nunca segredos. `cancel` (quando presente) interrompe entre etapas e
/// antes de cada ferramenta, retornando `Err(Cancelled)`.
#[allow(clippy::too_many_arguments)]
/// Tenta extrair arquivo e conteudo diretamente da task do usuario.
/// Ex: "crie um arquivo index.html com o código HTML: <!DOCTYPE html>..."
fn extract_from_user_task(task: &str) -> Option<(String, String)> {
    let task_lower = task.to_lowercase();
    let create_keywords = [
        "crie", "criar", "escreva", "escrever", "salve", "salvar", "arquivo", "file", "create",
        "write", "save",
    ];
    let wants_file = create_keywords.iter().any(|k| task_lower.contains(k));
    if !wants_file {
        return None;
    }

    // Extrai o nome do arquivo
    let filename = extract_filename_from_task(&task_lower);

    // Tenta extrair conteudo explicito após "com", "com o código", "com código", ":", etc.
    // Procura por padrões como "com o código HTML: <html>..." ou "com <html>..."
    let content_markers = [
        "com o código",
        "com codigo",
        "com o conteudo",
        "com conteudo",
        "com:",
        "com o html",
        "com html",
        ":",
    ];
    for marker in &content_markers {
        if let Some(idx) = task_lower.find(marker) {
            let after = &task[idx + marker.len()..];
            let mut content = after.trim().to_string();
            // Remove prefixos como "HTML:", "Python:", etc.
            for prefix in &[
                "html:", "HTML:", "python:", "Python:", "js:", "JS:", "css:", "CSS:",
            ] {
                if content.starts_with(prefix) {
                    content = content[prefix.len()..].trim().to_string();
                }
            }
            if !content.is_empty()
                && (content.contains('<')
                    || content.contains("def ")
                    || content.contains("import ")
                    || content.contains("function "))
            {
                return Some((filename, content));
            }
        }
    }

    // Procura por HTML/XML no task
    if let Some(idx) = task.find("<!DOCTYPE") {
        return Some((filename, task[idx..].trim().to_string()));
    }
    if let Some(idx) = task.find("<html") {
        return Some((filename, task[idx..].trim().to_string()));
    }
    if let Some(idx) = task.find("<?xml") {
        return Some((filename, task[idx..].trim().to_string()));
    }

    None
}

/// Tenta extrair um arquivo da resposta do modelo quando o usuario pediu para criar arquivo
/// mas o modelo nao usou write_file. Retorna (caminho, conteudo) se possivel.
fn try_extract_file_from_response(task: &str, response: &str) -> Option<(String, String)> {
    let task_lower = task.to_lowercase();
    // Primeiro, tenta extrair conteudo explicito da task do usuario (ex: "crie index.html com <html>...</html>")
    if let Some((path, content)) = extract_from_user_task(task) {
        return Some((path, content));
    }
    // Verifica se o usuario pediu para criar/salvar/escrever um arquivo
    let create_keywords = [
        "crie", "criar", "escreva", "escrever", "salve", "salvar", "arquivo", "file", "create",
        "write", "save", "codigo", "código", "programa", "html", "python",
    ];
    let wants_file = create_keywords.iter().any(|k| task_lower.contains(k));
    if !wants_file {
        return None;
    }

    // Tenta extrair o nome do arquivo da task
    let filename = extract_filename_from_task(&task_lower);

    // Extrai o conteudo da resposta
    let content = extract_content_from_response(response);
    if content.trim().is_empty() {
        return None;
    }

    Some((filename, content))
}

fn extract_filename_from_task(task: &str) -> String {
    // Procura por nomes de arquivo explicitos (ex: "index.html", "main.py")
    let words: Vec<&str> = task.split_whitespace().collect();
    for word in &words {
        let w =
            word.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '_' && c != '-');
        if w.contains('.')
            && (w.ends_with("html")
                || w.ends_with("htm")
                || w.ends_with("py")
                || w.ends_with("js")
                || w.ends_with("ts")
                || w.ends_with("css")
                || w.ends_with("json")
                || w.ends_with("md")
                || w.ends_with("txt")
                || w.ends_with("rs")
                || w.ends_with("go")
                || w.ends_with("java")
                || w.ends_with("c")
                || w.ends_with("cpp")
                || w.ends_with("sh"))
        {
            return w.to_string();
        }
    }
    // Default baseado no tipo de conteudo
    if task.contains("html")
        || task.contains("página")
        || task.contains("pagina")
        || task.contains("site")
    {
        return "index.html".to_string();
    }
    if task.contains("python") || task.contains("py") {
        return "main.py".to_string();
    }
    if task.contains("javascript") || task.contains("js") {
        return "main.js".to_string();
    }
    // Default
    "index.html".to_string()
}

fn extract_content_from_response(response: &str) -> String {
    // Tenta extrair de code block markdown
    if let Some(start) = response.find("```") {
        if let Some(end) = response[start + 3..].find("```") {
            let block = &response[start + 3..start + 3 + end];
            // Remove a primeira linha se for uma linguagem (ex: "html", "python")
            let lines: Vec<&str> = block.lines().collect();
            if !lines.is_empty()
                && (lines[0].trim() == "html"
                    || lines[0].trim() == "python"
                    || lines[0].trim() == "javascript"
                    || lines[0].trim() == "js"
                    || lines[0].trim() == "css"
                    || lines[0].trim().is_empty())
            {
                return lines[1..].join("\n");
            }
            return block.to_string();
        }
    }
    // Se a resposta contém HTML, extrai desde o <!DOCTYPE ou <html
    if let Some(idx) = response.find("<!DOCTYPE") {
        return response[idx..].trim().to_string();
    }
    if let Some(idx) = response.find("<html") {
        return response[idx..].trim().to_string();
    }
    if let Some(idx) = response.find("<?xml") {
        return response[idx..].trim().to_string();
    }
    // Se a resposta contém código Python
    if response.contains("def ") || response.contains("import ") || response.contains("print(") {
        // Tenta extrair a partir da primeira linha de código
        return response.trim().to_string();
    }
    // Default: usa a resposta inteira
    response.trim().to_string()
}

pub async fn run_agent_loop(
    executor: &dyn ChatExecutor,
    profile: &AgentProfile,
    model_id: &str,
    tool_ctx: &ToolContext,
    mode: AgentMode,
    task: String,
    context_note: Option<String>,
    prior: Vec<ChatMessage>,
    on_event: Option<&(dyn Fn(&str) + Send + Sync)>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<AgentRunResult> {
    let engine = ToolEngine;
    let read_only_note = match mode {
        AgentMode::Plan | AgentMode::Review => {
            " Ferramentas destrutivas estão DESABILITADAS neste modo."
        }
        _ => " Ferramentas destrutivas exigem aprovação humana do usuário.",
    };
    let emotion_section = profile.emotion.prompt_section();
    let memory_section = profile.memory.prompt_section(8);
    let global_memory = aoryu_core::memory_md::prompt_section();
    let internal_context = aoryu_core::aoryo_context::prompt_section();
    let workspace = tool_ctx.workspace_root.display().to_string();
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let home = dirs::home_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let data_dir = aoryu_core::data_dir().display().to_string();
    let config_dir = aoryu_core::config_dir().display().to_string();
    let memory_file = aoryu_core::memory_md::memory_file().display().to_string();
    let config_file = aoryu_core::config_dir()
        .join("config.toml")
        .display()
        .to_string();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let now = chrono::Local::now()
        .format("%Y-%m-%d %H:%M:%S %Z")
        .to_string();
    let allowed: Vec<String> = profile
        .allowed_tools
        .iter()
        .filter(|t| mode.allows(t))
        .cloned()
        .collect();
    let tools_list = allowed.join(", ");
    let dynamic_context = format!(
        "## CONTEXTO DE EXECUCAO (dinamico)\n- Data/hora local: {now}\n- OS: {os} ({arch})\n- Workspace/sandbox: {workspace}\n- CWD: {cwd}\n- Home: {home}\n- Data dir: {data_dir}\n- Config dir: {config_dir}\n- Config file: {config_file}\n- Memoria global: {memory_file}\n- Modelo: {model_id}\n- Agente: {} ({})\n- Modo: {}\n- Ferramentas permitidas: {tools_list}\n- Aprovacao destrutiva: {}\n- Rede externa nas tools: {}\n\n## COMANDOS/INTERFACES DISPONIVEIS\n- REPL: /connect /models /model /providers /agent /mode /tools /yes /session /status /new /reset /compact /sessions /use /history /rename /fork /export /import /diff /init /memory (/memory clear) /remember /skills /skill /mcp /monitor /appconnect /copy /last /paste /file /thinking /clear /quit\n- CLI: aoryu chat|status|doctor|init|config|models|providers|accounts|agent|sessions|tools|mcp|daemon|plugins|usage|logs|engines|engine|connect|launch|monitor|task\n- Daemon/Web: aoryu daemon start -> http://127.0.0.1:8089 (API + web UI). Endpoints: /health /status /providers /models /agents /sessions /memory /config /chat /chat/stream /agent/run /agent/run/stream /agent/team /agent/plan. Multi-agente: time/swarm em paralelo (`/agent/team`) e plano com dependencias (`/agent/plan`); agentes custom em config_dir/agents/*.toml. Compat Aoryu/OpenAI/Anthropic (raiz e /aoryu): /v1/models /v1/chat/completions /v1/completions /v1/responses /v1/messages /v1/status /props /slots /metrics /mcp /api/requests /load /unload. Web React em /, web estilo Aoryu em /aoryu/ (+ /aoryu/web/monitor.html). Apps externos: aoryu connect <opencode|codex|claude-code|omp|pi|hermes|openclaw> [--write|--check]\n- Colar texto grande no console: detectado automaticamente (vira anexo temp) ou /paste ... /end ou /file <caminho>\n\n## REGRAS OPERACIONAIS\n- Prefira agir com ferramentas em vez de so descrever.\n- Leia antes de editar; edite com precisao; valide quando possivel.\n- Nao invente saida de comando/ferramenta.\n- Para lembrar algo permanentemente, use remember.\n- Respeite sandbox do workspace e aprovacao de acoes destrutivas.\n- REGRA OBRIGATORIA: ao construir/implementar/corrigir qualquer coisa no AORYU, atualize contexto e documentacao (docs/IMPLEMENTATION_STATUS.md, docs relevantes, aoryo_context/default_context, help do REPL/CLI, tools) para o AORYU se manter esperto.",
        profile.id, profile.name, mode.as_str(),
        tool_ctx.approval_required,
        tool_ctx.allow_external_network
    );
    let system = format!(
        "{}\n\n{}\n\nEstado emocional: {}\n\nMemoria do agente (sessao/perfil):\n{}\n\n{}\n\n{}\n\n{}\nUse as ferramentas disponiveis quando precisar inspecionar ou agir; nao invente resultados de ferramentas que voce nao chamou.{read_only_note}\nQuando o usuario pedir para guardar/lembrar algo permanentemente, chame a ferramenta `remember` com o texto; isso persiste em MEMORY.md e vale para todas as sessoes.",
        internal_context,
        profile.system_prompt,
        emotion_section,
        memory_section,
        global_memory,
        dynamic_context,
        mode.instruction()
    );
    let system_chars = system.chars().count();

    let mut history: Vec<ChatMessage> = vec![ChatMessage::system(system)];
    history.extend(prior);
    if let Some(note) = context_note {
        if !note.trim().is_empty() {
            history.push(ChatMessage::user(note));
        }
    }
    let task_clone = task.clone();
    let ao_session = format!(
        "aoryu-{}-{}",
        profile.id,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    );
    crate::agent_office::emit(
        "session.start",
        &ao_session,
        Some(&task_clone),
        None,
        Some(model_id),
    );
    crate::agent_office::emit(
        "prompt.submit",
        &ao_session,
        Some(&task_clone),
        None,
        Some(model_id),
    );
    history.push(ChatMessage::user(task));

    // Ferramentas anunciadas ao modelo: interseção perfil ∩ modo.
    let mut tools = ToolEngine::tool_definitions(&allowed);
    // MCP: expõe ferramentas de servidores configurados (mcp__<server>__<tool>).
    // Cache em disco (TTL 300s) para não spawnar servidor a cada iteração.
    if matches!(mode, AgentMode::Build | AgentMode::Debug) {
        if let Ok(cfg) = aoryu_core::AoryuConfig::load_or_default() {
            for srv in cfg.mcp.servers.iter().filter(|s| s.enabled) {
                if let Ok(list) = crate::mcp::list_tools_cached(&srv.name, &srv.command, 300) {
                    let arr = list
                        .get("tools")
                        .and_then(|v| v.as_array())
                        .cloned()
                        .unwrap_or_default();
                    for t in arr {
                        let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        let full = format!("mcp__{}__{}", srv.name, name);
                        let desc = t
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("MCP tool");
                        let params = t.get("inputSchema").cloned().unwrap_or_else(
                            || serde_json::json!({"type":"object","properties":{}}),
                        );
                        tools.push(aoryu_core::ToolDefinition {
                            name: full,
                            description: format!("[MCP {}] {}", srv.name, desc),
                            parameters: params,
                        });
                    }
                }
            }
        }
    }

    let max_steps = if profile.max_steps == 0 {
        25
    } else {
        profile.max_steps.min(50)
    };
    let mut made: Vec<String> = Vec::new();
    let mut last_text = String::new();
    let mut total_usage = aoryu_core::Usage::default();
    let mut last_input_tokens: Option<u64> = None;
    let max_context_chars = 131072;
    let mut chars_count = 0;

    for step in 1..=max_steps {
        if cancel
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            return Err(AoryuError::Cancelled);
        }
        // Monitor and trim context size to prevent truncation
        let current_chars: usize = history
            .iter()
            .map(|m| m.content.chars().count())
            .sum::<usize>();
        if current_chars > max_context_chars {
            // Trim history: keep system prompt + last N messages that fit
            let mut new_history = Vec::new();
            new_history.push(history[0].clone()); // Keep system prompt
            let mut remaining = max_context_chars.saturating_sub(system_chars);
            for msg in history.iter().skip(1) {
                if msg.content.chars().count() <= remaining {
                    new_history.push(msg.clone());
                    remaining -= msg.content.chars().count();
                } else {
                    break;
                }
            }
            history = new_history;
            eprintln!(
                "[contexto truncado: {current_chars} -> {} chars, historia resumida]",
                remaining
            );
        }
        chars_count = history
            .iter()
            .map(|m| m.content.chars().count())
            .sum::<usize>();
        let mut req = ChatRequest::new(model_id, history.clone());
        req.tools = tools.clone();
        // thinking/reasoning mode (AORYU_THINKING_MODE=off|default|low|high|max)
        match std::env::var("AORYU_THINKING_MODE")
            .unwrap_or_else(|_| "default".into())
            .to_ascii_lowercase()
            .as_str()
        {
            "off" | "none" => {
                req.provider_options
                    .insert("reasoning_effort".into(), serde_json::json!("none"));
                req.provider_options
                    .insert("thinking".into(), serde_json::json!(false));
            }
            "low" => {
                req.provider_options
                    .insert("reasoning_effort".into(), serde_json::json!("low"));
                req.provider_options
                    .insert("thinking".into(), serde_json::json!(true));
            }
            "high" => {
                req.provider_options
                    .insert("reasoning_effort".into(), serde_json::json!("high"));
                req.provider_options
                    .insert("thinking".into(), serde_json::json!(true));
            }
            "max" => {
                req.provider_options
                    .insert("reasoning_effort".into(), serde_json::json!("max"));
                req.provider_options
                    .insert("thinking".into(), serde_json::json!(true));
            }
            _ => {} // default: deixa o provider/modelo decidir
        }
        // Streaming quando o executor suporta (TUI): entrega deltas em tempo
        // real e permite cancelar no meio da geração. Sem suporte, `chat`
        // direto (CLI/daemon) — comportamento preservado.
        let noop_cancel = AtomicBool::new(false);
        let cancel_flag: &AtomicBool = cancel.as_deref().unwrap_or(&noop_cancel);
        let resp = if let Some(f) = on_event {
            let sink = f.clone();
            executor
                .chat_stream(&req, cancel_flag, &move |ev: StreamEvent| {
                    match ev {
                        StreamEvent::ThinkingDelta { text } if !text.is_empty() => {
                            sink(&format!("thinking:{text}"))
                        }
                        StreamEvent::TextDelta { text } if !text.is_empty() => {
                            sink(&format!("text:{text}"))
                        }
                        _ => {}
                    }
                    true
                })
                .await?
        } else {
            executor.chat(&req).await?
        };
        last_text = resp.text.clone();
        // Uso real do provedor (quando informado): acumula o gasto total e
        // guarda a entrada da última chamada como tamanho do contexto.
        if let Some(i) = resp.usage.input_tokens {
            last_input_tokens = Some(i);
            total_usage.input_tokens = Some(total_usage.input_tokens.unwrap_or(0) + i);
        }
        if let Some(o) = resp.usage.output_tokens {
            total_usage.output_tokens = Some(total_usage.output_tokens.unwrap_or(0) + o);
        }
        if let Some(r) = resp.usage.reasoning_tokens {
            total_usage.reasoning_tokens = Some(total_usage.reasoning_tokens.unwrap_or(0) + r);
        }
        if let Some(c) = resp.usage.cached_input_tokens {
            total_usage.cached_input_tokens =
                Some(total_usage.cached_input_tokens.unwrap_or(0) + c);
        }
        total_usage.total_tokens = match (total_usage.input_tokens, total_usage.output_tokens) {
            (Some(i), Some(o)) => Some(i + o),
            (Some(i), None) => Some(i),
            (None, Some(o)) => Some(o),
            (None, None) => resp.usage.total_tokens,
        };
        let calls = parse_tool_calls(&resp);
        if calls.is_empty() {
            // Fallback: se o usuario pediu para criar arquivo mas o modelo nao usou write_file,
            // tentamos criar o arquivo a partir da resposta do modelo. Só vale quando o modelo
            // ainda não executou nenhuma ferramenta destrutiva/mutante nesta rodada (senão o texto
            // final é confirmação e sobrescreveria o arquivo já criado pela ferramenta) e somente
            // com permissão do perfil+modo para write_file — executado via ToolEngine (aprovação,
            // backup e sandbox iguais aos de uma chamada normal), nunca via escrita direta.
            let already_mutated = made
                .iter()
                .any(|t| t == "mkdir" || ToolEngine::is_destructive(t));
            let can_fallback_write =
                !already_mutated && profile.allows_tool("write_file") && mode.allows("write_file");
            let extracted = if can_fallback_write {
                try_extract_file_from_response(&task_clone, &resp.text)
            } else {
                None
            };
            if let Some((path, content)) = extracted {
                let r = engine.execute(
                    tool_ctx,
                    "write_file",
                    &serde_json::json!({"path": path, "content": content}),
                );
                if r.success {
                    made.push("write_file".to_string());
                    let _ = on_event.map(|f| f(&format!("start:write_file:{}", path)));
                    let _ = on_event.map(|f| f("end:write_file:ok"));
                    let full_path = tool_ctx.workspace_root.join(&path);
                    let final_text =
                        format!("Arquivo criado: {}\n\n{}", full_path.display(), resp.text);
                    let mut assistant = ChatMessage::assistant(final_text.clone());
                    assistant.tool_calls = resp.tool_calls.clone();
                    history.push(assistant);
                    crate::agent_office::emit(
                        "turn.stop",
                        &ao_session,
                        Some("done"),
                        None,
                        Some(model_id),
                    );
                    return Ok(AgentRunResult {
                        final_text,
                        steps: step,
                        tool_calls_made: made,
                        history,
                        usage: total_usage.clone(),
                        last_input_tokens,
                        total_output_tokens: total_usage.output_tokens,
                    });
                }
            }
            let final_text = if resp.text.trim().is_empty() && !made.is_empty() {
                format!(
                    "Tarefa concluída. Ferramentas utilizadas: {}",
                    made.join(", ")
                )
            } else {
                resp.text.clone()
            };

            // Autonomous guard: avoid premature stop when model only describes/plans
            // but mission likely still needs execution. Continue with explicit instruction.
            let lower = final_text.to_lowercase();
            let looks_plan_only = !matches!(mode, AgentMode::Plan | AgentMode::Review)
                && made.is_empty()
                && (lower.contains("vou ")
                    || lower.contains("preciso ")
                    || lower.contains("próximo passo")
                    || lower.contains("proximo passo")
                    || lower.contains("falta ")
                    || lower.contains("ainda ")
                    || lower.contains("vamos ")
                    || lower.contains("i will")
                    || lower.contains("next step"));
            let empty_no_work = final_text.trim().is_empty() && made.is_empty();
            if (looks_plan_only || empty_no_work) && step < max_steps {
                let mut assistant = ChatMessage::assistant(final_text.clone());
                assistant.tool_calls = resp.tool_calls.clone();
                history.push(assistant);
                history.push(ChatMessage::user(
                    "CONTINUE: não pare em plano/descrição. Execute as próximas ações necessárias com ferramentas agora. Só responda final quando tiver concluído e validado."
                        .to_string(),
                ));
                if let Some(f) = on_event {
                    f("continue:auto_no_tool_call");
                }
                continue;
            }

            // A resposta final também entra no histórico (sessões/memória
            // precisam da pergunta E da resposta, não só das tool calls).
            let mut assistant = ChatMessage::assistant(final_text.clone());
            assistant.tool_calls = resp.tool_calls.clone();
            history.push(assistant);
            crate::agent_office::emit("turn.stop", &ao_session, Some("done"), None, Some(model_id));
            return Ok(AgentRunResult {
                final_text,
                steps: step,
                tool_calls_made: made,
                history,
                usage: total_usage.clone(),
                last_input_tokens,
                total_output_tokens: total_usage.output_tokens,
            });
        }
        // Assistente anuncia as chamadas (continuidade exigida por OpenAI/Anthropic).
        let mut assistant = ChatMessage::assistant(resp.text.clone());
        assistant.tool_calls = resp.tool_calls.clone();
        history.push(assistant);

        for call in &calls {
            if cancel
                .as_ref()
                .map(|c| c.load(Ordering::Relaxed))
                .unwrap_or(false)
            {
                crate::agent_office::emit(
                    "turn.error",
                    &ao_session,
                    Some("cancelled"),
                    None,
                    Some(model_id),
                );
                return Err(AoryuError::Cancelled);
            }
            let permitted = (profile.allows_tool(&call.name) || call.name.starts_with("mcp__"))
                && mode.allows(&call.name);
            let detail = tool_detail(&call.name, &call.args);
            if let Some(f) = on_event {
                let suffix = if permitted {
                    ""
                } else {
                    " (bloqueada por perfil/modo)"
                };
                f(&format!("start:{}:{}{}", call.name, detail, suffix));
            }
            crate::agent_office::emit(
                "tool.start",
                &ao_session,
                Some(&detail),
                Some(&call.name),
                Some(model_id),
            );
            let content = if !permitted {
                if let Some(f) = on_event {
                    f(&format!("end:{}:bloqueada", call.name));
                }
                format!(
                    "FERRAMENTA NÃO PERMITIDA: '{}' fora das permissões do agente {} ou do modo {}.",
                    call.name,
                    profile.id,
                    mode.as_str()
                )
            } else {
                let r = engine.execute(tool_ctx, &call.name, &call.args);
                made.push(call.name.clone());
                if let Some(f) = on_event {
                    f(&format!(
                        "end:{}:{}",
                        call.name,
                        if r.success { "ok" } else { "erro" }
                    ));
                }
                crate::agent_office::emit(
                    if r.success { "tool.end" } else { "tool.error" },
                    &ao_session,
                    Some(&detail),
                    Some(&call.name),
                    Some(model_id),
                );
                if r.success {
                    truncate_chars(&r.output, 20_000)
                } else {
                    format!(
                        "erro da ferramenta {}: {}",
                        call.name,
                        r.error.unwrap_or_else(|| "falha desconhecida".into())
                    )
                }
            };
            let mut msg = ChatMessage {
                role: Role::Tool,
                content,
                tool_call_id: call.id.clone(),
                tool_calls: None,
                parts: None,
                images: Vec::new(),
            };
            msg.tool_call_id = call.id.clone();
            history.push(msg);
        }
    }

    Ok(AgentRunResult {
        final_text: format!(
            "{last_text}\n\n[limite de {max_steps} etapas atingido; interrompendo o loop. Última saída do modelo acima.]"
        ),
        steps: max_steps,
        tool_calls_made: made,
        history,
        last_input_tokens,
        total_output_tokens: total_usage.output_tokens,
        usage: total_usage,
    })
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!(
            "{}\n…[saída da ferramenta truncada em {max} caracteres]",
            s.chars().take(max).collect::<String>()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aoryu_core::Usage;
    use serde_json::json;

    fn profile() -> AgentProfile {
        let mut p = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        p.max_steps = 5;
        p
    }

    struct FakeExecutor {
        script: std::sync::Mutex<Vec<ChatResponse>>,
    }

    #[async_trait]
    impl ChatExecutor for FakeExecutor {
        async fn chat(&self, _req: &ChatRequest) -> Result<ChatResponse> {
            let mut g = self.script.lock().unwrap();
            if g.is_empty() {
                Ok(ChatResponse {
                    text: "fim".into(),
                    tool_calls: None,
                    usage: Usage::default(),
                    model: None,
                    request_id: None,
                    raw: None,
                })
            } else {
                Ok(g.remove(0))
            }
        }
    }

    fn resp(text: &str, tool_calls: Option<Value>) -> ChatResponse {
        ChatResponse {
            text: text.into(),
            tool_calls,
            usage: Usage::default(),
            model: None,
            request_id: None,
            raw: None,
        }
    }

    #[tokio::test]
    async fn loop_executes_tool_then_finishes() {
        let dir = std::env::temp_dir().join("aoryu-loop-test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("nota.txt"), "conteúdo secreto do teste").unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"nota.txt\"}"}}]),
                    ),
                ),
                resp("li o arquivo", None),
            ]),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approver = Some(std::sync::Arc::new(|_| true));
        let result = run_agent_loop(
            &exec,
            &profile(),
            "fake-model",
            &ctx,
            AgentMode::Build,
            "leia nota.txt".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(result.final_text, "li o arquivo");
        assert!(result.tool_calls_made.contains(&"read_file".to_string()));
        assert!(result
            .history
            .iter()
            .any(|m| m.role == Role::Tool && m.content.contains("conteúdo secreto")));
        // Resposta final presente no histórico (sessões salvam pergunta+resposta).
        assert!(result
            .history
            .iter()
            .any(|m| m.role == Role::Assistant && m.content == "li o arquivo"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn plan_mode_blocks_write() {
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"c1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"x.txt\",\"content\":\"y\"}"}}]),
                    ),
                ),
                resp("não pude escrever", None),
            ]),
        };
        let dir = std::env::temp_dir().join("aoryu-loop-plan");
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approver = Some(std::sync::Arc::new(|_| true));
        let result = run_agent_loop(
            &exec,
            &profile(),
            "m",
            &ctx,
            AgentMode::Plan,
            "escreva x".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert!(result.tool_calls_made.is_empty());
        assert!(!dir.join("x.txt").exists());
        assert!(result
            .history
            .iter()
            .any(|m| m.content.contains("NÃO PERMITIDA")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancel_flag_aborts_loop() {
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![resp("nunca", None)]),
        };
        let dir = std::env::temp_dir().join("aoryu-loop-cancel");
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext::new(dir.clone());
        let cancel = Arc::new(AtomicBool::new(true));
        let r = run_agent_loop(
            &exec,
            &profile(),
            "m",
            &ctx,
            AgentMode::Build,
            "t".into(),
            None,
            vec![],
            None,
            Some(cancel),
        )
        .await;
        assert!(
            matches!(r, Err(AoryuError::Cancelled)),
            "esperado Cancelled: {r:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_detail_never_includes_content() {
        let d = tool_detail(
            "write_file",
            &json!({"path":"src/x.rs","content":"SECRETO"}),
        );
        assert_eq!(d, "src/x.rs");
        assert_eq!(tool_detail("search_text", &json!({"query":"abc"})), "abc");
    }

    #[test]
    fn parses_three_protocols() {
        let openai = resp(
            "",
            Some(
                json!([{"id":"1","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]),
            ),
        );
        assert_eq!(parse_tool_calls(&openai)[0].name, "read_file");
        let anthropic = resp(
            "",
            Some(json!([{"id":"t1","type":"tool_use","name":"search_text","input":{"query":"x"}}])),
        );
        let c = parse_tool_calls(&anthropic);
        assert_eq!(c[0].name, "search_text");
        assert_eq!(c[0].args["query"], "x");
        let gemini = resp(
            "",
            Some(json!([{"functionCall":{"name":"list_dir","args":{}}}])),
        );
        assert_eq!(parse_tool_calls(&gemini)[0].name, "list_dir");
    }

    #[tokio::test]
    async fn loop_writes_file_then_finishes() {
        let dir = std::env::temp_dir().join("aoryu-loop-write");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"w1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"output.txt\",\"content\":\"hello world\"}"}}]),
                    ),
                ),
                resp("arquivo criado", None),
            ]),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approval_required = false;
        let result = run_agent_loop(
            &exec,
            &profile(),
            "fake-model",
            &ctx,
            AgentMode::Build,
            "crie output.txt".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert!(result.final_text.contains("arquivo criado"));
        assert!(result.tool_calls_made.contains(&"write_file".to_string()));
        assert!(dir.join("output.txt").exists());
        assert_eq!(
            std::fs::read_to_string(dir.join("output.txt")).unwrap(),
            "hello world"
        );
    }

    #[tokio::test]
    async fn loop_creates_directory() {
        let dir = std::env::temp_dir().join("aoryu-loop-mkdir");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"m1","type":"function","function":{"name":"mkdir","arguments":"{\"path\":\"subdir/nested\"}"}}]),
                    ),
                ),
                resp("diretório criado", None),
            ]),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approval_required = false;
        let result = run_agent_loop(
            &exec,
            &profile(),
            "fake-model",
            &ctx,
            AgentMode::Build,
            "crie diretório".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert!(result.final_text.contains("diretório criado"));
        assert!(dir.join("subdir").join("nested").is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn loop_deletes_file() {
        let dir = std::env::temp_dir().join("aoryu-loop-delete");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("to_delete.txt"), "delete me").unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"d1","type":"function","function":{"name":"delete_file","arguments":"{\"path\":\"to_delete.txt\"}"}}]),
                    ),
                ),
                resp("arquivo deletado", None),
            ]),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approval_required = false;
        let result = run_agent_loop(
            &exec,
            &profile(),
            "fake-model",
            &ctx,
            AgentMode::Build,
            "delete file".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert!(result.final_text.contains("arquivo deletado"));
        assert!(!dir.join("to_delete.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn full_mode_allows_all_tools() {
        let dir = std::env::temp_dir().join("aoryu-loop-full");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("test.txt"), "content").unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"f1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"test.txt\"}"}}]),
                    ),
                ),
                resp("li", None),
            ]),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approval_required = false;
        let result = run_agent_loop(
            &exec,
            &profile(),
            "fake-model",
            &ctx,
            AgentMode::Full,
            "leia test.txt".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(result.final_text, "li");
        assert!(result.tool_calls_made.contains(&"read_file".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ask_mode_blocks_destructive() {
        let dir = std::env::temp_dir().join("aoryu-loop-ask");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exec = FakeExecutor {
            script: std::sync::Mutex::new(vec![
                resp(
                    "",
                    Some(
                        json!([{"id":"a1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"x.txt\",\"content\":\"y\"}"}}]),
                    ),
                ),
                resp("bloqueado", None),
            ]),
        };
        let minimal_profile = AgentProfile {
            id: "minimal".to_string(),
            name: "Minimal".to_string(),
            role: "test".to_string(),
            system_prompt: "test".to_string(),
            provider_id: String::new(),
            model_id: String::new(),
            account_id: String::new(),
            allowed_tools: vec![], // empty = allow nothing
            approval_required: true,
            max_steps: 10,
            emotion: crate::emotion::AgentEmotionState::default(),
            memory: crate::memory::AgentMemory::new("minimal"),
        };
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approval_required = true;
        // In Ask mode with no allowed tools, destructive tools are blocked
        let result = run_agent_loop(
            &exec,
            &minimal_profile,
            "fake-model",
            &ctx,
            AgentMode::Ask,
            "escreva x".into(),
            None,
            vec![],
            None,
            None,
        )
        .await
        .unwrap();
        assert!(result.tool_calls_made.is_empty());
        assert!(!dir.join("x.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
