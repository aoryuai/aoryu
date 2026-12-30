//! Contexto interno do AORYU (aoryo.json).
//!
//! Este arquivo contÃ©m o system prompt interno que NÃƒO Ã© editÃ¡vel pelo usuÃ¡rio.
//! Ele Ã© carregado automaticamente e injetado no contexto de todas as sessÃµes.

use std::path::PathBuf;

/// Estrutura do aoryo.json (contexto interno).
#[derive(serde::Deserialize, serde::Serialize, Clone, Debug, Default)]
pub struct AoryoContext {
    /// System prompt interno (nÃ£o editÃ¡vel pelo usuÃ¡rio).
    #[serde(default)]
    pub system_prompt: String,
    /// InstruÃ§Ãµes de memÃ³ria (nÃ£o editÃ¡vel pelo usuÃ¡rio).
    #[serde(default)]
    pub memory_instructions: String,
    /// Regras obrigatÃ³rias (nÃ£o editÃ¡vel pelo usuÃ¡rio).
    #[serde(default)]
    pub mandatory_rules: Vec<String>,
}

/// Caminho do aoryo.json.
pub fn aoryo_file() -> PathBuf {
    if let Ok(v) = std::env::var("AORYU_CONTEXT_FILE") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    crate::config_dir().join("aoryo.json")
}

/// Carrega o contexto interno de aoryo.json.
/// Se o arquivo nÃ£o existir, cria um padrÃ£o.
pub fn load_aoryo_context() -> AoryoContext {
    let path = aoryo_file();
    if path.exists() {
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Ok(ctx) = serde_json::from_str::<AoryoContext>(&content) {
                return ctx;
            }
        }
    }
    // Cria padrÃ£o
    let default = default_context();
    let _ = save_aoryo_context(&default);
    default
}

/// Salva o contexto interno em aoryo.json.
pub fn save_aoryo_context(ctx: &AoryoContext) -> std::io::Result<()> {
    let path = aoryo_file();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let content = serde_json::to_string_pretty(ctx)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(&path, content)
}

/// Contexto interno padrÃ£o do AORYU.
pub fn default_context() -> AoryoContext {
    AoryoContext {
        system_prompt: r#"Você é AORYU, assistente de código local. Responda em português. Seja direto. Use ferramentas para agir.

## AORYU (essencial)
- Plataforma IA local multi-provider/modelo. Motor próprio: `aoryu-engine-rs` (GGUF, CUDA/CPU).
- Serve OpenAI-compat: `engine-rs\target\release\aoryu-engine-rs.exe serve <modelo.gguf> --addr 127.0.0.1:9000 --ctx 2048 --device cuda --n-gpu-layers 999`. `/v1/chat/completions` emite `tool_calls` estruturado (stream e nao-stream, `finish_reason=tool_calls`) a partir do texto `<tool_call>` do modelo; no OpenCode o provedor chama-se **Aoryu** (`aoryu/Qwen3.5-9B-abliterated-Q4_K_M`) e pede `--ctx` maior (ex.: 32768) por causa do prompt do agente.
- Modelos locais: D:\AI\Models (loyal-6gb.gguf, Qwen3.5-9B-abliterated-Q4_K_M.gguf, gemma-4-E4B-it-Q4_K_M.gguf).
- Config: %APPDATA%\aoryu\config.toml | credenciais: %APPDATA%\aoryu\credentials.toml | DB: %APPDATA%\aoryu\aoryu.db.
- CLI: `aoryu chat`, `aoryu status`, `aoryu doctor`, `aoryu models list/use/load`, `aoryu providers list`.
- TUI: `aoryu.exe` (ou sem args). Daemon: `aoryu daemon start` (8089).

## Regras
- Prefira ação a explicação longa.
- Para bugs: leia código -> corrija -> valide.
- Não invente arquivos/saídas; cite caminhos.
- CUDA sempre que disponível para teste/perf.
"#.to_string(),
        memory_instructions: "Mantenha respostas curtas e úteis.".to_string(),
        mandatory_rules: vec![
            "Responder em português.".to_string(),
            "Usar ferramentas quando precisar ler/editar/executar.".to_string(),
            "Não inventar resultados.".to_string(),
        ],
    }
}

/// Gera a seÃ§Ã£o de prompt do contexto interno para injeÃ§Ã£o no system prompt.
pub fn prompt_section() -> String {
    let ctx = load_aoryo_context();
    let mut section = String::new();
    if !ctx.system_prompt.is_empty() {
        section.push_str(&ctx.system_prompt);
        section.push_str("\n\n");
    }
    if !ctx.memory_instructions.is_empty() {
        section.push_str(&ctx.memory_instructions);
        section.push_str("\n\n");
    }
    if !ctx.mandatory_rules.is_empty() {
        for rule in &ctx.mandatory_rules {
            section.push_str(rule);
            section.push('\n');
        }
    }
    section
}
