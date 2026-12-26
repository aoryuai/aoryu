//! AORYU AI â€” CLI principal.
//!
//! `aoryu` abre a TUI. Subcomandos: init, doctor, status, config, logs,
//! providers, accounts, models, catalog, agent, daemon, chat.

use anyhow::{Context, Result};
use aoryu_agent::agents::AgentRegistry;
use aoryu_agent::r#loop::{run_agent_loop, AgentMode, ChatExecutor};
use aoryu_agent::orchestrator::Orchestrator;
use aoryu_agent::tools::{ToolContext, ToolEngine};
use aoryu_core::{session, sysinfo, AoryuConfig, ChatMessage, ChatRequest, ProviderInstance, Role};
use aoryu_providers::catalog::{ModelCatalog, ModelQuery};
use aoryu_providers::credentials::CredentialManager;
use aoryu_providers::gateway::ApiGateway;
use aoryu_providers::registry::ProviderRegistry;
use aoryu_providers::router::{ModelRouter, UsageTracker};
use aoryu_runtime::manager::RuntimeManager;
use clap::{Parser, Subcommand};
use std::io::{BufRead, Write};
use std::sync::Arc;

mod tui_runner;

#[derive(Parser, Debug)]
#[command(
    name = "aoryu",
    version,
    about = "AORYU AI â€” THE BLUE DRAGON ENGINE Â· One engine. Every model. Every provider. Total control.",
    long_about = "Plataforma autÃ´noma de IA multi-provider/multi-modelo com agentes, runtimes locais e TUI animada. Execute `aoryu` para abrir a interface."
)]
struct Cli {
    /// Modo nÃ£o-interativo: executa um prompt direto (equivalente a `aoryu chat`).
    #[arg(short, long, global = true)]
    prompt: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inicializa diretÃ³rios e configuraÃ§Ã£o padrÃ£o.
    Init,
    /// DiagnÃ³stico do ambiente (Rust, rede, runtimes, GPU).
    Doctor,
    /// Estado geral do AORYU.
    Status,
    /// Mostra/edita a configuraÃ§Ã£o.
    Config {
        /// Define chave=valor (ex.: models.default_model=gpt-4o).
        #[arg(long)]
        set: Option<String>,
    },
    /// Mostra logs recentes.
    Logs {
        #[arg(long, default_value_t = 50)]
        lines: usize,
    },
    /// Chat direto com um modelo (requer provedor conectado).
    Chat {
        /// Mensagem do usuÃ¡rio.
        /// Mensagem do usuário (omite para entrar no modo interativo / REPL).
        message: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        /// Modelo. PadrÃ£o: configurado.
        #[arg(long)]
        model: Option<String>,
        /// Streaming de tokens.
        #[arg(long)]
        stream: bool,
        /// SessÃ£o persistida (cria se nÃ£o existir; retoma o histÃ³rico).
        #[arg(long)]
        session: Option<String>,
        /// Limite aproximado de caracteres do histÃ³rico enviado (compactaÃ§Ã£o).
        #[arg(long)]
        max_context_chars: Option<usize>,
        /// Modo agente com ferramentas (plan | build | debug | review).
        /// Quando definido, o chat roda o loop de agente com ferramentas.
        #[arg(long)]
        mode: Option<String>,
        /// Atalho para --mode build (habilita ferramentas).
        #[arg(long)]
        tools: bool,
        /// Perfil de agente a usar no modo com ferramentas (padrÃ£o: developer).
        #[arg(long, default_value = "developer")]
        agent: String,
        /// Aprova automaticamente aÃ§Ãµes destrutivas (consentimento explÃ­cito).
        #[arg(long)]
        yes: bool,
        /// Raiz do workspace/sandbox (padrÃ£o: diretÃ³rio atual).
        #[arg(long)]
        workspace: Option<String>,
    },
    /// Gerenciamento de provedores.
    Providers {
        #[command(subcommand)]
        action: ProvidersAction,
    },
    /// Gerenciamento de contas/credenciais.
    Accounts {
        #[command(subcommand)]
        action: AccountsAction,
    },
    /// Gerenciamento de modelos.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// CatÃ¡logo universal de modelos.
    Catalog {
        #[command(subcommand)]
        action: CatalogAction,
    },
    /// Agentes.
    Agent {
        #[command(subcommand)]
        action: AgentAction,
    },
    /// Daemon local.
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// Ferramentas do coding agent (uso direto para inspeÃ§Ã£o).
    Tools {
        #[command(subcommand)]
        action: ToolsAction,
    },
    /// SessÃµes de conversa persistidas (Â§18).
    Sessions {
        #[command(subcommand)]
        action: SessionsAction,
    },
    /// Telemetria de uso (tokens, custo estimado, latÃªncia).
    Usage,
    /// Manifesto de plugins (Â§24).
    Plugins {
        #[command(subcommand)]
        action: PluginsAction,
    },
    /// Cliente MCP via stdio (Â§17).
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Motores locais (llama.cpp, RustingStrata): instalar/localizar.
    Engines {
        #[command(subcommand)]
        action: EnginesAction,
    },
    /// Motor nativo do AORYU (aoryu-engine): gera texto de GGUF sem llama.cpp.
    Engine {
        #[command(subcommand)]
        action: EngineAction,
    },
}

#[derive(Subcommand, Debug)]
enum EngineAction {
    /// Mostra arquitetura, metadados e tipos de tensor do GGUF.
    Info { model: String },
    /// Lista dispositivos detectados (CPU, CUDA, Vulkan) e tetos de recursos.
    Devices,
    /// Gera texto com o motor nativo (CPU; Qwen2/Llama; Q4_K/Q6_K/F16/F32).
    Run {
        /// Caminho do arquivo .gguf.
        model: String,
        /// Mensagem/prompt do usuÃ¡rio.
        #[arg(long, short = 'm')]
        message: String,
        /// System prompt (formataÃ§Ã£o ChatML).
        #[arg(long)]
        system: Option<String>,
        /// MÃ¡ximo de tokens gerados.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Contexto mÃ¡ximo (tokens).
        #[arg(long, default_value_t = 1024)]
        ctx: usize,
        /// Temperatura (0 = greedy).
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// Top-p da amostragem.
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Semente da amostragem.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// ContinuaÃ§Ã£o crua (sem template de chat).
        #[arg(long)]
        raw: bool,
        /// Threads de CPU (padrÃ£o: nÃºcleos disponÃ­veis).
        #[arg(long)]
        threads: Option<usize>,
        /// Dispositivo: auto (padrao; CUDA se couber no teto de VRAM) | cpu | cuda | vulkan.
        #[arg(long, default_value = "auto")]
        device: String,
    },
}

#[derive(Subcommand, Debug)]
enum EnginesAction {
    /// Instala o llama-server oficial (llama.cpp) em data/engines/llama.cpp.
    Install {
        /// Motor: llama (padrÃ£o) | strata.
        #[arg(default_value = "llama")]
        engine: String,
        /// Backend do build: auto (padrÃ£o) | cuda | vulkan | hip | cpu.
        #[arg(long)]
        backend: Option<String>,
    },
    /// Mostra onde cada motor foi encontrado.
    Path,
}

#[derive(Subcommand, Debug)]
enum ProvidersAction {
    /// Lista provedores do registry.
    List {
        #[arg(long)]
        connected: bool,
    },
    /// CatÃ¡logo completo de provedores conhecidos.
    Catalog,
    /// Busca no catÃ¡logo.
    Search { query: String },
    /// Adiciona uma instÃ¢ncia/conta de provedor (interativo ou via flags).
    Add {
        /// ID do provedor no catÃ¡logo (ou "custom").
        provider: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        region: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Nome da variÃ¡vel de ambiente com a chave (preferÃ­vel a --api-key).
        #[arg(long)]
        env_var: Option<String>,
        #[arg(long)]
        instance: Option<String>,
    },
    /// Conecta um provedor (alias de `add` com teste de conexÃ£o ao final).
    Connect {
        /// ID do provedor no catÃ¡logo (ou "custom").
        provider: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        region: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Nome da variÃ¡vel de ambiente com a chave.
        #[arg(long)]
        env_var: Option<String>,
        #[arg(long)]
        instance: Option<String>,
    },
    /// Testa a conexÃ£o de uma conta/instÃ¢ncia.
    Test {
        /// Instance ID ou provider ID.
        target: String,
    },
    /// Atualiza o catÃ¡logo de provedores (models.dev).
    Refresh,
    /// Detalhes de um provedor.
    Info { provider: String },
    /// Status das contas configuradas.
    Status,
    /// Desabilita uma instÃ¢ncia.
    Disconnect { target: String },
    /// Remove uma instÃ¢ncia e sua credencial.
    Remove { target: String },
}

#[derive(Subcommand, Debug)]
enum AccountsAction {
    /// Lista contas configuradas.
    List,
    /// Adiciona conta a um provedor.
    Add {
        provider: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        env_var: Option<String>,
        #[arg(long)]
        instance: Option<String>,
    },
    /// Testa uma conta.
    Test { account: String },
    /// Define conta padrÃ£o.
    SetDefault { account: String },
    /// Remove uma conta.
    Remove { account: String },
}

#[derive(Subcommand, Debug)]
enum ModelsAction {
    /// Lista modelos do catÃ¡logo local.
    List {
        #[arg(long)]
        local: bool,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Busca modelos.
    Search {
        query: String,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        vision: bool,
        #[arg(long)]
        tools: bool,
        #[arg(long)]
        local: bool,
        #[arg(long)]
        free: bool,
        #[arg(long)]
        context_min: Option<u64>,
        #[arg(long)]
        max_price: Option<f64>,
    },
    /// Detecta runtimes locais e varre diretÃ³rios de modelos.
    Scan,
    /// Atualiza o catÃ¡logo (models.dev + OpenRouter).
    Refresh {
        #[arg(long)]
        all: bool,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Detalhes de um modelo.
    Inspect { model: String },
    /// Compara dois modelos.
    Compare { a: String, b: String },
    /// Define o modelo padrÃ£o (formato provedor/modelo ou sÃ³ modelo).
    Use { model: String },
    /// Status dos runtimes locais.
    Status,
    /// Carrega modelo local via llama.cpp (background por padrÃ£o).
    Load {
        model: String,
        #[arg(long)]
        foreground: bool,
        /// Executa em segundo plano (padrÃ£o; mantido para compatibilidade com o prompt).
        #[arg(long)]
        background: bool,
        #[arg(long)]
        port: Option<u16>,
        /// Camadas na GPU (-ngl). Ex.: 99 = tudo na GPU (se couber).
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Calcula -ngl pelo orÃ§amento de VRAM (metadados GGUF + tetos de [resources]).
        #[arg(long)]
        auto_fit: bool,
        /// Tamanho do contexto (-c), em tokens.
        #[arg(long)]
        ctx_size: Option<u32>,
        /// Threads de CPU (-t).
        #[arg(long)]
        threads: Option<usize>,
        /// SequÃªncias paralelas (-np) para requisiÃ§Ãµes concorrentes.
        #[arg(long)]
        parallel: Option<u32>,
        /// Motor: llama (padrÃ£o) | strata (RustingStrata serve).
        #[arg(long, default_value = "llama")]
        engine: String,
        /// Backend: auto (padrÃ£o) | cuda | vulkan | hip | cpu. Auto escolhe CUDA em RTX 2060+ e Vulkan nas demais GPUs.
        #[arg(long)]
        backend: Option<String>,
        /// Dispositivos do llama.cpp (ex.: Vulkan0, CUDA0) via --device.
        #[arg(long)]
        device: Option<String>,
        /// Tipo do KV cache (-ctk/-ctv). PadrÃ£o: [resources] kv_cache_type.
        #[arg(long)]
        kv_type: Option<String>,
        /// Flash Attention: auto | on | off (-fa).
        #[arg(long)]
        flash_attn: Option<String>,
        /// Modo de carga do llama.cpp: auto|mmap|mlock|mmap+mlock|none (-lm).
        #[arg(long)]
        load_mode: Option<String>,
        /// Batch fÃ­sico (-ub).
        #[arg(long)]
        ubatch_size: Option<u32>,
        /// Cache de prompts em MiB (-cram). PadrÃ£o: [resources] prompt_cache_ram_mb.
        #[arg(long)]
        cache_ram_mb: Option<i64>,
        /// Modelo draft para decoding especulativo (--spec-draft-model).
        #[arg(long)]
        draft_model: Option<String>,
        /// MoE: mantÃ©m os experts no CPU/RAM (llama.cpp: -cmoe), liberando VRAM para atenÃ§Ã£o/camadas densas.
        #[arg(long)]
        cpu_moe: bool,
        /// MoE: mantÃ©m os experts das primeiras N camadas no CPU/RAM (llama.cpp: --n-cpu-moe).
        #[arg(long)]
        n_cpu_moe: Option<u32>,
        /// MoE: cache na GPU para experts mantidos em RAM, em MiB (llama.cpp: --moe-cache-mib).
        #[arg(long)]
        moe_cache_mib: Option<u32>,
        /// RAM livre mÃ­nima em MB (Strata: --ram-margin). PadrÃ£o: derivada de [resources] max_ram_percent.
        #[arg(long)]
        ram_margin: Option<u64>,
        /// Teto absoluto de RAM em MB (Strata: --max-ram). Sobrescreve a margem.
        #[arg(long)]
        max_ram: Option<u64>,
        /// Descarrega o modelo apÃ³s N segundos ocioso (Strata: --auto-unload).
        #[arg(long)]
        auto_unload: Option<u64>,
        /// Caminho explÃ­cito do llama-server (vence PATH/instalaÃ§Ã£o automÃ¡tica).
        #[arg(long)]
        llama_server: Option<std::path::PathBuf>,
        /// NÃ£o baixar llama.cpp automaticamente se o llama-server nÃ£o for encontrado.
        #[arg(long)]
        no_install: bool,
        /// Ignora os tetos de recursos (uso explÃ­cito e ciente).
        #[arg(long)]
        force: bool,
        /// Argumentos extras crus ao servidor (repetÃ­vel).
        #[arg(long = "extra")]
        extra_args: Vec<String>,
    },
    /// Baixa um GGUF do Hugging Face para o diretÃ³rio de modelos local.
    Download {
        /// RepositÃ³rio user/repo com quant opcional (ex.: Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M).
        repo: String,
        /// Arquivo especÃ­fico no repositÃ³rio (prioridade sobre a quant).
        #[arg(long)]
        file: Option<String>,
    },
    /// Descarrega um processo gerenciado.
    Unload { id: String },
    /// Reinicia um processo gerenciado (mesmo comando registrado).
    Restart { id: String },
    /// Descarrega todos os processos gerenciados.
    StopAll,
}

#[derive(Subcommand, Debug)]
enum CatalogAction {
    /// Atualiza o catÃ¡logo.
    Refresh {
        #[arg(long)]
        all: bool,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Busca no catÃ¡logo.
    Search { query: String },
    /// EstatÃ­sticas do catÃ¡logo.
    Stats,
}

#[derive(Subcommand, Debug)]
enum AgentAction {
    /// Lista os agentes.
    List,
    /// Cria um perfil de agente (interativo mÃ­nimo via flags).
    Create {
        #[arg(long)]
        id: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
    },
    /// Executa uma tarefa com um agente (uso Ãºnico ou loop com ferramentas).
    Run {
        /// ID do agente.
        agent: String,
        /// Tarefa.
        task: String,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Loop autÃ´nomo com ferramentas (respeita allowed_tools do perfil).
        #[arg(long)]
        tools: bool,
        /// Modo: plan | build | debug | review (implica --tools).
        #[arg(long)]
        mode: Option<String>,
        /// Aprova aÃ§Ãµes destrutivas sem perguntar (uso explÃ­cito e ciente).
        #[arg(long)]
        yes: bool,
        /// Raiz do workspace (sandbox das ferramentas). PadrÃ£o: diretÃ³rio atual.
        #[arg(long)]
        workspace: Option<String>,
        /// SessÃ£o persistida para retomar/salvar o histÃ³rico.
        #[arg(long)]
        session: Option<String>,
    },
    /// Executa o plano padrÃ£o multi-agente (sequencial por dependÃªncias).
    RunPlan {
        /// Objetivo.
        goal: String,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        workspace: Option<String>,
    },
    /// Para processos gerenciados (agentes em background via daemon).
    Stop,
    /// Status dos agentes e plano padrÃ£o.
    Status,
    /// Configura provedor/modelo de um agente.
    Config {
        agent: String,
        target: String,
    },
}

#[derive(Subcommand, Debug)]
enum DaemonAction {
    /// Inicia o daemon (foreground; use Start-Process no Windows para background).
    Start,
    /// Para o daemon via PID file.
    Stop,
    /// Reinicia (para + inicia).
    Restart,
    /// Status do daemon.
    Status,
}

#[derive(Subcommand, Debug)]
enum ToolsAction {
    /// Lista as ferramentas disponÃ­veis.
    List,
    /// Lista diretÃ³rio do workspace.
    ListDir {
        #[arg(default_value = ".")]
        path: String,
    },
    /// LÃª um arquivo do workspace.
    Read { path: String },
    /// Busca texto no workspace.
    Search { query: String },
    /// git status.
    GitStatus,
    /// git diff.
    GitDiff,
    /// git add (stage files).
    GitAdd { paths: String },
    /// git commit.
    GitCommit { message: String },
    /// git branch (list or create).
    GitBranch { name: Option<String> },
    /// git log (recent commits).
    GitLog { count: Option<usize> },
    /// git stash (push/pop/apply).
    GitStash { action: String },
    /// Desfaz write/patch restaurando o backup `.aoryu-bak`.
    Undo { path: String },
    /// GET HTTP/HTTPS direto (invocaÃ§Ã£o explÃ­cita do usuÃ¡rio).
    HttpGet { url: String },
}

#[derive(Subcommand, Debug)]
enum SessionsAction {
    /// Lista sessÃµes salvas.
    List,
    /// Cria uma sessÃ£o vazia e imprime o id.
    New {
        #[arg(long, default_value = "Nova sessÃ£o")]
        title: String,
    },
    /// Mostra mensagens de uma sessÃ£o (id ou tÃ­tulo).
    Show { id: String },
    /// Apaga uma sessÃ£o (id ou tÃ­tulo).
    Delete { id: String },
}

#[derive(Subcommand, Debug)]
enum PluginsAction {
    /// Lista manifestos vÃ¡lidos encontrados.
    List,
    /// Valida um manifesto TOML de plugin.
    Validate { path: String },
}

#[derive(Subcommand, Debug)]
enum McpAction {
    /// Lista ferramentas de um servidor MCP (stdio).
    Tools {
        /// Comando do servidor (ex.: "npx -y server-mcp").
        #[arg(long)]
        server: String,
    },
    /// Chama uma ferramenta MCP.
    Call {
        #[arg(long)]
        server: String,
        #[arg(long)]
        tool: String,
        /// Argumentos JSON.
        #[arg(long, default_value = "{}")]
        args: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    // `aoryu providers list | head` nÃ£o deve panicar com broken pipe.
    reset_sigpipe();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    // -p/--prompt direto
    if let Some(p) = cli.prompt.clone() {
        return cmd_chat(p, None, None, false, None, None, None, false, "developer".to_string(), false, None).await;
    }

    match cli.command {
        None => cmd_tui().await,
        Some(Command::Init) => cmd_init(),
        Some(Command::Doctor) => cmd_doctor().await,
        Some(Command::Status) => cmd_status().await,
        Some(Command::Config { set }) => cmd_config(set),
        Some(Command::Logs { lines }) => cmd_logs(lines),
        Some(Command::Chat { message, provider, model, stream, session, max_context_chars, mode, tools, agent, yes, workspace }) => {
            match message {
                Some(msg) => cmd_chat(msg, provider, model, stream, session, max_context_chars, mode, tools, agent, yes, workspace).await,
                None => cmd_repl(provider, model, session, mode, tools, agent, yes, workspace).await,
            }
        }
        Some(Command::Providers { action }) => cmd_providers(action).await,
        Some(Command::Accounts { action }) => cmd_accounts(action).await,
        Some(Command::Models { action }) => cmd_models(action).await,
        Some(Command::Catalog { action }) => cmd_catalog(action).await,
        Some(Command::Agent { action }) => cmd_agent(action).await,
        Some(Command::Daemon { action }) => cmd_daemon(action).await,
        Some(Command::Tools { action }) => cmd_tools(action),
        Some(Command::Sessions { action }) => cmd_sessions(action),
        Some(Command::Usage) => cmd_usage(),
        Some(Command::Plugins { action }) => cmd_plugins(action),
        Some(Command::Mcp { action }) => cmd_mcp(action),
        Some(Command::Engines { action }) => cmd_engines(action).await,
        Some(Command::Engine { action }) => cmd_engine(action),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_config() -> Result<AoryuConfig> {
    AoryuConfig::load_or_default().map_err(anyhow::Error::from)
}

/// RaÃ­zes `provider-registry/` encontradas a partir do cwd e do executÃ¡vel
/// (para `target\debug\aoryu.exe` achar `<repo>/provider-registry` de
/// qualquer terminal). Carregamento recursivo por categoria, sem recompilar.
fn provider_registry_roots() -> Vec<std::path::PathBuf> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    let mut push = |p: std::path::PathBuf| {
        if p.is_dir() && !roots.contains(&p) {
            roots.push(p);
        }
    };
    push(std::path::PathBuf::from("provider-registry"));
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..3 {
            match cur {
                Some(d) => {
                    push(d.join("provider-registry"));
                    cur = d.parent().map(|p| p.to_path_buf());
                }
                None => break,
            }
        }
    }
    roots
}

fn load_registry() -> ProviderRegistry {
    let mut reg = ProviderRegistry::builtin();
    // Customizados do usuÃ¡rio (config) + packs profissionais do repo
    // (provider-registry/{official,gateways,local,specialized,custom}/**),
    // sem recompilar â€” Â§2/Â§7.4 do prompt mestre. Arquivos do repo vencem o
    // builtin pelo mesmo id; invÃ¡lidos viram aviso em stderr (nunca somem).
    let report = reg.load_dir_recursive(&aoryu_core::config_dir().join("providers"));
    for e in &report.errors {
        eprintln!("aviso: provider invÃ¡lido (config): {e}");
    }
    for root in provider_registry_roots() {
        let report = reg.load_dir_recursive(&root);
        for e in &report.errors {
            eprintln!("aviso: provider invÃ¡lido: {e}");
        }
    }
    reg
}

async fn load_catalog() -> ModelCatalog {
    let mut cat = ModelCatalog::new();
    let _ = cat.load_cache();
    cat
}

fn copy_to_clipboard(text: &str) -> Result<()> {
    #[cfg(windows)]
    {
        use std::process::Stdio;
        // Prefer clip.exe (always present). Fallback to Set-Clipboard.
        let mut child = std::process::Command::new("cmd")
            .args(["/C", "clip"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("não foi possível executar clip.exe")?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin.write_all(text.as_bytes()).context("falha ao escrever no clipboard")?;
        }
        let status = child.wait()?;
        if status.success() { return Ok(()); }
        // fallback
        let ps = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        if let Ok(mut child) = ps {
            if let Some(mut stdin) = child.stdin.take() {
                use std::io::Write;
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            return Ok(());
        }
        return Err(anyhow::anyhow!("clip.exe falhou"));
    }
    #[cfg(not(windows))]
    {
        use std::process::Stdio;
        for (cmd, args) in [("wl-copy", vec![]), ("xclip", vec!["-selection","clipboard"]), ("pbcopy", vec![])] {
            if let Ok(mut child) = std::process::Command::new(cmd).args(&args).stdin(Stdio::piped()).spawn() {
                if let Some(mut stdin) = child.stdin.take() { use std::io::Write; let _ = stdin.write_all(text.as_bytes()); }
                let _ = child.wait();
                return Ok(());
            }
        }
        Err(anyhow::anyhow!("nenhum utilitário de clipboard encontrado (wl-copy/xclip/pbcopy)"))
    }
}

fn workspace_root() -> std::path::PathBuf {
    std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
}

fn prompt_line(label: &str) -> String {
    print!("{label}");
    let _ = std::io::stdout().flush();
    let mut s = String::new();
    let _ = std::io::stdin().lock().read_line(&mut s);
    s.trim().to_string()
}

fn mask_fingerprint(fp: &Option<String>) -> String {
    fp.clone().map(|f| format!("â€¦{f}")).unwrap_or_else(|| "â€”".to_string())
}

// ---------------------------------------------------------------------------
// Sistema
// ---------------------------------------------------------------------------

fn cmd_init() -> Result<()> {
    aoryu_core::ensure_dirs()?;
    let cfg = load_config()?;
    cfg.save()?;
    // Create .aoryu project directory
    let project_aoryu = std::env::current_dir().unwrap_or_default().join(".aoryu");
    let _ = std::fs::create_dir_all(&project_aoryu);
    let _ = std::fs::create_dir_all(project_aoryu.join("agents"));
    let _ = std::fs::create_dir_all(project_aoryu.join("skills"));
    let _ = std::fs::create_dir_all(project_aoryu.join("sessions"));
    println!(" pasta do projeto: {:?}", project_aoryu);
    println!("  agents: {:?}", project_aoryu.join("agents"));
    println!("  skills: {:?}", project_aoryu.join("skills"));
    println!("  sessions: {:?}", project_aoryu.join("sessions"));
    let cfg = load_config()?;
    cfg.save()?;
    Ok(())
}

async fn cmd_doctor() -> Result<()> {
    println!("AORYU AI â€” DOCTOR\n");
    let sys = sysinfo::collect();
    println!("Sistema: {} ({})", sys.os, sys.arch);
    println!("CPU: {} â€” {} nÃºcleos", sys.cpu_name, sys.cpu_cores);
    println!("RAM: {}", sys.ram_label());
    println!("GPU: {} (VRAM {})", sys.gpu_name.clone().unwrap_or_else(|| "nÃ£o detectada".into()), sys.vram_label());
    println!("Rust: {}", std::env::var("RUSTC_VERSION").unwrap_or_else(|_| "n/a (binÃ¡rio compilado)".into()));

    let cfg = load_config()?;
    println!("\nConfig: {:?}", AoryuConfig::config_path());
    println!("Contas configuradas: {}", cfg.providers.instances.len());

    // Rede: models.dev
    println!("\nVerificando rede (models.dev)â€¦");
    match reqwest::Client::new().get("https://models.dev/api.json?type=all").send().await {
        Ok(r) if r.status().is_success() => println!("  models.dev: OK"),
        Ok(r) => println!("  models.dev: HTTP {}", r.status()),
        Err(e) => println!("  models.dev: FALHOU ({e})"),
    }

    // Runtimes locais
    println!("\nRuntimes locais:");
    let mgr = RuntimeManager::new(cfg.clone());
    let detected = mgr.detect().await;
    if detected.is_empty() {
        println!("  nenhum runtime respondendo em localhost (Ollama :11434, llama.cpp :8080, LM Studio :1234, vLLM :8000)");
        println!("  instale Ollama ou llama.cpp e rode `aoryu models scan` novamente.");
    } else {
        for r in &detected {
            println!("  {} {} â€” {} modelos", r.kind, r.base_url, r.models.len());
        }
    }
    println!("\nDoctor concluÃ­do.");
    Ok(())
}

async fn cmd_status() -> Result<()> {
    let cfg = load_config()?;
    let reg = load_registry();
    let catalog = load_catalog().await;
    let stats = catalog.stats();
    let sys = sysinfo::collect();

    println!("AORYU AI â€” STATUS");
    println!("  ENGINE          ONLINE (v{})", aoryu_core::VERSION);
    println!("  PROVIDERS       {} registrados Â· {} contas", reg.len(), cfg.providers.instances.len());
    println!("  MODELS          {} no catÃ¡logo ({} provedores, {} locais)", stats.total_models, stats.providers, stats.local_models);
    println!("  DEFAULT         {} / {}", cfg.models.default_provider, cfg.models.default_model);
    println!("  DAEMON          {}:{}", cfg.daemon.host, cfg.daemon.port);
    println!("  GPU             {}", sys.gpu_name.clone().unwrap_or_else(|| "â€”".to_string()));
    println!("  CPU             {}", sys.cpu_name);
    println!("  RAM             {}", sys.ram_label());
    println!("  VRAM            {}", sys.vram_label());
    println!("  AGENTS          10 perfis");
    println!("  WORKSPACE       {}", workspace_root().display());
    Ok(())
}

fn cmd_config(set: Option<String>) -> Result<()> {
    let mut cfg = load_config()?;
    if let Some(kv) = set {
        let (key, value) = kv.split_once('=').context("formato esperado chave=valor")?;
        match key.trim() {
            "models.default_model" => cfg.models.default_model = value.trim().to_string(),
            "models.default_provider" => cfg.models.default_provider = value.trim().to_string(),
            "daemon.port" => cfg.daemon.port = value.trim().parse().context("porta invÃ¡lida")?,
            "daemon.host" => cfg.daemon.host = value.trim().to_string(),
            "routing.default_strategy" => cfg.routing.default_strategy = value.trim().to_string(),
            "interface.animations" => cfg.interface.animations = value.trim().parse().unwrap_or(true),
            "interface.reduced_motion" => cfg.interface.reduced_motion = value.trim().parse().unwrap_or(false),
            "security.allow_external_network" => cfg.security.allow_external_network = value.trim().parse().unwrap_or(false),
            other => anyhow::bail!("chave desconhecida: {other} (use models.default_model, daemon.port, routing.default_strategyâ€¦)"),
        }
        cfg.save()?;
        println!("ConfiguraÃ§Ã£o atualizada: {key} = {value}");
        return Ok(());
    }
    let path = AoryuConfig::config_path();
    println!("Config: {}\n", path.display());
    println!("{}", toml::to_string_pretty(&cfg).unwrap_or_default());
    Ok(())
}

fn cmd_logs(lines: usize) -> Result<()> {
    let log_path = aoryu_core::data_dir().join("logs").join("aoryu.log");
    if !log_path.exists() {
        println!("Nenhum log em {:?} ainda. Rode `aoryu doctor` ou inicie o daemon.", log_path);
        return Ok(());
    }
    let text = std::fs::read_to_string(&log_path)?;
    let all: Vec<&str> = text.lines().collect();
    let start = all.len().saturating_sub(lines);
    for line in &all[start..] {
        println!("{line}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

fn start_stdin_reader() -> std::sync::mpsc::Receiver<String> {
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        loop {
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => { if tx.send(line).is_err() { break; } }
            }
        }
    });
    rx
}

fn save_paste_temp(text: &str) -> std::path::PathBuf {
    let dir = aoryu_core::data_dir().join("pastes");
    let _ = std::fs::create_dir_all(&dir);
    let name = format!("paste-{}.txt", chrono::Local::now().format("%Y%m%d-%H%M%S-%3f"));
    let path = dir.join(name);
    let _ = std::fs::write(&path, text);
    path
}

async fn cmd_repl(
    provider: Option<String>,
    model: Option<String>,
    session: Option<String>,
    mode: Option<String>,
    with_tools: bool,
    agent_id: String,
    yes: bool,
    workspace: Option<String>,
) -> Result<()> {
    let mut cfg = load_config()?;
    // aplica thinking persistido
    std::env::set_var("AORYU_THINKING_MODE", &cfg.models.thinking);
    let mut current_provider = provider;
    let mut current_model = model.or_else(|| {
        if cfg.models.default_model.is_empty() { None } else { Some(cfg.models.default_model.clone()) }
    });
    let mut current_agent = agent_id;
    let mut current_session = session;
    let mut current_mode = mode.unwrap_or_else(|| "build".to_string());
    let mut tools_on = true; // REPL padrão: agente de código
    let mut last_answer = String::new();
    let mut auto_yes = yes;
    let mut thinking_mode = "default".to_string();
    let ws = workspace;

    println!("AORYU AI — REPL (agente de código)");
    println!("Digite uma mensagem ou um comando. /help para comandos.");
    if let Some(m) = &current_model { println!("Modelo: {m}"); } else { println!("Modelo: (não definido) — use /models ou /connect"); }
    println!("Agente: {} | modo: {} | ferramentas: {}", current_agent, current_mode, if tools_on { "on" } else { "off" });

    let rx = start_stdin_reader();
    let stdin = std::io::stdin(); // usado por prompts internos (/models, /connect)
    let mut paste_mode = false;
    let mut paste_buf = String::new();
    loop {
        if paste_mode {
            print!("paste> ");
        } else {
            print!("\naoryu> ");
        }
        let _ = std::io::stdout().flush();
        let first = match rx.recv() {
            Ok(v) => v,
            Err(_) => break,
        };
        let mut raw = first.trim_end_matches(&['\r','\n'][..]).to_string();
        let mut trimmed = raw.trim().to_string();

        // Detecta colagem grande (burst): se mais linhas chegam logo após a primeira,
        // agrupa tudo em um único input e salva como arquivo temporário.
        if !paste_mode && !trimmed.starts_with('/') {
            let mut burst: Vec<String> = vec![raw.clone()];
            let mut got_more = false;
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(60)) {
                    Ok(next) => {
                        got_more = true;
                        burst.push(next.trim_end_matches(&['\r','\n'][..]).to_string());
                        // continua coletando enquanto vier rápido
                        while let Ok(more) = rx.recv_timeout(std::time::Duration::from_millis(80)) {
                            burst.push(more.trim_end_matches(&['\r','\n'][..]).to_string());
                            if burst.len() > 4000 { break; }
                        }
                        break;
                    }
                    Err(_) => break,
                }
            }
            if got_more {
                let joined = burst.join("\n");
                let char_count = joined.chars().count();
                if char_count > 300 || burst.len() > 2 {
                    let path = save_paste_temp(&joined);
                    println!("[colar detectado: {} chars, {} linhas] salvo em {}", char_count, burst.len(), path.display());
                    raw = format!("[Texto colado pelo usuário — salvo em {} ({} chars)]\n\n{}", path.display(), char_count, joined);
                    trimmed = raw.clone();
                } else {
                    // burst pequeno: trata como linhas normais? usa só a primeira
                    // e reprocessa as demais como se fossem digitadas depois é complexo;
                    // então junta em uma única mensagem.
                    raw = joined;
                    trimmed = raw.trim().to_string();
                }
            }
        }

        if paste_mode {
            if trimmed == "/end" {
                paste_mode = false;
                let msg = paste_buf.trim().to_string();
                paste_buf.clear();
                if msg.is_empty() { println!("(paste vazio)"); continue; }
                {
                    let message_text = msg;
                    if current_model.is_none() { println!("Defina um modelo primeiro: /models ou /model <id> (e /connect se não houver conta)."); continue; }
                    let agent_mode = if tools_on { AgentMode::from_str(&current_mode).or(Some(AgentMode::Build)) } else { None };
                    if let Some(m) = agent_mode {
                        let profile = match load_agent_profile(&current_agent) { Some(p)=>p, None=>{ println!("Agente não encontrado: {current_agent}. Use /agent"); continue; } };
                        let ws_path = ws.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
                        let before = git_snapshot(&ws_path);
                        match run_one_agent(&cfg, &profile, current_provider.as_deref(), current_model.as_deref(), Some(m), message_text.clone(), None, auto_yes, ws.as_deref(), current_session.as_deref(), None, Some(default_event_sink())).await {
                            Ok(result) => { println!("\n{}", result.final_text); last_answer = result.final_text.clone(); if !result.tool_calls_made.is_empty() { eprintln!("[{} etapas · ferramentas: {}]", result.steps, result.tool_calls_made.join(", ")); } print_git_change_report(&ws_path, &before); }
                            Err(e) => { eprintln!("Erro: {e}"); }
                        }
                    } else {
                        match cmd_chat(message_text.clone(), current_provider.clone(), current_model.clone(), false, current_session.clone(), None, None, false, current_agent.clone(), false, ws.clone()).await { Ok(_) => {} Err(e) => eprintln!("Erro: {e}") }
                    }
                }
                continue;
            } else {
                paste_buf.push_str(&raw);
                paste_buf.push('\n');
                continue;
            }
        }
        if trimmed.is_empty() { continue; }
        let line = trimmed;

        if line.starts_with('/') {
            let mut parts = line.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
            let arg = parts.next().unwrap_or("").trim().to_string();
            match cmd.as_str() {
                "/quit" | "/exit" | "/q" => { println!("Até mais."); break; }
                "/help" | "/h" => {
                    println!("Comandos:");
                    println!("  /connect                 Conecta uma conta/provedor (API key)");
                    println!("  /models [filtro]         Lista e seleciona modelo");
                    println!("  /model <id>              Define modelo atual");
                    println!("  /providers [filtro]      Lista provedores");
                    println!("  /agent <id>              Define perfil de agente (developer, architect...)");
                    println!("  /mode <plan|build|debug|review>  Define modo");
                    println!("  /tools on|off            Liga/desliga ferramentas");
                    println!("  /session <nome>          Define sessão persistida");
                    println!("  /status                  Mostra estado atual");
                    println!("  /yes on|off              Aprovação automática de ações destrutivas");
                    println!("  /new                     Nova sessão (zera contexto)");
                    println!("  /reset                   Reseta sessão/contexto atual");
                    println!("  /compact                 Compacta o contexto da sessão atual no disco");
                    println!("  /sessions                Lista sessões salvas");
                    println!("  /use <id|título>         Troca para uma sessão existente");
                    println!("  /history [n]             Mostra últimas mensagens da sessão");
                    println!("  /rename <título>         Renomeia a sessão atual");
                    println!("  /fork [título]           Faz fork da sessão atual");
                    println!("  /export [arquivo]        Exporta sessão atual para JSON");
                    println!("  /import <arquivo.json>   Importa sessão de JSON");
                    println!("  /diff                    Mostra git diff do workspace");
                    println!("  /init                    Cria .aoryu/ no projeto (agents, skills, plugins, sessions, prompts)");
                    println!("  /memory                  Mostra a memória global persistente (MEMORY.md)");
                    println!("  /memory clear            Apaga TODA a memória global (MEMORY.md)");
                    println!("  /remember <texto>        Grava na memória global (vale em todas as sessões)");
                    println!("  /skills                  Lista skills disponíveis");
                    println!("  /skill <nome>            Carrega uma skill (SKILL.md) e mostra/injeta no contexto");
                    println!("  /mcp                     Lista servidores MCP configurados");
                    println!("  /mcp tools <cmd>         Lista tools de um servidor MCP (stdio)");
                    println!("  /mcp call <cmd> <tool> [json]  Chama tool MCP");
                    println!("  /paste                   Modo colar texto grande (termine com /end)");
                    println!("  /file <caminho> [pergunta] Envia conteúdo de arquivo como contexto");
                    println!("  /copy                    Copia a última resposta para a área de transferência");
                    println!("  /last                    Reimprime a última resposta (para copiar)");
                    println!("  /thinking [off|default|low|high|max|on]  Controla pensamento/reasoning");
                    println!("  /thinking <off|default|low|high|max>  Define força do raciocínio (thinking)");
                    println!("  /clear                   Limpa a tela");
                    println!("  /quit                    Sai");
                    println!("Qualquer outro texto é enviado ao agente.");
                }
                "/status" => {
                    println!("provider: {}", current_provider.clone().unwrap_or_else(|| "(padrão/config)".into()));
                    println!("model:    {}", current_model.clone().unwrap_or_else(|| "(não definido)".into()));
                    println!("agent:    {current_agent}");
                    println!("mode:     {current_mode}");
                    println!("tools:    {}", if tools_on { "on" } else { "off" });
                    println!("session:  {}", current_session.clone().unwrap_or_else(|| "(nenhuma)".into()));
                    println!("workspace: {}", ws.clone().unwrap_or_else(|| workspace_root().display().to_string()));
                    println!("thinking: {thinking_mode}");
                    println!("yes(auto-approve): {auto_yes}");
                }
                "/agent" => {
                    if arg.is_empty() {
                        let reg = AgentRegistry::builtin();
                        for a in reg.list() { println!("  {:22} {}", a.id, a.name); }
                        println!("Uso: /agent <id>");
                    } else { current_agent = arg; println!("Agente: {current_agent}"); }
                }
                "/mode" => {
                    if arg.is_empty() { println!("Modo atual: {current_mode}. Use /mode plan|build|debug|review"); }
                    else if AgentMode::from_str(&arg).is_some() { current_mode = arg.to_ascii_lowercase(); println!("Modo: {current_mode}"); }
                    else { println!("Modo inválido. Use plan|build|debug|review"); }
                }
                "/tools" => {
                    match arg.as_str() { "on" => { tools_on = true; println!("Ferramentas: on"); }, "off" => { tools_on = false; println!("Ferramentas: off"); }, _ => println!("Uso: /tools on|off (atual: {})", if tools_on {"on"} else {"off"}) }
                }
                "/yes" => {
                    match arg.as_str() { "on" => { auto_yes = true; println!("Auto-approve: on (ações destrutivas sem confirmação)"); }, "off" => { auto_yes = false; println!("Auto-approve: off"); }, _ => println!("Uso: /yes on|off (atual: {})", if auto_yes {"on"} else {"off"}) }
                }
                "/session" => {
                    if arg.is_empty() { println!("Sessão atual: {}. Uso: /session <nome>", current_session.clone().unwrap_or_else(|| "(nenhuma)".into())); }
                    else { current_session = Some(arg.clone()); println!("Sessão: {arg}"); }
                }
                "/copy" => {
                    if last_answer.is_empty() { println!("Nada para copiar ainda."); }
                    else { match copy_to_clipboard(&last_answer) { Ok(()) => println!("Resposta copiada para a área de transferência."), Err(e) => println!("Falha ao copiar: {e}") } }
                }
                "/last" => {
                    if last_answer.is_empty() { println!("Nenhuma resposta ainda."); }
                    else { println!("--- última resposta ---\n{}\n--- fim ---", last_answer); }
                }
                "/new" | "/reset" => {
                    // nova sessão = novo id; contexto anterior fica salvo no disco
                    let fresh = format!("sess-{}", chrono::Local::now().format("%Y%m%d-%H%M%S"));
                    current_session = Some(fresh.clone());
                    last_answer.clear();
                    println!("Nova sessão: {fresh} (contexto zerado).");
                }
                "/compact" => {
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => { println!("Nenhuma sessão ativa. Use /session <nome> ou envie uma mensagem primeiro."); continue; }
                    };
                    match session::load(&sid) {
                        Ok(mut s) => {
                            let before = s.messages.len();
                            let before_chars = s.approx_chars();
                            let max = 40_000usize;
                            s.messages = session::compact(&s.messages, max);
                            s.updated_at = chrono::Utc::now().to_rfc3339();
                            session::save(&s)?;
                            println!("Sessão {sid} compactada: {} -> {} msgs, ~{} -> ~{} chars", before, s.messages.len(), before_chars, s.approx_chars());
                        }
                        Err(e) => println!("Não foi possível compactar '{sid}': {e}"),
                    }
                }
                "/sessions" => {
                    match session::list() {
                        Ok(list) => {
                            if list.is_empty() { println!("Nenhuma sessão salva."); }
                            for s in list.iter().take(30) {
                                let mark = if current_session.as_deref() == Some(&s.id) { "*" } else { " " };
                                println!("{mark} {:24} {:>3} msgs  {}", s.id, s.messages, s.title);
                            }
                        }
                        Err(e) => println!("Erro ao listar sessões: {e}"),
                    }
                }
                "/use" => {
                    if arg.is_empty() { println!("Uso: /use <id|título>"); }
                    else {
                        // aceita id exato ou título
                        let mut chosen = Some(arg.clone());
                        if session::load(&arg).is_err() {
                            if let Ok(list) = session::list() {
                                chosen = list.iter().find(|s| s.title.eq_ignore_ascii_case(&arg) || s.id.starts_with(&arg)).map(|s| s.id.clone());
                            }
                        }
                        match chosen {
                            Some(id) if session::load(&id).is_ok() => { current_session = Some(id.clone()); println!("Sessão ativa: {id}"); }
                            _ => println!("Sessão não encontrada: {arg}"),
                        }
                    }
                }
                "/history" => {
                    let sid = match &current_session { Some(s)=>s.clone(), None=>{ println!("Nenhuma sessão ativa."); continue; } };
                    let n: usize = arg.parse().unwrap_or(12);
                    match session::load(&sid) {
                        Ok(s) => {
                            println!("Sessão {} — {} mensagens (~{} chars)", s.id, s.messages.len(), s.approx_chars());
                            for m in s.messages.iter().rev().take(n).collect::<Vec<_>>().into_iter().rev() {
                                let role = match m.role { Role::System=>"sys", Role::User=>"user", Role::Assistant=>"asst", Role::Tool=>"tool" };
                                let text = m.content.chars().take(160).collect::<String>() .replace('\n'," ");
                                println!("  [{role}] {text}");
                            }
                        }
                        Err(e) => println!("Erro: {e}"),
                    }
                }
                "/rename" => {
                    if arg.is_empty() { println!("Uso: /rename <novo título>"); continue; }
                    let sid = match &current_session { Some(s)=>s.clone(), None=>{ println!("Nenhuma sessão ativa."); continue; } };
                    match session::load(&sid) {
                        Ok(mut s) => { s.title = arg.clone(); s.updated_at = chrono::Utc::now().to_rfc3339(); session::save(&s)?; println!("Sessão renomeada: {arg}"); }
                        Err(e) => println!("Erro: {e}"),
                    }
                }
                "/fork" => {
                    let sid = match &current_session { Some(s)=>s.clone(), None=>{ println!("Nenhuma sessão ativa."); continue; } };
                    let title = if arg.is_empty() { None } else { Some(arg.clone()) };
                    match aoryu_core::session::fork(&sid, title) {
                        Ok(s) => { current_session = Some(s.id.clone()); println!("Fork criado: {} ({})", s.id, s.title); }
                        Err(e) => println!("Erro no fork: {e}"),
                    }
                }
                "/export" => {
                    let sid = match &current_session { Some(s)=>s.clone(), None=>{ println!("Nenhuma sessão ativa."); continue; } };
                    match aoryu_core::session::export_json(&sid) {
                        Ok(json) => {
                            let out = if arg.is_empty() { std::env::current_dir().unwrap_or_default().join(format!("{sid}.json")) } else { std::path::PathBuf::from(&arg) };
                            match std::fs::write(&out, &json) { Ok(_) => println!("Sessão exportada: {}", out.display()), Err(e)=> println!("Erro ao salvar: {e}") }
                        }
                        Err(e) => println!("Erro ao exportar: {e}"),
                    }
                }
                "/import" => {
                    if arg.is_empty() { println!("Uso: /import <arquivo.json>"); continue; }
                    match std::fs::read_to_string(arg.trim()) {
                        Ok(text) => match aoryu_core::session::import_json(&text) {
                            Ok(s) => { current_session = Some(s.id.clone()); println!("Sessão importada: {} ({})", s.id, s.title); }
                            Err(e) => println!("Erro ao importar: {e}"),
                        },
                        Err(e) => println!("Erro ao ler arquivo: {e}"),
                    }
                }
                "/diff" => {
                    let ws_path = ws.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
                    let out = std::process::Command::new("git").args(["-C", &ws_path.display().to_string(), "diff", "--stat"]).output();
                    match out {
                        Ok(o) => {
                            let txt = String::from_utf8_lossy(&o.stdout).to_string();
                            if txt.trim().is_empty() { println!("(sem diff)"); } else { print!("{txt}"); }
                            let err = String::from_utf8_lossy(&o.stderr);
                            if !err.trim().is_empty() { eprintln!("{err}"); }
                        }
                        Err(e) => println!("Falha ao executar git diff: {e}"),
                    }
                }
                "/init" => {
                    let root = ws.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
                    let base = root.join(".aoryu");
                    for d in ["agents","skills","plugins","sessions","prompts"] { std::fs::create_dir_all(base.join(d))?; }
                    let readme = base.join("README.md");
                    if !readme.exists() {
                        std::fs::write(&readme, "# .aoryu\n\nPasta local do projeto para o AORYU.\n\n- agents/: agentes locais do projeto (*.toml)\n- skills/: skills locais (*.md ou pasta/SKILL.md)\n- plugins/: plugins/manifests locais\n- sessions/: sessões locais (opcional)\n- prompts/: prompts locais\n")?;
                    }
                    let gitignore = base.join(".gitignore");
                    if !gitignore.exists() {
                        std::fs::write(&gitignore, "sessions/\n*.log\n")?;
                    }
                    // garante também estrutura global
                    let _ = aoryu_core::ensure_dirs();
                    cfg = load_config()?;
                    println!("Projeto inicializado: {}", base.display());
                    println!("  - agents/  (agentes locais)");
                    println!("  - skills/  (skills locais)");
                    println!("  - plugins/ (plugins locais)");
                    println!("  - sessions/");
                    println!("  - prompts/");
                    println!("Global: {}", aoryu_core::global_dir().display());
                }
                "/memory" => {
                    if arg.trim().eq_ignore_ascii_case("clear") || arg.trim().eq_ignore_ascii_case("reset") {
                        let path = aoryu_core::memory_md::clear_memory()?;
                        println!("Memória global apagada: {}", path.display());
                    } else {
                        println!("{}", aoryu_core::memory_md::for_display());
                    }
                }
                "/remember" => {
                    if arg.is_empty() { println!("Uso: /remember <texto a guardar>"); }
                    else {
                        let path = aoryu_core::memory_md::append_memory(&arg)?;
                        println!("Memória gravada em {} (vale para todas as sessões).", path.display());
                    }
                }
                "/paste" => {
                    paste_mode = true;
                    paste_buf.clear();
                    println!("Modo paste ativado. Cole o texto e digite /end em uma linha sozinha para enviar.");
                    continue;
                }
                "/file" => {
                    if arg.is_empty() { println!("Uso: /file <caminho> [pergunta opcional]"); continue; }
                    let mut parts = arg.splitn(2, char::is_whitespace);
                    let path = parts.next().unwrap_or("").trim().trim_matches('"');
                    let question = parts.next().unwrap_or("Analise este arquivo.").trim().to_string();
                    match std::fs::read_to_string(path) {
                        Ok(content) => {
                            let max = 120_000usize;
                            let clipped: String = content.chars().take(max).collect();
                            let msg = format!("{question}\n\n[arquivo: {path}]\n{clipped}");
                            // envia como mensagem normal
                            // reuse: set line-like by handling inline
                            let agent_mode = if tools_on { AgentMode::from_str(&current_mode).or(Some(AgentMode::Build)) } else { None };
                            if current_model.is_none() { println!("Defina um modelo primeiro: /models ou /model <id>"); continue; }
                            if let Some(m) = agent_mode {
                                let profile = match load_agent_profile(&current_agent) { Some(p)=>p, None=>{ println!("Agente não encontrado: {current_agent}. Use /agent"); continue; } };
                                let ws_path = ws.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
                                let before = git_snapshot(&ws_path);
                                match run_one_agent(&cfg, &profile, current_provider.as_deref(), current_model.as_deref(), Some(m), msg, None, auto_yes, ws.as_deref(), current_session.as_deref(), None, Some(default_event_sink())).await {
                                    Ok(result) => { println!("\n{}", result.final_text); last_answer = result.final_text.clone(); if !result.tool_calls_made.is_empty() { eprintln!("[{} etapas · ferramentas: {}]", result.steps, result.tool_calls_made.join(", ")); } print_git_change_report(&ws_path, &before); }
                                    Err(e) => { eprintln!("Erro: {e}"); }
                                }
                            } else {
                                match cmd_chat(msg, current_provider.clone(), current_model.clone(), false, current_session.clone(), None, None, false, current_agent.clone(), false, ws.clone()).await { Ok(_) => {} Err(e) => eprintln!("Erro: {e}") }
                            }
                            continue;
                        }
                        Err(e) => { println!("Não foi possível ler arquivo '{path}': {e}"); continue; }
                    }
                }
                "/mcp" => {
                    if arg.is_empty() {
                        let cfg2 = load_config()?;
                        if cfg2.mcp.servers.is_empty() { println!("Nenhum servidor MCP configurado em config.toml ([mcp] servers). CLI: aoryu mcp tools --server \"cmd\""); }
                        for s in &cfg2.mcp.servers { println!("  {}  enabled={}  cmd={}", s.name, s.enabled, s.command); }
                    } else if let Some(rest) = arg.strip_prefix("tools ") {
                        let cmdline = rest.trim();
                        let (mut client, init) = aoryu_agent::mcp::McpClient::start(cmdline).context("handshake MCP")?;
                        let tools = client.list_tools().context("tools/list")?;
                        println!("{}", serde_json::to_string_pretty(&tools).unwrap_or_else(|_| init.to_string()));
                    } else if let Some(rest) = arg.strip_prefix("call ") {
                        // formato: <cmd> :: <tool> :: <json?>  (cmd pode ter espaços, então use :: como separador)
                        let parts: Vec<&str> = rest.splitn(3, "::").map(|x| x.trim()).collect();
                        if parts.len() < 2 { println!("Uso: /mcp call <cmd> :: <tool> :: {{json args}}"); }
                        else {
                            let args_json: serde_json::Value = if parts.len() == 3 && !parts[2].is_empty() { serde_json::from_str(parts[2]).context("json inválido")? } else { serde_json::json!({}) };
                            let (mut client, _init) = aoryu_agent::mcp::McpClient::start(parts[0]).context("handshake MCP")?;
                            let result = client.call_tool(parts[1], args_json)?;
                            println!("{}", aoryu_agent::mcp::extract_text(&result));
                        }
                    } else {
                        println!("Uso: /mcp | /mcp tools <cmd> | /mcp call <cmd> :: <tool> :: {{json}}");
                    }
                }
                "/skill" => {
                    if arg.is_empty() { println!("Uso: /skill <nome> (procura SKILL.md em .opencode/skills, .claude/skills, skills/)"); continue; }
                    let name = arg.trim();
                    let mut roots = vec![workspace_root().join(".opencode").join("skills"), workspace_root().join(".claude").join("skills"), workspace_root().join("skills")];
                    if let Some(home) = dirs::home_dir() { roots.push(home.join(".config").join("opencode").join("skills")); roots.push(home.join(".claude").join("skills")); }
                    let mut found_path: Option<std::path::PathBuf> = None;
                    for root in &roots {
                        let p1 = root.join(name).join("SKILL.md");
                        let p2 = root.join(format!("{name}.md"));
                        if p1.exists() { found_path = Some(p1); break; }
                        if p2.exists() { found_path = Some(p2); break; }
                    }
                    match found_path {
                        Some(p) => {
                            let text = std::fs::read_to_string(&p).unwrap_or_default();
                            let max = 8000usize;
                            let shown: String = text.chars().take(max).collect();
                            println!("Skill '{}' carregada de {} ({} chars).", name, p.display(), text.chars().count());
                            println!("---\n{}\n---", shown);
                            // guarda como nota na memória da sessão via arquivo de sessão? não: apenas mostra.
                            // dica prática: o usuário pode colar/usar como contexto; o agente também pode ler o arquivo.
                            last_answer = shown;
                        }
                        None => println!("Skill não encontrada: {name}"),
                    }
                }
                "/skills" => {
                    // Skills carregadas do projeto (AGENTS.md / .opencode/skills / builtin). Lista simples.
                    let mut roots: Vec<std::path::PathBuf> = vec![workspace_root().join(".opencode").join("skills"), workspace_root().join(".claude").join("skills")];
                    if let Ok(exe) = std::env::current_exe() {
                        if let Some(p) = exe.parent() { roots.push(p.join("skills")); }
                    }
                    let mut found: Vec<String> = Vec::new();
                    for root in roots {
                        if let Ok(entries) = std::fs::read_dir(&root) {
                            for e in entries.flatten() {
                                let p = e.path();
                                let name = if p.is_dir() { p.join("SKILL.md").exists().then(|| e.file_name().to_string_lossy().to_string()) } else if p.extension().and_then(|x| x.to_str()) == Some("md") { Some(e.file_name().to_string_lossy().to_string()) } else { None };
                                if let Some(n) = name { if !found.contains(&n) { found.push(n); } }
                            }
                        }
                    }
                    // skills declaradas no AGENTS.md do workspace
                    let agents_md = workspace_root().join("AGENTS.md");
                    if agents_md.exists() { println!("AGENTS.md: {}", agents_md.display()); }
                    if found.is_empty() {
                        println!("Nenhuma skill de diretório encontrada (procurei .opencode/skills e .claude/skills). Use o Agent Skill do OpenCode via /... quando disponível.");
                    } else {
                        println!("Skills encontradas:");
                        for n in &found { println!("  - {n}"); }
                    }
                    println!("Dica: peça ao agente 'use a skill <nome>' ou mencione a tarefa; a memória global fica em /memory.");
                }
                "/thinking" => {
                    let v = arg.trim().to_ascii_lowercase();
                    match v.as_str() {
                        "" => println!("thinking atual: {thinking_mode} (use off|default|low|high|max|on)"),
                        "on" | "default" => { thinking_mode = "default".into(); std::env::set_var("AORYU_THINKING_MODE", &thinking_mode); println!("thinking: default"); }
                        "off" | "none" => { thinking_mode = "off".into(); std::env::set_var("AORYU_THINKING_MODE", &thinking_mode); println!("thinking: off"); }
                        "low" | "high" | "max" => { thinking_mode = v.clone(); std::env::set_var("AORYU_THINKING_MODE", &thinking_mode); println!("thinking: {thinking_mode}"); }
                        _ => println!("Uso: /thinking [off|default|low|high|max|on]"),
                    }
                }
                "/thinking" => {
                    let v = arg.trim().to_ascii_lowercase();
                    let allowed = ["off","default","low","high","max","on"];
                    if v.is_empty() {
                        let cur = cfg.models.thinking.clone();
                        println!("thinking atual: {cur} (use /thinking off|default|low|high|max)");
                    } else if !allowed.contains(&v.as_str()) {
                        println!("valor inválido: {v}. Use off|default|low|high|max");
                    } else {
                        let normalized = if v == "on" { "default".to_string() } else { v.clone() };
                        cfg.models.thinking = normalized.clone();
                        cfg.save()?;
                        std::env::set_var("AORYU_THINKING_MODE", &normalized);
                        println!("thinking definido: {normalized}");
                    }
                }
                "/clear" => { print!("\x1B[2J\x1B[1;1H"); let _ = std::io::stdout().flush(); }
                "/model" => {
                    if arg.is_empty() { println!("Modelo atual: {}. Uso: /model <id> ou /models", current_model.clone().unwrap_or_else(|| "(nenhum)".into())); }
                    else {
                        current_model = Some(arg.clone());
                        cfg.models.default_model = arg.clone();
                        cfg.save()?;
                        println!("Modelo padrão definido: {arg}");
                    }
                }
                "/providers" => {
                    let reg = load_registry();
                    let q = arg.to_ascii_lowercase();
                    let mut count = 0;
                    for p in reg.list() {
                        if !q.is_empty() && !p.id.contains(&q) && !p.name.to_ascii_lowercase().contains(&q) { continue; }
                        println!("  {:24} {:10} {}", p.id, p.status.as_str(), p.name);
                        count += 1; if count >= 40 { println!("  ... (use /providers <filtro>)"); break; }
                    }
                }
                "/models" => {
                    let mut cat = ModelCatalog::new();
                    let _ = cat.load_cache();
                    if cat.is_empty() {
                        println!("Catálogo vazio. Buscando de models.dev (pode demorar)...");
                        let _ = cat.refresh_from_models_dev().await;
                        let _ = cat.save_cache();
                    }
                    let q = arg.to_ascii_lowercase();
                    let provider_filter = current_provider.clone();
                    let mut items: Vec<_> = cat.all().iter().cloned().collect();
                    if let Some(pf) = &provider_filter {
                        let pf_l = pf.to_ascii_lowercase();
                        items.retain(|m| m.provider_id.to_ascii_lowercase().contains(&pf_l) || m.id.to_ascii_lowercase().contains(&pf_l));
                    }
                    if !q.is_empty() {
                        items.retain(|m| m.id.to_ascii_lowercase().contains(&q) || m.name.to_ascii_lowercase().contains(&q) || m.provider_id.to_ascii_lowercase().contains(&q));
                    }
                    items.sort_by(|a,b| a.provider_id.cmp(&b.provider_id).then(a.id.cmp(&b.id)));
                    if items.is_empty() {
                        println!("Nenhum modelo encontrado. Tente /models <filtro>, /providers, ou `aoryu catalog refresh --all`.");
                    } else {
                        let show = items.iter().take(40).cloned().collect::<Vec<_>>();
                        for (i, m) in show.iter().enumerate() {
                            let marker = if current_model.as_deref() == Some(&m.id) { "*" } else { " " };
                            println!("{marker} {:>3}. {:28} {}", i+1, m.provider_id, m.id);
                        }
                        if items.len() > show.len() { println!("  ... {} mais (refine com /models <filtro>)", items.len() - show.len()); }
                        print!("Selecione número (ou Enter para cancelar): ");
                        let _ = std::io::stdout().flush();
                        let mut sel = String::new();
                        let _ = stdin.lock().read_line(&mut sel);
                        let sel = sel.trim();
                        if let Ok(n) = sel.parse::<usize>() {
                            if n >= 1 && n <= show.len() {
                                let chosen = &show[n-1];
                                let full = if chosen.id.contains('/') { chosen.id.clone() } else { format!("{}/{}", chosen.provider_id, chosen.id) };
                                current_model = Some(full.clone());
                                current_provider = Some(chosen.provider_id.clone());
                                cfg.models.default_model = full.clone();
                                cfg.save()?;
                                println!("Modelo selecionado: {full}");
                            } else { println!("Seleção inválida."); }
                        } else if !sel.is_empty() {
                            // permite digitar o id direto
                            current_model = Some(sel.to_string());
                            cfg.models.default_model = sel.to_string();
                            cfg.save()?;
                            println!("Modelo definido: {sel}");
                        }
                    }
                }
                "/connect" => {
                    let reg = load_registry();
                    println!("Provedores populares (digite o id): openai, anthropic, google-gemini, openrouter, groq, deepseek, mistral, xai, ollama, lm-studio, openai-compatible");
                    print!("provider id: ");
                    let _ = std::io::stdout().flush();
                    let mut prov = String::new(); let _ = stdin.lock().read_line(&mut prov); let prov = prov.trim().to_string();
                    if prov.is_empty() { println!("Cancelado."); continue; }
                    let descriptor = reg.get(&prov);
                    let default_base = descriptor.and_then(|d| d.default_base_url.clone()).unwrap_or_default();
                    let base_url = if prov == "openai-compatible" || prov == "ollama" || prov == "lm-studio" || prov == "llama-cpp" || default_base.is_empty() {
                        print!("base_url [{}]: ", if default_base.is_empty() { "http://127.0.0.1:11434/v1" } else { &default_base });
                        let _ = std::io::stdout().flush();
                        let mut b = String::new(); let _ = stdin.lock().read_line(&mut b); let b = b.trim();
                        if b.is_empty() { if default_base.is_empty() { None } else { Some(default_base) } } else { Some(b.to_string()) }
                    } else { Some(default_base) };
                    print!("API key (vazio se não precisar / runtime local): ");
                    let _ = std::io::stdout().flush();
                    let mut key = String::new(); let _ = stdin.lock().read_line(&mut key); let key = key.trim().to_string();
                    let mut creds = CredentialManager::new()?;
                    let instance = add_account_flow(&mut cfg, &mut creds, &prov, Some("Main".into()), base_url, None, if key.is_empty() { None } else { Some(key) }, None, None)?;
                    cfg.save()?;
                    current_provider = Some(instance.provider.clone());
                    println!("Conta conectada: {} (provider={})", instance.id, instance.provider);
                    // Teste rápido
                    match creds.get_secret(instance.credential_ref.as_deref().unwrap_or("")) {
                        Ok(Some(_)) => println!("Credencial salva."),
                        Ok(None) => println!("Sem credencial salva (ok para runtime local sem auth)."),
                        Err(e) => println!("Aviso credencial: {e}"),
                    }
                    println!("Agora use /models para escolher um modelo.");
                }
                _ => { println!("Comando desconhecido: {cmd}. Use /help"); }
            }
            continue;
        }

        // Mensagem normal: roda como agente de código.
        if current_model.is_none() {
            println!("Defina um modelo primeiro: /models ou /model <id> (e /connect se não houver conta).");
            continue;
        }
        let agent_mode = if tools_on { AgentMode::from_str(&current_mode).or(Some(AgentMode::Build)) } else { None };
        if let Some(m) = agent_mode {
            let profile = match load_agent_profile(&current_agent) {
                Some(p) => p,
                None => { println!("Agente não encontrado: {current_agent}. Use /agent"); continue; }
            };
            let ws_path = ws.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
            let before = git_snapshot(&ws_path);
            match run_one_agent(&cfg, &profile, current_provider.as_deref(), current_model.as_deref(), Some(m), line.clone(), None, auto_yes, ws.as_deref(), current_session.as_deref(), None, Some(default_event_sink())).await {
                Ok(result) => {
                    // Mostrar resumo final em markdown
                    println!("\n---\n**Resumo Final**\n{}", result.final_text);
                    println!("---\n");
                    last_answer = result.final_text.clone();
                    // Mostrar etapas e ferramentas
                    if !result.tool_calls_made.is_empty() {
                        eprintln!("[{} etapas · ferramentas: {}]", result.steps, result.tool_calls_made.join(", "));
                    } else {
                        eprintln!("[{} etapa(s)]", result.steps);
                    }
                    // Mostrar arquivos editados
                    print_git_change_report(&ws_path, &before);
                }
                Err(e) => { eprintln!("Erro: {e}"); }
            }
        } else {
            // chat puro
            match cmd_chat(line.clone(), current_provider.clone(), current_model.clone(), false, current_session.clone(), None, None, false, current_agent.clone(), false, ws.clone()).await {
                Ok(_) => {}
                Err(e) => eprintln!("Erro: {e}"),
            }
        }
    }
    Ok(())
}

async fn cmd_chat(
    message: String,
    provider: Option<String>,
    model: Option<String>,
    stream: bool,
    session_id: Option<String>,
    max_context_chars: Option<usize>,
    mode: Option<String>,
    with_tools: bool,
    agent_id: String,
    yes: bool,
    workspace: Option<String>,
) -> Result<()> {
    let agent_mode = parse_agent_mode(mode.as_deref(), with_tools)?;
    if let Some(m) = agent_mode {
        let cfg = load_config()?;
        let profile = load_agent_profile(&agent_id)
            .context(format!("agente não encontrado: {agent_id} (use `aoryu agent list`)"))?;
        let ws_path = workspace.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
        let before = git_snapshot(&ws_path);
        let result = run_one_agent(
            &cfg,
            &profile,
            provider.as_deref(),
            model.as_deref(),
            Some(m),
            message,
            None,
            yes,
            workspace.as_deref(),
            session_id.as_deref(),
            None,
            Some(default_event_sink()),
        )
        .await?;
        // Mostrar resumo final em markdown
        println!("\n---\n**Resumo Final**\n{}", result.final_text);
        println!("---\n");
        // Mostrar etapas e ferramentas
        if !result.tool_calls_made.is_empty() {
            eprintln!("[{} etapas · ferramentas: {}]", result.steps, result.tool_calls_made.join(", "));
        } else {
            eprintln!("[{} etapa(s)]", result.steps);
        }
        // Mostrar arquivos editados
        print_git_change_report(&ws_path, &before);
        return Ok(());
    }

    let cfg = load_config()?;
    let creds = CredentialManager::new()?;
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let gateway = ApiGateway::new(cfg.clone(), creds).with_catalog(Arc::new(tokio::sync::Mutex::new(catalog)));

    // Resolve instância: flag > padrão do config > primeira conta habilitada.
    let instance = resolve_instance(&cfg, provider.as_deref())
        .context("nenhuma conta configurada. Rode `aoryu accounts add <provedor>` primeiro")?
        .clone();
    let model_id = model
        .clone()
        .filter(|m| !m.is_empty())
        .or_else(|| if !cfg.models.default_model.is_empty() { Some(cfg.models.default_model.clone()) } else { None })
        .context("nenhum modelo definido. Use --model <id> ou `aoryu models use <provedor/modelo>`")?;

    // Sessão: carrega (ou cria) e monta o histórico enviado.
    let mut sess: Option<session::Session> = None;
    let mut prior: Vec<ChatMessage> = Vec::new();
    if let Some(sid) = &session_id {
        let loaded = session::load(sid).ok().unwrap_or_else(|| {
            let provider_id = instance.provider.clone();
            session::Session::new(sid.clone(), provider_id, model_id.clone())
        });
        prior = loaded.messages.clone();
        sess = Some(loaded);
    }

    let history_before = prior.len();
    let mut messages = prior;
    // Carrega MEMORY.md e injeta na mensagem para que o agente sempre lembre.
    let user_msg = {
        let memory_path = aoryu_core::memory_md::memory_file();
        let memory_content = aoryu_core::memory_md::load_memory();
        if memory_content.trim().is_empty() {
            message.clone()
        } else {
            format!(
                "Contexto de memoria persistente ({}):\n{}\n\nPergunta: {}",
                memory_path.display(),
                memory_content.trim(),
                message
            )
        }
    };
    messages.push(ChatMessage::user(user_msg));
    // Compactação: limite explícito > contexto do modelo no catálogo (≈4 chars/token) > 200k.
    let limit = max_context_chars.unwrap_or_else(|| {
        gateway_catalog_context(&gateway, &instance.provider, &model_id).map(|c| (c.saturating_mul(4)) as usize).unwrap_or(200_000)
    });
    let compacted = session::compact(&messages, limit);
    if compacted.len() < messages.len() {
        eprintln!("[contexto compactado: {} de {} mensagens enviadas]", compacted.len(), messages.len());
    }

    // Carrega MEMORY.md se existir e injeta como contexto de sistema
    let memory_path = dirs::data_dir().unwrap_or_else(|| std::path::PathBuf::from(".")).join("aoryu").join("MEMORY.md");
    if let Ok(memory_content) = std::fs::read_to_string(&memory_path) {
        if !memory_content.trim().is_empty() {
            eprintln!("[memória carregada: {}]", memory_path.display());
        }
    }
    let mut req = ChatRequest::new(&model_id, compacted);
    match std::env::var("AORYU_THINKING_MODE").unwrap_or_else(|_| "default".into()).to_ascii_lowercase().as_str() {
        "off" | "none" => { req.provider_options.insert("reasoning_effort".into(), serde_json::json!("none")); req.provider_options.insert("thinking".into(), serde_json::json!(false)); }
        "low" => { req.provider_options.insert("reasoning_effort".into(), serde_json::json!("low")); req.provider_options.insert("thinking".into(), serde_json::json!(true)); }
        "high" => { req.provider_options.insert("reasoning_effort".into(), serde_json::json!("high")); req.provider_options.insert("thinking".into(), serde_json::json!(true)); }
        "max" => { req.provider_options.insert("reasoning_effort".into(), serde_json::json!("max")); req.provider_options.insert("thinking".into(), serde_json::json!(true)); }
        _ => {}
    }
    let mut answer_text: Option<String> = None;
    let tokens_streamed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let ts = tokens_streamed.clone();
    if stream {
        // Streaming incremental real: deltas chegam à tela conforme gerados;
        // raciocínio (<think>/reasoning_content) vai para stderr com marca.
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let acc = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let acc2 = acc.clone();
        let thinking_open = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thinking_open2 = thinking_open.clone();
        let resp = gateway
            .chat_stream_cb(&instance, &req, &cancel, &move |ev| {
                match ev {
                    aoryu_core::StreamEvent::TextDelta { text } => {
                        if thinking_open2.load(std::sync::atomic::Ordering::Relaxed) {
                            eprintln!();
                            thinking_open2.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                        print!("{text}");
                        let _ = std::io::stdout().flush();
                        acc2.lock().unwrap().push_str(&text);
                        ts.fetch_add(text.chars().count() / 4, std::sync::atomic::Ordering::Relaxed);
                    }
                    aoryu_core::StreamEvent::ThinkingDelta { text } => {
                        if !thinking_open2.load(std::sync::atomic::Ordering::Relaxed) {
                            eprint!("\n[pensando] ");
                            thinking_open2.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        eprint!("{text}");
                        let _ = std::io::stderr().flush();
                    }
                    aoryu_core::StreamEvent::Done { .. } => {
                        println!();
                        let n = tokens_streamed.load(std::sync::atomic::Ordering::Relaxed);
                        eprintln!("[tokens streamados (estimativa): {}]", n);
                    }
                    aoryu_core::StreamEvent::Error { message } => eprintln!("\n[erro stream] {message}"),
                    _ => {}
                }
                true
            })
            .await?;
        let _ = std::io::stdout().flush();
        answer_text = Some(resp.text.clone());
    } else {
        let resp = gateway.chat(&instance, &req).await?;
        println!("{}", resp.text);
        if let Some(u) = resp.usage.input_tokens {
            eprintln!("[tokens entrada={u} saída={}]", resp.usage.output_tokens.unwrap_or(0));
        }
        answer_text = Some(resp.text.clone());
    }

    if let Some(mut s) = sess {
        let _ = history_before;
        s.push(ChatMessage::user(message));
        if let Some(text) = answer_text {
            if !text.is_empty() {
                s.push(ChatMessage::assistant(text));
            }
        }
        s.provider_id = instance.provider.clone();
        s.model_id = model_id.clone();
        session::save(&s)?;
        eprintln!("[sessão {} salva · {} mensagens]", &s.id[..8.min(s.id.len())], s.messages.len());
    }
    Ok(())
}

fn gateway_catalog_context(gateway: &ApiGateway, provider: &str, model: &str) -> Option<u64> {
    // O catÃ¡logo Ã© carregado em cmd_chat; aqui apenas reutilizamos via arquivo
    // da sessÃ£o de gateway nÃ£o Ã© trivial â€” buscamos no cache em disco (barato o bastante).
    let _ = (gateway, provider, model);
    let mut cat = ModelCatalog::new();
    let _ = cat.load_cache();
    cat.get(model).and_then(|m| m.context_window)
}

fn resolve_instance<'a>(cfg: &'a AoryuConfig, provider: Option<&str>) -> Option<&'a ProviderInstance> {
    if let Some(p) = provider {
        // Aceita provider_id ("openai") ou instance_id ("openai-main").
        if let Some(i) = cfg.providers.instances.iter().find(|i| i.id == p && i.enabled) {
            return Some(i);
        }
        if let Some(i) = cfg.providers.instances.iter().find(|i| i.provider == p && i.enabled) {
            return Some(i);
        }
        return None;
    }
    cfg.default_instance()
}

// ---------------------------------------------------------------------------
// Providers / Accounts
// ---------------------------------------------------------------------------

fn add_account_flow(
    cfg: &mut AoryuConfig,
    creds: &mut CredentialManager,
    provider: &str,
    name: Option<String>,
    base_url: Option<String>,
    region: Option<String>,
    api_key: Option<String>,
    env_var: Option<String>,
    instance_opt: Option<String>,
) -> Result<ProviderInstance> {
    let reg = load_registry();
    let descriptor = reg.get(provider).cloned();
    if provider != "custom" && descriptor.is_none() {
        // Permite provedores ainda nÃ£o catalogados como customizados.
        eprintln!("Aviso: '{provider}' nÃ£o estÃ¡ no catÃ¡logo builtin; serÃ¡ registrado como endpoint personalizado.");
    }
    let account_name = name.unwrap_or_else(|| "Main".to_string());
    let instance_id = instance_opt.unwrap_or_else(|| {
        let base = account_name.to_ascii_lowercase().replace(' ', "-");
        if base == "main" || base.is_empty() {
            provider.to_string()
        } else {
            format!("{provider}-{base}")
        }
    });
    // Unicidade
    if cfg.providers.instances.iter().any(|i| i.id == instance_id) {
        anyhow::bail!("instÃ¢ncia '{instance_id}' jÃ¡ existe. Use --instance <novo-id>.");
    }

    let mut secret: Option<String> = api_key;
    let mut env_name = env_var;
    if secret.is_none() && env_name.is_none() {
        // Interativo apenas quando hÃ¡ TTY; em CI falha com mensagem clara.
        let from_env = std::env::var(format!("{}_API_KEY", provider.to_ascii_uppercase().replace('-', "_")));
        if let Ok(v) = from_env {
            secret = Some(v);
            println!("Chave obtida da variÃ¡vel de ambiente.");
        } else {
            let entered = prompt_line(&format!("API key para {provider} (Enter para pular/env var): "));
            if !entered.is_empty() {
                secret = Some(entered);
            }
        }
    }
    if env_name.is_none() {
        if let Some(sec) = &secret {
            // Se o usuÃ¡rio passou via env explicitamente, mantemos referÃªncia.
            let _ = sec;
        }
    }

    let auth_method = if env_name.is_some() { "env_var" } else { "api_key" };
    creds.add(provider, &account_name, &instance_id, auth_method, secret.as_deref(), env_name.as_deref())?;

    let mut inst = ProviderInstance::new(&instance_id, provider, &account_name);
    inst.base_url = base_url.or_else(|| descriptor.as_ref().and_then(|d| d.default_base_url.clone()));
    inst.region = region;
    if cfg.providers.instances.is_empty() {
        inst.is_default_account = true;
    }
    cfg.providers.instances.push(inst.clone());
    cfg.save()?;
    // ReferÃªncia para env_var fica no CredentialManager; limpa variÃ¡vel temporÃ¡ria.
    let _ = &mut env_name;
    Ok(inst)
}

async fn test_instance(cfg: &AoryuConfig, creds: CredentialManager, instance: &ProviderInstance) -> Result<()> {
    let gateway = ApiGateway::new(cfg.clone(), creds);
    let ctx = gateway.build_context(instance).await?;
    let adapter = gateway.adapter_for(instance);
    let report = adapter.validate_connection(&ctx).await?;
    println!("{}: {} â€” {} (latÃªncia {:?} ms, {} modelos)", instance.id, report.status.as_str(), report.message, report.latency_ms, report.models_found);
    Ok(())
}

async fn cmd_providers(action: ProvidersAction) -> Result<()> {
    let mut cfg = load_config()?;
    let reg = load_registry();
    match action {
        ProvidersAction::List { connected } => {
            if connected {
                println!("Contas conectadas/configuradas:");
                if cfg.providers.instances.is_empty() {
                    println!("  (nenhuma) â€” use `aoryu providers add <provedor>`");
                }
                for inst in &cfg.providers.instances {
                    println!("  {} ({}) â€” {}", inst.id, inst.provider, if inst.enabled { "habilitado" } else { "desabilitado" });
                }
            } else {
                println!("PROVEDORES NO REGISTRY ({}):\n", reg.len());
                for p in reg.list() {
                    println!(
                        "  {:28} {:<18} {:<14} {}",
                        p.id,
                        p.name,
                        p.status.as_str(),
                        p.default_base_url.clone().unwrap_or_default()
                    );
                }
                println!("\nEstados: catalog_only Â· planned Â· experimental Â· partial Â· fully_tested Â· deprecated");
                println!("Apenas provedores com adaptador real executam inferÃªncia; os demais aguardam integraÃ§Ã£o.");
            }
        }
        ProvidersAction::Catalog => {
            println!("CatÃ¡logo de provedores ({} entradas):\n", reg.len());
            let mut cats: Vec<&str> = reg.list().iter().map(|p| p.category.as_str()).collect();
            cats.sort();
            cats.dedup();
            for c in &cats {
                let items: Vec<_> = reg.list().iter().filter(|p| p.category.as_str() == *c).collect();
                println!("[{}] ({})", items.first().map(|p| p.category.label()).unwrap_or(c), items.len());
                for p in items {
                    println!("  - {} ({}) [{}]", p.name, p.id, p.status.as_str());
                }
                println!();
            }
        }
        ProvidersAction::Search { query } => {
            let results = reg.search(&query);
            if results.is_empty() {
                println!("Nenhum provedor encontrado para '{query}'.");
            } else {
                for p in results {
                    println!("{} â€” {} [{}] {}", p.id, p.name, p.status.as_str(), p.description);
                }
            }
        }
        ProvidersAction::Add { provider, name, base_url, region, api_key, env_var, instance } => {
            if provider == "custom" {
                let cname = name.clone().unwrap_or_else(|| prompt_line("Nome do provedor customizado: "));
                let curl = base_url.clone().unwrap_or_else(|| prompt_line("URL base (ex.: https://host/v1): "));
                let ckey = if api_key.is_none() && env_var.is_none() {
                    let k = prompt_line("API key (Enter para pular): ");
                    if k.is_empty() { None } else { Some(k) }
                } else {
                    api_key.clone()
                };
                let mut creds = CredentialManager::new()?;
                let inst = add_account_flow(&mut cfg, &mut creds, &format!("custom-{}", cname.to_ascii_lowercase().replace(' ', "-")), Some(cname), Some(curl), region, ckey, env_var, instance)?;
                println!("Provedor customizado '{}' adicionado como instÃ¢ncia '{}'.", inst.provider, inst.id);
            } else {
                let mut creds = CredentialManager::new()?;
                let inst = add_account_flow(&mut cfg, &mut creds, &provider, name, base_url, region, api_key, env_var, instance)?;
                println!("Conta '{}' ({}) adicionada.", inst.id, inst.provider);
                println!("Teste a conexÃ£o: aoryu providers test {}", inst.id);
            }
        }
        ProvidersAction::Connect { provider, name, base_url, region, api_key, env_var, instance } => {
            // `connect` = add + teste de conexÃ£o (seÃ§Ã£o 22 do prompt).
            let target_id = instance.clone().unwrap_or_else(|| provider.clone());
            Box::pin(cmd_providers(ProvidersAction::Add { provider, name, base_url, region, api_key, env_var, instance })).await?;
            let cfg2 = load_config()?;
            let creds = CredentialManager::new()?;
            match resolve_instance(&cfg2, Some(&target_id)) {
                Some(inst) => {
                    let inst = inst.clone();
                    println!("Testando conexÃ£oâ€¦");
                    test_instance(&cfg2, creds, &inst).await?;
                }
                None => println!("Conta criada; teste depois com `aoryu providers test {target_id}`."),
            }
        }
        ProvidersAction::Test { target } => {
            let creds = CredentialManager::new()?;
            match resolve_instance(&cfg, Some(&target)) {
                Some(inst) => {
                    let inst = inst.clone();
                    test_instance(&cfg, creds, &inst).await?;
                }
                None => {
                    // Tenta testar por provider_id com base_url padrÃ£o (sem conta salva).
                    match reg.get(&target) {
                        Some(d) => {
                            let mut inst = ProviderInstance::new(target.clone(), target.clone(), "test");
                            inst.base_url = d.default_base_url.clone();
                            inst.credential_ref = None;
                            test_instance(&cfg, creds, &inst).await?;
                        }
                        None => anyhow::bail!("provedor/instÃ¢ncia nÃ£o encontrado: {target}"),
                    }
                }
            }
        }
        ProvidersAction::Refresh => {
            let mut catalog = load_catalog().await;
            match catalog.refresh_from_models_dev().await {
                Ok(n) => println!("models.dev: {n} modelos sincronizados. Total no catÃ¡logo: {}", catalog.len()),
                Err(e) => println!("models.dev: {e}"),
            }
        }
        ProvidersAction::Info { provider } => {
            match reg.get(&provider) {
                Some(d) => {
                    println!("{} â€” {}", d.id, d.name);
                    println!("  categoria: {}", d.category.label());
                    println!("  status: {}", d.status.as_str());
                    println!("  website: {}", d.website);
                    println!("  docs: {}", d.api_docs_url);
                    println!("  base_url: {}", d.default_base_url.clone().unwrap_or_else(|| "(configurar)".into()));
                    println!("  protocolos: {:?}", d.protocols.iter().map(|p| p.as_str()).collect::<Vec<_>>());
                    println!("  auth: {}", d.auth_methods.join(", "));
                    println!("  modalidades: {:?}", d.modalities.iter().map(|m| m.as_str()).collect::<Vec<_>>());
                    println!("  descoberta: {}", d.discovery);
                    println!("  gateway: {} Â· requer deployment: {}", d.is_gateway, d.requires_deployment);
                    let accounts: Vec<_> = cfg.providers.instances.iter().filter(|i| i.provider == provider).collect();
                    println!("  contas configuradas: {}", accounts.len());
                    for a in accounts {
                        println!("    - {} ({})", a.id, a.account_name);
                    }
                }
                None => anyhow::bail!("provedor nÃ£o encontrado no catÃ¡logo: {provider}"),
            }
        }
        ProvidersAction::Status => {
            if cfg.providers.instances.is_empty() {
                println!("Nenhuma conta configurada.");
            } else {
                for inst in &cfg.providers.instances {
                    println!("{} ({}) â€” {}", inst.id, inst.provider, if inst.enabled { "habilitado" } else { "desabilitado" });
                }
            }
        }
        ProvidersAction::Disconnect { target } => {
            let mut found = false;
            for inst in cfg.providers.instances.iter_mut() {
                if inst.id == target || inst.provider == target {
                    inst.enabled = false;
                    found = true;
                }
            }
            if !found {
                anyhow::bail!("instÃ¢ncia nÃ£o encontrada: {target}");
            }
            cfg.save()?;
            println!("'{target}' desabilitado (credencial preservada; use `remove` para apagar).");
        }
        ProvidersAction::Remove { target } => {
            let before = cfg.providers.instances.len();
            cfg.providers.instances.retain(|i| i.id != target && i.provider != target);
            if cfg.providers.instances.len() == before {
                anyhow::bail!("instÃ¢ncia nÃ£o encontrada: {target}");
            }
            let mut creds = CredentialManager::new()?;
            let _ = creds.remove(&format!("credential:{target}"));
            cfg.save()?;
            println!("'{target}' removido.");
        }
    }
    Ok(())
}

async fn cmd_accounts(action: AccountsAction) -> Result<()> {
    let mut cfg = load_config()?;
    match action {
        AccountsAction::List => {
            let creds = CredentialManager::new()?;
            if cfg.providers.instances.is_empty() {
                println!("Nenhuma conta. Use `aoryu accounts add <provedor>`.");
                return Ok(());
            }
            for inst in &cfg.providers.instances {
                let entry = inst.credential_ref.as_deref().and_then(|r| creds.get_entry(r));
                let fp = entry.and_then(|e| e.fingerprint.clone());
                println!(
                    "{} ({}) conta='{}' auth={} fingerprint={} padrÃ£o={}",
                    inst.id,
                    inst.provider,
                    inst.account_name,
                    entry.map(|e| e.auth_method.as_str()).unwrap_or("â€”"),
                    mask_fingerprint(&fp),
                    inst.is_default_account
                );
            }
            println!("\nBackend de segredos: {}", creds.backend);
        }
        AccountsAction::Add { provider, name, base_url, api_key, env_var, instance } => {
            let mut creds = CredentialManager::new()?;
            let inst = add_account_flow(&mut cfg, &mut creds, &provider, name, base_url, None, api_key, env_var, instance)?;
            println!("Conta '{}' adicionada (segredo protegido, backend: {}).", inst.id, creds.backend);
        }
        AccountsAction::Test { account } => {
            let creds = CredentialManager::new()?;
            match resolve_instance(&cfg, Some(&account)) {
                Some(inst) => {
                    let inst = inst.clone();
                    test_instance(&cfg, creds, &inst).await?;
                }
                None => anyhow::bail!("conta nÃ£o encontrada: {account}"),
            }
        }
        AccountsAction::SetDefault { account } => {
            let mut found = false;
            for inst in cfg.providers.instances.iter_mut() {
                let is = inst.id == account;
                inst.is_default_account = is;
                if is {
                    found = true;
                }
            }
            if !found {
                anyhow::bail!("conta nÃ£o encontrada: {account}");
            }
            cfg.save()?;
            println!("Conta padrÃ£o definida: {account}");
        }
        AccountsAction::Remove { account } => {
            let before = cfg.providers.instances.len();
            cfg.providers.instances.retain(|i| i.id != account);
            if cfg.providers.instances.len() == before {
                anyhow::bail!("conta nÃ£o encontrada: {account}");
            }
            let mut creds = CredentialManager::new()?;
            let _ = creds.remove(&format!("credential:{account}"));
            cfg.save()?;
            println!("Conta '{account}' removida (credencial apagada do cofre).");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Models / Catalog
// ---------------------------------------------------------------------------

/// Baixa um GGUF do Hugging Face (resumÃ­vel via curl) para o diretÃ³rio local
/// padrÃ£o (`[models] local_model_dirs[0]` ou `~/models`).
async fn cmd_models_download(cfg: &AoryuConfig, repo_quant: &str, file_override: Option<&str>) -> Result<()> {
    let (repo, quant) = match repo_quant.rsplit_once(':') {
        Some((r, q)) if !q.is_empty() && !r.contains(' ') => (r.to_string(), Some(q.to_string())),
        _ => (repo_quant.to_string(), None),
    };
    let url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()?;
    let resp = client.get(&url).send().await.context("consultar HF")?;
    if !resp.status().is_success() {
        anyhow::bail!("HF API {} para {repo} (verifique owner/repo)", resp.status());
    }
    let v: serde_json::Value = resp.json().await.context("JSON HF")?;
    let siblings = v.get("siblings").and_then(|s| s.as_array()).cloned().unwrap_or_default();
    let pick = |pred: &dyn Fn(&str) -> bool| -> Option<(String, Option<u64>)> {
        siblings.iter().find_map(|s| {
            let name = s.get("rfilename").and_then(|x| x.as_str())?;
            if pred(name) {
                Some((name.to_string(), s.get("size").and_then(|x| x.as_u64())))
            } else {
                None
            }
        })
    };
    let chosen = if let Some(f) = file_override {
        pick(&|n| n == f)
    } else if let Some(q) = &quant {
        let ql = q.to_ascii_lowercase();
        pick(&|n| n.to_ascii_lowercase().ends_with(".gguf") && n.to_ascii_lowercase().contains(&ql))
    } else {
        pick(&|n| n.to_ascii_lowercase().ends_with(".gguf"))
    };
    let (rfilename, expected_size) = chosen.context(format!("nenhum .gguf adequado em {repo} (use --file <nome>)"))?;
    let file_name = std::path::Path::new(&rfilename)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| rfilename.clone());
    let dir = cfg
        .models
        .local_model_dirs
        .first()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("USERPROFILE").unwrap_or_else(|_| std::env::var("HOME").unwrap_or_else(|_| ".".into()));
            std::path::PathBuf::from(home).join("models")
        });
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(&file_name);
    let dl_url = format!("https://huggingface.co/{repo}/resolve/main/{rfilename}");
    println!("Baixando {rfilename} â†’ {}", dest.display());
    let status = std::process::Command::new("curl")
        .args(["-L", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o"])
        .arg(&dest)
        .arg(&dl_url)
        .status()
        .context("curl nÃ£o encontrado no PATH (instale curl ou use `hf download`)")?;
    if !status.success() {
        anyhow::bail!("curl falhou com exit {:?}", status.code());
    }
    if let Some(exp) = expected_size {
        let got = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        if got != exp {
            eprintln!("AVISO: tamanho final {got} difere do esperado {exp} (download pode estar incompleto; rode de novo para resumir).");
        }
    }
    println!("Download concluÃ­do: {}", dest.display());
    println!("PrÃ³ximo: aoryu models scan Â· aoryu models load {} --auto-fit", dest.display());
    Ok(())
}

fn cmd_engine(action: EngineAction) -> Result<()> {
    match action {
        EngineAction::Info { model } => {
            let path = std::path::Path::new(&model);
            let g = aoryu_engine::GgufFile::open(path)
                .with_context(|| format!("nÃ£o foi possÃ­vel abrir o GGUF {model}"))?;
            let cfg = aoryu_engine::ModelConfig::from_gguf(&g)?;
            println!("GGUF v{} â€” {} ({} bytes)", g.version, model, g.data.len());
            println!(
                "  arquitetura: {} Â· {} camadas Â· {} dim Â· {} FF Â· {} heads ({} KV) Â· head_dim {} Â· ctx {} Â· rope_theta {}",
                cfg.architecture, cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.context_length, cfg.rope_theta
            );
            println!("  vocabulÃ¡rio: {} tokens Â· eos={:?}", cfg.vocab_size, g.meta_u64("tokenizer.ggml.eos_token_id"));
            let mut by_type: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            for t in &g.tensors {
                *by_type.entry(t.ty.name()).or_insert(0) += 1;
            }
            println!("  tensores: {} ({:?})", g.tensors.len(), by_type);
            println!("  motor nativo (aoryu-engine): CPU, Qwen2/Llama, quantizaÃ§Ãµes F32/F16/Q4_K/Q6_K/Q8_0/Q4_0");
            for t in &g.tensors {
                if t.name.starts_with("blk.0.") || t.name == "token_embd.weight" || t.name == "output.weight" {
                    println!("    {} {:?} {}", t.name, t.dims, t.ty.name());
                }
            }
        }
        EngineAction::Devices => {
            let cfg = load_config()?;
            let sys = sysinfo::collect();
            let rep = aoryu_engine::detect_device_report();
            let ram_cap = cfg.resources.ram_budget_mb(sys.ram_total_mb);
            let vram_cap = cfg.resources.vram_budget_mb(sys.vram_total_mb);
            println!("Dispositivos do motor nativo (aoryu-engine):");
            println!("  cpu: disponivel - {} nucleos - RAM total {} MB - teto RAM {} MB", rep.cpu_cores, rep.ram_total_mb, ram_cap);
            println!(
                "  cuda: {} - GPU {} - VRAM {} MB - teto VRAM {:?} MB",
                if rep.cuda_available { "disponivel (driver NVIDIA detectado)" } else { "indisponivel" },
                rep.gpu_name.clone().unwrap_or_else(|| "-".into()),
                rep.vram_total_mb.unwrap_or(0),
                vram_cap
            );
            println!(
                "  vulkan: {} (execucao GPU Vulkan ainda nao implementada; fallback CPU)",
                if rep.vulkan_available { "runtime vulkan-1.dll detectado" } else { "indisponivel" }
            );
            println!("  padrao --device auto: usa CUDA se os pesos couberem no teto de VRAM; senao CPU.");
        }
        EngineAction::Run { model, message, system, max_tokens, ctx, temperature, top_p, seed, raw, threads, device } => {
            let device = aoryu_engine::DevicePreference::parse(&device)
                .ok_or_else(|| anyhow::anyhow!("--device invalido: '{device}' (use auto|cpu|cuda|vulkan)"))?;
            let cfg = load_config()?;
            let t0 = std::time::Instant::now();
            let mut engine = aoryu_engine::Engine::new_with_options(
                std::path::Path::new(&model),
                ctx,
                threads,
                device,
                &cfg.resources,
            )
            .with_context(|| format!("falha ao carregar {model} no motor nativo"))?;
            let c = engine.cfg.clone();
            if let Some(note) = &engine.gpu_note {
                eprintln!("nota GPU: {note}");
            }
            eprintln!("dispositivo: {}", engine.device);
            eprintln!(
                "motor nativo aoryu-engine v{} Â· {} Â· {} camadas Â· ctx {}/{} Â· threads {} Â· carregado em {:.2}s",
                aoryu_core::VERSION, c.architecture, c.n_layer, ctx, engine.max_seq(), engine.threads(), t0.elapsed().as_secs_f32()
            );
            let prompt_tokens = if raw {
                engine.tokenizer.encode(&message)
            } else {
                engine.tokenizer.chatml_encode(system.as_deref(), &message)
            };
            eprintln!("prompt: {} tokens Â· gerando atÃ© {} tokens", prompt_tokens.len(), max_tokens);
            let opts = aoryu_engine::GenerateOptions { max_tokens, temperature, top_p, seed };
            let t1 = std::time::Instant::now();
            let mut on_text = |t: &str| aoryu_engine::print_stream(t);
            let ids = engine.generate(&prompt_tokens, &opts, &mut on_text)?;
            println!();
            let dt = t1.elapsed().as_secs_f32();
            eprintln!("{} tokens em {:.2}s ({:.2} tok/s)", ids.len(), dt, if dt > 0.0 { ids.len() as f32 / dt } else { 0.0 });
        }
    }
    Ok(())
}

async fn cmd_engines(action: EnginesAction) -> Result<()> {
    match action {
        EnginesAction::Install { engine, backend } => {
            match engine.to_ascii_lowercase().as_str() {
                "llama" | "llama.cpp" | "llama-cpp" => {
                    let be = match backend.as_deref().map(|b| b.to_ascii_lowercase()) {
                        Some(ref b) if b != "auto" => b.clone(),
                        _ => {
                            let sys = sysinfo::collect();
                            aoryu_runtime::manager::preferred_backend(sys.gpu_name.as_deref()).to_string()
                        }
                    };
                    println!("Instalando llama.cpp (backend {be}) em {}â€¦", aoryu_core::data_dir().join("engines").join("llama.cpp").display());
                    let path = aoryu_runtime::manager::install_llama_cpp(&be).await?;
                    println!("llama-server instalado: {}", path.display());
                    println!("Verifique: \"{}\" --version", path.display());
                }
                "strata" | "rustingstrata" => {
                    if let Some(p) = aoryu_runtime::manager::find_strata_executable() {
                        println!("RustingStrata jÃ¡ instalado: {}", p.display());
                    } else {
                        anyhow::bail!("RustingStrata nÃ£o encontrado. Instale pelo instalador oficial e rode `aoryu engines path`.");
                    }
                }
                other => anyhow::bail!("motor desconhecido: '{other}' (use llama|strata)"),
            }
            Ok(())
        }
        EnginesAction::Path => {
            match aoryu_runtime::manager::find_llama_server() {
                Some(p) => println!("llama-server: {}", p.display()),
                None => println!("llama-server: nÃ£o encontrado (instale com `aoryu engines install llama`)"),
            }
            match aoryu_runtime::manager::find_strata_executable() {
                Some(p) => println!("rustingstrata: {}", p.display()),
                None => println!("rustingstrata: nÃ£o encontrado"),
            }
            Ok(())
        }
    }
}

async fn cmd_models(action: ModelsAction) -> Result<()> {
    let mut cfg = load_config()?;
    let mut catalog = load_catalog().await;
    match action {
        ModelsAction::List { local, provider } => {
            let q = ModelQuery {
                text: String::new(),
                provider,
                local_only: local,
                ..Default::default()
            };
            let results = catalog.search(&q);
            if results.is_empty() {
                println!("Nenhum modelo no catÃ¡logo local. Rode `aoryu catalog refresh --all` ou `aoryu models scan`.");
                return Ok(());
            }
            for m in results.iter().take(300) {
                let price = match m.price_input_per_1m {
                    Some(p) => format!("${p:.2}/1M in"),
                    None => "preÃ§o â€”".to_string(),
                };
                let ctx = m.context_window.map(|c| format!("{c} ctx")).unwrap_or_else(|| "ctx â€”".into());
                let access = if m.accessible { "acessÃ­vel" } else if m.is_local { "local" } else { "pÃºblico" };
                println!("  [{access}] {}/{} â€” {} Â· {} Â· {}", m.provider_id, m.id, m.name, ctx, price);
            }
            if results.len() > 300 {
                println!("â€¦e mais {} (use search para filtrar)", results.len() - 300);
            }
        }
        ModelsAction::Search { query, provider, vision, tools, local, free, context_min, max_price } => {
            let q = ModelQuery {
                text: query.clone(),
                provider,
                vision,
                tools,
                local_only: local,
                free_only: free,
                context_min,
                max_price_per_1m: max_price,
            };
            let results = catalog.search(&q);
            if results.is_empty() {
                println!("Nenhum modelo para '{query}'. Atualize o catÃ¡logo: `aoryu catalog refresh --all`.");
                return Ok(());
            }
            for m in results.iter().take(100) {
                println!("  {}/{} â€” {} ({})", m.provider_id, m.id, m.name, m.source);
            }
        }
        ModelsAction::Scan => {
            let mgr = RuntimeManager::new(cfg.clone());
            println!("Detectando runtimes locaisâ€¦");
            let detected = mgr.detect().await;
            if detected.is_empty() {
                println!("  nenhum runtime respondendo (Ollama/llama.cpp/LM Studio/vLLM).");
            }
            for r in &detected {
                println!("  {} {} â€” {} modelos", r.kind, r.base_url, r.models.len());
                for m in &r.models {
                    catalog.add_or_update(m.clone());
                }
            }
            println!("\nArquivos de modelo em diretÃ³rios configurados/padrÃ£o:");
            let files = mgr.scan_model_dirs();
            if files.is_empty() {
                println!("  nenhum .gguf/.safetensors encontrado. Configure [models] local_model_dirs no config.toml.");
            } else {
                for f in files.iter().take(50) {
                    println!("  {} ({} MB, {})", f.path, f.size_mb, f.format);
                }
            }
            let _ = catalog.save_cache();
        }
        ModelsAction::Refresh { all, provider } => {
            if all || provider.is_none() {
                match catalog.refresh_from_models_dev().await {
                    Ok(n) => println!("models.dev: {n} modelos."),
                    Err(e) => println!("models.dev: {e}"),
                }
                match catalog.refresh_from_openrouter().await {
                    Ok(n) => println!("openrouter: {n} modelos."),
                    Err(e) => println!("openrouter: {e}"),
                }
                println!("Total no catÃ¡logo: {}", catalog.len());
            } else if let Some(p) = provider {
                // Descoberta direta via conta conectada, quando suportada.
                let creds = CredentialManager::new()?;
                let gateway = ApiGateway::new(cfg.clone(), creds);
                match resolve_instance(&cfg, Some(&p)) {
                    Some(inst) => {
                        let inst = inst.clone();
                        let ctx = gateway.build_context(&inst).await?;
                        let adapter = gateway.adapter_for(&inst);
                        match adapter.discover_models(&ctx).await {
                            Ok(models) => {
                                let n = models.len();
                                catalog.add_many(models);
                                let _ = catalog.save_cache();
                                println!("{p}: {n} modelos descobertos pela conta.");
                            }
                            Err(e) => println!("{p}: {e} (cadastro manual ou catÃ¡logo pÃºblico podem ser usados)"),
                        }
                    }
                    None => println!("Nenhuma conta para '{p}'. Conecte com `aoryu accounts add {p}`."),
                }
            }
        }
        ModelsAction::Inspect { model } => {
            match catalog.get(&model) {
                Some(m) => {
                    println!("{} â€” {}", m.id, m.name);
                    println!("  provedor: {} Â· criador: {}", m.provider_id, m.creator.clone().unwrap_or_else(|| "â€”".into()));
                    println!("  famÃ­lia: {} Â· tipo: {}", m.family.clone().unwrap_or_else(|| "â€”".into()), m.model_type.clone().unwrap_or_else(|| "â€”".into()));
                    println!("  contexto: {} Â· saÃ­da mÃ¡x: {}", m.context_window.map(|c| c.to_string()).unwrap_or_else(|| "â€”".into()), m.max_output_tokens.map(|c| c.to_string()).unwrap_or_else(|| "â€”".into()));
                    println!("  entrada: {:?} Â· saÃ­da: {:?}", m.input_modalities.iter().map(|x| x.as_str()).collect::<Vec<_>>(), m.output_modalities.iter().map(|x| x.as_str()).collect::<Vec<_>>());
                    println!("  reasoning: {:?} Â· tools: {:?} Â· streaming: {:?} Â· vision: {:?} Â· json: {:?} Â· structured: {:?}", m.supports_reasoning, m.supports_tools, m.supports_streaming, m.supports_vision, m.supports_json_mode, m.supports_structured_output);
                    println!("  preÃ§o in/out por 1M: {:?} / {:?} USD", m.price_input_per_1m, m.price_output_per_1m);
                    println!("  local: {} Â· gratuito: {:?} Â· acessÃ­vel: {}", m.is_local, m.is_free, m.accessible);
                    println!("  fonte: {} Â· confianÃ§a: {:?} Â· atualizado: {}", m.source, m.confidence, m.updated_at.clone().unwrap_or_else(|| "â€”".into()));
                }
                None => println!("Modelo nÃ£o encontrado no catÃ¡logo local: {model}\nAtualize: aoryu catalog refresh --all"),
            }
        }
        ModelsAction::Compare { a, b } => {
            let ma = catalog.get(&a);
            let mb = catalog.get(&b);
            match (ma, mb) {
                (Some(x), Some(y)) => {
                    println!("{:<22} {:<28} {:<28}", "", x.id, y.id);
                    println!("{:<22} {:<28} {:<28}", "provedor", x.provider_id, y.provider_id);
                    println!("{:<22} {:<28} {:<28}", "contexto", x.context_window.map(|c| c.to_string()).unwrap_or_else(|| "â€”".into()), y.context_window.map(|c| c.to_string()).unwrap_or_else(|| "â€”".into()));
                    println!("{:<22} {:<28} {:<28}", "preÃ§o in/1M", x.price_input_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "â€”".into()), y.price_input_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "â€”".into()));
                    println!("{:<22} {:<28} {:<28}", "preÃ§o out/1M", x.price_output_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "â€”".into()), y.price_output_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "â€”".into()));
                    println!("{:<22} {:<28} {:<28}", "tools", format!("{:?}", x.supports_tools), format!("{:?}", y.supports_tools));
                    println!("{:<22} {:<28} {:<28}", "vision", format!("{:?}", x.supports_vision), format!("{:?}", y.supports_vision));
                    println!("{:<22} {:<28} {:<28}", "reasoning", format!("{:?}", x.supports_reasoning), format!("{:?}", y.supports_reasoning));
                    println!("{:<22} {:<28} {:<28}", "local", x.is_local, y.is_local);
                    println!("{:<22} {:<28} {:<28}", "fonte", x.source, y.source);
                }
                _ => println!("Um dos modelos nÃ£o estÃ¡ no catÃ¡logo local. Rode `aoryu catalog refresh --all` primeiro."),
            }
        }
        ModelsAction::Use { model } => {
            if let Some((p, m)) = model.split_once('/') {
                cfg.models.default_provider = p.to_string();
                cfg.models.default_model = m.to_string();
            } else {
                cfg.models.default_model = model.clone();
            }
            cfg.save()?;
            println!("Modelo padrÃ£o: {} / {}", cfg.models.default_provider, cfg.models.default_model);
        }
        ModelsAction::Status => {
            let mgr = RuntimeManager::new(cfg.clone());
            let detected = mgr.detect().await;
            if detected.is_empty() {
                println!("Nenhum runtime local respondendo.");
            }
            for r in &detected {
                println!("{} {} â€” saudÃ¡vel={} modelos={}", r.kind, r.base_url, r.healthy, r.models.len());
            }
            let procs = mgr.list_processes().await;
            println!("\nProcessos gerenciados: {}", procs.len());
            for p in procs {
                println!("  {} ({}) pid={:?} {}", p.id, p.runtime, p.pid, p.base_url);
            }
        }
        ModelsAction::Load {
            model, foreground, background: bg_flag, port, gpu_layers, auto_fit, ctx_size, threads,
            parallel, engine, backend, device, kv_type, flash_attn, load_mode, ubatch_size,
            cache_ram_mb, draft_model, cpu_moe, n_cpu_moe, moe_cache_mib, ram_margin, max_ram,
            auto_unload, llama_server, no_install, force, extra_args,
        } => {
            if !std::path::Path::new(&model).is_file() {
                anyhow::bail!("arquivo de modelo nÃ£o encontrado: {model}");
            }
            if let Some(p) = &llama_server {
                if !p.exists() {
                    anyhow::bail!("--llama-server aponta para caminho inexistente: {}", p.display());
                }
                aoryu_runtime::manager::set_llama_server_override(p.clone());
            }
            let mgr = RuntimeManager::new(cfg.clone());
            let p = port.unwrap_or(8080);
            let background = if foreground { false } else { true };
            let _ = bg_flag;
            let sys = sysinfo::collect();
            let res = &cfg.resources;
            let ram_budget = res.ram_budget_mb(sys.ram_total_mb);
            let vram_budget = res.vram_budget_mb(sys.vram_total_mb);
            let kv_effective = kv_type.clone().unwrap_or_else(|| res.kv_cache_type.clone());
            let gguf_info = aoryu_runtime::gguf::parse_gguf_header(std::path::Path::new(&model)).ok();
            let file_size_mb = std::fs::metadata(&model).map(|m| m.len() / 1024 / 1024).unwrap_or(0);

            // --- Plano de carga (transparente) + guardrail de produÃ§Ã£o ---
            // Footprint estimado: pesos Ã—1.25 (buffers) deve caber em
            // RAM(teto) + VRAM(teto); caso contrÃ¡rio RECUSA sem --force.
            let footprint_mb = (file_size_mb as f64 * 1.25) as u64;
            let combined_budget: Option<u64> = match (ram_budget > 0, vram_budget) {
                (true, Some(v)) => Some(ram_budget + v),
                (true, None) => Some(ram_budget),
                (false, Some(v)) => Some(v),
                (false, None) => None,
            };
            if let (Some(budget), true) = (combined_budget, file_size_mb > 0) {
                if footprint_mb > budget && !force {
                    anyhow::bail!(
                        "recusado pelos tetos de recursos: modelo ~{file_size_mb} MB (footprint ~{footprint_mb} MB) excede o orÃ§amento combinado RAM+VRAM de {budget} MB (RAM teto {ram_budget} MB Â· VRAM teto {:?} MB). Aumente [resources] no config ou use --force ciente do risco.",
                        vram_budget.unwrap_or(0)
                    );
                }
                if footprint_mb > budget {
                    eprintln!("AVISO: --force ativo; footprint estimado excede o orÃ§amento ({footprint_mb} > {budget} MB).");
                }
            }

            // Backend/GPU: auto = CUDA em RTX 2060+ (Turing+), Vulkan nas
            // demais GPUs, CPU sem GPU. Flag explÃ­cita vence.
            let gpu_name = sys.gpu_name.clone();
            let backend_arg = backend.clone().unwrap_or_else(|| "auto".to_string()).to_ascii_lowercase();
            let mut resolved_backend = if backend_arg == "auto" {
                aoryu_runtime::manager::preferred_backend(gpu_name.as_deref()).to_string()
            } else {
                backend_arg.clone()
            };
            // Threads de CPU para a parte que roda fora da GPU (hÃ­brido).
            let cores = sys.cpu_cores.max(1);
            let default_threads = if cores > 1 { cores - 1 } else { 1 };
            let threads_eff = threads.map(|t| t.clamp(1, cores));

            let engine_l = engine.to_ascii_lowercase();
            if engine_l == "strata" {
                // Strata: --gpu roda na GPU e manda para CPU/RAM os experts que
                // nÃ£o cabem na VRAM; os tetos de recursos sÃ£o repassados.
                let be = resolved_backend.clone();
                let ctx_eff = ctx_size.unwrap_or(8192);
                let (max_ram_opt, ram_margin_opt) = if let Some(m) = max_ram {
                    (Some(m), None)
                } else if let Some(rm) = ram_margin {
                    (None, Some(rm))
                } else if ram_budget > 0 && sys.ram_total_mb > 0 {
                    (None, Some(sys.ram_total_mb.saturating_sub(ram_budget).max(512)))
                } else {
                    (None, Some(512))
                };
                let cache_ram = Some(if res.prompt_cache_ram_mb > 0 { res.prompt_cache_ram_mb } else { 2048 });
                let opts = aoryu_runtime::manager::StrataOptions {
                    backend: be.clone(),
                    device: device.clone(),
                    parallel,
                    threads: threads_eff.or(Some(default_threads)),
                    ctx: Some(ctx_eff),
                    kv: Some(kv_effective.clone()),
                    vram_margin_mb: Some(res.vram_reserve_mb),
                    ram_margin_mb: ram_margin_opt,
                    max_ram_mb: max_ram_opt,
                    cache_ram_mb: cache_ram,
                    auto_unload_secs: auto_unload,
                };
                println!(
                    "Plano: engine=strata backend={be} device={:?} threads={:?} ctx={ctx_eff} kv={} paralelo={:?} vramMargem={}MB ramMargem={:?}MB ramMax={:?}MB cacheRam={:?}MB RAMtet={ram_budget}MB VRAMtet={vram_budget:?}MB",
                    opts.device,
                    opts.threads,
                    aoryu_runtime::manager::strata_kv_type(&kv_effective),
                    parallel,
                    res.vram_reserve_mb,
                    opts.ram_margin_mb,
                    opts.max_ram_mb,
                    opts.cache_ram_mb
                );
                let mp = mgr.load_strata(&model, p, &opts, background).await?;
                println!("Modelo carregando via Strata: {} (PID {:?}, {})", mp.id, mp.pid, mp.base_url);
                println!("Log: {}", mp.log_path);
                println!("Conecte: aoryu accounts add strata --base-url http://127.0.0.1:{p}/v1 --instance strata-local");
            } else if engine_l == "llama" {
                // Localiza o llama-server; se ausente, instala o release oficial.
                if aoryu_runtime::manager::find_llama_server().is_none() {
                    if no_install {
                        anyhow::bail!("llama-server nÃ£o encontrado (use --llama-server <caminho>, AORYU_LLAMA_SERVER, ou `aoryu engines install llama`)");
                    }
                    println!("llama-server nÃ£o encontrado; baixando release oficial do llama.cpp (backend {resolved_backend})â€¦");
                    let installed = aoryu_runtime::manager::install_llama_cpp(&resolved_backend).await?;
                    println!("llama-server instalado em {}", installed.display());
                }
                if let Some(p) = aoryu_runtime::manager::find_llama_server() {
                    println!("llama-server: {}", p.display());
                }
                // O build instalado pode ser de outro backend (ex.: Vulkan num
                // PC NVIDIA): ajusta o backend ao que ele anuncia.
                let effective_backend = aoryu_runtime::manager::backend_for_llama_binary(&resolved_backend);
                if effective_backend != resolved_backend {
                    println!(
                        "Backend ajustado para '{effective_backend}' conforme o build do llama-server (dispositivos: {:?}).",
                        aoryu_runtime::manager::llama_available_devices()
                    );
                    resolved_backend = effective_backend;
                }
                // Probe de flags no --help do build instalado (builds variam).
                let supports = |hint: &str| aoryu_runtime::manager::llama_server_supports(hint);
                let mut extra: Vec<String> = Vec::new();
                let push_flag = |extra: &mut Vec<String>, flag: &str, value: &str, hint: &str, explicit: bool| {
                    if supports(hint) {
                        extra.push(flag.to_string());
                        extra.push(value.to_string());
                    } else if explicit {
                        eprintln!("AVISO: llama-server instalado nÃ£o anuncia '{hint}'; ignorando {flag} {value}.");
                    }
                };

                // ResoluÃ§Ã£o do -ngl: flag > auto-fit do GGUF (padrÃ£o) > auto do
                // llama.cpp (--fit). A maior parte das camadas vai para a GPU
                // que couber no teto de VRAM; o resto roda no CPU/RAM.
                let ctx_for_est = ctx_size.map(|c| c as u64).unwrap_or(8192);
                let auto_computed = if gpu_layers.is_none() && resolved_backend != "cpu" {
                    gguf_info.as_ref().and_then(|info| {
                        vram_budget.and_then(|b| aoryu_runtime::gguf::recommend_gpu_layers(info, ctx_for_est, b, &kv_effective))
                    })
                } else {
                    None
                };
                let ngl_value: Option<String> = if let Some(n) = gpu_layers {
                    Some(n.to_string())
                } else if resolved_backend == "cpu" {
                    Some("0".to_string())
                } else if let Some(n) = auto_computed {
                    let layers = gguf_info.as_ref().and_then(|i| i.block_count).unwrap_or(n as u64);
                    println!(
                        "Auto-fit: {n}/{layers} camadas na GPU (VRAM teto {:?} MB, KV {kv_effective}, ctx {ctx_for_est}); restante no CPU/RAM.",
                        vram_budget.unwrap_or(0)
                    );
                    Some(n.to_string())
                } else if auto_fit {
                    eprintln!("Auto-fit indisponÃ­vel (metadados GGUF/orÃ§amento); usando -ngl auto do llama.cpp (--fit).");
                    Some("auto".to_string())
                } else {
                    None
                };
                let partial_offload = gguf_info
                    .as_ref()
                    .and_then(|i| i.block_count)
                    .zip(ngl_value.as_deref().and_then(|v| v.parse::<u64>().ok()))
                    .map(|(layers, ngl)| ngl > 0 && ngl < layers)
                    .unwrap_or(false);

                if let Some(ngl) = &ngl_value {
                    push_flag(&mut extra, "-ngl", ngl, "-ngl", true);
                }
                // Dispositivo GPU: flag > escolha pelo backend detectado.
                let mut device_eff = device.clone();
                if device_eff.is_none() {
                    if resolved_backend == "cpu" {
                        if supports("--device") {
                            extra.push("--device".to_string());
                            extra.push("none".to_string());
                        }
                    } else if let Some(d) = aoryu_runtime::manager::pick_llama_device(&resolved_backend) {
                        device_eff = Some(d);
                    } else if resolved_backend != "auto" {
                        // Build nÃ£o anunciou o dispositivo: pede o backend mesmo assim.
                        let upper = match resolved_backend.as_str() {
                            "cuda" => "CUDA0",
                            "vulkan" => "Vulkan0",
                            "hip" | "rocm" => "ROCm0",
                            "metal" => "Metal0",
                            other => other,
                        };
                        device_eff = Some(upper.to_string());
                    }
                }
                if let Some(d) = &device_eff {
                    push_flag(&mut extra, "--device", d, "--device", true);
                }
                // --fit/--fit-target: sÃ³ quando o build anuncia (novo o bastante).
                if supports("--fit-target") {
                    extra.push("--fit-target".to_string());
                    extra.push(res.vram_reserve_mb.to_string());
                }
                if let Some(n) = ctx_size {
                    extra.push("-c".to_string());
                    extra.push(n.to_string());
                }
                // Threads de CPU: explÃ­citas ou padrÃ£o (cores-1) no offload parcial.
                let llama_threads = threads_eff.or(if partial_offload || resolved_backend == "cpu" {
                    Some(default_threads)
                } else {
                    None
                });
                if let Some(n) = llama_threads {
                    extra.push("-t".to_string());
                    extra.push(n.to_string());
                }
                if let Some(n) = parallel {
                    extra.push("-np".to_string());
                    extra.push(n.to_string());
                }
                // MoE: experts pesados no CPU/RAM (VRAM fica para atenÃ§Ã£o/densas).
                if cpu_moe && supports("--cpu-moe") {
                    extra.push("--cpu-moe".to_string());
                }
                if let Some(n) = n_cpu_moe {
                    push_flag(&mut extra, "--n-cpu-moe", &n.to_string(), "--n-cpu-moe", true);
                }
                if let Some(n) = moe_cache_mib {
                    push_flag(&mut extra, "--moe-cache-mib", &n.to_string(), "--moe-cache-mib", true);
                }
                // KV quantizado (regra de produÃ§Ã£o: menos VRAM, perda desprezÃ­vel).
                if supports("--cache-type-k") {
                    extra.push("-ctk".to_string());
                    extra.push(kv_effective.clone());
                    extra.push("-ctv".to_string());
                    extra.push(kv_effective.clone());
                }
                let fa = flash_attn.clone().unwrap_or_else(|| res.flash_attention.clone());
                if !fa.is_empty() && fa != "auto" || flash_attn.is_some() {
                    push_flag(&mut extra, "-fa", &fa, "--flash-attn", flash_attn.is_some());
                }
                let lm = load_mode.clone().unwrap_or_else(|| res.load_mode.clone());
                if lm != "auto" || true {
                    push_flag(&mut extra, "-lm", &lm, "--load-mode", load_mode.is_some());
                }
                let ub = ubatch_size.or(res.ubatch_size);
                if let Some(n) = ub {
                    push_flag(&mut extra, "-ub", &n.to_string(), "--ubatch-size", ubatch_size.is_some());
                }
                let cram = cache_ram_mb.unwrap_or(res.prompt_cache_ram_mb);
                if cram != 0 {
                    push_flag(&mut extra, "-cram", &cram.to_string(), "--cache-ram", cache_ram_mb.is_some());
                }
                if let Some(draft) = &draft_model {
                    if supports("--spec-draft-model") {
                        extra.push("--spec-draft-model".to_string());
                        extra.push(draft.clone());
                        if supports("--spec-type") {
                            extra.push("--spec-type".to_string());
                            extra.push("draft-simple".to_string());
                        }
                    } else {
                        eprintln!("AVISO: build sem suporte a --spec-draft-model; decoding especulativo ignorado.");
                    }
                }
                extra.extend(extra_args.iter().cloned());
                println!(
                    "Plano: engine=llama backend={resolved_backend} device={:?} ngl={} threads={:?} fit-target={}MB kv={kv_effective} ctx={:?} ramTeto={ram_budget}MB vramTeto={vram_budget:?}MB args_extras={}",
                    device_eff,
                    ngl_value.clone().unwrap_or_else(|| "auto(--fit)".to_string()),
                    llama_threads,
                    res.vram_reserve_mb,
                    ctx_size,
                    extra.len()
                );
                if file_size_mb > 0 {
                    let (_fits, msg) = aoryu_runtime::process::estimate_fit(file_size_mb, sys.vram_total_mb, sys.ram_total_mb, 0.15);
                    println!("Estimativa ({file_size_mb} MB, VRAM {}): {msg}", sys.vram_label());
                }
                let mp = mgr.load_llama(&model, p, &extra, background).await?;
                println!("Modelo carregando via llama.cpp: {} (PID {:?}, {})", mp.id, mp.pid, mp.base_url);
                println!("Log: {}", mp.log_path);
            } else {
                anyhow::bail!("engine desconhecida: '{engine}' (use llama|strata)");
            }
        }
        ModelsAction::Download { repo, file } => {
            cmd_models_download(&cfg, &repo, file.as_deref()).await?;
        }
        ModelsAction::Unload { id } => {
            let mgr = RuntimeManager::new(cfg.clone());
            mgr.unload(&id).await?;
            println!("Processo '{id}' encerrado.");
        }
        ModelsAction::Restart { id } => {
            let mgr = RuntimeManager::new(cfg.clone());
            let mp = mgr.restart(&id).await?;
            println!("Processo '{id}' reiniciado (PID {:?}, {})", mp.pid, mp.base_url);
        }
        ModelsAction::StopAll => {
            let mgr = RuntimeManager::new(cfg.clone());
            let n = mgr.stop_all().await;
            println!("{n} processo(s) gerenciado(s) encerrado(s).");
        }
    }
    Ok(())
}

async fn cmd_catalog(action: CatalogAction) -> Result<()> {
    let mut catalog = load_catalog().await;
    match action {
        CatalogAction::Refresh { all, provider } => {
            if all || provider.is_none() {
                match catalog.refresh_from_models_dev().await {
                    Ok(n) => println!("models.dev: {n} modelos sincronizados."),
                    Err(e) => println!("models.dev: {e}"),
                }
                match catalog.refresh_from_openrouter().await {
                    Ok(n) => println!("openrouter: {n} modelos sincronizados."),
                    Err(e) => println!("openrouter: {e}"),
                }
            } else if let Some(p) = provider {
                // Refresh direcionado delega para descoberta direta.
                return cmd_models(ModelsAction::Refresh { all: false, provider: Some(p) }).await;
            }
            let stats = catalog.stats();
            println!("Total: {} modelos de {} provedores ({} locais, {} gratuitos)", stats.total_models, stats.providers, stats.local_models, stats.free_models);
            println!("Ãšltima atualizaÃ§Ã£o dos metadados: {}", stats.last_refresh.clone().unwrap_or_else(|| "â€”".into()));
        }
        CatalogAction::Search { query } => {
            let q = ModelQuery { text: query.clone(), ..Default::default() };
            let results = catalog.search(&q);
            if results.is_empty() {
                println!("Nada para '{query}'. Rode `aoryu catalog refresh --all`.");
            } else {
                for m in results.iter().take(100) {
                    println!("  {}/{} â€” {}", m.provider_id, m.id, m.name);
                }
            }
        }
        CatalogAction::Stats => {
            let s = catalog.stats();
            println!("Modelos: {} Â· Provedores: {} Â· Locais: {} Â· Gratuitos: {}", s.total_models, s.providers, s.local_models, s.free_models);
            println!("Fontes: {}", s.sources.join(", "));
            println!("Ãšltima atualizaÃ§Ã£o: {}", s.last_refresh.clone().unwrap_or_else(|| "â€”".into()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Agents / Daemon / Tools / TUI
// ---------------------------------------------------------------------------

/// Executor do loop de agente sobre o API Gateway (uma conta resolvida).
struct GatewayExecutor {
    gateway: ApiGateway,
    instance: ProviderInstance,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
}

#[async_trait::async_trait]
impl ChatExecutor for GatewayExecutor {
    async fn chat(&self, req: &ChatRequest) -> aoryu_core::Result<aoryu_core::ChatResponse> {
        if self.cancel.as_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(false) {
            return Err(aoryu_core::AoryuError::Cancelled);
        }
        self.gateway.chat(&self.instance, req).await
    }
}

fn chat_catalog(cfg_model: &str, cfg_provider: &str) -> Arc<tokio::sync::Mutex<ModelCatalog>> {
    let _ = (cfg_model, cfg_provider);
    let mut cat = ModelCatalog::new();
    let _ = cat.load_cache();
    Arc::new(tokio::sync::Mutex::new(cat))
}

fn parse_agent_mode(mode_arg: Option<&str>, with_tools: bool) -> Result<Option<AgentMode>> {
    if let Some(m) = mode_arg {
        let mode = AgentMode::from_str(m)
            .ok_or_else(|| anyhow::anyhow!("modo invÃ¡lido: '{m}' (use plan | build | debug | review)"))?;
        return Ok(Some(mode));
    }
    if with_tools {
        return Ok(Some(AgentMode::Build));
    }
    Ok(None)
}

fn stdin_approver() -> Arc<dyn Fn(&str) -> bool + Send + Sync> {
    Arc::new(|desc: &str| {
        print!("\nAprovar aÃ§Ã£o destrutiva?\n  {desc}\n[s/N] ");
        let _ = std::io::stdout().flush();
        let mut s = String::new();
        let _ = std::io::stdin().lock().read_line(&mut s);
        matches!(s.trim().to_ascii_lowercase().as_str(), "s" | "sim" | "y" | "yes")
    })
}

fn make_tool_context(cfg: &AoryuConfig, workspace: Option<&str>, auto_approve: bool) -> ToolContext {
    let root = workspace
        .map(std::path::PathBuf::from)
        .unwrap_or_else(workspace_root);
    let mut ctx = ToolContext::new(root);
    ctx.allow_external_network = cfg.security.allow_external_network;
    if auto_approve {
        ctx.approval_required = false;
    } else {
        ctx.approval_required = cfg.security.require_approval_for_destructive_tools;
        ctx.approver = Some(stdin_approver());
    }
    ctx
}

/// Carrega o perfil do agente: builtin, perfil customizado criado com
/// `agent create` (`config_dir/agents/<id>.toml`) e override de
/// `agent config` (`<id>.override.toml`) quando existir.
fn load_agent_profile(id: &str) -> Option<aoryu_agent::agents::AgentProfile> {
    let reg = AgentRegistry::builtin();
    let mut profile = match reg.get(id).cloned() {
        Some(p) => p,
        None => {
            // busca local (.aoryu/agents) depois global (~/.config/aoryu/agents)
            let local = std::env::current_dir().unwrap_or_default().join(".aoryu").join("agents").join(format!("{id}.toml"));
            let global = aoryu_core::config_dir().join("agents").join(format!("{id}.toml"));
            let path = if local.exists() { local } else { global };
            let text = std::fs::read_to_string(&path).ok()?;
            toml::from_str::<aoryu_agent::agents::AgentProfile>(&text).ok()?
        }
    };
    let override_path = aoryu_core::config_dir().join("agents").join(format!("{id}.override.toml"));
    if let Ok(text) = std::fs::read_to_string(&override_path) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                let v = v.trim().trim_matches('"');
                match k.trim() {
                    "provider" if !v.is_empty() => profile.provider_id = v.to_string(),
                    "model" if !v.is_empty() => profile.model_id = v.to_string(),
                    _ => {}
                }
            }
        }
    }
    Some(profile)
}

/// Resolve (instÃ¢ncia, modelo) de um agente: flags > perfil > config padrÃ£o.
fn resolve_agent_target(
    cfg: &AoryuConfig,
    profile: &aoryu_agent::agents::AgentProfile,
    provider_arg: Option<&str>,
    model_arg: Option<&str>,
) -> Result<(ProviderInstance, String)> {
    let provider_hint = provider_arg
        .filter(|s| !s.is_empty())
        .or(if profile.provider_id.is_empty() { None } else { Some(profile.provider_id.as_str()) });
    // Conta autorizada do perfil tem precedÃªncia sobre o provedor genÃ©rico.
    let instance = if !profile.account_id.is_empty() {
        cfg.providers.instances.iter().find(|i| i.id == profile.account_id && i.enabled)
    } else {
        None
    }
    .or_else(|| resolve_instance(cfg, provider_hint))
    .cloned()
    .context("nenhuma conta configurada para este agente (rode `aoryu accounts add <provedor>`)")?;
    let model_id = model_arg
        .filter(|m| !m.is_empty())
        .map(|s| s.to_string())
        .or_else(|| if !profile.model_id.is_empty() { Some(profile.model_id.clone()) } else if !cfg.models.default_model.is_empty() { Some(cfg.models.default_model.clone()) } else { None })
        .context("defina --model, o modelo do perfil ou o modelo padrÃ£o (`aoryu models use â€¦`)")?;
    Ok((instance, model_id))
}

/// Hook de eventos do loop para a UI (formato `start:<tool>:<detalhe>` /
/// `end:<tool>:<ok|erro>`). Por padrÃ£o imprime em stderr.
fn default_event_sink() -> Arc<dyn Fn(&str) + Send + Sync> {
    Arc::new(|msg: &str| {
        if let Some(rest) = msg.strip_prefix("start:") {
            let (tool, detail) = match rest.split_once(':') {
                Some((t, d)) => (t.to_string(), d.to_string()),
                None => (rest.to_string(), String::new()),
            };
            if detail.is_empty() {
                eprintln!("  â†’ {tool}");
            } else {
                eprintln!("  â†’ {tool} {detail}");
            }
        } else if let Some(rest) = msg.strip_prefix("end:") {
            eprintln!("  âœ“ {rest}");
        } else {
            eprintln!("  Â· {msg}");
        }
    })
}

/// Executa um agente: sem modo/tools = turno Ãºnico (legado); com modo = loop.
/// `cancel` interrompe entre etapas; `on_event` recebe eventos de ferramenta.
#[allow(clippy::too_many_arguments)]
async fn run_one_agent(
    cfg: &AoryuConfig,
    profile: &aoryu_agent::agents::AgentProfile,
    provider_arg: Option<&str>,
    model_arg: Option<&str>,
    mode: Option<AgentMode>,
    task: String,
    context_note: Option<String>,
    auto_approve: bool,
    workspace: Option<&str>,
    session_arg: Option<&str>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    on_event: Option<Arc<dyn Fn(&str) + Send + Sync>>,
) -> Result<aoryu_agent::r#loop::AgentRunResult> {
    let (instance, model_id) = resolve_agent_target(cfg, profile, provider_arg, model_arg)?;
    let creds = CredentialManager::new()?;
    let gateway = ApiGateway::new(cfg.clone(), creds).with_catalog(chat_catalog(&model_id, &instance.provider));
    let executor = GatewayExecutor { gateway, instance: instance.clone(), cancel: cancel.clone() };

    // SessÃ£o opcional: histÃ³rico anterior entra como contexto (apÃ³s o system).
    let mut sess: Option<session::Session> = None;
    let mut prior: Vec<ChatMessage> = Vec::new();
    if let Some(sid) = session_arg {
        let loaded = session::load(sid).ok().unwrap_or_else(|| {
            session::Session::new(sid.to_string(), instance.provider.clone(), model_id.clone())
        });
        prior = loaded.messages.clone();
        sess = Some(loaded);
    }

    let result = match mode {
        Some(mode) => {
            let ctx = make_tool_context(cfg, workspace, auto_approve);
            let hook: Arc<dyn Fn(&str) + Send + Sync> = on_event.unwrap_or_else(default_event_sink);
            let hook_ref: &(dyn Fn(&str) + Send + Sync) = hook.as_ref();
            run_agent_loop(&executor, profile, &model_id, &ctx, mode, task, context_note, prior, Some(hook_ref), cancel).await?
        }
        None => {
            // Turno Ãºnico sem ferramentas (comportamento original do CLI).
            // Carrega MEMORY.md se existir
            let memory_path = dirs::data_dir().unwrap_or_else(|| std::path::PathBuf::from(".")).join("aoryu").join("MEMORY.md");
            let memory_content = std::fs::read_to_string(&memory_path).unwrap_or_default();
            let system_prompt = if memory_content.trim().is_empty() {
                format!("{}\n\n--- MEMÓRIA PERSISTENTE ---\nPara lembrar de algo que o usuário pedir, use a ferramenta write_file para gravar em MEMORY.md (em {}: ~/.local/share/aoryu/MEMORY.md no Linux, %LOCALAPPDATA%\\aoryu\\MEMORY.md no Windows). Leia o arquivo antes de escrever para não perder conteúdo.", profile.system_prompt, memory_path.display())
            } else {
                format!("{}\n\n--- MEMÓRIA PERSISTENTE ---\n{}\n\nPara lembrar de mais algo, use write_file para gravar em {} (leia antes de escrever para não perder conteúdo).", profile.system_prompt, memory_content, memory_path.display())
            };
            let mut messages = vec![ChatMessage::system(system_prompt.clone())];
            messages.extend(prior);
            if let Some(note) = context_note {
                if !note.trim().is_empty() {
                    messages.push(ChatMessage::user(note));
                }
            }
            messages.push(ChatMessage::user(task.clone()));
            let req = ChatRequest::new(&model_id, messages);
            let resp = executor.chat(&req).await?;
            let final_text = resp.text.clone();
            let mut history = vec![
                ChatMessage::system(system_prompt.clone()),
                ChatMessage::user(task.clone()),
            ];
            if !final_text.is_empty() {
                history.push(ChatMessage::assistant(final_text.clone()));
            }
            aoryu_agent::r#loop::AgentRunResult { final_text, steps: 1, tool_calls_made: Vec::new(), history }
        }
    };

    if let Some(mut s) = sess {
        // Persiste apenas user/assistant/tool (o system prompt muda por agente).
        // Assistente vazio de turno de tool-call nÃ£o polui a sessÃ£o.
        for m in result.history.iter().filter(|m| {
            m.role != Role::System
                && !(m.role == Role::Assistant && m.content.trim().is_empty())
        }) {
            s.push(m.clone());
        }
        s.provider_id = instance.provider.clone();
        s.model_id = model_id.clone();
        session::save(&s)?;
        eprintln!("[sessÃ£o {} salva Â· {} mensagens]", &s.id[..8.min(s.id.len())], s.messages.len());
    }
    Ok(result)
}

/// Snapshot git (porcelain) para diffs de arquivos apÃ³s tasks.
fn git_snapshot(ws: &std::path::Path) -> Vec<String> {
    let out = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(ws)
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(|l| l.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

/// Linhas do relatÃ³rio git (status + diff --stat) para linhas novas/alteradas.
fn git_change_lines(ws: &std::path::Path, before: &[String]) -> Vec<String> {
    let after = git_snapshot(ws);
    let mut lines: Vec<String> = Vec::new();
    let new_lines: Vec<&String> = after.iter().filter(|l| !before.contains(l)).collect();
    if !new_lines.is_empty() {
        lines.push("Arquivos (git status):".to_string());
        for l in &new_lines {
            lines.push(format!("  {l}"));
        }
    }
    if let Ok(o) = std::process::Command::new("git")
        .args(["diff", "--stat"])
        .current_dir(ws)
        .output()
    {
        if o.status.success() {
            let stat = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !stat.is_empty() {
                lines.push("Diff (git diff --stat):".to_string());
                for l in stat.lines() {
                    lines.push(format!("  {l}"));
                }
            }
        }
    }
    lines
}

fn print_git_change_report(ws: &std::path::Path, before: &[String]) {
    let lines = git_change_lines(ws, before);
    if lines.is_empty() {
        return;
    }
    println!("\nâ”€â”€ Arquivos modificados â”€â”€");
    for l in &lines {
        println!("{l}");
    }
}

async fn cmd_agent(action: AgentAction) -> Result<()> {
    let cfg = load_config()?;
    match action {
        AgentAction::List => {
            let reg = AgentRegistry::builtin();
            for a in reg.list() {
                println!("  {:22} {:<28} tools={}", a.id, a.name, a.allowed_tools.join(","));
            }
        }
        AgentAction::Create { id, name, prompt } => {
            // Persiste como perfil customizado em config_dir/agents/<id>.toml
            let dir = aoryu_core::config_dir().join("agents");
            std::fs::create_dir_all(&dir)?;
            let name = name.unwrap_or_else(|| id.clone());
            let prompt = prompt.unwrap_or_else(|| "VocÃª Ã© um agente AORYU personalizado.".to_string());
            let text = format!(
                "id = \"{id}\"\nname = \"{name}\"\nrole = \"Personalizado\"\nsystem_prompt = \"{prompt}\"\nprovider_id = \"\"\nmodel_id = \"\"\naccount_id = \"\"\nallowed_tools = []\napproval_required = true\nmax_steps = 25\n"
            );
            std::fs::write(dir.join(format!("{id}.toml")), text)?;
            println!("Agente '{id}' criado em {:?}", dir.join(format!("{id}.toml")));
        }
        AgentAction::Run { agent, task, provider, model, tools, mode, yes, workspace, session: session_arg } => {
            let profile = load_agent_profile(&agent).context(format!("agente nÃ£o encontrado: {agent} (use `aoryu agent list`)"))?;
            let mode = parse_agent_mode(mode.as_deref(), tools)?;
            let ws_path = workspace.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
            let before = git_snapshot(&ws_path);
            let result = run_one_agent(&cfg, &profile, provider.as_deref(), model.as_deref(), mode, task, None, yes, workspace.as_deref(), session_arg.as_deref(), None, None).await?;
            // Mostrar resumo final em markdown
            println!("\n---\n**Resumo Final**\n{}", result.final_text);
            println!("---\n");
            // Mostrar etapas e ferramentas
            if !result.tool_calls_made.is_empty() {
                eprintln!("[{} etapas · ferramentas: {}]", result.steps, result.tool_calls_made.join(", "));
            } else {
                eprintln!("[{} etapa(s)]", result.steps);
            }
            // Mostrar arquivos editados
            print_git_change_report(&ws_path, &before);
        }
        AgentAction::RunPlan { goal, mode, yes, workspace } => {
            let mode = parse_agent_mode(mode.as_deref(), true)?;
            let reg = AgentRegistry::builtin();
            let orch = Orchestrator::new(reg.clone(), cfg.agents.max_concurrent);
            let plan = orch.default_feature_plan(&goal);
            orch.validate_plan(&plan).map_err(|e| anyhow::anyhow!(e))?;
            let order = orch.execution_order(&plan).map_err(|e| anyhow::anyhow!(e))?;
            println!("Plano ({} subtarefas, modo {}):", plan.subtasks.len(), mode.unwrap_or(AgentMode::Build).as_str());
            for st in &plan.subtasks {
                println!("  {} [{}] {}", st.id, st.agent_id, st.title);
            }
            let mut summaries: Vec<String> = Vec::new();
            let ws_path = workspace.as_ref().map(std::path::PathBuf::from).unwrap_or_else(workspace_root);
            let before_plan = git_snapshot(&ws_path);
            for subtask_id in &order {
                let st = plan.subtasks.iter().find(|s| &s.id == subtask_id).unwrap();
                let profile = reg.get(&st.agent_id).cloned().unwrap();
                let context = if summaries.is_empty() {
                    None
                } else {
                    Some(format!("Resultados das etapas anteriores:\n{}", summaries.join("\n\n")))
                };
                println!("\nâ”€â”€ {} ({}) â”€â”€", st.id, st.agent_id);
                let result = run_one_agent(&cfg, &profile, None, None, mode, st.prompt.clone(), context, yes, workspace.as_deref(), None, None, None).await?;
                println!("{}", result.final_text);
                let summary = format!(
                    "[{} via {}] {}",
                    st.id,
                    st.agent_id,
                    result.final_text.chars().take(1500).collect::<String>()
                );
                summaries.push(summary);
            }
            print_git_change_report(&ws_path, &before_plan);
            println!("\nPlano concluÃ­do ({} etapas).", summaries.len());
        }
        AgentAction::Stop => {
            println!("Agentes em background sÃ£o encerrados via daemon/processos gerenciados:");
            println!("  aoryu daemon stop Â· aoryu models unload <id>");
        }
        AgentAction::Status => {
            let reg = AgentRegistry::builtin();
            let orch = Orchestrator::new(reg.clone(), cfg.agents.max_concurrent);
            let plan = orch.default_feature_plan("(exemplo) implementar funcionalidade");
            println!("Agentes: {}", reg.list().len());
            println!("ConcorrÃªncia mÃ¡xima: {}", cfg.agents.max_concurrent);
            println!("Plano padrÃ£o de exemplo:");
            for st in &plan.subtasks {
                println!("  {} [{}] {}", st.id, st.agent_id, st.title);
            }
        }
        AgentAction::Config { agent, target } => {
            // Persiste override simples no config (mapa por agente via arquivo dedicado).
            let dir = aoryu_core::config_dir().join("agents");
            std::fs::create_dir_all(&dir)?;
            let (p, m) = target.split_once('/').unwrap_or(("", target.as_str()));
            let text = format!("agent = \"{agent}\"\nprovider = \"{p}\"\nmodel = \"{m}\"\n");
            std::fs::write(dir.join(format!("{agent}.override.toml")), text)?;
            println!("Agente '{agent}' configurado para {target} ({} / {}).", p, m);
        }
    }
    Ok(())
}

async fn cmd_daemon(action: DaemonAction) -> Result<()> {
    let cfg = load_config()?;
    let pid_path = aoryu_core::data_dir().join("daemon.pid");
    match action {
        DaemonAction::Start => {
            std::fs::write(&pid_path, std::process::id().to_string())?;
            let mut catalog = ModelCatalog::new();
            let _ = catalog.load_cache();
            let creds = CredentialManager::new()?;
            let runtimes = RuntimeManager::new(cfg.clone());
            let state = aoryu_daemon::DaemonState {
                config: cfg.clone(),
                registry: load_registry(),
                catalog: std::sync::Arc::new(tokio::sync::Mutex::new(catalog)),
                credentials: std::sync::Arc::new(tokio::sync::Mutex::new(creds)),
                runtimes: std::sync::Arc::new(runtimes),
                agents: AgentRegistry::builtin(),
            };
            println!("AORYU daemon em http://{}:{} (Ctrl+C encerra)", cfg.daemon.host, cfg.daemon.port);
            aoryu_daemon::serve(state).await?;
        }
        DaemonAction::Stop => {
            if pid_path.exists() {
                let pid: u32 = std::fs::read_to_string(&pid_path)?.trim().parse().unwrap_or(0);
                if pid > 0 {
                    #[cfg(windows)]
                    {
                        let _ = std::process::Command::new("taskkill").args(["/PID", &pid.to_string(), "/F"]).status();
                    }
                    #[cfg(not(windows))]
                    {
                        let _ = std::process::Command::new("kill").arg(pid.to_string()).status();
                    }
                    let _ = std::fs::remove_file(&pid_path);
                    println!("Daemon (PID {pid}) encerrado.");
                } else {
                    println!("PID invÃ¡lido no arquivo; remova {:?}", pid_path);
                }
            } else {
                println!("Nenhum daemon registrado ({:?} ausente).", pid_path);
            }
        }
        DaemonAction::Restart => {
            println!("Reiniciando daemonâ€¦ execute `aoryu daemon stop` e depois `aoryu daemon start`.");
        }
        DaemonAction::Status => {
            let url = format!("http://{}:{}/health", cfg.daemon.host, cfg.daemon.port);
            match reqwest::Client::new().get(&url).send().await {
                Ok(r) if r.status().is_success() => println!("Daemon ONLINE em {url}"),
                _ => println!("Daemon offline ({url}). Inicie com `aoryu daemon start`."),
            }
        }
    }
    Ok(())
}

fn cmd_tools(action: ToolsAction) -> Result<()> {
    let cfg = load_config()?;
    if let ToolsAction::List = action {
        println!("Ferramentas disponÃ­veis (destrutivas marcadas com â—†):");
        for name in ToolEngine::tool_names() {
            let mark = if ToolEngine::is_destructive(name) { "â—†" } else { " " };
            println!("  {mark} {name}");
        }
        println!("\nUso direto: aoryu tools <list-dir|read|search|git-status|git-diff|undo|http-get>");
        return Ok(());
    }
    let mut ctx = ToolContext::new(workspace_root());
    ctx.approval_required = cfg.security.require_approval_for_destructive_tools;
    ctx.allow_external_network = cfg.security.allow_external_network;
    // CLI Ã© interativa: aprova explicitamente (usuÃ¡rio invocou o comando).
    ctx.approver = Some(stdin_approver());
    let engine = ToolEngine;
    let (tool, args) = match action {
        ToolsAction::List => unreachable!(),
        ToolsAction::ListDir { path } => ("list_dir", serde_json::json!({"path": path})),
        ToolsAction::Read { path } => ("read_file", serde_json::json!({"path": path})),
        ToolsAction::Search { query } => ("search_text", serde_json::json!({"query": query})),
        ToolsAction::GitStatus => ("git_status", serde_json::json!({})),
        ToolsAction::GitDiff => ("git_diff", serde_json::json!({})),
        ToolsAction::GitAdd { paths } => ("git_add", serde_json::json!({"paths": paths})),
        ToolsAction::GitCommit { message } => ("git_commit", serde_json::json!({"message": message})),
        ToolsAction::GitBranch { name } => ("git_branch", serde_json::json!({"name": name})),
        ToolsAction::GitLog { count } => ("git_log", serde_json::json!({"count": count})),
        ToolsAction::GitStash { action } => ("git_stash", serde_json::json!({"action": action})),
        ToolsAction::Undo { path } => ("undo_file", serde_json::json!({"path": path})),
        ToolsAction::HttpGet { url } => {
            // InvocaÃ§Ã£o direta e explÃ­cita do usuÃ¡rio libera a rede sÃ³ aqui.
            ctx.allow_external_network = true;
            ("http_get", serde_json::json!({"url": url}))
        }
    };
    let result = engine.execute(&ctx, tool, &args);
    if result.success {
        println!("{}", result.output);
    } else {
        println!("Erro: {}", result.error.clone().unwrap_or_default());
    }
    Ok(())
}

fn cmd_sessions(action: SessionsAction) -> Result<()> {
    match action {
        SessionsAction::List => {
            let sessions = session::list()?;
            if sessions.is_empty() {
                println!("Nenhuma sessÃ£o salva. Crie com `aoryu chat \"...\" --session <nome>` ou `aoryu sessions new`.");
                return Ok(());
            }
            for s in &sessions {
                println!(
                    "  {}  '{}'  {} Â· {} Â· {} msgs Â· {}",
                    &s.id[..8.min(s.id.len())],
                    s.title,
                    s.provider_id,
                    s.model_id,
                    s.messages,
                    s.updated_at
                );
            }
        }
        SessionsAction::New { title } => {
            let s = session::Session::new(title, "", "");
            session::save(&s)?;
            println!("SessÃ£o criada: {} (id completo para --session)", s.id);
        }
        SessionsAction::Show { id } => {
            let s = session::load(&id)?;
            println!("SessÃ£o '{}' ({}) Â· {} Â· {} Â· {} msgs", s.title, s.id, s.provider_id, s.model_id, s.messages.len());
            for m in &s.messages {
                let who = match m.role {
                    Role::System => "sistema",
                    Role::User => "vocÃª",
                    Role::Assistant => "aoryu",
                    Role::Tool => "ferramenta",
                };
                let text: String = m.content.chars().take(300).collect();
                println!("\n[{who}] {text}");
            }
        }
        SessionsAction::Delete { id } => {
            session::delete(&id)?;
            println!("SessÃ£o '{id}' apagada.");
        }
    }
    Ok(())
}

fn cmd_usage() -> Result<()> {
    let mut tracker = UsageTracker::default();
    let loaded = tracker.load_persisted();
    let sum = tracker.summary();
    println!("USO REGISTRADO (persistido em {:?})", UsageTracker::persist_path());
    println!("  requisiÃ§Ãµes      {} ({} ok Â· {} falhas)", sum.total_requests, sum.successful, sum.failed);
    println!("  tokens entrada   {}", sum.input_tokens);
    println!("  tokens saÃ­da     {}", sum.output_tokens);
    println!("  custo estimado   ${:.6} USD (calculado dos preÃ§os do catÃ¡logo; pode ser None por chamada)", sum.estimated_cost_usd);
    match sum.avg_latency_ms {
        Some(v) => println!("  latÃªncia mÃ©dia   {v:.0} ms"),
        None => println!("  latÃªncia mÃ©dia   â€”"),
    }
    if loaded > 0 {
        println!("\nÃšltimas chamadas:");
        for r in tracker.recent(5) {
            println!(
                "  {} {} {} {} in={:?} out={:?} custo={:?} {}",
                r.at, r.provider_id, r.model, r.account_id,
                r.input_tokens, r.output_tokens, r.estimated_cost_usd,
                if r.success { "ok" } else { "FALHA" }
            );
        }
    } else {
        println!("\nNenhum registro ainda. Rode `aoryu chat \"...\"` com um provedor conectado.");
    }
    Ok(())
}

fn cmd_plugins(action: PluginsAction) -> Result<()> {
    match action {
        PluginsAction::List => {
            let found = aoryu_core::plugins::list_manifests();
            if found.is_empty() {
                println!("Nenhum plugin encontrado em:");
                for d in aoryu_core::plugins::plugin_dirs() {
                    println!("  {:?}", d);
                }
                println!("Crie um manifesto TOML (ver provider-registry/custom/ ou docs/plugins.md).");
                return Ok(());
            }
            for (path, m) in &found {
                let provider = if m.plugin.provider_id.is_empty() {
                    String::new()
                } else {
                    format!(" provider={}", m.plugin.provider_id)
                };
                let entrypoint = if m.plugin.entrypoint.is_empty() {
                    String::new()
                } else {
                    format!(" entrypoint={}", m.plugin.entrypoint)
                };
                println!(
                    "  {} v{} [{}] â€” {} (chat={} streaming={} tools={} net={} fs={} proc={}){}{}",
                    m.plugin.id,
                    m.plugin.version,
                    m.plugin.kind,
                    path.display(),
                    m.capabilities.chat,
                    m.capabilities.streaming,
                    m.capabilities.tools,
                    m.permissions.network,
                    m.permissions.filesystem,
                    m.permissions.process_execution,
                    provider,
                    entrypoint
                );
            }
        }
        PluginsAction::Validate { path } => {
            let m = aoryu_core::plugins::PluginManifest::load_from(std::path::Path::new(&path))?;
            // ValidaÃ§Ã£o cruzada profissional: plugin de provider sÃ³ Ã© vÃ¡lido
            // se o provider_id existir no registry (builtin ou TOML).
            let cross = if m.plugin.kind == "provider" {
                let reg = load_registry();
                match reg.get(m.provider_id()) {
                    Some(d) => format!(
                        " provider={} [{}] status={}",
                        d.id,
                        d.name,
                        d.status.as_str()
                    ),
                    None => {
                        return Err(anyhow::anyhow!(
                            "plugin.provider_id '{}' nÃ£o encontrado no registry â€” crie provider-registry/<categoria>/{}.toml ou corrija o manifesto",
                            m.provider_id(),
                            m.provider_id()
                        ));
                    }
                }
            } else if !m.provider_id().is_empty() {
                format!(" provider={}", m.provider_id())
            } else {
                String::new()
            };
            println!(
                "Manifesto vÃ¡lido: {} ({}) v{} [{}] â€” capacidades: discovery={} chat={} streaming={} tools={}{}",
                m.plugin.name,
                m.plugin.id,
                m.plugin.version,
                m.plugin.kind,
                m.capabilities.model_discovery,
                m.capabilities.chat,
                m.capabilities.streaming,
                m.capabilities.tools,
                cross
            );
        }
    }
    Ok(())
}

fn cmd_mcp(action: McpAction) -> Result<()> {
    match action {
        McpAction::Tools { server } => {
            let (mut client, _init) = aoryu_agent::mcp::McpClient::start(&server).context("handshake MCP")?;
            let tools = client.list_tools().context("tools/list")?;
            println!("{}", serde_json::to_string_pretty(&tools).unwrap_or_default());
        }
        McpAction::Call { server, tool, args } => {
            let parsed: serde_json::Value = serde_json::from_str(&args).context("--args deve ser JSON vÃ¡lido")?;
            let (mut client, _init) = aoryu_agent::mcp::McpClient::start(&server).context("handshake MCP")?;
            let result = client.call_tool(&tool, parsed).context("tools/call")?;
            println!("{}", aoryu_agent::mcp::extract_text(&result));
        }
    }
    Ok(())
}

async fn cmd_tui() -> Result<()> {
    let cfg = load_config()?;
    // Contadores reais para a tela de boot (registry + cache do catÃ¡logo).
    let providers_count = load_registry().len();
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let models_count = catalog.len();

    // Modelo/contexto exibidos no cabeÃ§alho e na barra de contexto.
    let model_id = cfg.models.default_model.clone();
    let context_window = if model_id.is_empty() {
        None
    } else {
        catalog.get(&model_id).and_then(|m| m.context_window)
    };
    let model_label = match resolve_instance(&cfg, None) {
        Some(inst) if !model_id.is_empty() => format!("{}/{}", inst.provider, model_id),
        Some(inst) => format!("{}/â€”", inst.provider),
        None => "â€”".to_string(),
    };

    // Worker do motor em thread prÃ³pria: recebe comandos (submit/steer/cancel)
    // e publica eventos de streaming/ferramentas/diffs; a UI nunca bloqueia.
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<aoryu_tui::UiCommand>();
    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<aoryu_tui::TuiEvent>();
    let worker = tui_runner::spawn_worker(cfg.clone(), cmd_rx, ev_tx);

    println!("Iniciando AORYU AI â€” THE BLUE DRAGONâ€¦");
    let bridge = aoryu_tui::TuiBridge {
        commands: cmd_tx.clone(),
        events: ev_rx,
        model: model_label,
        context_window,
    };
    let res = aoryu_tui::run_tui(cfg, providers_count, models_count, Some(bridge)).await;
    let _ = cmd_tx.send(aoryu_tui::UiCommand::Shutdown);
    let _ = worker.join();
    res
}

// Router apenas para silenciar warning em builds sem uso direto.
#[allow(dead_code)]
fn _router_hint(cfg: AoryuConfig) -> ModelRouter {
    ModelRouter::new(cfg)
}

fn reset_sigpipe() {
    #[cfg(unix)]
    unsafe {
        // Restaurar SIG_DFL: `aoryu ... | head` encerra silenciosamente (como ferramentas Unix),
        // em vez de panicar com "failed printing to stdout: Broken pipe".
        unsafe extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        const SIGPIPE: i32 = 13;
        const SIG_DFL: usize = 0;
        signal(SIGPIPE, SIG_DFL);
    }
}

