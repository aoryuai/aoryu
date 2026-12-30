//! AORYU AI Ã¢â‚¬â€ CLI principal.
//!
//! `aoryu` abre a TUI. Subcomandos: init, doctor, status, config, logs,
//! providers, accounts, models, catalog, agent, daemon, chat.

use anyhow::{Context, Result};
use aoryu_agent::agents::AgentRegistry;
use aoryu_agent::orchestrator::Orchestrator;
use aoryu_agent::r#loop::{run_agent_loop, AgentMode, ChatExecutor};
use aoryu_agent::tools::{ToolContext, ToolEngine};
use aoryu_core::{session, sysinfo, AoryuConfig, ChatMessage, ChatRequest, ProviderInstance, Role};
use aoryu_providers::catalog::{ModelCatalog, ModelQuery};
use aoryu_providers::credentials::CredentialManager;
use aoryu_providers::gateway::ApiGateway;
use aoryu_providers::registry::ProviderRegistry;
use aoryu_providers::router::{ModelRouter, UsageTracker};
use aoryu_runtime::manager::RuntimeManager;
use clap::{Parser, Subcommand};
use std::io::{BufRead, Read, Write};
use std::sync::Arc;

mod connect;
mod launch;
mod tui_runner;

#[derive(Parser, Debug)]
#[command(
    name = "aoryu",
    version,
    about = "AORYU AI Ã¢â‚¬â€ THE BLUE DRAGON ENGINE Ã‚Â· One engine. Every model. Every provider. Total control.",
    long_about = "Plataforma autÃƒÂ´noma de IA multi-provider/multi-modelo com agentes, runtimes locais e TUI animada. Execute `aoryu` para abrir a interface."
)]
struct Cli {
    /// Modo nÃƒÂ£o-interativo: executa um prompt direto (equivalente a `aoryu chat`).
    #[arg(short, long, global = true)]
    prompt: Option<String>,

    /// Continua uma sessÃ£o existente (id/cÃ³digo). Ex.: aoryu -s abc123
    #[arg(short = 's', global = true, value_name = "SESSION")]
    resume_session: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inicializa diretÃƒÂ³rios e configuraÃƒÂ§ÃƒÂ£o padrÃƒÂ£o.
    Init,
    /// Mostra/garante a instalacao limpa (pastas, config, binarios irmaos).
    Install {
        /// So mostra o estado, sem criar nada.
        #[arg(long)]
        check: bool,
    },
    /// DiagnÃƒÂ³stico do ambiente (Rust, rede, runtimes, GPU).
    Doctor,
    /// Estado geral do AORYU (ou de um servidor em --url, como `aoryu status`).
    Status {
        /// URL de um daemon AORYU/servidor Aoryu para consultar (/status).
        #[arg(long)]
        url: Option<String>,
        /// SaÃ­da em JSON.
        #[arg(long)]
        json: bool,
    },
    /// Setup de apps externos no daemon AORYU (OpenCode, Codex, Claude Code...).
    Connect {
        /// Ferramenta: opencode|codex|claude-code|cline|omp|pi|hermes|openclaw|deepseek-harness.
        tool: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        key: Option<String>,
        /// Nome da variÃ¡vel de ambiente com a chave (padrÃ£o: AORYU_API_KEY).
        #[arg(long = "key-env")]
        key_env: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Contexto declarado (ex.: 32k, 128k, 32768). PadrÃ£o: 32768.
        #[arg(long)]
        context: Option<String>,
        /// Escreve os arquivos de configuraÃ§Ã£o (com backup .aoryu-bak-*).
        #[arg(long)]
        write: bool,
        /// NÃ£o pergunta antes de --write.
        #[arg(long)]
        yes: bool,
        /// Mostra a chave real em vez de mascarada.
        #[arg(long = "show-key")]
        show_key: bool,
        /// Envia um prompt e uma tool call como a ferramenta faria.
        #[arg(long)]
        check: bool,
        /// SaÃ­da estruturada (--output json).
        #[arg(long)]
        output: Option<String>,
    },
    /// Resolve/sobe o daemon e mostra as URLs (como `aoryu launch`).
    Launch {
        /// SÃ³ mostra o plano; nada muda.
        #[arg(long)]
        plan: bool,
        /// O que estÃ¡ servindo agora.
        #[arg(long)]
        status: bool,
        /// Para o daemon.
        #[arg(long)]
        stop: bool,
        /// Aplica sem perguntar (grava --model como padrÃ£o).
        #[arg(long)]
        yes: bool,
        /// Sem telas: sobe e retorna (o daemon jÃ¡ Ã© headless).
        #[arg(long = "no-tui")]
        no_tui: bool,
        /// Abre a web no navegador ao final.
        #[arg(long)]
        open: bool,
        /// FamÃ­lia do modelo no catÃ¡logo (atalho de --model).
        #[arg(long)]
        family: Option<String>,
        /// Modelo do catÃ¡logo (provedor/modelo ou nome).
        #[arg(long)]
        model: Option<String>,
        /// Porta do daemon (padrÃ£o: config).
        #[arg(long)]
        port: Option<u16>,
    },
    /// Painel de terminal sobre /metrics (como `aoryu monitor`).
    Monitor {
        #[arg(long)]
        url: Option<String>,
        /// Um Ãºnico quadro e sai.
        #[arg(long)]
        once: bool,
        /// JSON cru de /metrics.
        #[arg(long)]
        json: bool,
        /// Segundos entre quadros (padrÃ£o: 2).
        #[arg(long)]
        interval: Option<u64>,
    },
    /// Mostra/edita a configuraÃƒÂ§ÃƒÂ£o.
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
        /// Mensagem do usuÃƒÂ¡rio.
        /// Mensagem do usuÃ¡rio (omite para entrar no modo interativo / REPL).
        message: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        /// Modelo. PadrÃƒÂ£o: configurado.
        #[arg(long)]
        model: Option<String>,
        /// Streaming de tokens.
        #[arg(long)]
        stream: bool,
        /// SessÃƒÂ£o persistida (cria se nÃƒÂ£o existir; retoma o histÃƒÂ³rico).
        #[arg(long)]
        session: Option<String>,
        /// Limite aproximado de caracteres do histÃƒÂ³rico enviado (compactaÃƒÂ§ÃƒÂ£o).
        #[arg(long)]
        max_context_chars: Option<usize>,
        /// Modo agente com ferramentas (plan | build | debug | review).
        /// Quando definido, o chat roda o loop de agente com ferramentas.
        #[arg(long)]
        mode: Option<String>,
        /// Atalho para --mode build (habilita ferramentas).
        #[arg(long)]
        tools: bool,
        /// Perfil de agente a usar no modo com ferramentas (padrÃƒÂ£o: developer).
        #[arg(long, default_value = "developer")]
        agent: String,
        /// Aprova automaticamente aÃƒÂ§ÃƒÂµes destrutivas (consentimento explÃƒÂ­cito).
        #[arg(long)]
        yes: bool,
        /// Raiz do workspace/sandbox (padrÃƒÂ£o: diretÃƒÂ³rio atual).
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
    /// CatÃƒÂ¡logo universal de modelos.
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
    /// Ferramentas do coding agent (uso direto para inspeÃƒÂ§ÃƒÂ£o).
    Tools {
        #[command(subcommand)]
        action: ToolsAction,
    },
    /// SessÃƒÂµes de conversa persistidas (Ã‚Â§18).
    Sessions {
        #[command(subcommand)]
        action: SessionsAction,
    },
    /// Telemetria de uso (tokens, custo estimado, latÃƒÂªncia).
    Usage,
    /// Workflows salvos (sequencias reutilizaveis de prompts/comandos).
    Workflow {
        #[command(subcommand)]
        action: WorkflowAction,
    },
    /// Verifica atualizacoes do AORYU (GitHub releases).
    Update {
        #[command(subcommand)]
        action: UpdateAction,
    },
    /// Referencia de custos e resumo de telemetria local.
    Costs {
        /// Mostra apenas o resumo local de uso.
        #[arg(long)]
        local: bool,
    },
    /// Manifesto de plugins (Ã‚Â§24).
    Plugins {
        #[command(subcommand)]
        action: PluginsAction,
    },

    /// Tarefas persistentes/autônomas (execution engine).
    Task {
        #[command(subcommand)]
        action: TaskAction,
    },
    /// Cliente MCP via stdio (Ã‚Â§17).
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Motores locais (llama.cpp, Aoryu): instalar/localizar.
    Engines {
        #[command(subcommand)]
        action: EnginesAction,
    },
    /// Motor nativo do AORYU (aoryu-engine): gera texto de GGUF sem llama.cpp.
    Engine {
        #[command(subcommand)]
        action: EngineAction,
    },
    /// Gera??o de imagem via modelo (DALL-E, gpt-image, etc.).
    Image {
        #[command(subcommand)]
        action: ImageAction,
    },
    /// Gera??o/transcri??o de ?udio via modelo (TTS/STT).
    Audio {
        #[command(subcommand)]
        action: AudioAction,
    },
    /// Skydive: controle de computador (captura de tela, mouse/teclado, overlay).
    Skydive {
        #[command(subcommand)]
        action: SkydiveAction,
    },
}

#[derive(Subcommand, Debug)]
enum ImageAction {
    /// Gera imagem(ns) a partir de um prompt.
    Generate {
        /// Prompt da imagem.
        prompt: String,
        /// Modelo (ex.: dall-e-3, gpt-image-1). Padr?o: config models.default_image_model ou dall-e-3.
        #[arg(long)]
        model: Option<String>,
        /// Provider/inst?ncia a usar (id). Padr?o: inst?ncia padr?o.
        #[arg(long)]
        provider: Option<String>,
        /// Tamanho (ex.: 1024x1024).
        #[arg(long)]
        size: Option<String>,
        /// Qualidade (ex.: standard, hd, low, medium, high).
        #[arg(long)]
        quality: Option<String>,
        /// N?mero de imagens.
        #[arg(long)]
        n: Option<u32>,
        /// Formato de resposta: url ou b64_json.
        #[arg(long)]
        response_format: Option<String>,
        /// Arquivo de sa?da (PNG). Se omitido, salva em .aoryu/generated-image-<ts>.png quando b64_json; sen?o imprime URL.
        #[arg(long, short)]
        out: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
enum AudioAction {
    /// Gera fala (TTS) a partir de texto.
    Speak {
        /// Texto para falar.
        text: String,
        /// Modelo (ex.: tts-1, gpt-4o-mini-tts). Padr?o: config models.default_audio_model ou tts-1.
        #[arg(long)]
        model: Option<String>,
        /// Provider/inst?ncia a usar (id).
        #[arg(long)]
        provider: Option<String>,
        /// Voz (ex.: alloy, nova).
        #[arg(long)]
        voice: Option<String>,
        /// Formato (mp3, wav, opus, aac, flac, pcm).
        #[arg(long)]
        format: Option<String>,
        /// Velocidade (ex.: 1.0).
        #[arg(long)]
        speed: Option<f32>,
        /// Instru??es de estilo.
        #[arg(long)]
        instructions: Option<String>,
        /// Arquivo de sa?da.
        #[arg(long, short)]
        out: Option<String>,
    },
    /// Transcreve um arquivo de ?udio (STT).
    Transcribe {
        /// Caminho do arquivo de ?udio.
        file: String,
        /// Modelo (ex.: whisper-1, gpt-4o-mini-transcribe).
        #[arg(long)]
        model: Option<String>,
        /// Provider/inst?ncia a usar (id).
        #[arg(long)]
        provider: Option<String>,
        /// Idioma (ex.: pt, en).
        #[arg(long)]
        language: Option<String>,
        /// Prompt de contexto.
        #[arg(long)]
        prompt: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
enum SkydiveAction {
    /// Captura a tela atual e salva um PNG.
    Capture {
        /// Arquivo de saída (PNG). Padrão: .aoryu/skydive-capture.png
        #[arg(long, short)]
        out: Option<String>,
        /// Índice do monitor (0 = principal).
        #[arg(long, default_value_t = 0)]
        monitor: usize,
        /// Imprime também o base64 do PNG em stdout.
        #[arg(long)]
        base64: bool,
    },
    /// Mostra status da sessão Skydive (monitores, segurança).
    Status,
    /// Move o mouse para (x,y).
    MouseMove { x: i32, y: i32 },
    /// Clica no mouse (left|right|middle).
    Click {
        #[arg(default_value = "left")]
        button: String,
    },
    /// Digita texto.
    Type { text: String },
    /// Pressiona uma tecla (enter, tab, esc, ...).
    Key { key: String },
    /// Para emerg?ncia (marca sess?o como parada).
    Stop {
        #[arg(long, default_value = "manual stop")]
        reason: String,
    },
    /// Modo Computer Use: captura tela -> modelo decide a??o -> executa (loop).
    Agent {
        /// Tarefa em linguagem natural (ex.: "abra o youtube no navegador")
        task: String,
        /// Provedor (opcional, usa default)
        #[arg(long)]
        provider: Option<String>,
        /// Modelo (idealmente com vis?o)
        #[arg(long)]
        model: Option<String>,
        /// M?ximo de passos
        #[arg(long, default_value_t = 15)]
        max_steps: usize,
    },
}

#[derive(Subcommand, Debug)]
enum EngineAction {
    /// Mostra arquitetura, metadados e tipos de tensor do GGUF.
    Info { model: String },
    /// Extrai metadados/tensores de qualquer GGUF (inclusive arquiteturas
    /// ainda nÃ£o executÃ¡veis pelo motor nativo, ex.: qwen35).
    Inspect { model: String },
    /// Quantiza um GGUF (F16/F32) com o quantizador nativo do AORYU.
    /// Tipos: q4_k | q6_k | q4_k_m (misto Q6_K em embd/output/attn) | q8_0 | q4_0.
    Quantize {
        input: String,
        output: String,
        #[arg(long = "type", default_value = "q4_k_m")]
        qtype: String,
    },
    /// Lista dispositivos detectados (CPU, CUDA, Vulkan) e tetos de recursos.
    Devices,
    /// Suporte DLSS/NGX: GPU, DLLs do driver, simbolos, presets e config.
    Dlss,
    /// Gera texto com o motor nativo (CPU; Qwen2/Llama; Q4_K/Q6_K/F16/F32).
    Run {
        /// Caminho do arquivo .gguf.
        model: String,
        /// Mensagem/prompt do usuÃƒÂ¡rio.
        #[arg(long, short = 'm')]
        message: String,
        /// System prompt (formataÃƒÂ§ÃƒÂ£o ChatML).
        #[arg(long)]
        system: Option<String>,
        /// MÃƒÂ¡ximo de tokens gerados.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Contexto mÃƒÂ¡ximo (tokens).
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
        /// ContinuaÃƒÂ§ÃƒÂ£o crua (sem template de chat).
        #[arg(long)]
        raw: bool,
        /// Threads de CPU (padrÃƒÂ£o: nÃƒÂºcleos disponÃƒÂ­veis).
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
        /// Motor: llama (padrÃƒÂ£o) | aoryu.
        #[arg(default_value = "llama")]
        engine: String,
        /// Backend do build: auto (padrÃƒÂ£o) | cuda | vulkan | hip | cpu.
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
    /// CatÃƒÂ¡logo completo de provedores conhecidos.
    Catalog,
    /// Busca no catÃƒÂ¡logo.
    Search { query: String },
    /// Adiciona uma instÃƒÂ¢ncia/conta de provedor (interativo ou via flags).
    Add {
        /// ID do provedor no catÃƒÂ¡logo (ou "custom").
        provider: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        region: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Nome da variÃƒÂ¡vel de ambiente com a chave (preferÃƒÂ­vel a --api-key).
        #[arg(long)]
        env_var: Option<String>,
        #[arg(long)]
        instance: Option<String>,
    },
    /// Conecta um provedor (alias de `add` com teste de conexÃƒÂ£o ao final).
    Connect {
        /// ID do provedor no catÃƒÂ¡logo (ou "custom").
        provider: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        region: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Nome da variÃƒÂ¡vel de ambiente com a chave.
        #[arg(long)]
        env_var: Option<String>,
        #[arg(long)]
        instance: Option<String>,
    },
    /// Testa a conexÃƒÂ£o de uma conta/instÃƒÂ¢ncia.
    Test {
        /// Instance ID ou provider ID.
        target: String,
    },
    /// Atualiza o catÃƒÂ¡logo de provedores (models.dev).
    Refresh,
    /// Detalhes de um provedor.
    Info { provider: String },
    /// Status das contas configuradas.
    Status,
    /// Desabilita uma instÃƒÂ¢ncia.
    Disconnect { target: String },
    /// Remove uma instÃƒÂ¢ncia e sua credencial.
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
    /// Define conta padrÃƒÂ£o.
    SetDefault { account: String },
    /// Remove uma conta.
    Remove { account: String },
}

#[derive(Subcommand, Debug)]
enum ModelsAction {
    /// Lista modelos do catÃƒÂ¡logo local.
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
    /// Detecta runtimes locais e varre diretÃƒÂ³rios de modelos.
    Scan,
    /// Atualiza o catÃƒÂ¡logo (models.dev + OpenRouter).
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
    /// Define o modelo padrÃƒÂ£o (formato provedor/modelo ou sÃƒÂ³ modelo).
    Use { model: String },
    /// Status dos runtimes locais.
    Status,
    /// Carrega modelo local via llama.cpp (background por padrÃƒÂ£o).
    Load {
        model: String,
        #[arg(long)]
        foreground: bool,
        /// Executa em segundo plano (padrÃƒÂ£o; mantido para compatibilidade com o prompt).
        #[arg(long)]
        background: bool,
        #[arg(long)]
        port: Option<u16>,
        /// Camadas na GPU (-ngl). Ex.: 99 = tudo na GPU (se couber).
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Calcula -ngl pelo orÃƒÂ§amento de VRAM (metadados GGUF + tetos de [resources]).
        #[arg(long)]
        auto_fit: bool,
        /// Tamanho do contexto (-c), em tokens.
        #[arg(long)]
        ctx_size: Option<u32>,
        /// Threads de CPU (-t).
        #[arg(long)]
        threads: Option<usize>,
        /// SequÃƒÂªncias paralelas (-np) para requisiÃƒÂ§ÃƒÂµes concorrentes.
        #[arg(long)]
        parallel: Option<u32>,
        /// Motor: llama (padrÃƒÂ£o) | aoryu (Aoryu serve).
        #[arg(long, default_value = "aoryu")]
        engine: String,
        /// Backend: auto (padrÃƒÂ£o) | cuda | vulkan | hip | cpu. Auto escolhe CUDA em RTX 2060+ e Vulkan nas demais GPUs.
        #[arg(long)]
        backend: Option<String>,
        /// Dispositivos do llama.cpp (ex.: Vulkan0, CUDA0) via --device.
        #[arg(long)]
        device: Option<String>,
        /// Tipo do KV cache (-ctk/-ctv). PadrÃƒÂ£o: [resources] kv_cache_type.
        #[arg(long)]
        kv_type: Option<String>,
        /// Flash Attention: auto | on | off (-fa).
        #[arg(long)]
        flash_attn: Option<String>,
        /// Modo de carga do llama.cpp: auto|mmap|mlock|mmap+mlock|none (-lm).
        #[arg(long)]
        load_mode: Option<String>,
        /// Batch fÃƒÂ­sico (-ub).
        #[arg(long)]
        ubatch_size: Option<u32>,
        /// Cache de prompts em MiB (-cram). PadrÃƒÂ£o: [resources] prompt_cache_ram_mb.
        #[arg(long)]
        cache_ram_mb: Option<i64>,
        /// Modelo draft para decoding especulativo (--spec-draft-model).
        #[arg(long)]
        draft_model: Option<String>,
        /// MoE: mantÃƒÂ©m os experts no CPU/RAM (llama.cpp: -cmoe), liberando VRAM para atenÃƒÂ§ÃƒÂ£o/camadas densas.
        #[arg(long)]
        cpu_moe: bool,
        /// MoE: mantÃƒÂ©m os experts das primeiras N camadas no CPU/RAM (llama.cpp: --n-cpu-moe).
        #[arg(long)]
        n_cpu_moe: Option<u32>,
        /// MoE: cache na GPU para experts mantidos em RAM, em MiB (llama.cpp: --moe-cache-mib).
        #[arg(long)]
        moe_cache_mib: Option<u32>,
        /// RAM livre mÃƒÂ­nima em MB (Aoryu: --ram-margin). PadrÃƒÂ£o: derivada de [resources] max_ram_percent.
        #[arg(long)]
        ram_margin: Option<u64>,
        /// Teto absoluto de RAM em MB (Aoryu: --max-ram). Sobrescreve a margem.
        #[arg(long)]
        max_ram: Option<u64>,
        /// Descarrega o modelo apÃƒÂ³s N segundos ocioso (Aoryu: --auto-unload).
        #[arg(long)]
        auto_unload: Option<u64>,
        /// Caminho explÃƒÂ­cito do llama-server (vence PATH/instalaÃƒÂ§ÃƒÂ£o automÃƒÂ¡tica).
        #[arg(long)]
        llama_server: Option<std::path::PathBuf>,
        /// NÃƒÂ£o baixar llama.cpp automaticamente se o llama-server nÃƒÂ£o for encontrado.
        #[arg(long)]
        no_install: bool,
        /// Ignora os tetos de recursos (uso explÃƒÂ­cito e ciente).
        #[arg(long)]
        force: bool,
        /// Argumentos extras crus ao servidor (repetÃƒÂ­vel).
        #[arg(long = "extra")]
        extra_args: Vec<String>,
    },
    /// Baixa um GGUF do Hugging Face para o diretÃƒÂ³rio de modelos local.
    Download {
        /// RepositÃƒÂ³rio user/repo com quant opcional (ex.: Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M).
        repo: String,
        /// Arquivo especÃƒÂ­fico no repositÃƒÂ³rio (prioridade sobre a quant).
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
    /// Atualiza o catÃƒÂ¡logo.
    Refresh {
        #[arg(long)]
        all: bool,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Busca no catÃƒÂ¡logo.
    Search { query: String },
    /// EstatÃƒÂ­sticas do catÃƒÂ¡logo.
    Stats,
}

#[derive(Subcommand, Debug)]
enum AgentAction {
    /// Lista os agentes.
    List,
    /// Cria um perfil de agente (interativo mÃƒÂ­nimo via flags).
    /// Cria um perfil de agente.
    Create {
        #[arg(long)]
        id: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        /// Papel/role do agente (ex: "security reviewer").
        #[arg(long)]
        role: Option<String>,
        /// Ferramentas permitidas separadas por vírgula (vazio = todas as não-destrutivas).
        #[arg(long, value_delimiter = ',')]
        tools: Vec<String>,
    },
    /// Executa uma tarefa com um agente (uso ÃƒÂºnico ou loop com ferramentas).
    Run {
        /// ID do agente.
        agent: String,
        /// Tarefa.
        task: String,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Loop autÃƒÂ´nomo com ferramentas (respeita allowed_tools do perfil).
        #[arg(long)]
        tools: bool,
        /// Modo: plan | build | debug | review (implica --tools).
        #[arg(long)]
        mode: Option<String>,
        /// Aprova aÃƒÂ§ÃƒÂµes destrutivas sem perguntar (uso explÃƒÂ­cito e ciente).
        #[arg(long)]
        yes: bool,
        /// Raiz do workspace (sandbox das ferramentas). PadrÃƒÂ£o: diretÃƒÂ³rio atual.
        #[arg(long)]
        workspace: Option<String>,
        /// SessÃƒÂ£o persistida para retomar/salvar o histÃƒÂ³rico.
        #[arg(long)]
        session: Option<String>,
    },
    /// Executa o plano padrão multi-agente (sequencial por dependências).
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
    /// Executa vários agentes em paralelo (time/swarm). Aceita tarefa única ou tarefa por agente.
    Team {
        /// Objetivo/tarefa padrão (usada quando --assign não especifica tarefa para um agente).
        task: String,
        /// IDs dos agentes separados por vírgula (ex: developer,tester,debugger). Vazio = seleção automática.
        #[arg(long, value_delimiter = ',')]
        agents: Vec<String>,
        /// Atribuição por agente: "agent_id=tarefa" (pode repetir). Ex.: --assign "developer=implemente src/"
        #[arg(long = "assign", value_name = "AGENT=TASK")]
        assigns: Vec<String>,
        /// Quantidade máxima de agentes no time (1-50). Usado na seleção automática.
        #[arg(long, default_value_t = 5)]
        count: usize,
        /// Modo: plan | build | debug | review.
        #[arg(long)]
        mode: Option<String>,
        /// Aprova ações destrutivas sem perguntar.
        #[arg(long)]
        yes: bool,
        /// Raiz do workspace.
        #[arg(long)]
        workspace: Option<String>,
        /// Provedor para todos os agentes (override).
        #[arg(long)]
        provider: Option<String>,
        /// Modelo para todos os agentes (override).
        #[arg(long)]
        model: Option<String>,
        /// Mostrar saída completa de cada agente.
        #[arg(long)]
        verbose: bool,
        /// Isola cada agente em um git worktree (quando o repo for git).
        #[arg(long)]
        isolate_worktree: bool,
    },
    /// Lista execucoes de agentes (instancias/runs com estado e sessao).
    Runs {
        /// Limite de runs exibidos.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Mostra detalhes de uma execucao (run) e seus eventos.
    RunInfo {
        /// run_id (ou prefixo)
        id: String,
    },
    /// Cancela uma execucao de agente (cooperativo).
    CancelRun {
        /// run_id (ou prefixo)
        id: String,
    },
    /// Mostra fila persistida de runs.
    Queue,
    /// Limpa worktrees isolados criados pelo team.
    WorktreesClean,
    /// Para processos gerenciados (agentes em background via daemon).
    Stop,
    /// Status dos agentes e plano padrão.
    Status,
    /// Configura provedor/modelo de um agente.
    Config { agent: String, target: String },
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
    /// Lista as ferramentas disponÃƒÂ­veis.
    List,
    /// Lista diretÃƒÂ³rio do workspace.
    ListDir {
        #[arg(default_value = ".")]
        path: String,
    },
    /// LÃƒÂª um arquivo do workspace.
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
    /// GET HTTP/HTTPS direto (invocaÃƒÂ§ÃƒÂ£o explÃƒÂ­cita do usuÃƒÂ¡rio).
    HttpGet { url: String },
}

#[derive(Subcommand, Debug)]
enum WorkflowAction {
    /// Lista workflows salvos.
    List,
    /// Salva um workflow (nome + passos).
    Save {
        /// Nome curto (letras, numeros, hifen).
        name: String,
        /// Passos em JSON (lista de strings) ou texto unico.
        /// Ex.: '["resuma o README","gere testes"]'
        steps: String,
    },
    /// Mostra um workflow.
    Show { name: String },
    /// Executa um workflow (cada passo como prompt para o agente/chat).
    Run {
        name: String,
        /// Entrada opcional para substituir {{input}} nos passos.
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Executa via agente com ferramentas.
        #[arg(long)]
        tools: bool,
        #[arg(long, default_value = "developer")]
        agent: String,
        #[arg(long)]
        yes: bool,
    },
    /// Remove um workflow.
    Delete { name: String },
}

#[derive(Subcommand, Debug)]
enum UpdateAction {
    /// Verifica se ha nova versao no GitHub.
    Check,
}

#[derive(Subcommand, Debug)]
enum SessionsAction {
    /// Lista sessÃƒÂµes salvas.
    List,
    /// Cria uma sessÃƒÂ£o vazia e imprime o id.
    New {
        #[arg(long, default_value = "Nova sessÃƒÂ£o")]
        title: String,
    },
    /// Mostra mensagens de uma sessÃƒÂ£o (id ou tÃƒÂ­tulo).
    Show { id: String },
    /// Apaga uma sessÃƒÂ£o (id ou tÃƒÂ­tulo).
    Delete { id: String },
}

#[derive(Subcommand, Debug)]
enum PluginsAction {
    /// Lista manifestos vÃƒÂ¡lidos encontrados.
    List,
    /// Valida um manifesto TOML de plugin.
    Validate { path: String },
}

#[derive(Subcommand, Debug)]
enum TaskAction {
    /// Cria uma task persistente autônoma.
    Create {
        /// Missão/objetivo da task.
        mission: String,
        /// Modo (plan|build|debug|review).
        #[arg(long, default_value = "build")]
        mode: String,
        /// Agente.
        #[arg(long, default_value = "developer")]
        agent: String,
        /// Modelo (id ou provider/model).
        #[arg(long)]
        model: Option<String>,
    },
    /// Lista tasks persistentes.
    List,
    /// Mostra uma task.
    Show { id: String },
    /// Marca task como pausada.
    Pause { id: String },
    /// Cancela task.
    Cancel { id: String },
    /// Verifica conclusão (completion gate). Opcional: roda checks reais.
    Verify {
        id: String,
        /// Roda `cargo check` nos crates principais e registra evidência.
        #[arg(long)]
        run_checks: bool,
    },
    /// Executa/retoma task persistentemente (loop autônomo + completion gate).
    Resume {
        id: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        workspace: Option<String>,
    },
    /// Alias de resume (executa task).
    Run {
        id: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        workspace: Option<String>,
    },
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

fn main() -> Result<()> {
    // Thread com pilha grande: em debug (-O0) o parse do Clap (Ã¡rvore de
    // subcomandos) estourava a pilha padrÃ£o da thread principal.
    let handle = std::thread::Builder::new()
        .name("aoryu-main".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(real_main())
        })
        .expect("falha ao criar a thread principal do aoryu");
    match handle.join() {
        Ok(r) => r,
        Err(e) => std::panic::resume_unwind(e),
    }
}

async fn real_main() -> Result<()> {
    // `aoryu providers list | head` nÃƒÂ£o deve panicar com broken pipe.
    reset_sigpipe();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    // Instalacao limpa (estilo Claude/OpenCode): rodar o binario pela
    // primeira vez cria config/pastas sozinho -- inclusive em --help/
    // --version, onde o clap sai antes do despacho. Idempotente e
    // silencioso depois disso. Unica excecao: `aoryu install --check`
    // apenas inspeciona o estado, sem criar nada.
    let raw_args: Vec<String> = std::env::args().collect();
    let install_check_only = raw_args.windows(2).any(|w| w[0] == "install" && w[1] == "--check")
        || (raw_args.iter().any(|a| a == "install") && raw_args.iter().any(|a| a == "--check"));
    if !install_check_only {
        match aoryu_core::setup_first_run() {
            Ok(fr) if fr.created => {
                eprintln!("AORYU instalado em {:?}", fr.install_dir);
                eprintln!("  configuracao: {:?}", fr.config_path);
                eprintln!("  modelos:      {:?}", fr.models_dir);
                eprintln!("  Coloque um modelo .gguf em {:?} ou configure um provedor com `aoryu providers`.", fr.models_dir);
            }
            _ => {}
        }
    }

    let cli = Cli::parse();

    // -p/--prompt direto
    if let Some(p) = cli.prompt.clone() {
        return cmd_chat(
            p,
            None,
            None,
            false,
            cli.resume_session.clone(),
            None,
            None,
            false,
            "developer".to_string(),
            false,
            None,
        )
        .await;
    }

    match cli.command {
        None => {
            if let Some(sid) = cli.resume_session.clone() {
                cmd_repl(
                    None,
                    None,
                    Some(sid),
                    None,
                    false,
                    "developer".to_string(),
                    false,
                    None,
                )
                .await
            } else {
                cmd_tui().await
            }
        }
        Some(Command::Init) => cmd_init(),
        Some(Command::Install { check }) => cmd_install(check),
        Some(Command::Doctor) => cmd_doctor().await,
        Some(Command::Status { url, json }) => cmd_status(url, json).await,
        Some(Command::Connect {
            tool,
            url,
            key,
            key_env,
            model,
            context,
            write,
            yes,
            show_key,
            check,
            output,
        }) => {
            connect::cmd_connect(connect::ConnectOpts {
                tool,
                url,
                key,
                key_env,
                model,
                context,
                write,
                yes,
                show_key,
                check,
                output_json: output.as_deref() == Some("json"),
            })
            .await
        }
        Some(Command::Launch {
            plan,
            status,
            stop,
            yes,
            no_tui,
            open,
            family,
            model,
            port,
        }) => {
            launch::cmd_launch(launch::LaunchOpts {
                plan,
                status,
                stop,
                yes,
                no_tui,
                open,
                family,
                model,
                port,
            })
            .await
        }
        Some(Command::Monitor {
            url,
            once,
            json,
            interval,
        }) => launch::cmd_monitor(url, once, json, interval).await,
        Some(Command::Config { set }) => cmd_config(set),
        Some(Command::Logs { lines }) => cmd_logs(lines),
        Some(Command::Chat {
            message,
            provider,
            model,
            stream,
            session,
            max_context_chars,
            mode,
            tools,
            agent,
            yes,
            workspace,
        }) => {
            let session = session.or(cli.resume_session.clone());
            match message {
                Some(msg) => {
                    cmd_chat(
                        msg,
                        provider,
                        model,
                        stream,
                        session,
                        max_context_chars,
                        mode,
                        tools,
                        agent,
                        yes,
                        workspace,
                    )
                    .await
                }
                None => {
                    cmd_repl(provider, model, session, mode, tools, agent, yes, workspace).await
                }
            }
        }
        Some(Command::Providers { action }) => cmd_providers(action).await,
        Some(Command::Accounts { action }) => cmd_accounts(action).await,
        Some(Command::Models { action }) => cmd_models(action).await,
        Some(Command::Catalog { action }) => cmd_catalog(action).await,
        Some(Command::Agent { action }) => cmd_agent(action).await,
        Some(Command::Daemon { action }) => cmd_daemon(action).await,
        Some(Command::Tools { action }) => cmd_tools(action),
        Some(Command::Skydive { action }) => cmd_skydive(action),
        Some(Command::Sessions { action }) => cmd_sessions(action),
        Some(Command::Usage) => cmd_usage(),
        Some(Command::Workflow { action }) => cmd_workflow(action).await,
        Some(Command::Update { action }) => cmd_update(action).await,
        Some(Command::Costs { local }) => cmd_costs(local),
        Some(Command::Plugins { action }) => cmd_plugins(action),
        Some(Command::Task { action }) => cmd_task(action).await,
        Some(Command::Mcp { action }) => cmd_mcp(action),
        Some(Command::Engines { action }) => cmd_engines(action).await,
        Some(Command::Engine { action }) => cmd_engine(action),
        Some(Command::Image { action }) => cmd_image(action).await,
        Some(Command::Audio { action }) => cmd_audio(action).await,
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_config() -> Result<AoryuConfig> {
    AoryuConfig::load_or_default().map_err(anyhow::Error::from)
}

/// RaÃƒÂ­zes `provider-registry/` encontradas a partir do cwd e do executÃƒÂ¡vel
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
    // Customizados do usuÃƒÂ¡rio (config) + packs profissionais do repo
    // (provider-registry/{official,gateways,local,specialized,custom}/**),
    // sem recompilar Ã¢â‚¬â€ Ã‚Â§2/Ã‚Â§7.4 do prompt mestre. Arquivos do repo vencem o
    // builtin pelo mesmo id; invÃƒÂ¡lidos viram aviso em stderr (nunca somem).
    let report = reg.load_dir_recursive(&aoryu_core::config_dir().join("providers"));
    for e in &report.errors {
        eprintln!("aviso: provider invÃƒÂ¡lido (config): {e}");
    }
    for root in provider_registry_roots() {
        let report = reg.load_dir_recursive(&root);
        for e in &report.errors {
            eprintln!("aviso: provider invÃƒÂ¡lido: {e}");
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
            .context("nÃ£o foi possÃ­vel executar clip.exe")?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin
                .write_all(text.as_bytes())
                .context("falha ao escrever no clipboard")?;
        }
        let status = child.wait()?;
        if status.success() {
            return Ok(());
        }
        // fallback
        let ps = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
            ])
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
        for (cmd, args) in [
            ("wl-copy", vec![]),
            ("xclip", vec!["-selection", "clipboard"]),
            ("pbcopy", vec![]),
        ] {
            if let Ok(mut child) = std::process::Command::new(cmd)
                .args(&args)
                .stdin(Stdio::piped())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    use std::io::Write;
                    let _ = stdin.write_all(text.as_bytes());
                }
                let _ = child.wait();
                return Ok(());
            }
        }
        Err(anyhow::anyhow!(
            "nenhum utilitÃ¡rio de clipboard encontrado (wl-copy/xclip/pbcopy)"
        ))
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
    fp.clone()
        .map(|f| format!("Ã¢â‚¬Â¦{f}"))
        .unwrap_or_else(|| "Ã¢â‚¬â€".to_string())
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


fn cmd_install(check_only: bool) -> Result<()> {
    if check_only {
        let home = aoryu_core::config_dir();
        let cfg_path = aoryu_core::config::AoryuConfig::config_path();
        println!("AORYU - instalacao\n");
        println!("  pasta de instalacao  : {:?}", aoryu_core::bin_dir());
        println!("  pasta de configuracao: {:?}", home);
        println!("  config.toml          : {} {:?}", if cfg_path.exists() { "[ok]" } else { "[--]" }, cfg_path);
        println!("  pasta de modelos     : {:?}", home.join("models"));
        for (label, name) in [
            ("aoryu (CLI/daemon)", "aoryu"),
            ("aoryu-engine-rs (motor)", "aoryu-engine-rs"),
            ("aoryu-gui", "aoryu-gui"),
            ("aoryu-desktop", "aoryu-desktop"),
        ] {
            match aoryu_core::sibling_binary(name) {
                Some(b) => println!("  {:<26} [ok] {:?}", label, b),
                None => println!("  {:<26} [--] (nao encontrado ao lado do executavel)", label),
            }
        }
        return Ok(());
    }
    let fr = aoryu_core::setup_first_run()?;
    let project_aoryu = std::env::current_dir().unwrap_or_default().join(".aoryu");
    for sub in ["", "agents", "skills", "sessions"] {
        let _ = std::fs::create_dir_all(project_aoryu.join(sub));
    }
    println!("AORYU - instalacao {}\n", if fr.created { "criada agora" } else { "ja existia (nada sobrescrito)" });
    println!("  pasta de instalacao : {:?}", fr.install_dir);
    println!("  configuracao        : {:?}", fr.home);
    println!("  config.toml         : {:?}", fr.config_path);
    println!("  modelos             : {:?}", fr.models_dir);
    println!("  sessoes             : {:?}", fr.home.join("sessions"));
    println!("  logs                : {:?}", fr.home.join("logs"));
    println!("  projeto (.aoryu)    : {:?}", project_aoryu);
    for (label, name) in [
        ("aoryu (CLI/daemon)", "aoryu"),
        ("aoryu-engine-rs (motor)", "aoryu-engine-rs"),
        ("aoryu-gui", "aoryu-gui"),
        ("aoryu-desktop", "aoryu-desktop"),
    ] {
        match aoryu_core::sibling_binary(name) {
            Some(b) => println!("  {:<26} [ok] {:?}", label, b),
            None => println!("  {:<26} [--]", label),
        }
    }
    println!("\nProximo passo: coloque um .gguf em {:?} ou rode `aoryu providers` para configurar um provedor.", fr.models_dir);
    Ok(())
}

async fn cmd_doctor() -> Result<()> {
    println!("AORYU AI Ã¢â‚¬â€ DOCTOR\n");
    let sys = sysinfo::collect();
    println!("Sistema: {} ({})", sys.os, sys.arch);
    println!(
        "CPU: {} Ã¢â‚¬â€ {} nÃƒÂºcleos",
        sys.cpu_name, sys.cpu_cores
    );
    println!("RAM: {}", sys.ram_label());
    println!(
        "GPU: {} (VRAM {})",
        sys.gpu_name
            .clone()
            .unwrap_or_else(|| "nÃƒÂ£o detectada".into()),
        sys.vram_label()
    );
    println!(
        "Rust: {}",
        std::env::var("RUSTC_VERSION").unwrap_or_else(|_| "n/a (binÃƒÂ¡rio compilado)".into())
    );

    let cfg = load_config()?;
    println!("\nConfig: {:?}", AoryuConfig::config_path());
    println!("Contas configuradas: {}", cfg.providers.instances.len());

    // Rede: models.dev
    println!("\nVerificando rede (models.dev)Ã¢â‚¬Â¦");
    match reqwest::Client::new()
        .get("https://models.dev/api.json?type=all")
        .send()
        .await
    {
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
            println!(
                "  {} {} Ã¢â‚¬â€ {} modelos",
                r.kind,
                r.base_url,
                r.models.len()
            );
        }
    }
    println!("\nDoctor concluÃƒÂ­do.");
    Ok(())
}

async fn cmd_status(url: Option<String>, as_json: bool) -> Result<()> {
    if let Some(u) = url {
        return launch::cmd_status_url(&u, as_json).await;
    }
    let cfg = load_config()?;
    if as_json {
        let catalog = load_catalog().await;
        let stats = catalog.stats();
        println!(
            "{}",
            serde_json::json!({
                "default_provider": cfg.models.default_provider,
                "default_model": cfg.models.default_model,
                "providers_registered": load_registry().len(),
                "models_in_catalog": stats.total_models,
                "daemon": format!("{}:{}", cfg.daemon.host, cfg.daemon.port),
                "version": aoryu_core::VERSION,
            })
        );
        return Ok(());
    }
    let reg = load_registry();
    let catalog = load_catalog().await;
    let stats = catalog.stats();
    let sys = sysinfo::collect();

    println!("AORYU AI Ã¢â‚¬â€ STATUS");
    println!("  ENGINE          ONLINE (v{})", aoryu_core::VERSION);
    println!(
        "  PROVIDERS       {} registrados Ã‚Â· {} contas",
        reg.len(),
        cfg.providers.instances.len()
    );
    println!(
        "  MODELS          {} no catÃƒÂ¡logo ({} provedores, {} locais)",
        stats.total_models, stats.providers, stats.local_models
    );
    println!(
        "  DEFAULT         {} / {}",
        cfg.models.default_provider, cfg.models.default_model
    );
    println!("  DAEMON          {}:{}", cfg.daemon.host, cfg.daemon.port);
    println!(
        "  GPU             {}",
        sys.gpu_name
            .clone()
            .unwrap_or_else(|| "Ã¢â‚¬â€".to_string())
    );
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
            "daemon.port" => cfg.daemon.port = value.trim().parse().context("porta invÃƒÂ¡lida")?,
            "daemon.host" => cfg.daemon.host = value.trim().to_string(),
            "routing.default_strategy" => cfg.routing.default_strategy = value.trim().to_string(),
            "interface.animations" => cfg.interface.animations = value.trim().parse().unwrap_or(true),
            "interface.reduced_motion" => cfg.interface.reduced_motion = value.trim().parse().unwrap_or(false),
            "security.allow_external_network" => cfg.security.allow_external_network = value.trim().parse().unwrap_or(false),
            other => anyhow::bail!("chave desconhecida: {other} (use models.default_model, daemon.port, routing.default_strategyÃ¢â‚¬Â¦)"),
        }
        cfg.save()?;
        println!("ConfiguraÃƒÂ§ÃƒÂ£o atualizada: {key} = {value}");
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
        println!(
            "Nenhum log em {:?} ainda. Rode `aoryu doctor` ou inicie o daemon.",
            log_path
        );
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
                Ok(_) => {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            }
        }
    });
    rx
}

fn save_paste_temp(text: &str) -> std::path::PathBuf {
    let dir = aoryu_core::data_dir().join("pastes");
    let _ = std::fs::create_dir_all(&dir);
    let name = format!(
        "paste-{}.txt",
        chrono::Local::now().format("%Y%m%d-%H%M%S-%3f")
    );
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
        if cfg.models.default_model.is_empty() {
            None
        } else {
            Some(cfg.models.default_model.clone())
        }
    });
    let mut current_agent = agent_id;
    let mut current_session = session;
    let mut current_mode = mode.unwrap_or_else(|| "build".to_string());
    let mut tools_on = true; // REPL padrÃ£o: agente de cÃ³digo
    let mut last_answer = String::new();
    let mut pending_images: Vec<String> = Vec::new();
    let mut auto_yes = yes;
    let mut thinking_mode = "default".to_string();
    let ws = workspace;

    println!("AORYU AI â€” REPL (agente de cÃ³digo)");
    println!("Digite uma mensagem ou um comando. /help para comandos.");
    if let Some(m) = &current_model {
        println!("Modelo: {m}");
    } else {
        println!("Modelo: (nÃ£o definido) â€” use /models ou /connect");
    }
    println!(
        "Agente: {} | modo: {} | ferramentas: {}",
        current_agent,
        current_mode,
        if tools_on { "on" } else { "off" }
    );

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
        let mut raw = first.trim_end_matches(&['\r', '\n'][..]).to_string();
        let mut trimmed = raw.trim().to_string();

        // Detecta colagem grande (burst): se mais linhas chegam logo apÃ³s a primeira,
        // agrupa tudo em um Ãºnico input e salva como arquivo temporÃ¡rio.
        // No terminal Windows uma colagem grande pode chegar em blocos; por isso
        // espera atÃ© 250 ms pela prÃ³xima linha antes de tratar como envio Ãºnico.
        if !paste_mode && !trimmed.starts_with('/') {
            let mut burst: Vec<String> = vec![raw.clone()];
            let mut got_more = false;
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(250)) {
                    Ok(next) => {
                        got_more = true;
                        burst.push(next.trim_end_matches(&['\r', '\n'][..]).to_string());
                        // continua coletando enquanto vier rÃ¡pido
                        while burst.len() < 20_000 {
                            match rx.recv_timeout(std::time::Duration::from_millis(120)) {
                                Ok(more) => {
                                    burst
                                        .push(more.trim_end_matches(&['\r', '\n'][..]).to_string());
                                }
                                Err(_) => break,
                            }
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
                    println!(
                        "[colar detectado: {} chars, {} linhas] salvo em {}",
                        char_count,
                        burst.len(),
                        path.display()
                    );
                    raw = format!(
                        "[Texto colado pelo usuÃ¡rio â€” salvo em {} ({} chars)]\n\n{}",
                        path.display(),
                        char_count,
                        joined
                    );
                    trimmed = raw.clone();
                } else {
                    // burst pequeno: trata como linhas normais? usa sÃ³ a primeira
                    // e reprocessa as demais como se fossem digitadas depois Ã© complexo;
                    // entÃ£o junta em uma Ãºnica mensagem.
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
                if msg.is_empty() {
                    println!("(paste vazio)");
                    continue;
                }
                {
                    let message_text = msg;
                    if current_model.is_none() {
                        println!("Defina um modelo primeiro: /models ou /model <id> (e /connect se nÃ£o houver conta).");
                        continue;
                    }
                    let agent_mode = if tools_on {
                        AgentMode::from_str(&current_mode).or(Some(AgentMode::Build))
                    } else {
                        None
                    };
                    if let Some(m) = agent_mode {
                        let profile = match load_agent_profile(&current_agent) {
                            Some(p) => p,
                            None => {
                                println!("Agente nÃ£o encontrado: {current_agent}. Use /agent");
                                continue;
                            }
                        };
                        let ws_path = ws
                            .as_ref()
                            .map(std::path::PathBuf::from)
                            .unwrap_or_else(workspace_root);
                        let before = git_snapshot(&ws_path);
                        match run_one_agent(
                            &cfg,
                            &profile,
                            current_provider.as_deref(),
                            current_model.as_deref(),
                            Some(m),
                            message_text.clone(),
                            None,
                            auto_yes,
                            ws.as_deref(),
                            current_session.as_deref(),
                            None,
                            Some(default_event_sink()),
                        )
                        .await
                        {
                            Ok(result) => {
                                println!("\n{}", result.final_text);
                                last_answer = result.final_text.clone();
                                if !result.tool_calls_made.is_empty() {
                                    eprintln!(
                                        "[{} etapas Â· ferramentas: {}]",
                                        result.steps,
                                        result.tool_calls_made.join(", ")
                                    );
                                }
                                print_git_change_report(&ws_path, &before);
                            }
                            Err(e) => {
                                eprintln!("Erro: {e}");
                            }
                        }
                    } else {
                        match cmd_chat(
                            message_text.clone(),
                            current_provider.clone(),
                            current_model.clone(),
                            false,
                            current_session.clone(),
                            None,
                            None,
                            false,
                            current_agent.clone(),
                            false,
                            ws.clone(),
                        )
                        .await
                        {
                            Ok(_) => {}
                            Err(e) => eprintln!("Erro: {e}"),
                        }
                    }
                }
                continue;
            } else {
                paste_buf.push_str(&raw);
                paste_buf.push('\n');
                continue;
            }
        }
        if trimmed.is_empty() {
            continue;
        }
        let line = trimmed;

        if line.starts_with('/') {
            let mut parts = line.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
            let arg = parts.next().unwrap_or("").trim().to_string();
            match cmd.as_str() {
                "/quit" | "/exit" | "/q" => {
                    println!("AtÃ© mais.");
                    if let Some(sid) = &current_session {
                        println!(
                            "
  Session
  Continue  aoryu chat --session {sid}
"
                        );
                    }
                    break;
                }
                "/help" | "/h" => {
                    println!("Comandos:");
                    println!("  /connect                 Conecta uma conta/provedor (API key)");
                    println!("  /models [filtro]         Lista e seleciona modelo");
                    println!("  /model <id>              Define modelo atual");
                    println!("  /providers [filtro]      Lista provedores");
                    println!("  /agent <id>              Define perfil de agente (developer, architect...)");
                    println!("  /team <tarefa>           Roda time de agentes em paralelo (até 50). Ex: /team --count 5 revisar projeto");
                    println!("  /runs                    Lista runs/instancias de agentes (sessao+estado)");
                    println!(
                        "  /run <id>                Mostra detalhes/eventos de um run de agente"
                    );
                    println!("  /agents                  Lista agentes (builtin + custom)");
                    println!("  /mode <plan|build|debug|review>  Define modo");
                    println!("  /tools on|off            Liga/desliga ferramentas");
                    println!("  /session <nome>          Define sessÃ£o persistida");
                    println!("  /status                  Mostra estado atual");
                    println!(
                        "  /yes on|off              AprovaÃ§Ã£o automÃ¡tica de aÃ§Ãµes destrutivas"
                    );
                    println!("  /new                     Nova sessÃ£o (zera contexto)");
                    println!("  /reset                   Reseta sessÃ£o/contexto atual");
                    println!(
                        "  /compact                 Compacta o contexto da sessÃ£o atual no disco"
                    );
                    println!("  /sessions                Lista sessÃµes salvas");
                    println!("  /use <id|tÃ­tulo>         Troca para uma sessÃ£o existente");
                    println!("  /history [n]             Mostra Ãºltimas mensagens da sessÃ£o");
                    println!("  /rename <tÃ­tulo>         Renomeia a sessÃ£o atual");
                    println!("  /fork [tÃ­tulo]           Faz fork da sessÃ£o atual");
                    println!("  /export [arquivo]        Exporta sessÃ£o atual para JSON");
                    println!("  /import <arquivo.json>   Importa sessÃ£o de JSON");
                    println!("  /diff                    Mostra git diff do workspace");
                    println!("  /workflow list|show|save|delete  Workflows salvos (sequencias de passos)");
                    println!("  /costs                   Referencia de custos + telemetria local");
                    println!("  /update                  Verifica atualizacoes do AORYU");
                    println!("  /init                    Cria .aoryu/ no projeto (agents, skills, plugins, sessions, prompts)");
                    println!("  /memory                  Mostra a memÃ³ria global persistente (MEMORY.md)");
                    println!("  /memory clear            Apaga TODA a memÃ³ria global (MEMORY.md)");
                    println!("  /remember <texto>        Grava na memÃ³ria global (vale em todas as sessÃµes)");
                    println!("  /skills                  Lista skills disponÃ­veis");
                    println!("  /skill <nome>            Carrega uma skill (SKILL.md) e mostra/injeta no contexto");
                    println!("  /mcp                     Lista servidores MCP configurados");
                    println!("  /mcp tools <cmd>         Lista tools de um servidor MCP (stdio)");
                    println!("  /mcp call <cmd> <tool> [json]  Chama tool MCP");
                    println!("  Colar (Ctrl+V)           Prompt grande/multilinha: linhas coladas viram uma mensagem unica");
                    println!(
                        "  /paste                   Modo colar texto grande (termine com /end)"
                    );
                    println!(
                        "  /file <caminho> [pergunta] Envia conteÃºdo de arquivo como contexto"
                    );
                    println!(
                        "  /image <path|url>        Anexa imagem Ã  prÃ³xima mensagem (multimodal)"
                    );
                    println!("  /image clear             Remove imagens pendentes");
                    println!("  /copy                    Copia a Ãºltima resposta para a Ã¡rea de transferÃªncia");
                    println!(
                        "  /last                    Reimprime a Ãºltima resposta (para copiar)"
                    );
                    println!(
                        "  /thinking [off|default|low|high|max|on]  Controla pensamento/reasoning"
                    );
                    println!("  /thinking <off|default|low|high|max>  Define forÃ§a do raciocÃ­nio (thinking)");
                    println!("  /thinking <off|default|low|high|max>  Define forÃ§a do raciocÃ­nio (thinking)");
                    println!("  /monitor                 Painel do daemon (/metrics) um quadro");
                    println!("  /appconnect [ferramenta] Setup de app externo (opencode|codex|claude-code|omp|pi|hermes|openclaw)");
                    println!("  /clear                   Limpa a tela");
                    println!("  /quit                    Sai");
                    println!("Qualquer outro texto Ã© enviado ao agente.");
                }
                "/workflow" => {
                    let mut p = arg.splitn(2, char::is_whitespace);
                    let sub = p.next().unwrap_or("");
                    let rest = p.next().unwrap_or("").trim();
                    match sub {
                        "list" | "" => match aoryu_core::workflows::list() {
                            Ok(items) if items.is_empty() => println!("Nenhum workflow salvo."),
                            Ok(items) => {
                                for w in items {
                                    println!("  {:24} ({} passos)", w.name, w.steps.len());
                                }
                            }
                            Err(e) => eprintln!("erro: {e}"),
                        },
                        "show" => match aoryu_core::workflows::get(rest) {
                            Ok(Some(wf)) => {
                                println!("{} ({} passos)", wf.name, wf.steps.len());
                                for (i, s) in wf.steps.iter().enumerate() {
                                    println!("  {}. {}", i + 1, s);
                                }
                            }
                            Ok(None) => println!("Workflow nao encontrado: {rest}"),
                            Err(e) => eprintln!("erro: {e}"),
                        },
                        "save" => {
                            let mut p2 = rest.splitn(2, char::is_whitespace);
                            let name = p2.next().unwrap_or("");
                            let steps_raw = p2.next().unwrap_or("").trim();
                            let parsed: Vec<String> = serde_json::from_str::<Vec<String>>(
                                steps_raw,
                            )
                            .unwrap_or_else(|_| {
                                steps_raw
                                    .split(';')
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty())
                                    .collect()
                            });
                            match aoryu_core::workflows::save(name, parsed, None) {
                                Ok(wf) => println!(
                                    "Workflow '{}' salvo ({} passos).",
                                    wf.name,
                                    wf.steps.len()
                                ),
                                Err(e) => eprintln!("erro: {e}"),
                            }
                        }
                        "delete" => match aoryu_core::workflows::delete(rest) {
                            Ok(_) => println!("Workflow removido."),
                            Err(e) => eprintln!("erro: {e}"),
                        },
                        _ => println!(
                            "Uso: /workflow list|show <nome>|save <nome> <json-ou-;>|delete <nome>"
                        ),
                    }
                }
                "/costs" => {
                    let _ = cmd_costs(false);
                }
                "/update" => {
                    let _ = cmd_update(UpdateAction::Check).await;
                }
                "/status" => {
                    println!(
                        "provider: {}",
                        current_provider
                            .clone()
                            .unwrap_or_else(|| "(padrÃ£o/config)".into())
                    );
                    println!(
                        "model:    {}",
                        current_model
                            .clone()
                            .unwrap_or_else(|| "(nÃ£o definido)".into())
                    );
                    println!("agent:    {current_agent}");
                    println!("mode:     {current_mode}");
                    println!("tools:    {}", if tools_on { "on" } else { "off" });
                    println!(
                        "session:  {}",
                        current_session
                            .clone()
                            .unwrap_or_else(|| "(nenhuma)".into())
                    );
                    println!(
                        "workspace: {}",
                        ws.clone()
                            .unwrap_or_else(|| workspace_root().display().to_string())
                    );
                    println!("thinking: {thinking_mode}");
                    println!("yes(auto-approve): {auto_yes}");
                }
                "/agent" => {
                    if arg.is_empty() {
                        let reg = AgentRegistry::builtin();
                        for a in reg.list() {
                            println!("  {:22} {}", a.id, a.name);
                        }
                        println!("Uso: /agent <id>");
                    } else {
                        current_agent = arg;
                        println!("Agente: {current_agent}");
                    }
                }
                "/mode" => {
                    if arg.is_empty() {
                        println!("Modo atual: {current_mode}. Use /mode plan|build|debug|review");
                    } else if AgentMode::from_str(&arg).is_some() {
                        current_mode = arg.to_ascii_lowercase();
                        println!("Modo: {current_mode}");
                    } else {
                        println!("Modo invÃ¡lido. Use plan|build|debug|review");
                    }
                }
                "/agents" => {
                    let _ = cmd_agent(AgentAction::List).await;
                }
                "/runs" => {
                    let _ = cmd_agent(AgentAction::Runs { limit: 20 }).await;
                }
                "/run" => {
                    let id = arg.trim().to_string();
                    if id.is_empty() {
                        println!("Uso: /run <run_id>");
                    } else {
                        let _ = cmd_agent(AgentAction::RunInfo { id }).await;
                    }
                }
                "/team" | "/swarm" => {
                    if arg.is_empty() {
                        println!("Uso: /team <tarefa>  (roda time de agentes em paralelo)");
                        println!("     /team --agents developer,tester <tarefa>");
                        println!("     /team --count 10 <tarefa>  (até 50 agentes)");
                        println!("     /swarm <tarefa>  (alias)");
                    } else {
                        let mut agents: Vec<String> = Vec::new();
                        let mut count: usize = 5;
                        let mut parts = arg.split_whitespace().peekable();
                        let mut task_parts: Vec<String> = Vec::new();
                        while let Some(p) = parts.next() {
                            if p == "--agents" {
                                if let Some(v) = parts.next() {
                                    agents = v
                                        .split(',')
                                        .map(|s| s.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                        .collect();
                                }
                            } else if p == "--count" {
                                if let Some(v) = parts.next() {
                                    count = v.parse().unwrap_or(5);
                                }
                            } else {
                                task_parts.push(p.to_string());
                            }
                        }
                        let task_text = task_parts.join(" ");
                        if task_text.is_empty() {
                            println!("Faltou a tarefa. Ex: /team revisar segurança do projeto");
                        } else {
                            if let Err(e) = cmd_agent(AgentAction::Team {
                                task: task_text,
                                agents,
                                assigns: Vec::new(),
                                count,
                                mode: Some(current_mode.clone()),
                                yes: auto_yes,
                                workspace: ws.clone(),
                                provider: current_provider.clone(),
                                model: current_model.clone(),
                                verbose: false,
                                isolate_worktree: false,
                            })
                            .await
                            {
                                eprintln!("Erro no team: {e}");
                            }
                        }
                    }
                }
                "/tools" => match arg.as_str() {
                    "on" => {
                        tools_on = true;
                        println!("Ferramentas: on");
                    }
                    "off" => {
                        tools_on = false;
                        println!("Ferramentas: off");
                    }
                    _ => println!(
                        "Uso: /tools on|off (atual: {})",
                        if tools_on { "on" } else { "off" }
                    ),
                },
                "/yes" => match arg.as_str() {
                    "on" => {
                        auto_yes = true;
                        println!("Auto-approve: on (aÃ§Ãµes destrutivas sem confirmaÃ§Ã£o)");
                    }
                    "off" => {
                        auto_yes = false;
                        println!("Auto-approve: off");
                    }
                    _ => println!(
                        "Uso: /yes on|off (atual: {})",
                        if auto_yes { "on" } else { "off" }
                    ),
                },
                "/session" => {
                    if arg.is_empty() {
                        println!(
                            "SessÃ£o atual: {}. Uso: /session <nome>",
                            current_session
                                .clone()
                                .unwrap_or_else(|| "(nenhuma)".into())
                        );
                    } else {
                        current_session = Some(arg.clone());
                        println!("SessÃ£o: {arg}");
                    }
                }
                "/monitor" => {
                    if let Err(e) = launch::cmd_monitor(None, true, false, None).await {
                        println!("monitor: {e}");
                    }
                }
                "/appconnect" => {
                    let tool = if arg.trim().is_empty() {
                        None
                    } else {
                        Some(arg.trim().to_string())
                    };
                    if let Err(e) = connect::cmd_connect(connect::ConnectOpts {
                        tool,
                        ..Default::default()
                    })
                    .await
                    {
                        println!("appconnect: {e}");
                    }
                }
                "/copy" => {
                    if last_answer.is_empty() {
                        println!("Nada para copiar ainda.");
                    } else {
                        match copy_to_clipboard(&last_answer) {
                            Ok(()) => println!("Resposta copiada para a Ã¡rea de transferÃªncia."),
                            Err(e) => println!("Falha ao copiar: {e}"),
                        }
                    }
                }
                "/last" => {
                    if last_answer.is_empty() {
                        println!("Nenhuma resposta ainda.");
                    } else {
                        println!("--- Ãºltima resposta ---\n{}\n--- fim ---", last_answer);
                    }
                }
                "/new" | "/reset" => {
                    // nova sessÃ£o = novo id; contexto anterior fica salvo no disco
                    let fresh = format!("sess-{}", chrono::Local::now().format("%Y%m%d-%H%M%S"));
                    current_session = Some(fresh.clone());
                    last_answer.clear();
                    println!("Nova sessÃ£o: {fresh} (contexto zerado).");
                }
                "/compact" => {
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => {
                            println!("Nenhuma sessÃ£o ativa. Use /session <nome> ou envie uma mensagem primeiro.");
                            continue;
                        }
                    };
                    match session::load(&sid) {
                        Ok(mut s) => {
                            let before = s.messages.len();
                            let before_chars = s.approx_chars();
                            let max = 40_000usize;
                            s.messages = session::compact(&s.messages, max);
                            s.updated_at = chrono::Utc::now().to_rfc3339();
                            session::save(&s)?;
                            println!(
                                "SessÃ£o {sid} compactada: {} -> {} msgs, ~{} -> ~{} chars",
                                before,
                                s.messages.len(),
                                before_chars,
                                s.approx_chars()
                            );
                        }
                        Err(e) => println!("NÃ£o foi possÃ­vel compactar '{sid}': {e}"),
                    }
                }
                "/sessions" => match session::list() {
                    Ok(list) => {
                        if list.is_empty() {
                            println!("Nenhuma sessÃ£o salva.");
                        }
                        for s in list.iter().take(30) {
                            let mark = if current_session.as_deref() == Some(&s.id) {
                                "*"
                            } else {
                                " "
                            };
                            println!("{mark} {:24} {:>3} msgs  {}", s.id, s.messages, s.title);
                        }
                    }
                    Err(e) => println!("Erro ao listar sessÃµes: {e}"),
                },
                "/use" => {
                    if arg.is_empty() {
                        println!("Uso: /use <id|tÃ­tulo>");
                    } else {
                        // aceita id exato ou tÃ­tulo
                        let mut chosen = Some(arg.clone());
                        if session::load(&arg).is_err() {
                            if let Ok(list) = session::list() {
                                chosen = list
                                    .iter()
                                    .find(|s| {
                                        s.title.eq_ignore_ascii_case(&arg) || s.id.starts_with(&arg)
                                    })
                                    .map(|s| s.id.clone());
                            }
                        }
                        match chosen {
                            Some(id) if session::load(&id).is_ok() => {
                                current_session = Some(id.clone());
                                println!("SessÃ£o ativa: {id}");
                            }
                            _ => println!("SessÃ£o nÃ£o encontrada: {arg}"),
                        }
                    }
                }
                "/history" => {
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => {
                            println!("Nenhuma sessÃ£o ativa.");
                            continue;
                        }
                    };
                    let n: usize = arg.parse().unwrap_or(12);
                    match session::load(&sid) {
                        Ok(s) => {
                            println!(
                                "SessÃ£o {} â€” {} mensagens (~{} chars)",
                                s.id,
                                s.messages.len(),
                                s.approx_chars()
                            );
                            for m in s
                                .messages
                                .iter()
                                .rev()
                                .take(n)
                                .collect::<Vec<_>>()
                                .into_iter()
                                .rev()
                            {
                                let role = match m.role {
                                    Role::System => "sys",
                                    Role::User => "user",
                                    Role::Assistant => "asst",
                                    Role::Tool => "tool",
                                };
                                let text = m
                                    .content
                                    .chars()
                                    .take(160)
                                    .collect::<String>()
                                    .replace('\n', " ");
                                println!("  [{role}] {text}");
                            }
                        }
                        Err(e) => println!("Erro: {e}"),
                    }
                }
                "/rename" => {
                    if arg.is_empty() {
                        println!("Uso: /rename <novo tÃ­tulo>");
                        continue;
                    }
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => {
                            println!("Nenhuma sessÃ£o ativa.");
                            continue;
                        }
                    };
                    match session::load(&sid) {
                        Ok(mut s) => {
                            s.title = arg.clone();
                            s.updated_at = chrono::Utc::now().to_rfc3339();
                            session::save(&s)?;
                            println!("SessÃ£o renomeada: {arg}");
                        }
                        Err(e) => println!("Erro: {e}"),
                    }
                }
                "/fork" => {
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => {
                            println!("Nenhuma sessÃ£o ativa.");
                            continue;
                        }
                    };
                    let title = if arg.is_empty() {
                        None
                    } else {
                        Some(arg.clone())
                    };
                    match aoryu_core::session::fork(&sid, title) {
                        Ok(s) => {
                            current_session = Some(s.id.clone());
                            println!("Fork criado: {} ({})", s.id, s.title);
                        }
                        Err(e) => println!("Erro no fork: {e}"),
                    }
                }
                "/export" => {
                    let sid = match &current_session {
                        Some(s) => s.clone(),
                        None => {
                            println!("Nenhuma sessÃ£o ativa.");
                            continue;
                        }
                    };
                    match aoryu_core::session::export_json(&sid) {
                        Ok(json) => {
                            let out = if arg.is_empty() {
                                std::env::current_dir()
                                    .unwrap_or_default()
                                    .join(format!("{sid}.json"))
                            } else {
                                std::path::PathBuf::from(&arg)
                            };
                            match std::fs::write(&out, &json) {
                                Ok(_) => println!("SessÃ£o exportada: {}", out.display()),
                                Err(e) => println!("Erro ao salvar: {e}"),
                            }
                        }
                        Err(e) => println!("Erro ao exportar: {e}"),
                    }
                }
                "/import" => {
                    if arg.is_empty() {
                        println!("Uso: /import <arquivo.json>");
                        continue;
                    }
                    match std::fs::read_to_string(arg.trim()) {
                        Ok(text) => match aoryu_core::session::import_json(&text) {
                            Ok(s) => {
                                current_session = Some(s.id.clone());
                                println!("SessÃ£o importada: {} ({})", s.id, s.title);
                            }
                            Err(e) => println!("Erro ao importar: {e}"),
                        },
                        Err(e) => println!("Erro ao ler arquivo: {e}"),
                    }
                }
                "/diff" => {
                    let ws_path = ws
                        .as_ref()
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(workspace_root);
                    let out = std::process::Command::new("git")
                        .args(["-C", &ws_path.display().to_string(), "diff", "--stat"])
                        .output();
                    match out {
                        Ok(o) => {
                            let txt = String::from_utf8_lossy(&o.stdout).to_string();
                            if txt.trim().is_empty() {
                                println!("(sem diff)");
                            } else {
                                print!("{txt}");
                            }
                            let err = String::from_utf8_lossy(&o.stderr);
                            if !err.trim().is_empty() {
                                eprintln!("{err}");
                            }
                        }
                        Err(e) => println!("Falha ao executar git diff: {e}"),
                    }
                }
                "/init" => {
                    let root = ws
                        .as_ref()
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(workspace_root);
                    let base = root.join(".aoryu");
                    for d in ["agents", "skills", "plugins", "sessions", "prompts"] {
                        std::fs::create_dir_all(base.join(d))?;
                    }
                    let readme = base.join("README.md");
                    if !readme.exists() {
                        std::fs::write(&readme, "# .aoryu\n\nPasta local do projeto para o AORYU.\n\n- agents/: agentes locais do projeto (*.toml)\n- skills/: skills locais (*.md ou pasta/SKILL.md)\n- plugins/: plugins/manifests locais\n- sessions/: sessÃµes locais (opcional)\n- prompts/: prompts locais\n")?;
                    }
                    let gitignore = base.join(".gitignore");
                    if !gitignore.exists() {
                        std::fs::write(&gitignore, "sessions/\n*.log\n")?;
                    }
                    // garante tambÃ©m estrutura global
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
                    if arg.trim().eq_ignore_ascii_case("clear")
                        || arg.trim().eq_ignore_ascii_case("reset")
                    {
                        let path = aoryu_core::memory_md::clear_memory()?;
                        println!("MemÃ³ria global apagada: {}", path.display());
                    } else {
                        println!("{}", aoryu_core::memory_md::for_display());
                    }
                }
                "/remember" => {
                    if arg.is_empty() {
                        println!("Uso: /remember <texto a guardar>");
                    } else {
                        let path = aoryu_core::memory_md::append_memory(&arg)?;
                        println!(
                            "MemÃ³ria gravada em {} (vale para todas as sessÃµes).",
                            path.display()
                        );
                    }
                }
                "/paste" => {
                    paste_mode = true;
                    paste_buf.clear();
                    println!("Modo paste ativado. Cole o texto e digite /end em uma linha sozinha para enviar.");
                    continue;
                }
                "/file" => {
                    if arg.is_empty() {
                        println!("Uso: /file <caminho> [pergunta opcional]");
                        continue;
                    }
                    let mut parts = arg.splitn(2, char::is_whitespace);
                    let path = parts.next().unwrap_or("").trim().trim_matches('"');
                    let question = parts
                        .next()
                        .unwrap_or("Analise este arquivo.")
                        .trim()
                        .to_string();
                    match std::fs::read_to_string(path) {
                        Ok(content) => {
                            let max = 120_000usize;
                            let clipped: String = content.chars().take(max).collect();
                            let msg = format!("{question}\n\n[arquivo: {path}]\n{clipped}");
                            // envia como mensagem normal
                            // reuse: set line-like by handling inline
                            let agent_mode = if tools_on {
                                AgentMode::from_str(&current_mode).or(Some(AgentMode::Build))
                            } else {
                                None
                            };
                            if current_model.is_none() {
                                println!("Defina um modelo primeiro: /models ou /model <id>");
                                continue;
                            }
                            if let Some(m) = agent_mode {
                                let profile = match load_agent_profile(&current_agent) {
                                    Some(p) => p,
                                    None => {
                                        println!(
                                            "Agente nÃ£o encontrado: {current_agent}. Use /agent"
                                        );
                                        continue;
                                    }
                                };
                                let ws_path = ws
                                    .as_ref()
                                    .map(std::path::PathBuf::from)
                                    .unwrap_or_else(workspace_root);
                                let before = git_snapshot(&ws_path);
                                match run_one_agent(
                                    &cfg,
                                    &profile,
                                    current_provider.as_deref(),
                                    current_model.as_deref(),
                                    Some(m),
                                    msg,
                                    None,
                                    auto_yes,
                                    ws.as_deref(),
                                    current_session.as_deref(),
                                    None,
                                    Some(default_event_sink()),
                                )
                                .await
                                {
                                    Ok(result) => {
                                        println!("\n{}", result.final_text);
                                        last_answer = result.final_text.clone();
                                        if !result.tool_calls_made.is_empty() {
                                            eprintln!(
                                                "[{} etapas Â· ferramentas: {}]",
                                                result.steps,
                                                result.tool_calls_made.join(", ")
                                            );
                                        }
                                        print_git_change_report(&ws_path, &before);
                                    }
                                    Err(e) => {
                                        eprintln!("Erro: {e}");
                                    }
                                }
                            } else {
                                match cmd_chat(
                                    msg,
                                    current_provider.clone(),
                                    current_model.clone(),
                                    false,
                                    current_session.clone(),
                                    None,
                                    None,
                                    false,
                                    current_agent.clone(),
                                    false,
                                    ws.clone(),
                                )
                                .await
                                {
                                    Ok(_) => {}
                                    Err(e) => eprintln!("Erro: {e}"),
                                }
                            }
                            continue;
                        }
                        Err(e) => {
                            println!("NÃ£o foi possÃ­vel ler arquivo '{path}': {e}");
                            continue;
                        }
                    }
                }
                "/mcp" => {
                    if arg.is_empty() {
                        let cfg2 = load_config()?;
                        if cfg2.mcp.servers.is_empty() {
                            println!("Nenhum servidor MCP configurado em config.toml ([mcp] servers). CLI: aoryu mcp tools --server \"cmd\"");
                        }
                        for s in &cfg2.mcp.servers {
                            println!("  {}  enabled={}  cmd={}", s.name, s.enabled, s.command);
                        }
                    } else if let Some(rest) = arg.strip_prefix("tools ") {
                        let cmdline = rest.trim();
                        let (mut client, init) =
                            aoryu_agent::mcp::McpClient::start(cmdline).context("handshake MCP")?;
                        let tools = client.list_tools().context("tools/list")?;
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&tools)
                                .unwrap_or_else(|_| init.to_string())
                        );
                    } else if let Some(rest) = arg.strip_prefix("call ") {
                        // formato: <cmd> :: <tool> :: <json?>  (cmd pode ter espaÃ§os, entÃ£o use :: como separador)
                        let parts: Vec<&str> = rest.splitn(3, "::").map(|x| x.trim()).collect();
                        if parts.len() < 2 {
                            println!("Uso: /mcp call <cmd> :: <tool> :: {{json args}}");
                        } else {
                            let args_json: serde_json::Value =
                                if parts.len() == 3 && !parts[2].is_empty() {
                                    serde_json::from_str(parts[2]).context("json invÃ¡lido")?
                                } else {
                                    serde_json::json!({})
                                };
                            let (mut client, _init) = aoryu_agent::mcp::McpClient::start(parts[0])
                                .context("handshake MCP")?;
                            let result = client.call_tool(parts[1], args_json)?;
                            println!("{}", aoryu_agent::mcp::extract_text(&result));
                        }
                    } else {
                        println!(
                            "Uso: /mcp | /mcp tools <cmd> | /mcp call <cmd> :: <tool> :: {{json}}"
                        );
                    }
                }
                "/skill" => {
                    let a = arg.trim();
                    if a.is_empty() {
                        println!("Uso: /skill <nome> | /skill install <caminho|dir>");
                        continue;
                    }
                    if let Some(path) = a.strip_prefix("install ").map(str::trim) {
                        match aoryu_core::skills::install_from_path(
                            std::path::Path::new(path),
                            true,
                        ) {
                            Ok(dest) => println!("Skill instalada: {}", dest.display()),
                            Err(e) => println!("Erro ao instalar skill: {e}"),
                        }
                        continue;
                    }
                    match aoryu_core::skills::load_skill(a) {
                        Ok((p, text)) => {
                            let max = 8000usize;
                            let shown: String = text.chars().take(max).collect();
                            println!(
                                "Skill '{}' carregada de {} ({} chars).",
                                a,
                                p.display(),
                                text.chars().count()
                            );
                            println!("---\n{}\n---", shown);
                            last_answer = shown;
                        }
                        Err(e) => println!("{e}"),
                    }
                }
                "/skills" => {
                    let a = arg.trim();
                    if let Some(path) = a.strip_prefix("install ").map(str::trim) {
                        match aoryu_core::skills::install_from_path(
                            std::path::Path::new(path),
                            true,
                        ) {
                            Ok(dest) => println!("Skill instalada: {}", dest.display()),
                            Err(e) => println!("Erro ao instalar skill: {e}"),
                        }
                        continue;
                    }
                    let list = aoryu_core::skills::list_all();
                    let agents_md = workspace_root().join("AGENTS.md");
                    if agents_md.exists() {
                        println!("AGENTS.md: {}", agents_md.display());
                    }
                    if list.is_empty() {
                        println!("{}", aoryu_core::skills::usage_hint());
                    } else {
                        println!("Skills/commands encontradas ({}):", list.len());
                        for s in &list {
                            println!("  - {:<28} [{}/{}] {}", s.name, s.kind, s.source, s.summary);
                            println!("      {}", s.path.display());
                        }
                    }
                    println!("Dica: /skill <nome> carrega; /skills install <caminho|dir> instala. Compat: OpenCode/Claude (SKILL.md, .claude/.opencode/skills).");
                }
                "/image" => {
                    let a = arg.trim();
                    if a.is_empty() || a.eq_ignore_ascii_case("list") {
                        if pending_images.is_empty() {
                            println!("Nenhuma imagem pendente. Uso: /image <caminho|url>");
                        } else {
                            for (i, img) in pending_images.iter().enumerate() {
                                println!("  {}. {}", i + 1, img);
                            }
                        }
                    } else if a.eq_ignore_ascii_case("clear") {
                        pending_images.clear();
                        println!("Imagens pendentes removidas.");
                    } else {
                        let ok = if a.starts_with("http://")
                            || a.starts_with("https://")
                            || a.starts_with("data:")
                        {
                            true
                        } else {
                            std::path::Path::new(a).exists() || workspace_root().join(a).exists()
                        };
                        if !ok {
                            println!("Imagem nÃ£o encontrada: {a}");
                        } else {
                            pending_images.push(a.to_string());
                            println!("Imagem anexada ({} pendente). SerÃ¡ incluÃ­da na prÃ³xima mensagem.", pending_images.len());
                        }
                    }
                }
                "/thinking" => {
                    let v = arg.trim().to_ascii_lowercase();
                    let allowed = ["off", "default", "low", "high", "max", "on"];
                    if v.is_empty() {
                        println!(
                            "thinking atual: {thinking_mode} (use off|default|low|high|max|on)"
                        );
                    } else if !allowed.contains(&v.as_str()) {
                        println!("valor inválido: {v}. Use off|default|low|high|max|on");
                    } else {
                        let normalized = if v == "on" {
                            "default".to_string()
                        } else {
                            v.clone()
                        };
                        thinking_mode = normalized.clone();
                        cfg.models.thinking = normalized.clone();
                        cfg.save()?;
                        std::env::set_var("AORYU_THINKING_MODE", &normalized);
                        println!("thinking definido: {normalized}");
                    }
                }
                "/clear" => {
                    print!("\x1B[2J\x1B[1;1H");
                    let _ = std::io::stdout().flush();
                }
                "/model" => {
                    if arg.is_empty() {
                        println!(
                            "Modelo atual: {}. Uso: /model <id> ou /models",
                            current_model.clone().unwrap_or_else(|| "(nenhum)".into())
                        );
                    } else {
                        current_model = Some(arg.clone());
                        cfg.models.default_model = arg.clone();
                        cfg.save()?;
                        println!("Modelo padrÃ£o definido: {arg}");
                    }
                }
                "/providers" => {
                    let reg = load_registry();
                    let q = arg.to_ascii_lowercase();
                    let mut count = 0;
                    for p in reg.list() {
                        if !q.is_empty()
                            && !p.id.contains(&q)
                            && !p.name.to_ascii_lowercase().contains(&q)
                        {
                            continue;
                        }
                        println!("  {:24} {:10} {}", p.id, p.status.as_str(), p.name);
                        count += 1;
                        if count >= 40 {
                            println!("  ... (use /providers <filtro>)");
                            break;
                        }
                    }
                }
                "/models" => {
                    let mut cat = ModelCatalog::new();
                    let _ = cat.load_cache();
                    if cat.is_empty() {
                        println!("CatÃ¡logo vazio. Buscando de models.dev (pode demorar)...");
                        let _ = cat.refresh_from_models_dev().await;
                        let _ = cat.save_cache();
                    }
                    let q = arg.to_ascii_lowercase();
                    let provider_filter = current_provider.clone();
                    let mut items: Vec<_> = cat.all().iter().cloned().collect();
                    if let Some(pf) = &provider_filter {
                        let pf_l = pf.to_ascii_lowercase();
                        items.retain(|m| {
                            m.provider_id.to_ascii_lowercase().contains(&pf_l)
                                || m.id.to_ascii_lowercase().contains(&pf_l)
                        });
                    }
                    if !q.is_empty() {
                        items.retain(|m| {
                            m.id.to_ascii_lowercase().contains(&q)
                                || m.name.to_ascii_lowercase().contains(&q)
                                || m.provider_id.to_ascii_lowercase().contains(&q)
                        });
                    }
                    items.sort_by(|a, b| a.provider_id.cmp(&b.provider_id).then(a.id.cmp(&b.id)));
                    if items.is_empty() {
                        println!("Nenhum modelo encontrado. Tente /models <filtro>, /providers, ou `aoryu catalog refresh --all`.");
                    } else {
                        let show = items.iter().take(40).cloned().collect::<Vec<_>>();
                        for (i, m) in show.iter().enumerate() {
                            let marker = if current_model.as_deref() == Some(&m.id) {
                                "*"
                            } else {
                                " "
                            };
                            println!("{marker} {:>3}. {:28} {}", i + 1, m.provider_id, m.id);
                        }
                        if items.len() > show.len() {
                            println!(
                                "  ... {} mais (refine com /models <filtro>)",
                                items.len() - show.len()
                            );
                        }
                        print!("Selecione nÃºmero (ou Enter para cancelar): ");
                        let _ = std::io::stdout().flush();
                        let mut sel = String::new();
                        let _ = stdin.lock().read_line(&mut sel);
                        let sel = sel.trim();
                        if let Ok(n) = sel.parse::<usize>() {
                            if n >= 1 && n <= show.len() {
                                let chosen = &show[n - 1];
                                let full = if chosen.id.contains('/') {
                                    chosen.id.clone()
                                } else {
                                    format!("{}/{}", chosen.provider_id, chosen.id)
                                };
                                current_model = Some(full.clone());
                                current_provider = Some(chosen.provider_id.clone());
                                cfg.models.default_model = full.clone();
                                cfg.save()?;
                                println!("Modelo selecionado: {full}");
                            } else {
                                println!("SeleÃ§Ã£o invÃ¡lida.");
                            }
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
                    let mut prov = String::new();
                    let _ = stdin.lock().read_line(&mut prov);
                    let prov = prov.trim().to_string();
                    if prov.is_empty() {
                        println!("Cancelado.");
                        continue;
                    }
                    let descriptor = reg.get(&prov);
                    let default_base = descriptor
                        .and_then(|d| d.default_base_url.clone())
                        .unwrap_or_default();
                    let base_url = if prov == "openai-compatible"
                        || prov == "ollama"
                        || prov == "lm-studio"
                        || prov == "llama-cpp"
                        || default_base.is_empty()
                    {
                        print!(
                            "base_url [{}]: ",
                            if default_base.is_empty() {
                                "http://127.0.0.1:11434/v1"
                            } else {
                                &default_base
                            }
                        );
                        let _ = std::io::stdout().flush();
                        let mut b = String::new();
                        let _ = stdin.lock().read_line(&mut b);
                        let b = b.trim();
                        if b.is_empty() {
                            if default_base.is_empty() {
                                None
                            } else {
                                Some(default_base)
                            }
                        } else {
                            Some(b.to_string())
                        }
                    } else {
                        Some(default_base)
                    };
                    print!("API key (vazio se nÃ£o precisar / runtime local): ");
                    let _ = std::io::stdout().flush();
                    let mut key = String::new();
                    let _ = stdin.lock().read_line(&mut key);
                    let key = key.trim().to_string();
                    let mut creds = CredentialManager::new()?;
                    let instance = add_account_flow(
                        &mut cfg,
                        &mut creds,
                        &prov,
                        Some("Main".into()),
                        base_url,
                        None,
                        if key.is_empty() { None } else { Some(key) },
                        None,
                        None,
                    )?;
                    cfg.save()?;
                    current_provider = Some(instance.provider.clone());
                    println!(
                        "Conta conectada: {} (provider={})",
                        instance.id, instance.provider
                    );
                    // Teste rÃ¡pido
                    match creds.get_secret(instance.credential_ref.as_deref().unwrap_or("")) {
                        Ok(Some(_)) => println!("Credencial salva."),
                        Ok(None) => {
                            println!("Sem credencial salva (ok para runtime local sem auth).")
                        }
                        Err(e) => println!("Aviso credencial: {e}"),
                    }
                    println!("Agora use /models para escolher um modelo.");
                }
                _ => {
                    println!("Comando desconhecido: {cmd}. Use /help");
                }
            }
            continue;
        }

        // Mensagem normal: roda como agente de cÃ³digo.
        if current_model.is_none() {
            println!("Defina um modelo primeiro: /models ou /model <id> (e /connect se nÃ£o houver conta).");
            continue;
        }
        let agent_mode = if tools_on {
            AgentMode::from_str(&current_mode).or(Some(AgentMode::Build))
        } else {
            None
        };
        if let Some(m) = agent_mode {
            let profile = match load_agent_profile(&current_agent) {
                Some(p) => p,
                None => {
                    println!("Agente nÃ£o encontrado: {current_agent}. Use /agent");
                    continue;
                }
            };
            let ws_path = ws
                .as_ref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(workspace_root);
            let before = git_snapshot(&ws_path);
            let mut msg_text = line.clone();
            if !pending_images.is_empty() {
                msg_text.push_str(
                    "

[imagens anexadas]
",
                );
                for img in &pending_images {
                    msg_text.push_str(&format!(
                        "- {img}
"
                    ));
                }
                pending_images.clear();
            }
            match run_one_agent(
                &cfg,
                &profile,
                current_provider.as_deref(),
                current_model.as_deref(),
                Some(m),
                msg_text,
                None,
                auto_yes,
                ws.as_deref(),
                current_session.as_deref(),
                None,
                Some(default_event_sink()),
            )
            .await
            {
                Ok(result) => {
                    // Mostrar resumo final em markdown
                    println!("\n---\n**Resumo Final**\n{}", result.final_text);
                    println!("---\n");
                    last_answer = result.final_text.clone();
                    // Mostrar etapas e ferramentas
                    if !result.tool_calls_made.is_empty() {
                        eprintln!(
                            "[{} etapas Â· ferramentas: {}]",
                            result.steps,
                            result.tool_calls_made.join(", ")
                        );
                    } else {
                        eprintln!("[{} etapa(s)]", result.steps);
                    }
                    // Mostrar arquivos editados
                    print_git_change_report(&ws_path, &before);
                }
                Err(e) => {
                    eprintln!("Erro: {e}");
                }
            }
        } else {
            // chat puro
            match cmd_chat(
                line.clone(),
                current_provider.clone(),
                current_model.clone(),
                false,
                current_session.clone(),
                None,
                None,
                false,
                current_agent.clone(),
                false,
                ws.clone(),
            )
            .await
            {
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
        let profile = load_agent_profile(&agent_id).context(format!(
            "agente nÃ£o encontrado: {agent_id} (use `aoryu agent list`)"
        ))?;
        let ws_path = workspace
            .as_ref()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(workspace_root);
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
            eprintln!(
                "[{} etapas Â· ferramentas: {}]",
                result.steps,
                result.tool_calls_made.join(", ")
            );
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
    let gateway = ApiGateway::new(cfg.clone(), creds)
        .with_catalog(Arc::new(tokio::sync::Mutex::new(catalog)));

    // Resolve instÃ¢ncia: flag > padrÃ£o do config > primeira conta habilitada.
    let instance = resolve_instance(&cfg, provider.as_deref())
        .context("nenhuma conta configurada. Rode `aoryu accounts add <provedor>` primeiro")?
        .clone();
    let model_id = model
        .clone()
        .filter(|m| !m.is_empty())
        .or_else(|| {
            if !cfg.models.default_model.is_empty() {
                Some(cfg.models.default_model.clone())
            } else {
                None
            }
        })
        .context(
            "nenhum modelo definido. Use --model <id> ou `aoryu models use <provedor/modelo>`",
        )?;

    // Garante que um runtime local esteja servindo o modelo antes de tentar
    // O agente: detecta se o endpoint responde e, se não, sobe o motor próprio automaticamente
    // (sem exigir `aoryu models load` manual).
    if std::path::Path::new(&model_id).is_file() {
        let base_url_str = instance.base_url.clone().unwrap_or_default();
        if !base_url_str.is_empty() {
            if let Some(port) = parse_port_from_base_url(&base_url_str) {
                let host = parse_host_from_base_url(&base_url_str);
                if !health_is_aoryu_engine(&host, port) {
                    eprintln!("[runtime local não detectado em {host}:{port}; iniciando motor próprio automaticamente…]");
                    match auto_start_runtime(&model_id, port, &cfg).await {
                        Ok(()) => {
                            eprintln!("[runtime iniciado em {host}:{port}]");
                        }
                        Err(e) => {
                            eprintln!("[falha ao iniciar runtime local: {e}]");
                            eprintln!("[dica: rode `aoryu models load \"{model_id}\" --port {port}` manualmente ou configure um provedor remoto]");
                        }
                    }
                }
            }
        }
    }

    // SessÃ£o: carrega (ou cria) e monta o histÃ³rico enviado.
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
    // CompactaÃ§Ã£o: limite explÃ­cito > contexto do modelo no catÃ¡logo (â‰ˆ4 chars/token) > 200k.
    let limit = max_context_chars.unwrap_or_else(|| {
        gateway_catalog_context(&gateway, &instance.provider, &model_id)
            .map(|c| (c.saturating_mul(4)) as usize)
            .unwrap_or(131072)
    });
    let compacted = session::compact(&messages, limit);
    if compacted.len() < messages.len() {
        eprintln!(
            "[contexto compactado: {} de {} mensagens enviadas]",
            compacted.len(),
            messages.len()
        );
    }

    // Carrega MEMORY.md se existir e injeta como contexto de sistema
    let memory_path = dirs::data_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("aoryu")
        .join("MEMORY.md");
    if let Ok(memory_content) = std::fs::read_to_string(&memory_path) {
        if !memory_content.trim().is_empty() {
            eprintln!("[memÃ³ria carregada: {}]", memory_path.display());
        }
    }
    let mut req = ChatRequest::new(&model_id, compacted);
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
        _ => {}
    }
    let mut answer_text: Option<String> = None;
    let tokens_streamed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let ts = tokens_streamed.clone();
    if stream {
        // Streaming incremental real: deltas chegam Ã  tela conforme gerados;
        // raciocÃ­nio (<think>/reasoning_content) vai para stderr com marca.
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
                        ts.fetch_add(
                            text.chars().count() / 4,
                            std::sync::atomic::Ordering::Relaxed,
                        );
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
                    aoryu_core::StreamEvent::Error { message } => {
                        eprintln!("\n[erro stream] {message}")
                    }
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
            eprintln!(
                "[tokens entrada={u} saÃ­da={}]",
                resp.usage.output_tokens.unwrap_or(0)
            );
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
        eprintln!(
            "[sessÃ£o {} salva Â· {} mensagens]",
            &s.id[..8.min(s.id.len())],
            s.messages.len()
        );
    }
    Ok(())
}

fn gateway_catalog_context(gateway: &ApiGateway, provider: &str, model: &str) -> Option<u64> {
    // O catÃƒÂ¡logo ÃƒÂ© carregado em cmd_chat; aqui apenas reutilizamos via arquivo
    // da sessÃƒÂ£o de gateway nÃƒÂ£o ÃƒÂ© trivial Ã¢â‚¬â€ buscamos no cache em disco (barato o bastante).
    let _ = (gateway, provider, model);
    let mut cat = ModelCatalog::new();
    let _ = cat.load_cache();
    cat.get(model).and_then(|m| m.context_window)
}

fn resolve_instance<'a>(
    cfg: &'a AoryuConfig,
    provider: Option<&str>,
) -> Option<&'a ProviderInstance> {
    if let Some(p) = provider {
        // Aceita provider_id ("openai") ou instance_id ("openai-main").
        if let Some(i) = cfg
            .providers
            .instances
            .iter()
            .find(|i| i.id == p && i.enabled)
        {
            return Some(i);
        }
        if let Some(i) = cfg
            .providers
            .instances
            .iter()
            .find(|i| i.provider == p && i.enabled)
        {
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
        // Permite provedores ainda nÃƒÂ£o catalogados como customizados.
        eprintln!("Aviso: '{provider}' nÃƒÂ£o estÃƒÂ¡ no catÃƒÂ¡logo builtin; serÃƒÂ¡ registrado como endpoint personalizado.");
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
        anyhow::bail!("instÃƒÂ¢ncia '{instance_id}' jÃƒÂ¡ existe. Use --instance <novo-id>.");
    }

    let mut secret: Option<String> = api_key;
    let mut env_name = env_var;
    if secret.is_none() && env_name.is_none() {
        // Interativo apenas quando hÃƒÂ¡ TTY; em CI falha com mensagem clara.
        let from_env = std::env::var(format!(
            "{}_API_KEY",
            provider.to_ascii_uppercase().replace('-', "_")
        ));
        if let Ok(v) = from_env {
            secret = Some(v);
            println!("Chave obtida da variÃƒÂ¡vel de ambiente.");
        } else {
            let entered = prompt_line(&format!(
                "API key para {provider} (Enter para pular/env var): "
            ));
            if !entered.is_empty() {
                secret = Some(entered);
            }
        }
    }
    if env_name.is_none() {
        if let Some(sec) = &secret {
            // Se o usuÃƒÂ¡rio passou via env explicitamente, mantemos referÃƒÂªncia.
            let _ = sec;
        }
    }

    let auth_method = if env_name.is_some() {
        "env_var"
    } else {
        "api_key"
    };
    creds.add(
        provider,
        &account_name,
        &instance_id,
        auth_method,
        secret.as_deref(),
        env_name.as_deref(),
    )?;

    let mut inst = ProviderInstance::new(&instance_id, provider, &account_name);
    inst.base_url =
        base_url.or_else(|| descriptor.as_ref().and_then(|d| d.default_base_url.clone()));
    inst.region = region;
    if cfg.providers.instances.is_empty() {
        inst.is_default_account = true;
    }
    cfg.providers.instances.push(inst.clone());
    cfg.save()?;
    // ReferÃƒÂªncia para env_var fica no CredentialManager; limpa variÃƒÂ¡vel temporÃƒÂ¡ria.
    let _ = &mut env_name;
    Ok(inst)
}

async fn test_instance(
    cfg: &AoryuConfig,
    creds: CredentialManager,
    instance: &ProviderInstance,
) -> Result<()> {
    let gateway = ApiGateway::new(cfg.clone(), creds);
    let ctx = gateway.build_context(instance).await?;
    let adapter = gateway.adapter_for(instance);
    let report = adapter.validate_connection(&ctx).await?;
    println!(
        "{}: {} Ã¢â‚¬â€ {} (latencia {:?} ms, {} modelos)",
        instance.id,
        report.status.as_str(),
        report.message,
        report.latency_ms,
        report.models_found
    );
    Ok(())
}

// Extrai a porta da base_url (formato http://host:port/v1 ou http://host:port/)
pub fn parse_port_from_base_url(base_url: &str) -> Option<u16> {
    let url = base_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let host_and_port: Vec<&str> = url.split('/').next()?.split(':').collect();
    host_and_port.get(1).and_then(|p| p.parse().ok())
}
// Extrai o host da base_url
pub fn parse_host_from_base_url(base_url: &str) -> String {
    let url = base_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let host_port: Vec<&str> = url.split('/').next().unwrap_or("").split(':').collect();
    host_port[0].to_string()
}
// Verifica se o endpoint /health responde (timeout 3s)
pub fn endpoint_healthy(host: &str, port: u16) -> bool {
    let addr = format!("{}:{}", host, port);
    // Tenta conectar ao endpoint com timeout de 3s
    let result = std::net::TcpStream::connect_timeout(
        &addr
            .parse::<std::net::SocketAddr>()
            .map_err(|_| std::net::SocketAddr::from(([0, 0, 0, 0], 0)))
            .unwrap_or_else(|_| format!("{}:{}", host, port).parse().unwrap()),
        std::time::Duration::from_secs(3),
    );
    match result {
        Ok(mut stream) => {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(800)));
            let request = format!("GET /health HTTP/1.0\r\nHost: {} \r\n\r\n", host);
            if stream.write_all(request.as_bytes()).is_err() {
                return false;
            }
            let mut buf = [0u8; 512];
            if let Ok(n) = stream.read(&mut buf) {
                return String::from_utf8_lossy(&buf[..n]).contains("200");
            }
            false
        }
        Err(_) => false,
    }
}

// Verifica se o endpoint é do motor próprio AORYU (body contém "arch" e "loaded")
pub fn health_is_aoryu_engine(host: &str, port: u16) -> bool {
    let addr = format!("{}:{}", host, port);
    let result = std::net::TcpStream::connect_timeout(
        &addr
            .parse::<std::net::SocketAddr>()
            .unwrap_or_else(|_| "127.0.0.1:9000".parse().unwrap()),
        std::time::Duration::from_secs(3),
    );
    match result {
        Ok(mut stream) => {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(800)));
            let request = format!("GET /health HTTP/1.0\r\nHost: {}\r\n\r\n", host);
            if stream.write_all(request.as_bytes()).is_err() {
                return false;
            }
            let mut buf = [0u8; 4096];
            if let Ok(n) = stream.read(&mut buf) {
                let body = String::from_utf8_lossy(&buf[..n]);
                body.contains("\"arch\"") && body.contains("\"loaded\":true")
            } else {
                false
            }
        }
        Err(_) => false,
    }
}

pub fn health_model_name(host: &str, port: u16) -> Option<String> {
    let addr = format!("{}:{}", host, port);
    let mut stream = std::net::TcpStream::connect_timeout(
        &addr.parse::<std::net::SocketAddr>().unwrap_or_else(|_| "127.0.0.1:9000".parse().unwrap()),
        std::time::Duration::from_secs(2),
    ).ok()?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(800)));
    let request = format!("GET /health HTTP/1.0\r\nHost: {}\r\n\r\n", host);
    stream.write_all(request.as_bytes()).ok()?;
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).ok()?;
    let body = String::from_utf8_lossy(&buf[..n]);
    let needle = "\"model\":\"";
    let i = body.find(needle)? + needle.len();
    let rest = &body[i..];
    let j = rest.find('"')?;
    Some(rest[..j].to_string())
}
// Inicia motor próprio automaticamente para um modelo GGUF local
pub async fn auto_start_runtime(model_path: &str, port: u16, cfg: &AoryuConfig) -> Result<()> {
    let mgr = RuntimeManager::new(cfg.clone());
    let sys = sysinfo::collect();
    let res = &cfg.resources;
    let ram_budget = res.ram_budget_mb(sys.ram_total_mb);
    let vram_budget = res.vram_budget_mb(sys.vram_total_mb);
    let file_size_mb = std::fs::metadata(std::path::Path::new(model_path))
        .map(|m| m.len() / 1024 / 1024)
        .unwrap_or(0);
    let footprint_mb = (file_size_mb as f64 * 1.25) as u64;
    let combined_budget: Option<u64> = match (ram_budget > 0, vram_budget.is_some()) {
        (true, true) => Some(ram_budget + vram_budget.unwrap_or(0)),
        (true, false) => Some(ram_budget),
        (false, true) => Some(vram_budget.unwrap_or(0)),
        (false, false) => None,
    };
    if let (Some(budget), true) = (combined_budget, file_size_mb > 0) {
        if footprint_mb > budget {
            anyhow::bail!(
                "recusado pelos tetos de recursos: modelo ~{file_size_mb} MB (footprint ~{footprint_mb} MB) excede o orçamento combinado RAM+VRAM de {budget} MB"
            );
        }
    }
    // Se já está saudável, não reinicia (evita matar servidor em uso).
    if health_is_aoryu_engine("127.0.0.1", port) {
        let want = std::path::Path::new(model_path)
            .file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        let loaded = health_model_name("127.0.0.1", port).unwrap_or_default().to_lowercase();
        if want.is_empty() || loaded.is_empty() || loaded == want || want.contains(&loaded) || loaded.contains(&want) {
            return Ok(());
        }
        eprintln!("[runtime em 127.0.0.1:{port} rodando '{loaded}', mas o pedido é '{want}'; reiniciando...]");
    }
    // Detecta backend: CUDA por padrão quando GPU NVIDIA disponível; env sobrescreve.
    let has_nvidia = std::process::Command::new("nvidia-smi")
        .arg("-L")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let device = std::env::var("AORYU_ENGINE_DEVICE")
        .ok()
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| if has_nvidia { "cuda".to_string() } else { "cpu".to_string() });
    let n_gpu_layers = std::env::var("AORYU_ENGINE_NGL")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(if device == "cuda" { 999 } else { 0 });
    let ctx = std::env::var("AORYU_ENGINE_CTX")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(2048);
    // Localiza o executável aoryu-engine-rs
    let engine_path = aoryu_runtime::manager::find_aoryu_engine_rs();
    let program = engine_path
        .map(|p| p.to_string_lossy().to_string())
        .ok_or_else(|| anyhow::anyhow!(
            "aoryu-engine-rs não encontrado. Defina AORYU_ENGINE_RS ou coloque aoryu-engine-rs.exe em engine-rs/target/release/."
        ))?;
    // Remove registro obsoleto de llama se existir
    let _ = mgr.processes.stop(&format!("llama-{}", port)).await;
    // Remove registro obsoleto de aoryu-engine se existir
    let _ = mgr.processes.stop(&format!("aoryu-engine-{}", port)).await;
    // Inicia o motor próprio aoryu-engine-rs
    let id = format!("aoryu-engine-{}", port);
    let args = vec![
        "serve".to_string(),
        model_path.to_string(), // PATH posicional (não --model)
        "--addr".to_string(),
        format!("127.0.0.1:{port}"),
        "--ctx".to_string(),
        ctx.to_string(),
        "--device".to_string(),
        device.clone(),
        "--n-gpu-layers".to_string(),
        n_gpu_layers.to_string(),
    ];
    eprintln!("[iniciando aoryu-engine-rs: device={device} n_gpu_layers={n_gpu_layers} ctx={ctx} model={model_path}]");
    mgr.processes
        .start(
            &id,
            "aoryu-engine",
            Some(model_path),
            &program,
            &args,
            Some(port),
            &format!("http://127.0.0.1:{port}"),
            true,
        )
        .await?;
    // Aguarda ficar saudável (checa body contém "arch" e "loaded")
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(300);
    while tokio::time::Instant::now() < deadline {
        if health_is_aoryu_engine("127.0.0.1", port) {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
    anyhow::bail!("aoryu-engine-rs não ficou saudável após 300s")
}

async fn cmd_providers(action: ProvidersAction) -> Result<()> {
    let mut cfg = load_config()?;
    let reg = load_registry();
    match action {
        ProvidersAction::List { connected } => {
            if connected {
                println!("Contas conectadas/configuradas:");
                if cfg.providers.instances.is_empty() {
                    println!("  (nenhuma) Ã¢â‚¬â€ use `aoryu providers add <provedor>`");
                }
                for inst in &cfg.providers.instances {
                    println!(
                        "  {} ({}) Ã¢â‚¬â€ {}",
                        inst.id,
                        inst.provider,
                        if inst.enabled {
                            "habilitado"
                        } else {
                            "desabilitado"
                        }
                    );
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
                println!("\nEstados: catalog_only Ã‚Â· planned Ã‚Â· experimental Ã‚Â· partial Ã‚Â· fully_tested Ã‚Â· deprecated");
                println!("Apenas provedores com adaptador real executam inferÃƒÂªncia; os demais aguardam integraÃƒÂ§ÃƒÂ£o.");
            }
        }
        ProvidersAction::Catalog => {
            println!("CatÃƒÂ¡logo de provedores ({} entradas):\n", reg.len());
            let mut cats: Vec<&str> = reg.list().iter().map(|p| p.category.as_str()).collect();
            cats.sort();
            cats.dedup();
            for c in &cats {
                let items: Vec<_> = reg
                    .list()
                    .iter()
                    .filter(|p| p.category.as_str() == *c)
                    .collect();
                println!(
                    "[{}] ({})",
                    items.first().map(|p| p.category.label()).unwrap_or(c),
                    items.len()
                );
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
                    println!(
                        "{} Ã¢â‚¬â€ {} [{}] {}",
                        p.id,
                        p.name,
                        p.status.as_str(),
                        p.description
                    );
                }
            }
        }
        ProvidersAction::Add {
            provider,
            name,
            base_url,
            region,
            api_key,
            env_var,
            instance,
        } => {
            if provider == "custom" {
                let cname = name
                    .clone()
                    .unwrap_or_else(|| prompt_line("Nome do provedor customizado: "));
                let curl = base_url
                    .clone()
                    .unwrap_or_else(|| prompt_line("URL base (ex.: https://host/v1): "));
                let ckey = if api_key.is_none() && env_var.is_none() {
                    let k = prompt_line("API key (Enter para pular): ");
                    if k.is_empty() {
                        None
                    } else {
                        Some(k)
                    }
                } else {
                    api_key.clone()
                };
                let mut creds = CredentialManager::new()?;
                let inst = add_account_flow(
                    &mut cfg,
                    &mut creds,
                    &format!("custom-{}", cname.to_ascii_lowercase().replace(' ', "-")),
                    Some(cname),
                    Some(curl),
                    region,
                    ckey,
                    env_var,
                    instance,
                )?;
                println!(
                    "Provedor customizado '{}' adicionado como instÃƒÂ¢ncia '{}'.",
                    inst.provider, inst.id
                );
            } else {
                let mut creds = CredentialManager::new()?;
                let inst = add_account_flow(
                    &mut cfg, &mut creds, &provider, name, base_url, region, api_key, env_var,
                    instance,
                )?;
                println!("Conta '{}' ({}) adicionada.", inst.id, inst.provider);
                println!("Teste a conexÃƒÂ£o: aoryu providers test {}", inst.id);
            }
        }
        ProvidersAction::Connect {
            provider,
            name,
            base_url,
            region,
            api_key,
            env_var,
            instance,
        } => {
            // `connect` = add + teste de conexÃƒÂ£o (seÃƒÂ§ÃƒÂ£o 22 do prompt).
            let target_id = instance.clone().unwrap_or_else(|| provider.clone());
            Box::pin(cmd_providers(ProvidersAction::Add {
                provider,
                name,
                base_url,
                region,
                api_key,
                env_var,
                instance,
            }))
            .await?;
            let cfg2 = load_config()?;
            let creds = CredentialManager::new()?;
            match resolve_instance(&cfg2, Some(&target_id)) {
                Some(inst) => {
                    let inst = inst.clone();
                    println!("Testando conexÃƒÂ£oÃ¢â‚¬Â¦");
                    test_instance(&cfg2, creds, &inst).await?;
                }
                None => {
                    println!("Conta criada; teste depois com `aoryu providers test {target_id}`.")
                }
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
                    // Tenta testar por provider_id com base_url padrÃƒÂ£o (sem conta salva).
                    match reg.get(&target) {
                        Some(d) => {
                            let mut inst =
                                ProviderInstance::new(target.clone(), target.clone(), "test");
                            inst.base_url = d.default_base_url.clone();
                            inst.credential_ref = None;
                            test_instance(&cfg, creds, &inst).await?;
                        }
                        None => anyhow::bail!("provedor/instÃƒÂ¢ncia nÃƒÂ£o encontrado: {target}"),
                    }
                }
            }
        }
        ProvidersAction::Refresh => {
            let mut catalog = load_catalog().await;
            match catalog.refresh_from_models_dev().await {
                Ok(n) => println!(
                    "models.dev: {n} modelos sincronizados. Total no catÃƒÂ¡logo: {}",
                    catalog.len()
                ),
                Err(e) => println!("models.dev: {e}"),
            }
        }
        ProvidersAction::Info { provider } => match reg.get(&provider) {
            Some(d) => {
                println!("{} Ã¢â‚¬â€ {}", d.id, d.name);
                println!("  categoria: {}", d.category.label());
                println!("  status: {}", d.status.as_str());
                println!("  website: {}", d.website);
                println!("  docs: {}", d.api_docs_url);
                println!(
                    "  base_url: {}",
                    d.default_base_url
                        .clone()
                        .unwrap_or_else(|| "(configurar)".into())
                );
                println!(
                    "  protocolos: {:?}",
                    d.protocols.iter().map(|p| p.as_str()).collect::<Vec<_>>()
                );
                println!("  auth: {}", d.auth_methods.join(", "));
                println!(
                    "  modalidades: {:?}",
                    d.modalities.iter().map(|m| m.as_str()).collect::<Vec<_>>()
                );
                println!("  descoberta: {}", d.discovery);
                println!(
                    "  gateway: {} Ã‚Â· requer deployment: {}",
                    d.is_gateway, d.requires_deployment
                );
                let accounts: Vec<_> = cfg
                    .providers
                    .instances
                    .iter()
                    .filter(|i| i.provider == provider)
                    .collect();
                println!("  contas configuradas: {}", accounts.len());
                for a in accounts {
                    println!("    - {} ({})", a.id, a.account_name);
                }
            }
            None => anyhow::bail!("provedor nÃƒÂ£o encontrado no catÃƒÂ¡logo: {provider}"),
        },
        ProvidersAction::Status => {
            if cfg.providers.instances.is_empty() {
                println!("Nenhuma conta configurada.");
            } else {
                for inst in &cfg.providers.instances {
                    println!(
                        "{} ({}) Ã¢â‚¬â€ {}",
                        inst.id,
                        inst.provider,
                        if inst.enabled {
                            "habilitado"
                        } else {
                            "desabilitado"
                        }
                    );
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
                anyhow::bail!("instÃƒÂ¢ncia nÃƒÂ£o encontrada: {target}");
            }
            cfg.save()?;
            println!("'{target}' desabilitado (credencial preservada; use `remove` para apagar).");
        }
        ProvidersAction::Remove { target } => {
            let before = cfg.providers.instances.len();
            cfg.providers
                .instances
                .retain(|i| i.id != target && i.provider != target);
            if cfg.providers.instances.len() == before {
                anyhow::bail!("instÃƒÂ¢ncia nÃƒÂ£o encontrada: {target}");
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
                let entry = inst
                    .credential_ref
                    .as_deref()
                    .and_then(|r| creds.get_entry(r));
                let fp = entry.and_then(|e| e.fingerprint.clone());
                println!(
                    "{} ({}) conta='{}' auth={} fingerprint={} padrÃƒÂ£o={}",
                    inst.id,
                    inst.provider,
                    inst.account_name,
                    entry.map(|e| e.auth_method.as_str()).unwrap_or("Ã¢â‚¬â€"),
                    mask_fingerprint(&fp),
                    inst.is_default_account
                );
            }
            println!("\nBackend de segredos: {}", creds.backend);
        }
        AccountsAction::Add {
            provider,
            name,
            base_url,
            api_key,
            env_var,
            instance,
        } => {
            let mut creds = CredentialManager::new()?;
            let inst = add_account_flow(
                &mut cfg, &mut creds, &provider, name, base_url, None, api_key, env_var, instance,
            )?;
            println!(
                "Conta '{}' adicionada (segredo protegido, backend: {}).",
                inst.id, creds.backend
            );
        }
        AccountsAction::Test { account } => {
            let creds = CredentialManager::new()?;
            match resolve_instance(&cfg, Some(&account)) {
                Some(inst) => {
                    let inst = inst.clone();
                    test_instance(&cfg, creds, &inst).await?;
                }
                None => anyhow::bail!("conta nÃƒÂ£o encontrada: {account}"),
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
                anyhow::bail!("conta nÃƒÂ£o encontrada: {account}");
            }
            cfg.save()?;
            println!("Conta padrÃƒÂ£o definida: {account}");
        }
        AccountsAction::Remove { account } => {
            let before = cfg.providers.instances.len();
            cfg.providers.instances.retain(|i| i.id != account);
            if cfg.providers.instances.len() == before {
                anyhow::bail!("conta nÃƒÂ£o encontrada: {account}");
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

/// Baixa um GGUF do Hugging Face (resumÃƒÂ­vel via curl) para o diretÃƒÂ³rio local
/// padrÃƒÂ£o (`[models] local_model_dirs[0]` ou `~/models`).
async fn cmd_models_download(
    cfg: &AoryuConfig,
    repo_quant: &str,
    file_override: Option<&str>,
) -> Result<()> {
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
        anyhow::bail!(
            "HF API {} para {repo} (verifique owner/repo)",
            resp.status()
        );
    }
    let v: serde_json::Value = resp.json().await.context("JSON HF")?;
    let siblings = v
        .get("siblings")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();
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
    let (rfilename, expected_size) = chosen.context(format!(
        "nenhum .gguf adequado em {repo} (use --file <nome>)"
    ))?;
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
            let home = std::env::var("USERPROFILE")
                .unwrap_or_else(|_| std::env::var("HOME").unwrap_or_else(|_| ".".into()));
            std::path::PathBuf::from(home).join("models")
        });
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(&file_name);
    let dl_url = format!("https://huggingface.co/{repo}/resolve/main/{rfilename}");
    println!("Baixando {rfilename} Ã¢â€ â€™ {}", dest.display());
    let status = std::process::Command::new("curl")
        .args(["-L", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o"])
        .arg(&dest)
        .arg(&dl_url)
        .status()
        .context("curl nÃƒÂ£o encontrado no PATH (instale curl ou use `hf download`)")?;
    if !status.success() {
        anyhow::bail!("curl falhou com exit {:?}", status.code());
    }
    if let Some(exp) = expected_size {
        let got = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        if got != exp {
            eprintln!("AVISO: tamanho final {got} difere do esperado {exp} (download pode estar incompleto; rode de novo para resumir).");
        }
    }
    println!("Download concluÃƒÂ­do: {}", dest.display());
    println!(
        "PrÃƒÂ³ximo: aoryu models scan Ã‚Â· aoryu models load {} --auto-fit",
        dest.display()
    );
    Ok(())
}

fn pick_instance(cfg: &AoryuConfig, provider_hint: Option<&str>) -> Result<ProviderInstance> {
    if let Some(hint) = provider_hint {
        if let Some(inst) = cfg
            .providers
            .instances
            .iter()
            .find(|p| p.id == hint || p.provider == hint)
        {
            return Ok(inst.clone());
        }
        anyhow::bail!("provider/inst?ncia n?o encontrada: {hint}");
    }
    if let Some(inst) = cfg.default_instance() {
        return Ok(inst.clone());
    }
    if let Some(inst) = cfg.providers.instances.first() {
        return Ok(inst.clone());
    }
    anyhow::bail!("nenhum provider configurado. Use oryu providers add <provider> --api-key ...")
}

async fn cmd_image(action: ImageAction) -> Result<()> {
    let cfg = load_config()?;
    match action {
        ImageAction::Generate {
            prompt,
            model,
            provider,
            size,
            quality,
            n,
            response_format,
            out,
        } => {
            let instance = pick_instance(&cfg, provider.as_deref())?;
            let model = model
                .or_else(|| cfg.models.default_model.clone().into())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "dall-e-3".to_string());
            let creds = CredentialManager::new()?;
            let gw = ApiGateway::new(cfg.clone(), creds);
            let mut req = aoryu_core::ImageGenerationRequest::new(model.clone(), prompt);
            req.size = size;
            req.quality = quality;
            req.n = n;
            req.response_format = response_format;
            let resp = gw.generate_image(&instance, &req).await.with_context(|| {
                format!(
                    "falha ao gerar imagem via {} ({})",
                    instance.provider, model
                )
            })?;
            if resp.images.is_empty() {
                println!("(nenhuma imagem retornada)");
                return Ok(());
            }
            std::fs::create_dir_all(".aoryu").ok();
            for (i, img) in resp.images.iter().enumerate() {
                if let Some(url) = &img.url {
                    println!("image[{i}] url: {url}");
                }
                if let Some(b64) = &img.b64_json {
                    use base64::Engine as _;
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(b64)
                        .context("b64_json inv?lido na resposta")?;
                    let path = if let Some(ref o) = out {
                        if resp.images.len() == 1 {
                            o.clone()
                        } else {
                            format!("{o}.{i}.png")
                        }
                    } else {
                        format!(
                            ".aoryu/generated-image-{}-{i}.png",
                            chrono::Utc::now().format("%Y%m%d-%H%M%S")
                        )
                    };
                    std::fs::write(&path, &bytes)
                        .with_context(|| format!("falha ao salvar {path}"))?;
                    println!("image[{i}] salvo em: {path}");
                }
                if let Some(rp) = &img.revised_prompt {
                    println!("image[{i}] revised_prompt: {rp}");
                }
            }
            Ok(())
        }
    }
}

async fn cmd_audio(action: AudioAction) -> Result<()> {
    let cfg = load_config()?;
    match action {
        AudioAction::Speak {
            text,
            model,
            provider,
            voice,
            format,
            speed,
            instructions,
            out,
        } => {
            let instance = pick_instance(&cfg, provider.as_deref())?;
            let model = model.unwrap_or_else(|| "tts-1".to_string());
            let creds = CredentialManager::new()?;
            let gw = ApiGateway::new(cfg.clone(), creds);
            let mut req = aoryu_core::AudioSpeechRequest::new(model.clone(), text);
            req.voice = voice;
            req.format = format.clone();
            req.speed = speed;
            req.instructions = instructions;
            let resp = gw.generate_speech(&instance, &req).await.with_context(|| {
                format!("falha ao gerar ?udio via {} ({})", instance.provider, model)
            })?;
            let ext = resp
                .format
                .clone()
                .unwrap_or_else(|| format.clone().unwrap_or_else(|| "mp3".to_string()));
            let path = out.unwrap_or_else(|| {
                format!(
                    ".aoryu/generated-audio-{}.{}",
                    chrono::Utc::now().format("%Y%m%d-%H%M%S"),
                    ext
                )
            });
            if let Some(parent) = std::path::Path::new(&path).parent() {
                std::fs::create_dir_all(parent).ok();
            }
            std::fs::write(&path, &resp.audio)
                .with_context(|| format!("falha ao salvar {path}"))?;
            println!(
                "?udio salvo em: {path} ({} bytes, {})",
                resp.audio.len(),
                resp.mime.clone().unwrap_or_default()
            );
            Ok(())
        }
        AudioAction::Transcribe {
            file,
            model,
            provider,
            language,
            prompt,
        } => {
            let instance = pick_instance(&cfg, provider.as_deref())?;
            let model = model.unwrap_or_else(|| "whisper-1".to_string());
            let bytes =
                std::fs::read(&file).with_context(|| format!("falha ao ler arquivo: {file}"))?;
            let filename = std::path::Path::new(&file)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("audio.bin")
                .to_string();
            let creds = CredentialManager::new()?;
            let gw = ApiGateway::new(cfg.clone(), creds);
            let req = aoryu_core::AudioTranscriptionRequest {
                model: model.clone(),
                filename,
                audio: bytes,
                language,
                prompt,
                temperature: None,
                provider_options: Default::default(),
            };
            let resp = gw
                .transcribe_audio(&instance, &req)
                .await
                .with_context(|| {
                    format!("falha ao transcrever via {} ({})", instance.provider, model)
                })?;
            println!("{}", resp.text);
            Ok(())
        }
    }
}

fn cmd_engine(action: EngineAction) -> Result<()> {
    match action {
        EngineAction::Info { model } => {
            let path = std::path::Path::new(&model);
            let g = aoryu_engine::GgufFile::open(path)
                .with_context(|| format!("nÃƒÂ£o foi possÃƒÂ­vel abrir o GGUF {model}"))?;
            let cfg = aoryu_engine::ModelConfig::from_gguf(&g)?;
            println!(
                "GGUF v{} Ã¢â‚¬â€ {} ({} bytes)",
                g.version,
                model,
                g.data.len()
            );
            println!(
                "  arquitetura: {} Ã‚Â· {} camadas Ã‚Â· {} dim Ã‚Â· {} FF Ã‚Â· {} heads ({} KV) Ã‚Â· head_dim {} Ã‚Â· ctx {} Ã‚Â· rope_theta {}",
                cfg.architecture, cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.context_length, cfg.rope_theta
            );
            println!(
                "  vocabulÃƒÂ¡rio: {} tokens Ã‚Â· eos={:?}",
                cfg.vocab_size,
                g.meta_u64("tokenizer.ggml.eos_token_id")
            );
            let mut by_type: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for t in &g.tensors {
                *by_type.entry(t.ty.name()).or_insert(0) += 1;
            }
            println!("  tensores: {} ({:?})", g.tensors.len(), by_type);
            println!("  motor nativo (aoryu-engine): CPU, Qwen2/Llama, quantizaÃƒÂ§ÃƒÂµes F32/F16/Q4_K/Q6_K/Q8_0/Q4_0");
            for t in &g.tensors {
                if t.name.starts_with("blk.0.")
                    || t.name == "token_embd.weight"
                    || t.name == "output.weight"
                {
                    println!("    {} {:?} {}", t.name, t.dims, t.ty.name());
                }
            }
        }
        EngineAction::Inspect { model } => {
            let path = std::path::Path::new(&model);
            let g = aoryu_engine::GgufFile::open(path)
                .with_context(|| format!("nao foi possivel abrir o GGUF {model}"))?;
            println!("GGUF v{} - {} ({} bytes)", g.version, model, g.data.len());
            let arch = g
                .meta_str("general.architecture")
                .unwrap_or("?")
                .to_string();
            println!(
                "  arquitetura: {arch} | nome: {:?}",
                g.meta_str("general.name")
            );
            let mut keys: Vec<&String> = g.metadata.keys().collect();
            keys.sort();
            println!("  metadados ({} chaves):", keys.len());
            for k in keys {
                if k.contains("tokens") || k.contains("merges") || k.contains("scores") {
                    continue;
                }
                println!("    {k} = {}", g.metadata[k].summary());
            }
            let mut total_elems: u64 = 0;
            let mut by_ty: std::collections::BTreeMap<String, (usize, u64, usize)> =
                Default::default();
            for t in &g.tensors {
                total_elems += t.n_elements;
                let e = by_ty.entry(t.ty.name()).or_insert((0, 0, 0));
                e.0 += 1;
                e.1 += t.n_elements;
                e.2 += t.byte_size;
            }
            println!(
                "  tensores: {} | parametros: {} ({:.3}B)",
                g.tensors.len(),
                total_elems,
                total_elems as f64 / 1e9
            );
            for (ty, (n, elems, bytes)) in &by_ty {
                println!(
                    "    {ty}: {n} tensores, {elems} elementos, {:.2} MiB",
                    *bytes as f64 / 1048576.0
                );
            }
            for t in &g.tensors {
                if t.name.starts_with("blk.0.")
                    || t.name.starts_with("blk.3.")
                    || t.name == "token_embd.weight"
                    || t.name == "output.weight"
                {
                    println!(
                        "    {} {:?} {} ({:.2} MiB)",
                        t.name,
                        t.dims,
                        t.ty.name(),
                        t.byte_size as f64 / 1048576.0
                    );
                }
            }
            match aoryu_engine::ModelConfig::from_gguf(&g) {
                Ok(cfg) => println!("  motor nativo: EXECUTAVEL ({} camadas, dim {}, ctx {}, vocab {})", cfg.n_layer, cfg.n_embd, cfg.context_length, cfg.vocab_size),
                Err(e) => println!("  motor nativo: NAO executavel ainda ({e}); dados acima servem p/ extracao/destilacao"),
            }
        }
        EngineAction::Quantize {
            input,
            output,
            qtype,
        } => {
            let kind = aoryu_engine::QuantizeKind::parse(&qtype).ok_or_else(|| {
                anyhow::anyhow!("--type invalido: '{qtype}' (use q4_k|q6_k|q4_k_m|q8_0|q4_0)")
            })?;
            let t0 = std::time::Instant::now();
            let rep = aoryu_engine::quantize_gguf(
                std::path::Path::new(&input),
                std::path::Path::new(&output),
                kind,
            )
            .with_context(|| format!("falha ao quantizar {input}"))?;
            println!("Quantizado ({}) -> {}", kind.label(), output);
            println!(
                "  entrada: {:.2} MiB | saida: {:.2} MiB | parametros: {:.3}B | tempo: {:.1}s",
                rep.input_bytes as f64 / 1048576.0,
                rep.output_bytes as f64 / 1048576.0,
                rep.total_params as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
            let mut types: Vec<_> = rep.by_out_type.iter().collect();
            types.sort();
            for (ty, (n, elems)) in types {
                println!("    {ty}: {n} tensores, {elems} elementos");
            }
            println!(
                "  Valide com: aoryu engine info {output} && aoryu engine run {output} -m \"...\""
            );
        }
        EngineAction::Dlss => {
            let cfg = load_config()?;
            let rep = aoryu_engine::dlss::detect_dlss();
            println!("DLSS / NVIDIA NGX - relatorio (aoryu-engine):");
            println!(
                "  GPU: {} | geracao RTX: {:?}",
                rep.gpu_name.clone().unwrap_or_else(|| "-".into()),
                rep.rtx_generation
            );
            println!(
                "  nvngx.dll: {}",
                rep.ngx_dll_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "nao encontrado".into())
            );
            println!(
                "  nvngx_dlssg.dll (frame gen): {}",
                rep.dlssg_dll_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "nao encontrado".into())
            );
            let backends: Vec<&str> = ["CUDA", "D3D11", "D3D12", "VULKAN"]
                .into_iter()
                .filter(|b| rep.has_backend(b))
                .collect();
            println!(
                "  simbolos NGX probados: {} | backends: {}",
                rep.ngx_symbols.len(),
                if backends.is_empty() {
                    "-".into()
                } else {
                    backends.join(", ")
                }
            );
            println!(
                "  DLSS Super Resolution: {}",
                if rep.sr_supported {
                    "suportado (runtime NGX presente)"
                } else {
                    "indisponivel"
                }
            );
            println!(
                "  DLSS Frame Generation: {}",
                if rep.frame_gen_supported {
                    "suportado (RTX 40+)"
                } else {
                    "nao suportado (requer RTX 40+)"
                }
            );
            for n in &rep.notes {
                println!("  nota: {n}");
            }
            let pid = cfg
                .resources
                .dlss_project_id
                .clone()
                .or_else(|| std::env::var("AORYU_DLSS_PROJECT_ID").ok());
            println!(
                "  config [resources]: modo={} preset={} sharpness={} frame_gen={} project_id={}",
                cfg.resources.dlss_mode,
                cfg.resources.dlss_preset,
                cfg.resources.dlss_sharpness,
                cfg.resources.dlss_frame_generation,
                if pid.is_some() {
                    "configurado"
                } else {
                    "ausente (registre em developer.nvidia.com p/ NGX temporal)"
                }
            );
            println!("  presets (render -> saida 2560x1440 / 3840x2160):");
            for preset in [
                aoryu_engine::DlssPreset::UltraPerformance,
                aoryu_engine::DlssPreset::Performance,
                aoryu_engine::DlssPreset::Balanced,
                aoryu_engine::DlssPreset::Quality,
                aoryu_engine::DlssPreset::UltraQuality,
                aoryu_engine::DlssPreset::Dlaa,
            ] {
                let (w1, h1) = aoryu_engine::render_resolution(2560, 1440, preset);
                let (w2, h2) = aoryu_engine::render_resolution(3840, 2160, preset);
                println!(
                    "    {:18} escala {:.3} | {}x{} | {}x{}",
                    preset.label(),
                    preset.render_scale(),
                    w1,
                    h1,
                    w2,
                    h2
                );
            }
            println!("  fallback sem NGX/superficie: upscaler espacial Catmull-Rom + sharpen (aoryu_engine::upscale_rgba).");
        }
        EngineAction::Devices => {
            let cfg = load_config()?;
            let sys = sysinfo::collect();
            let rep = aoryu_engine::detect_device_report();
            let ram_cap = cfg.resources.ram_budget_mb(sys.ram_total_mb);
            let vram_cap = cfg.resources.vram_budget_mb(sys.vram_total_mb);
            println!("Dispositivos do motor nativo (aoryu-engine):");
            println!(
                "  cpu: disponivel - {} nucleos - RAM total {} MB - teto RAM {} MB",
                rep.cpu_cores, rep.ram_total_mb, ram_cap
            );
            println!(
                "  cuda: {} - GPU {} - VRAM {} MB - teto VRAM {:?} MB",
                if rep.cuda_available {
                    "disponivel (driver NVIDIA detectado)"
                } else {
                    "indisponivel"
                },
                rep.gpu_name.clone().unwrap_or_else(|| "-".into()),
                rep.vram_total_mb.unwrap_or(0),
                vram_cap
            );
            println!(
                "  vulkan: {} (execucao GPU Vulkan ainda nao implementada; fallback CPU)",
                if rep.vulkan_available {
                    "runtime vulkan-1.dll detectado"
                } else {
                    "indisponivel"
                }
            );
            println!(
                "  padrao --device auto: usa CUDA se os pesos couberem no teto de VRAM; senao CPU."
            );
            let dlss_backends: Vec<&str> = ["CUDA", "D3D11", "D3D12", "VULKAN"]
                .into_iter()
                .filter(|b| rep.dlss.has_backend(b))
                .collect();
            println!(
                "  dlss: {} | frame-gen: {} | NGX: {} | config: preset={} modo={}",
                if rep.dlss.sr_supported {
                    "SR suportado"
                } else {
                    "indisponivel"
                },
                if rep.dlss.frame_gen_supported {
                    "suportado"
                } else {
                    "nao (requer RTX 40+)"
                },
                if dlss_backends.is_empty() {
                    "-".to_string()
                } else {
                    dlss_backends.join(",")
                },
                cfg.resources.dlss_preset,
                cfg.resources.dlss_mode
            );
        }
        EngineAction::Run {
            model,
            message,
            system,
            max_tokens,
            ctx,
            temperature,
            top_p,
            seed,
            raw,
            threads,
            device,
        } => {
            let device = aoryu_engine::DevicePreference::parse(&device).ok_or_else(|| {
                anyhow::anyhow!("--device invalido: '{device}' (use auto|cpu|cuda|vulkan)")
            })?;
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
                "motor nativo aoryu-engine v{} Ã‚Â· {} Ã‚Â· {} camadas Ã‚Â· ctx {}/{} Ã‚Â· threads {} Ã‚Â· carregado em {:.2}s",
                aoryu_core::VERSION, c.architecture, c.n_layer, ctx, engine.max_seq(), engine.threads(), t0.elapsed().as_secs_f32()
            );
            let prompt_tokens = if raw {
                engine.tokenizer.encode(&message)
            } else {
                engine.tokenizer.chatml_encode(system.as_deref(), &message)
            };
            eprintln!(
                "prompt: {} tokens Ã‚Â· gerando atÃƒÂ© {} tokens",
                prompt_tokens.len(),
                max_tokens
            );
            let opts = aoryu_engine::GenerateOptions {
                max_tokens,
                temperature,
                top_p,
                seed,
            };
            let t1 = std::time::Instant::now();
            let mut on_text = |t: &str| aoryu_engine::print_stream(t);
            let ids = engine.generate(&prompt_tokens, &opts, &mut on_text)?;
            println!();
            let dt = t1.elapsed().as_secs_f32();
            eprintln!(
                "{} tokens em {:.2}s ({:.2} tok/s)",
                ids.len(),
                dt,
                if dt > 0.0 { ids.len() as f32 / dt } else { 0.0 }
            );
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
                            aoryu_runtime::manager::preferred_backend(sys.gpu_name.as_deref())
                                .to_string()
                        }
                    };
                    println!(
                        "Instalando llama.cpp (backend {be}) em {}Ã¢â‚¬Â¦",
                        aoryu_core::data_dir()
                            .join("engines")
                            .join("llama.cpp")
                            .display()
                    );
                    let path = aoryu_runtime::manager::install_llama_cpp(&be).await?;
                    println!("llama-server instalado: {}", path.display());
                    println!("Verifique: \"{}\" --version", path.display());
                }
                "aoryu" | "aoryu" => {
                    if let Some(p) = aoryu_runtime::manager::find_aoryu_executable() {
                        println!("Aoryu jÃƒÂ¡ instalado: {}", p.display());
                    } else {
                        anyhow::bail!("Aoryu nÃƒÂ£o encontrado. Instale pelo instalador oficial e rode `aoryu engines path`.");
                    }
                }
                other => anyhow::bail!("motor desconhecido: '{other}' (use llama|aoryu)"),
            }
            Ok(())
        }
        EnginesAction::Path => {
            match aoryu_runtime::manager::find_llama_server() {
                Some(p) => println!("llama-server: {}", p.display()),
                None => println!(
                    "llama-server: nÃƒÂ£o encontrado (instale com `aoryu engines install llama`)"
                ),
            }
            match aoryu_runtime::manager::find_aoryu_executable() {
                Some(p) => println!("aoryu: {}", p.display()),
                None => println!("aoryu: nÃƒÂ£o encontrado"),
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
                println!("Nenhum modelo no catÃƒÂ¡logo local. Rode `aoryu catalog refresh --all` ou `aoryu models scan`.");
                return Ok(());
            }
            for m in results.iter().take(300) {
                let price = match m.price_input_per_1m {
                    Some(p) => format!("${p:.2}/1M in"),
                    None => "preÃƒÂ§o Ã¢â‚¬â€".to_string(),
                };
                let ctx = m.context_window.map(|c| format!("{c} ctx")).unwrap_or_else(|| "ctx Ã¢â‚¬â€".into());
                let access = if m.accessible { "acessÃƒÂ­vel" } else if m.is_local { "local" } else { "pÃƒÂºblico" };
                println!("  [{access}] {}/{} Ã¢â‚¬â€ {} Ã‚Â· {} Ã‚Â· {}", m.provider_id, m.id, m.name, ctx, price);
            }
            if results.len() > 300 {
                println!("Ã¢â‚¬Â¦e mais {} (use search para filtrar)", results.len() - 300);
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
                println!("Nenhum modelo para '{query}'. Atualize o catÃƒÂ¡logo: `aoryu catalog refresh --all`.");
                return Ok(());
            }
            for m in results.iter().take(100) {
                println!("  {}/{} Ã¢â‚¬â€ {} ({})", m.provider_id, m.id, m.name, m.source);
            }
        }
        ModelsAction::Scan => {
            let mgr = RuntimeManager::new(cfg.clone());
            println!("Detectando runtimes locaisÃ¢â‚¬Â¦");
            let detected = mgr.detect().await;
            if detected.is_empty() {
                println!("  nenhum runtime respondendo (Ollama/llama.cpp/LM Studio/vLLM).");
            }
            for r in &detected {
                println!("  {} {} Ã¢â‚¬â€ {} modelos", r.kind, r.base_url, r.models.len());
                for m in &r.models {
                    catalog.add_or_update(m.clone());
                }
            }
            println!("\nArquivos de modelo em diretÃƒÂ³rios configurados/padrÃƒÂ£o:");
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
                println!("Total no catÃƒÂ¡logo: {}", catalog.len());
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
                            Err(e) => println!("{p}: {e} (cadastro manual ou catÃƒÂ¡logo pÃƒÂºblico podem ser usados)"),
                        }
                    }
                    None => println!("Nenhuma conta para '{p}'. Conecte com `aoryu accounts add {p}`."),
                }
            }
        }
        ModelsAction::Inspect { model } => {
            match catalog.get(&model) {
                Some(m) => {
                    println!("{} Ã¢â‚¬â€ {}", m.id, m.name);
                    println!("  provedor: {} Ã‚Â· criador: {}", m.provider_id, m.creator.clone().unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("  famÃƒÂ­lia: {} Ã‚Â· tipo: {}", m.family.clone().unwrap_or_else(|| "Ã¢â‚¬â€".into()), m.model_type.clone().unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("  contexto: {} Ã‚Â· saÃƒÂ­da mÃƒÂ¡x: {}", m.context_window.map(|c| c.to_string()).unwrap_or_else(|| "Ã¢â‚¬â€".into()), m.max_output_tokens.map(|c| c.to_string()).unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("  entrada: {:?} Ã‚Â· saÃƒÂ­da: {:?}", m.input_modalities.iter().map(|x| x.as_str()).collect::<Vec<_>>(), m.output_modalities.iter().map(|x| x.as_str()).collect::<Vec<_>>());
                    println!("  reasoning: {:?} Ã‚Â· tools: {:?} Ã‚Â· streaming: {:?} Ã‚Â· vision: {:?} Ã‚Â· json: {:?} Ã‚Â· structured: {:?}", m.supports_reasoning, m.supports_tools, m.supports_streaming, m.supports_vision, m.supports_json_mode, m.supports_structured_output);
                    println!("  preÃƒÂ§o in/out por 1M: {:?} / {:?} USD", m.price_input_per_1m, m.price_output_per_1m);
                    println!("  local: {} Ã‚Â· gratuito: {:?} Ã‚Â· acessÃƒÂ­vel: {}", m.is_local, m.is_free, m.accessible);
                    println!("  fonte: {} Ã‚Â· confianÃƒÂ§a: {:?} Ã‚Â· atualizado: {}", m.source, m.confidence, m.updated_at.clone().unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                }
                None => println!("Modelo nÃƒÂ£o encontrado no catÃƒÂ¡logo local: {model}\nAtualize: aoryu catalog refresh --all"),
            }
        }
        ModelsAction::Compare { a, b } => {
            let ma = catalog.get(&a);
            let mb = catalog.get(&b);
            match (ma, mb) {
                (Some(x), Some(y)) => {
                    println!("{:<22} {:<28} {:<28}", "", x.id, y.id);
                    println!("{:<22} {:<28} {:<28}", "provedor", x.provider_id, y.provider_id);
                    println!("{:<22} {:<28} {:<28}", "contexto", x.context_window.map(|c| c.to_string()).unwrap_or_else(|| "Ã¢â‚¬â€".into()), y.context_window.map(|c| c.to_string()).unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("{:<22} {:<28} {:<28}", "preÃƒÂ§o in/1M", x.price_input_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "Ã¢â‚¬â€".into()), y.price_input_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("{:<22} {:<28} {:<28}", "preÃƒÂ§o out/1M", x.price_output_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "Ã¢â‚¬â€".into()), y.price_output_per_1m.map(|p| format!("${p:.2}")).unwrap_or_else(|| "Ã¢â‚¬â€".into()));
                    println!("{:<22} {:<28} {:<28}", "tools", format!("{:?}", x.supports_tools), format!("{:?}", y.supports_tools));
                    println!("{:<22} {:<28} {:<28}", "vision", format!("{:?}", x.supports_vision), format!("{:?}", y.supports_vision));
                    println!("{:<22} {:<28} {:<28}", "reasoning", format!("{:?}", x.supports_reasoning), format!("{:?}", y.supports_reasoning));
                    println!("{:<22} {:<28} {:<28}", "local", x.is_local, y.is_local);
                    println!("{:<22} {:<28} {:<28}", "fonte", x.source, y.source);
                }
                _ => println!("Um dos modelos nÃƒÂ£o estÃƒÂ¡ no catÃƒÂ¡logo local. Rode `aoryu catalog refresh --all` primeiro."),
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
            println!("Modelo padrÃƒÂ£o: {} / {}", cfg.models.default_provider, cfg.models.default_model);
        }
        ModelsAction::Status => {
            let mgr = RuntimeManager::new(cfg.clone());
            let detected = mgr.detect().await;
            if detected.is_empty() {
                println!("Nenhum runtime local respondendo.");
            }
            for r in &detected {
                println!("{} {} Ã¢â‚¬â€ saudÃƒÂ¡vel={} modelos={}", r.kind, r.base_url, r.healthy, r.models.len());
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
                anyhow::bail!("arquivo de modelo nÃƒÂ£o encontrado: {model}");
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

            // --- Plano de carga (transparente) + guardrail de produÃƒÂ§ÃƒÂ£o ---
            // Footprint estimado: pesos Ãƒâ€”1.25 (buffers) deve caber em
            // RAM(teto) + VRAM(teto); caso contrÃƒÂ¡rio RECUSA sem --force.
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
                        "recusado pelos tetos de recursos: modelo ~{file_size_mb} MB (footprint ~{footprint_mb} MB) excede o orÃƒÂ§amento combinado RAM+VRAM de {budget} MB (RAM teto {ram_budget} MB Ã‚Â· VRAM teto {:?} MB). Aumente [resources] no config ou use --force ciente do risco.",
                        vram_budget.unwrap_or(0)
                    );
                }
                if footprint_mb > budget {
                    eprintln!("AVISO: --force ativo; footprint estimado excede o orÃƒÂ§amento ({footprint_mb} > {budget} MB).");
                }
            }

            // Backend/GPU: auto = CUDA em RTX 2060+ (Turing+), Vulkan nas
            // demais GPUs, CPU sem GPU. Flag explÃƒÂ­cita vence.
            let gpu_name = sys.gpu_name.clone();
            let backend_arg = backend.clone().unwrap_or_else(|| "auto".to_string()).to_ascii_lowercase();
            let mut resolved_backend = if backend_arg == "auto" {
                aoryu_runtime::manager::preferred_backend(gpu_name.as_deref()).to_string()
            } else {
                backend_arg.clone()
            };
            // Threads de CPU para a parte que roda fora da GPU (hÃƒÂ­brido).
            let cores = sys.cpu_cores.max(1);
            let default_threads = if cores > 1 { cores - 1 } else { 1 };
            let threads_eff = threads.map(|t| t.clamp(1, cores));

            let engine_l = engine.to_ascii_lowercase();
            if engine_l == "aoryu" {
                // Aoryu: --gpu roda na GPU e manda para CPU/RAM os experts que
                // nÃƒÂ£o cabem na VRAM; os tetos de recursos sÃƒÂ£o repassados.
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
                let opts = aoryu_runtime::manager::AoryuOptions {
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
                    "Plano: engine=aoryu backend={be} device={:?} threads={:?} ctx={ctx_eff} kv={} paralelo={:?} vramMargem={}MB ramMargem={:?}MB ramMax={:?}MB cacheRam={:?}MB RAMtet={ram_budget}MB VRAMtet={vram_budget:?}MB",
                    opts.device,
                    opts.threads,
                    aoryu_runtime::manager::aoryu_kv_type(&kv_effective),
                    parallel,
                    res.vram_reserve_mb,
                    opts.ram_margin_mb,
                    opts.max_ram_mb,
                    opts.cache_ram_mb
                );
                let mp = mgr.load_aoryu(&model, p, &opts, background).await?;
                println!("Modelo carregando via Aoryu: {} (PID {:?}, {})", mp.id, mp.pid, mp.base_url);
                println!("Log: {}", mp.log_path);
                println!("Conecte: aoryu accounts add aoryu --base-url http://127.0.0.1:{p}/v1 --instance aoryu-local");
            } else if engine_l == "llama" {
                // Localiza o llama-server; se ausente, instala o release oficial.
                if aoryu_runtime::manager::find_llama_server().is_none() {
                    if no_install {
                        anyhow::bail!("llama-server nÃƒÂ£o encontrado (use --llama-server <caminho>, AORYU_LLAMA_SERVER, ou `aoryu engines install llama`)");
                    }
                    println!("llama-server nÃƒÂ£o encontrado; baixando release oficial do llama.cpp (backend {resolved_backend})Ã¢â‚¬Â¦");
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
                        eprintln!("AVISO: llama-server instalado nÃƒÂ£o anuncia '{hint}'; ignorando {flag} {value}.");
                    }
                };

                // ResoluÃƒÂ§ÃƒÂ£o do -ngl: flag > auto-fit do GGUF (padrÃƒÂ£o) > auto do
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
                    eprintln!("Auto-fit indisponÃƒÂ­vel (metadados GGUF/orÃƒÂ§amento); usando -ngl auto do llama.cpp (--fit).");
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
                        // Build nÃƒÂ£o anunciou o dispositivo: pede o backend mesmo assim.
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
                // --fit/--fit-target: sÃƒÂ³ quando o build anuncia (novo o bastante).
                if supports("--fit-target") {
                    extra.push("--fit-target".to_string());
                    extra.push(res.vram_reserve_mb.to_string());
                }
                if let Some(n) = ctx_size {
                    extra.push("-c".to_string());
                    extra.push(n.to_string());
                }
                // Threads de CPU: explÃƒÂ­citas ou padrÃƒÂ£o (cores-1) no offload parcial.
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
                // MoE: experts pesados no CPU/RAM (VRAM fica para atenÃƒÂ§ÃƒÂ£o/densas).
                if cpu_moe && supports("--cpu-moe") {
                    extra.push("--cpu-moe".to_string());
                }
                if let Some(n) = n_cpu_moe {
                    push_flag(&mut extra, "--n-cpu-moe", &n.to_string(), "--n-cpu-moe", true);
                }
                if let Some(n) = moe_cache_mib {
                    push_flag(&mut extra, "--moe-cache-mib", &n.to_string(), "--moe-cache-mib", true);
                }
                // KV quantizado (regra de produÃƒÂ§ÃƒÂ£o: menos VRAM, perda desprezÃƒÂ­vel).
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
                anyhow::bail!("engine desconhecida: '{engine}' (use llama|aoryu)");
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
                return cmd_models(ModelsAction::Refresh {
                    all: false,
                    provider: Some(p),
                })
                .await;
            }
            let stats = catalog.stats();
            println!(
                "Total: {} modelos de {} provedores ({} locais, {} gratuitos)",
                stats.total_models, stats.providers, stats.local_models, stats.free_models
            );
            println!(
                "ÃƒÅ¡ltima atualizaÃƒÂ§ÃƒÂ£o dos metadados: {}",
                stats
                    .last_refresh
                    .clone()
                    .unwrap_or_else(|| "Ã¢â‚¬â€".into())
            );
        }
        CatalogAction::Search { query } => {
            let q = ModelQuery {
                text: query.clone(),
                ..Default::default()
            };
            let results = catalog.search(&q);
            if results.is_empty() {
                println!("Nada para '{query}'. Rode `aoryu catalog refresh --all`.");
            } else {
                for m in results.iter().take(100) {
                    println!("  {}/{} Ã¢â‚¬â€ {}", m.provider_id, m.id, m.name);
                }
            }
        }
        CatalogAction::Stats => {
            let s = catalog.stats();
            println!(
                "Modelos: {} Ã‚Â· Provedores: {} Ã‚Â· Locais: {} Ã‚Â· Gratuitos: {}",
                s.total_models, s.providers, s.local_models, s.free_models
            );
            println!("Fontes: {}", s.sources.join(", "));
            println!(
                "ÃƒÅ¡ltima atualizaÃƒÂ§ÃƒÂ£o: {}",
                s.last_refresh.clone().unwrap_or_else(|| "Ã¢â‚¬â€".into())
            );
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
        if self
            .cancel
            .as_ref()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
        {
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
        let mode = AgentMode::from_str(m).ok_or_else(|| {
            anyhow::anyhow!("modo invÃƒÂ¡lido: '{m}' (use plan | build | debug | review)")
        })?;
        return Ok(Some(mode));
    }
    if with_tools {
        return Ok(Some(AgentMode::Build));
    }
    Ok(None)
}

fn stdin_approver() -> Arc<dyn Fn(&str) -> bool + Send + Sync> {
    Arc::new(|desc: &str| {
        print!("\nAprovar aÃƒÂ§ÃƒÂ£o destrutiva?\n  {desc}\n[s/N] ");
        let _ = std::io::stdout().flush();
        let mut s = String::new();
        let _ = std::io::stdin().lock().read_line(&mut s);
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "s" | "sim" | "y" | "yes"
        )
    })
}

fn make_tool_context(
    cfg: &AoryuConfig,
    workspace: Option<&str>,
    auto_approve: bool,
) -> ToolContext {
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
            let local = std::env::current_dir()
                .unwrap_or_default()
                .join(".aoryu")
                .join("agents")
                .join(format!("{id}.toml"));
            let global = aoryu_core::config_dir()
                .join("agents")
                .join(format!("{id}.toml"));
            let path = if local.exists() { local } else { global };
            let text = std::fs::read_to_string(&path).ok()?;
            toml::from_str::<aoryu_agent::agents::AgentProfile>(&text).ok()?
        }
    };
    let override_path = aoryu_core::config_dir()
        .join("agents")
        .join(format!("{id}.override.toml"));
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

/// Resolve (instÃƒÂ¢ncia, modelo) de um agente: flags > perfil > config padrÃƒÂ£o.
fn resolve_agent_target(
    cfg: &AoryuConfig,
    profile: &aoryu_agent::agents::AgentProfile,
    provider_arg: Option<&str>,
    model_arg: Option<&str>,
) -> Result<(ProviderInstance, String)> {
    let provider_hint =
        provider_arg
            .filter(|s| !s.is_empty())
            .or(if profile.provider_id.is_empty() {
                None
            } else {
                Some(profile.provider_id.as_str())
            });
    // Conta autorizada do perfil tem precedÃƒÂªncia sobre o provedor genÃƒÂ©rico.
    let instance = if !profile.account_id.is_empty() {
        cfg.providers
            .instances
            .iter()
            .find(|i| i.id == profile.account_id && i.enabled)
    } else {
        None
    }
    .or_else(|| resolve_instance(cfg, provider_hint))
    .cloned()
    .context("nenhuma conta configurada para este agente (rode `aoryu accounts add <provedor>`)")?;
    let model_id = model_arg
        .filter(|m| !m.is_empty())
        .map(|s| s.to_string())
        .or_else(|| {
            if !profile.model_id.is_empty() {
                Some(profile.model_id.clone())
            } else if !cfg.models.default_model.is_empty() {
                Some(cfg.models.default_model.clone())
            } else {
                None
            }
        })
        .context(
            "defina --model, o modelo do perfil ou o modelo padrÃƒÂ£o (`aoryu models use Ã¢â‚¬Â¦`)",
        )?;
    Ok((instance, model_id))
}

/// Hook de eventos do loop para a UI (formato `start:<tool>:<detalhe>` /
/// `end:<tool>:<ok|erro>`). Por padrÃƒÂ£o imprime em stderr.
fn default_event_sink() -> Arc<dyn Fn(&str) + Send + Sync> {
    Arc::new(|msg: &str| {
        if let Some(rest) = msg.strip_prefix("start:") {
            let (tool, detail) = match rest.split_once(':') {
                Some((t, d)) => (t.to_string(), d.to_string()),
                None => (rest.to_string(), String::new()),
            };
            if detail.is_empty() {
                eprintln!("  Ã¢â€ â€™ {tool}");
            } else {
                eprintln!("  Ã¢â€ â€™ {tool} {detail}");
            }
        } else if let Some(rest) = msg.strip_prefix("end:") {
            eprintln!("  Ã¢Å“â€œ {rest}");
        } else {
            eprintln!("  Ã‚Â· {msg}");
        }
    })
}

/// Executa um agente: sem modo/tools = turno ÃƒÂºnico (legado); com modo = loop.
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
    // Garante que um runtime local esteja servindo o modelo antes de tentar
    // o agente: detecta se o endpoint responde com contexto suficiente e,
    // se não, sobe/reinicia o motor próprio automaticamente.
    if std::path::Path::new(&model_id).is_file() {
        let base_url_str = instance.base_url.clone().unwrap_or_default();
        if !base_url_str.is_empty() {
            if let Some(port) = parse_port_from_base_url(&base_url_str) {
                let host = parse_host_from_base_url(&base_url_str);
                // Sempre chama auto_start_runtime: se o motor estiver rodando
                // com contexto suficiente, ele retorna sem fazer nada.
                if !health_is_aoryu_engine(&host, port) {
                    eprintln!("[runtime local não detectado em {host}:{port}; iniciando motor próprio automaticamente…]");
                } else {
                    eprintln!("[verificando runtime local em {host}:{port}…]");
                }
                match auto_start_runtime(&model_id, port, cfg).await {
                    Ok(()) => {
                        eprintln!("[runtime pronto em {host}:{port}]");
                    }
                    Err(e) => {
                        eprintln!("[falha ao iniciar runtime local: {e}]");
                        eprintln!("[dica: rode `aoryu models load \"{model_id}\" --port {port}` manualmente ou configure um provedor remoto]");
                    }
                }
            }
        }
    }
    let creds = CredentialManager::new()?;
    let gateway = ApiGateway::new(cfg.clone(), creds)
        .with_catalog(chat_catalog(&model_id, &instance.provider));
    let executor = GatewayExecutor {
        gateway,
        instance: instance.clone(),
        cancel: cancel.clone(),
    };

    // SessÃƒÂ£o opcional: histÃƒÂ³rico anterior entra como contexto (apÃƒÂ³s o system).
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
            run_agent_loop(
                &executor,
                profile,
                &model_id,
                &ctx,
                mode,
                task,
                context_note,
                prior,
                Some(hook_ref),
                cancel,
            )
            .await?
        }
        None => {
            // Turno ÃƒÂºnico sem ferramentas (comportamento original do CLI).
            // Carrega MEMORY.md se existir
            let memory_path = dirs::data_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join("aoryu")
                .join("MEMORY.md");
            let memory_content = std::fs::read_to_string(&memory_path).unwrap_or_default();
            let system_prompt = if memory_content.trim().is_empty() {
                format!("{}\n\n--- MEMÃ“RIA PERSISTENTE ---\nPara lembrar de algo que o usuÃ¡rio pedir, use a ferramenta write_file para gravar em MEMORY.md (em {}: ~/.local/share/aoryu/MEMORY.md no Linux, %LOCALAPPDATA%\\aoryu\\MEMORY.md no Windows). Leia o arquivo antes de escrever para nÃ£o perder conteÃºdo.", profile.system_prompt, memory_path.display())
            } else {
                format!("{}\n\n--- MEMÃ“RIA PERSISTENTE ---\n{}\n\nPara lembrar de mais algo, use write_file para gravar em {} (leia antes de escrever para nÃ£o perder conteÃºdo).", profile.system_prompt, memory_content, memory_path.display())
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
            aoryu_agent::r#loop::AgentRunResult {
                final_text,
                steps: 1,
                tool_calls_made: Vec::new(),
                history,
                usage: resp.usage.clone(),
                last_input_tokens: resp.usage.input_tokens,
                total_output_tokens: resp.usage.output_tokens,
            }
        }
    };

    if let Some(mut s) = sess {
        // Persiste apenas user/assistant/tool (o system prompt muda por agente).
        // Assistente vazio de turno de tool-call nÃƒÂ£o polui a sessÃƒÂ£o.
        for m in result.history.iter().filter(|m| {
            m.role != Role::System && !(m.role == Role::Assistant && m.content.trim().is_empty())
        }) {
            s.push(m.clone());
        }
        s.provider_id = instance.provider.clone();
        s.model_id = model_id.clone();
        session::save(&s)?;
        eprintln!(
            "[sessÃƒÂ£o {} salva Ã‚Â· {} mensagens]",
            &s.id[..8.min(s.id.len())],
            s.messages.len()
        );
    }
    Ok(result)
}

/// Snapshot git (porcelain) para diffs de arquivos apÃƒÂ³s tasks.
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

/// Linhas do relatÃƒÂ³rio git (status + diff --stat) para linhas novas/alteradas.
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
    println!("\nÃ¢â€â‚¬Ã¢â€â‚¬ Arquivos modificados Ã¢â€â‚¬Ã¢â€â‚¬");
    for l in &lines {
        println!("{l}");
    }
}

async fn cmd_agent(action: AgentAction) -> Result<()> {
    let cfg = load_config()?;
    match action {
        AgentAction::List => {
            let reg = AgentRegistry::builtin();
            let mut count = 0usize;
            println!("=== Agentes (builtin) ===");
            for a in reg.list() {
                println!(
                    "  {:22} {:<28} tools={}",
                    a.id,
                    a.name,
                    a.allowed_tools.join(",")
                );
                count += 1;
            }
            let agents_dir = aoryu_core::config_dir().join("agents");
            let mut custom: Vec<aoryu_agent::agents::AgentProfile> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&agents_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|s| s.to_str()) != Some("toml") {
                        continue;
                    }
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    if name.ends_with(".override") {
                        continue;
                    }
                    if reg.get(&name).is_some() {
                        continue;
                    }
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        if let Ok(p) = toml::from_str::<aoryu_agent::agents::AgentProfile>(&text) {
                            custom.push(p);
                        }
                    }
                }
            }
            if !custom.is_empty() {
                println!("=== Agentes (custom) ===");
                for a in &custom {
                    println!(
                        "  {:22} {:<28} tools={}",
                        a.id,
                        a.name,
                        a.allowed_tools.join(",")
                    );
                    count += 1;
                }
            }
            println!("Total: {} agente(s). (máx 50 em team/swarm)", count);
        }
        AgentAction::Create {
            id,
            name,
            prompt,
            role,
            tools,
        } => {
            let dir = aoryu_core::config_dir().join("agents");
            std::fs::create_dir_all(&dir)?;
            // limite prático: evita bagunça acidental
            let existing = std::fs::read_dir(&dir)
                .ok()
                .into_iter()
                .flat_map(|d| d.flatten())
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("toml"))
                .count();
            if existing >= 100 && !dir.join(format!("{id}.toml")).exists() {
                anyhow::bail!("limite de agentes custom atingido (100 arquivos em agents/). Remova alguns antes de criar novos.");
            }
            let name = name.unwrap_or_else(|| id.clone());
            let role = role.unwrap_or_else(|| "Personalizado".to_string());
            let prompt =
                prompt.unwrap_or_else(|| "Você é um agente AORYU personalizado.".to_string());
            let tools_toml = if tools.is_empty() {
                "[]".to_string()
            } else {
                let items = tools
                    .iter()
                    .map(|t| format!("\"{}\"", t.replace('"', "")))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{}]", items)
            };
            let text = format!(
                "id = \"{id}\"\nname = \"{name}\"\nrole = \"{role}\"\nsystem_prompt = \"\"\"{prompt}\"\"\"\nprovider_id = \"\"\nmodel_id = \"\"\naccount_id = \"\"\nallowed_tools = {tools_toml}\napproval_required = true\nmax_steps = 25\n"
            );
            std::fs::write(dir.join(format!("{id}.toml")), text)?;
            println!(
                "Agente '{id}' criado em {:?}",
                dir.join(format!("{id}.toml"))
            );
        }
        AgentAction::Run {
            agent,
            task,
            provider,
            model,
            tools,
            mode,
            yes,
            workspace,
            session: session_arg,
        } => {
            let profile = load_agent_profile(&agent).context(format!(
                "agente não encontrado: {agent} (use `aoryu agent list`)"
            ))?;
            let mode = parse_agent_mode(mode.as_deref(), tools)?;
            let ws_path = workspace
                .as_ref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(workspace_root);
            let before = git_snapshot(&ws_path);
            let result = run_one_agent(
                &cfg,
                &profile,
                provider.as_deref(),
                model.as_deref(),
                mode,
                task,
                None,
                yes,
                workspace.as_deref(),
                session_arg.as_deref(),
                None,
                None,
            )
            .await?;
            println!("\n---\n**Resumo Final**\n{}", result.final_text);
            println!("---\n");
            // Mostrar etapas e ferramentas
            if !result.tool_calls_made.is_empty() {
                eprintln!(
                    "[{} etapas Â· ferramentas: {}]",
                    result.steps,
                    result.tool_calls_made.join(", ")
                );
            } else {
                eprintln!("[{} etapa(s)]", result.steps);
            }
            // Mostrar arquivos editados
            print_git_change_report(&ws_path, &before);
        }
        AgentAction::RunPlan {
            goal,
            mode,
            yes,
            workspace,
        } => {
            let mode = parse_agent_mode(mode.as_deref(), true)?;
            let reg = AgentRegistry::builtin();
            let orch = Orchestrator::new(reg.clone(), cfg.agents.max_concurrent);
            let plan = orch.default_feature_plan(&goal);
            orch.validate_plan(&plan).map_err(|e| anyhow::anyhow!(e))?;
            let order = orch
                .execution_order(&plan)
                .map_err(|e| anyhow::anyhow!(e))?;
            println!(
                "Plano ({} subtarefas, modo {}):",
                plan.subtasks.len(),
                mode.unwrap_or(AgentMode::Build).as_str()
            );
            for st in &plan.subtasks {
                println!("  {} [{}] {}", st.id, st.agent_id, st.title);
            }
            let mut summaries: Vec<String> = Vec::new();
            let ws_path = workspace
                .as_ref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(workspace_root);
            let before_plan = git_snapshot(&ws_path);
            for subtask_id in &order {
                let st = plan.subtasks.iter().find(|s| &s.id == subtask_id).unwrap();
                let profile = reg.get(&st.agent_id).cloned().unwrap();
                let context = if summaries.is_empty() {
                    None
                } else {
                    Some(format!(
                        "Resultados das etapas anteriores:\n{}",
                        summaries.join("\n\n")
                    ))
                };
                println!(
                    "\nÃ¢â€â‚¬Ã¢â€â‚¬ {} ({}) Ã¢â€â‚¬Ã¢â€â‚¬",
                    st.id, st.agent_id
                );
                let result = run_one_agent(
                    &cfg,
                    &profile,
                    None,
                    None,
                    mode,
                    st.prompt.clone(),
                    context,
                    yes,
                    workspace.as_deref(),
                    None,
                    None,
                    None,
                )
                .await?;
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
            println!("\nPlano concluÃƒÂ­do ({} etapas).", summaries.len());
        }
        AgentAction::Team {
            task,
            agents,
            assigns,
            count,
            mode,
            yes,
            workspace,
            provider,
            model,
            verbose,
            isolate_worktree,
        } => {
            let count = count.clamp(1, 50);
            let mode = parse_agent_mode(mode.as_deref(), true)?;
            let reg = AgentRegistry::builtin();
            // --assign agent=tarefa (pode repetir) => cada agente recebe tarefa específica
            let mut assign_map: std::collections::BTreeMap<String, String> =
                std::collections::BTreeMap::new();
            for a in &assigns {
                if let Some((id, t)) = a.split_once('=') {
                    let id = id.trim().to_string();
                    let t = t.trim().to_string();
                    if !id.is_empty() && !t.is_empty() {
                        assign_map.insert(id, t);
                    }
                } else {
                    eprintln!("[team] --assign ignorado (formato esperado agent=tarefa): {a}");
                }
            }
            let mut available: Vec<aoryu_agent::agents::AgentProfile> =
                reg.list().iter().cloned().collect();
            let agents_dir = aoryu_core::config_dir().join("agents");
            if let Ok(entries) = std::fs::read_dir(&agents_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|s| s.to_str()) != Some("toml") {
                        continue;
                    }
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    if name.ends_with(".override") {
                        continue;
                    }
                    if available.iter().any(|a| a.id == name) {
                        continue;
                    }
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        if let Ok(p) = toml::from_str::<aoryu_agent::agents::AgentProfile>(&text) {
                            available.push(p);
                        }
                    }
                }
            }
            let selected: Vec<aoryu_agent::agents::AgentProfile> =
                if !assign_map.is_empty() && agents.is_empty() {
                    let mut out = Vec::new();
                    for id in assign_map.keys() {
                        if let Some(p) = load_agent_profile(id) {
                            out.push(p);
                        } else {
                            eprintln!("[team] agente ignorado (não encontrado): {id}");
                        }
                    }
                    out
                } else if !agents.is_empty() {
                    let mut out = Vec::new();
                    for id in &agents {
                        let id = id.trim();
                        if id.is_empty() {
                            continue;
                        }
                        if let Some(p) = load_agent_profile(id) {
                            out.push(p);
                        } else {
                            eprintln!("[team] agente ignorado (não encontrado): {id}");
                        }
                    }
                    out
                } else {
                    available.into_iter().take(count).collect()
                };
            if selected.is_empty() {
                anyhow::bail!("nenhum agente selecionado. Use --agents id1,id2 ou crie agentes com `aoryu agent create`.");
            }
            if selected.len() > 50 {
                anyhow::bail!("limite máximo: 50 agentes (recebido {}).", selected.len());
            }
            println!("=== AORYU TEAM / SWARM ===");
            if assign_map.is_empty() {
                println!("Objetivo: {}", task);
            } else {
                println!("Objetivo (padrão): {}", task);
                println!("Atribuições por agente:");
                for (id, t) in &assign_map {
                    println!("  - {} => {}", id, t);
                }
            }
            println!(
                "Agentes ({}): {}",
                selected.len(),
                selected
                    .iter()
                    .map(|a| a.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!("Modo: {}", mode.unwrap_or(AgentMode::Build).as_str());
            println!();
            let ws_path = workspace
                .as_ref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(workspace_root);
            let before = git_snapshot(&ws_path);
            let mut join_set = tokio::task::JoinSet::new();
            let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(selected.len().clamp(1, 50)));
            for (idx, profile) in selected.iter().cloned().enumerate() {
                let cfg2 = cfg.clone();
                let task2 = assign_map
                    .get(&profile.id)
                    .cloned()
                    .unwrap_or_else(|| task.clone());
                let provider2 = provider.clone();
                let model2 = model.clone();
                let mut workspace2 = workspace.clone();
                let sem2 = sem.clone();
                let agent_num = idx + 1;
                let total = selected.len();
                // Isolamento opcional por worktree (evita conflito de escrita entre agentes).
                if isolate_worktree {
                    let ws_base = workspace2
                        .clone()
                        .unwrap_or_else(|| ws_path.display().to_string());
                    let short = format!("{}", chrono::Utc::now().timestamp_millis() % 100000);
                    let wt_dir = std::path::PathBuf::from(&ws_base)
                        .join(".aoryu")
                        .join("worktrees")
                        .join(format!("{}-{}", profile.id, short));
                    if std::fs::create_dir_all(wt_dir.parent().unwrap_or(std::path::Path::new(".")))
                        .is_ok()
                    {
                        let git = std::process::Command::new("git")
                            .args(["worktree", "add", "--detach"])
                            .arg(&wt_dir)
                            .arg("HEAD")
                            .current_dir(&ws_base)
                            .output();
                        match git {
                            Ok(o) if o.status.success() => {
                                eprintln!(
                                    "[team {}/{}] worktree isolado: {}",
                                    agent_num,
                                    total,
                                    wt_dir.display()
                                );
                                workspace2 = Some(wt_dir.display().to_string());
                            }
                            _ => {
                                // fallback: copia leve nao feita; usa workspace compartilhado
                                eprintln!("[team {}/{}] worktree nao criado (git indisponivel?) - usando workspace compartilhado", agent_num, total);
                            }
                        }
                    }
                }
                // Cria uma sessao propria para o agente (sessao por agente, estilo OpenCode).
                let short_task: String = task2.chars().take(60).collect();
                let sess_title = format!("[team:{}] {} - {}", profile.id, profile.name, short_task);
                let mut agent_session = session::Session::new(
                    sess_title,
                    provider2
                        .clone()
                        .unwrap_or_else(|| cfg2.models.default_provider.clone()),
                    model2
                        .clone()
                        .unwrap_or_else(|| cfg2.models.default_model.clone()),
                );
                agent_session.push(ChatMessage::system(format!(
                    "Agente: {} ({})\nPapel: {}\nMissao: membro {}/{} do time AORYU\nObjetivo: {}",
                    profile.id, profile.name, profile.role, agent_num, total, task2
                )));
                let _ = session::save(&agent_session);
                let agent_session_id = agent_session.id.clone();
                // Cria AgentRun (instancia real) para monitoramento/estado.
                let mut run = aoryu_core::agent_runs::AgentRun::new(
                    profile.id.clone(),
                    profile.name.clone(),
                    task2.clone(),
                    mode.unwrap_or(AgentMode::Build).as_str().to_string(),
                    provider2
                        .clone()
                        .unwrap_or_else(|| cfg2.models.default_provider.clone()),
                    model2
                        .clone()
                        .unwrap_or_else(|| cfg2.models.default_model.clone()),
                );
                run.session_id = Some(agent_session_id.clone());
                run.status = aoryu_core::agent_runs::AgentRunStatus::Running;
                run.started_at = Some(chrono::Utc::now().to_rfc3339());
                let _ = aoryu_core::agent_runs::save(&run);
                let _ = aoryu_core::agent_runs::append_event(
                    &run.run_id,
                    "started",
                    format!("agent {} started", profile.id),
                    serde_json::json!({"agent":profile.id,"session_id":agent_session_id}),
                );
                let _ = aoryu_core::agent_runs::enqueue(aoryu_core::agent_runs::QueuedRun {
                    run_id: run.run_id.clone(),
                    agent_id: profile.id.clone(),
                    task: task2.clone(),
                    priority: 0,
                    enqueued_at: chrono::Utc::now().to_rfc3339(),
                    status: "running".into(),
                });
                let agent_run_id = run.run_id.clone();
                eprintln!(
                    "[team {}/{}] sessao={} run={} agente={}",
                    agent_num, total, agent_session_id, agent_run_id, profile.id
                );

                let mission = match profile.id.as_str() {
                    "architect" => "Analise a arquitetura/estrutura e proponha o plano tecnico (arquivos, riscos, decisoes). Nao implemente; entregue o plano.",
                    "developer" => "Implemente a solucao no codigo (mudancas pequenas e testaveis). Mostre o que mudou.",
                    "code-reviewer" => "Revise o codigo/mudancas em busca de bugs, regressoes e riscos. Nao edite; entregue achados priorizados.",
                    "debugger" => "Reproduza/diagnostique falhas e proponha correcao minima com validacao.",
                    "tester" => "Defina e/ou execute testes para validar o objetivo. Reporte falhas e cobertura.",
                    "researcher" => "Pesquise no codigo/contexto e traga evidencias (arquivos, funcoes, linhas) relevantes para o objetivo.",
                    "optimizer" => "Identifique gargalos e proponha/aplique otimizacoes seguras com justificativa.",
                    "documenter" => "Documente o que foi feito: como usar, limites e proximos passos.",
                    "master-orchestrator" => "Coordene o time: decomponha o objetivo, identifique dependencias e sintetize um plano de execucao.",
                    _ => "Atue conforme seu papel e entregue um resultado concreto para o objetivo.",
                };
                let prompt = format!(
                    "Voce e o agente '{}' ({}) - membro {}/{} de um time AORYU trabalhando em PARALELO.\n\nOBJETIVO DO TIME:\n{}\n\nSEU PAPEL: {}\nSUA MISSAO NESTA RODADA: {}\n\nRegras: seja objetivo, nao invente resultados de ferramentas nao executadas, e termine com um RESUMO CURTO (bullets) do que voce fez/encontrou/decidiu.",
                    profile.id, profile.name, agent_num, total, task2, profile.role, mission
                );
                join_set.spawn(async move {
                    let _permit = sem2.acquire().await.ok();
                    eprintln!(
                        "[team {}/{}] > {} ({}) iniciando...",
                        agent_num, total, profile.id, profile.name
                    );
                    let cancel_flag =
                        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let cancel_watch = cancel_flag.clone();
                    let run_id_watch = agent_run_id.clone();
                    tokio::spawn(async move {
                        loop {
                            if aoryu_core::agent_runs::is_cancel_requested(&run_id_watch) {
                                cancel_watch.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                        }
                    });
                    let res = run_one_agent(
                        &cfg2,
                        &profile,
                        provider2.as_deref(),
                        model2.as_deref(),
                        mode,
                        prompt,
                        None,
                        yes,
                        workspace2.as_deref(),
                        Some(&agent_session_id),
                        Some(cancel_flag),
                        None,
                    )
                    .await;
                    // Atualiza AgentRun (estado final).
                    match &res {
                        Ok(r) => {
                            let _ = aoryu_core::agent_runs::update_status(
                                &agent_run_id,
                                aoryu_core::agent_runs::AgentRunStatus::Completed,
                                Some(r.final_text.chars().take(4000).collect()),
                                None,
                            );
                            if let Ok(mut rr) = aoryu_core::agent_runs::load(&agent_run_id) {
                                rr.steps = r.steps;
                                rr.tool_calls = r.tool_calls_made.clone();
                                rr.session_id = Some(agent_session_id.clone());
                                let _ = aoryu_core::agent_runs::save(&rr);
                            }
                            let _ = aoryu_core::agent_runs::update_queue_status(
                                &agent_run_id,
                                "completed",
                            );
                            let _ = aoryu_core::agent_runs::append_event(
                                &agent_run_id,
                                "completed",
                                "agent completed",
                                serde_json::json!({"steps":r.steps,"tools":r.tool_calls_made}),
                            );
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            let is_cancel = msg.to_lowercase().contains("cancel");
                            let st = if is_cancel {
                                aoryu_core::agent_runs::AgentRunStatus::Cancelled
                            } else {
                                aoryu_core::agent_runs::AgentRunStatus::Failed
                            };
                            let _ = aoryu_core::agent_runs::update_status(
                                &agent_run_id,
                                st,
                                None,
                                Some(msg.clone()),
                            );
                            let _ = aoryu_core::agent_runs::update_queue_status(
                                &agent_run_id,
                                if is_cancel { "cancelled" } else { "failed" },
                            );
                            let _ = aoryu_core::agent_runs::append_event(
                                &agent_run_id,
                                if is_cancel { "cancelled" } else { "failed" },
                                msg,
                                serde_json::json!({}),
                            );
                        }
                    }
                    (
                        agent_num,
                        total,
                        profile.id.clone(),
                        profile.name.clone(),
                        agent_session_id,
                        agent_run_id,
                        res,
                    )
                });
            }
            let mut reports: Vec<(String, String, String, String, String, bool)> = Vec::new(); // (id,name,session_id,run_id,text,ok)
            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok((agent_num, total, id, name, session_id, run_id, res)) => match res {
                        Ok(r) => {
                            eprintln!("[team {}/{}] OK {} concluido ({} etapa(s), ferramentas: {}) sessao={} run={}", agent_num, total, id, r.steps, r.tool_calls_made.len(), session_id, run_id);
                            let text = r.final_text.clone();
                            if verbose {
                                println!(
                                    "\n---\n## Agente: {} ({})\nSessao: {}\nRun: {}\n\n{}\n",
                                    name, id, session_id, run_id, text
                                );
                            } else {
                                let short: String = text.chars().take(800).collect();
                                let suffix = if text.chars().count() > 800 {
                                    "\n...(resumo truncado, use --verbose)"
                                } else {
                                    ""
                                };
                                println!(
                                    "\n[{} / {}] sessao={} run={}\n{}{}",
                                    name, id, session_id, run_id, short, suffix
                                );
                            }
                            reports.push((id, name, session_id, run_id, text, true));
                        }
                        Err(e) => {
                            eprintln!("[team {}/{}] ERRO {}: {}", agent_num, total, id, e);
                            reports.push((
                                id,
                                name,
                                session_id,
                                run_id,
                                format!("ERRO: {e}"),
                                false,
                            ));
                        }
                    },
                    Err(e) => {
                        eprintln!("[team] task join falhou: {e}");
                    }
                }
            }
            let ok_count = reports.iter().filter(|r| r.5).count();
            let fail_count = reports.len() - ok_count;
            println!("\n=== RESUMO DO TIME ===");
            println!(
                "Agentes: {} | OK: {} | Falhas: {}",
                reports.len(),
                ok_count,
                fail_count
            );
            for (id, name, session_id, run_id, text, ok) in &reports {
                let status = if *ok { "OK" } else { "FALHA" };
                let short: String = text
                    .chars()
                    .take(220)
                    .collect::<String>()
                    .replace('\n', " ");
                println!("- [{status}] {name} ({id}) run={run_id} sessao={session_id}: {short}");
            }
            println!("\nDica: aoryu agent runs  |  aoryu sessions show <session_id>  |  /use <session_id>");
            println!("\nDica: abra a sessao de um agente com: aoryu sessions show <id>  (ou /use <id> no REPL)");
            print_git_change_report(&ws_path, &before);
            println!("\n=== FIM DO TIME ===");
        }
        AgentAction::Runs { limit } => {
            let runs = aoryu_core::agent_runs::list(limit)?;
            if runs.is_empty() {
                println!("Nenhuma execucao de agente registrada ainda.");
                println!("Dica: rode `aoryu agent team \"...\"` ou `aoryu agent run <id> --tools \"...\"` para criar runs.");
                return Ok(());
            }
            println!("=== AGENT RUNS (instancias) ===");
            for r in &runs {
                let sid = r.session_id.as_deref().unwrap_or("-");
                let short: String = r
                    .task
                    .chars()
                    .take(60)
                    .collect::<String>()
                    .replace('\n', " ");
                println!(
                    "- [{}] {} run={} session={} agent={} steps={} :: {}",
                    r.status.as_str(),
                    r.updated_at,
                    &r.run_id[..8.min(r.run_id.len())],
                    &sid[..8.min(sid.len())],
                    r.agent_id,
                    r.steps,
                    short
                );
            }
            println!("\nVer detalhes: aoryu agent run-info <run_id>");
        }
        AgentAction::RunInfo { id } => {
            let r = aoryu_core::agent_runs::load(&id)?;
            println!("=== AGENT RUN ===");
            println!("run_id: {}", r.run_id);
            println!("agent: {} ({})", r.agent_name, r.agent_id);
            println!("status: {}", r.status.as_str());
            println!("mode: {}", r.mode);
            println!("provider/model: {} / {}", r.provider, r.model);
            println!("session_id: {}", r.session_id.as_deref().unwrap_or("-"));
            println!("created_at: {}", r.created_at);
            println!("started_at: {}", r.started_at.as_deref().unwrap_or("-"));
            println!("ended_at: {}", r.ended_at.as_deref().unwrap_or("-"));
            println!("steps: {}", r.steps);
            println!(
                "tools: {}",
                if r.tool_calls.is_empty() {
                    "-".into()
                } else {
                    r.tool_calls.join(", ")
                }
            );
            println!("task: {}", r.task);
            if let Some(err) = &r.error {
                println!("error: {err}");
            }
            if !r.summary.is_empty() {
                println!("\n--- summary ---\n{}\n--- end ---", r.summary);
            }
            let events = aoryu_core::agent_runs::read_events(&r.run_id, 50)?;
            if !events.is_empty() {
                println!("\nEventos (ultimos {}):", events.len());
                for ev in events {
                    println!("- {} {} {}", ev.ts, ev.kind, ev.message);
                }
            }
        }
        AgentAction::CancelRun { id } => {
            let r = aoryu_core::agent_runs::request_cancel(&id)?;
            println!(
                "Run {} marcado como {} (cancelamento cooperativo).",
                r.run_id,
                r.status.as_str()
            );
        }
        AgentAction::Queue => {
            let q = aoryu_core::agent_runs::list_queue()?;
            if q.is_empty() {
                println!("Fila vazia.");
                return Ok(());
            }
            println!("=== AGENT QUEUE ===");
            for it in q {
                println!(
                    "- [{}] prio={} run={} agent={} :: {}",
                    it.status,
                    it.priority,
                    &it.run_id[..8.min(it.run_id.len())],
                    it.agent_id,
                    it.task.chars().take(80).collect::<String>()
                );
            }
        }
        AgentAction::WorktreesClean => {
            let base = std::path::PathBuf::from(".aoryu").join("worktrees");
            if base.exists() {
                let _ = std::process::Command::new("git")
                    .args(["worktree", "prune"])
                    .output();
                for e in std::fs::read_dir(&base).into_iter().flatten().flatten() {
                    let p = e.path();
                    let _ = std::process::Command::new("git")
                        .args(["worktree", "remove", "--force"])
                        .arg(&p)
                        .output();
                    let _ = std::fs::remove_dir_all(&p);
                }
                println!("Worktrees limpos em {}", base.display());
            } else {
                println!("Nenhum worktree em {}", base.display());
            }
        }
        AgentAction::Stop => {
            println!("Agentes em background sÃƒÂ£o encerrados via daemon/processos gerenciados:");
            println!("  aoryu daemon stop Ã‚Â· aoryu models unload <id>");
        }
        AgentAction::Status => {
            let reg = AgentRegistry::builtin();
            let orch = Orchestrator::new(reg.clone(), cfg.agents.max_concurrent);
            let plan = orch.default_feature_plan("(exemplo) implementar funcionalidade");
            println!("Agentes: {}", reg.list().len());
            println!("ConcorrÃƒÂªncia mÃƒÂ¡xima: {}", cfg.agents.max_concurrent);
            println!("Plano padrÃƒÂ£o de exemplo:");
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
            println!(
                "Agente '{agent}' configurado para {target} ({} / {}).",
                p, m
            );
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
            let state = aoryu_daemon::DaemonState::new(
                cfg.clone(),
                load_registry(),
                std::sync::Arc::new(tokio::sync::Mutex::new(catalog)),
                std::sync::Arc::new(tokio::sync::Mutex::new(creds)),
                std::sync::Arc::new(runtimes),
                AgentRegistry::builtin(),
            );
            println!(
                "AORYU daemon em http://{}:{} (Ctrl+C encerra)",
                cfg.daemon.host, cfg.daemon.port
            );
            aoryu_daemon::serve(state).await?;
        }
        DaemonAction::Stop => {
            if pid_path.exists() {
                let pid: u32 = std::fs::read_to_string(&pid_path)?
                    .trim()
                    .parse()
                    .unwrap_or(0);
                if pid > 0 {
                    #[cfg(windows)]
                    {
                        let _ = std::process::Command::new("taskkill")
                            .args(["/PID", &pid.to_string(), "/F"])
                            .status();
                    }
                    #[cfg(not(windows))]
                    {
                        let _ = std::process::Command::new("kill")
                            .arg(pid.to_string())
                            .status();
                    }
                    let _ = std::fs::remove_file(&pid_path);
                    println!("Daemon (PID {pid}) encerrado.");
                } else {
                    println!("PID invÃƒÂ¡lido no arquivo; remova {:?}", pid_path);
                }
            } else {
                println!("Nenhum daemon registrado ({:?} ausente).", pid_path);
            }
        }
        DaemonAction::Restart => {
            println!("Reiniciando daemonÃ¢â‚¬Â¦ execute `aoryu daemon stop` e depois `aoryu daemon start`.");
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

async fn skydive_agent_loop_owned(
    cfg: AoryuConfig,
    session: aoryu_skydive::SkydiveSession,
    task: String,
    provider: Option<String>,
    model: Option<String>,
    max_steps: usize,
) -> Result<()> {
    skydive_agent_loop(
        &cfg,
        &session,
        &task,
        provider.as_deref(),
        model.as_deref(),
        max_steps,
    )
    .await
}

async fn skydive_agent_loop(
    cfg: &AoryuConfig,
    session: &aoryu_skydive::SkydiveSession,
    task: &str,
    provider_arg: Option<&str>,
    model_arg: Option<&str>,
    max_steps: usize,
) -> Result<()> {
    use aoryu_core::{ChatMessage, ChatRequest, ImageInput, Role};
    use base64::Engine;

    let (provider_id, model_id) = if let Some(m) = model_arg {
        if let Some(p) = provider_arg {
            (p.to_string(), m.to_string())
        } else if m.contains('/') {
            let mut s = m.splitn(2, '/');
            (
                s.next().unwrap_or_default().to_string(),
                s.next().unwrap_or(m).to_string(),
            )
        } else {
            (cfg.models.default_provider.clone(), m.to_string())
        }
    } else {
        (
            cfg.models.default_provider.clone(),
            cfg.models.default_model.clone(),
        )
    };
    let creds = CredentialManager::new()?;
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let catalog = std::sync::Arc::new(tokio::sync::Mutex::new(catalog));
    let gateway = ApiGateway::new(cfg.clone(), creds).with_catalog(catalog);
    let inst = cfg
        .providers
        .instances
        .iter()
        .find(|p| {
            p.enabled
                && (p.id == provider_id || p.provider == provider_id)
                && p.id.contains("vision")
        })
        .or_else(|| {
            cfg.providers
                .instances
                .iter()
                .find(|p| p.enabled && (p.id == provider_id || p.provider == provider_id))
        })
        .or_else(|| cfg.providers.instances.iter().find(|p| p.enabled))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("nenhum provider configurado"))?;

    session.start();
    let sys = "Output ONLY one JSON object. No prose. Screen 1280x720. Actions: {\"action\":\"open_url\",\"url\":\"https://...\"} {\"action\":\"focus_window\",\"title\":\"Brave\"} {\"action\":\"move\",\"x\":640,\"y\":360} {\"action\":\"click\",\"button\":\"left\"} {\"action\":\"type\",\"text\":\"hello\"} {\"action\":\"key\",\"key\":\"Enter\"} {\"action\":\"scroll\",\"amount\":-300} {\"action\":\"wait\",\"ms\":500} {\"action\":\"done\",\"summary\":\"ok\"}. Use open_url to open sites. Use move then click.".to_string();
    let mut history: Vec<ChatMessage> = vec![ChatMessage::system(sys)];
    println!(
        "skydive agent: tarefa='{task}' modelo={provider_id}/{model_id} max_steps={max_steps}"
    );
    // a??o determin?stica inicial para garantir resposta imediata
    let tl = task.to_lowercase();
    if tl.contains("youtube") {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", "https://www.youtube.com/"])
            .spawn();
        println!("[skydive] abrindo YouTube...");
        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    } else if let Some(url) = task
        .split_whitespace()
        .find(|w| w.starts_with("http://") || w.starts_with("https://"))
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
        println!("[skydive] abrindo URL {url}...");
        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    }

    for step in 1..=max_steps.max(1) {
        if !session.is_running() {
            anyhow::bail!("sess?o skydive parada");
        }
        let shot = session.capture_frame()?;
        // redimensiona para acelerar VLM (1280x720) e mapeia coords de volta
        let img =
            image::load_from_memory(&shot.png_bytes).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let small = img.resize(1280, 720, image::imageops::FilterType::Triangle);
        let mut buf: Vec<u8> = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut buf);
        small
            .write_to(&mut cursor, image::ImageOutputFormat::Png)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&buf);
        let mut user = ChatMessage::user(format!(
            "Tarefa: {task}\nPasso {step}/{max_steps}. Responda s? JSON."
        ));
        user.images = vec![ImageInput {
            path: None,
            url: Some(format!("data:image/png;base64,{b64}")),
            base64: None,
            mime: Some("image/png".into()),
        }];
        let mut msgs = history.clone();
        msgs.push(user);
        let mut req = ChatRequest::new(&model_id, msgs);
        req.max_tokens = Some(80);
        req.temperature = Some(0.1);
        let resp = gateway.chat(&inst, &req).await?;
        let text = resp.text.trim().to_string();
        println!("[skydive step {step}] {text}");
        history.push(ChatMessage::assistant(text.clone()));
        if history.len() > 8 {
            history = history
                .into_iter()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        }

        let parsed = serde_json::from_str::<serde_json::Value>(extract_json(&text)).ok();
        let v: serde_json::Value = if let Some(v) = parsed {
            v
        } else {
            // modelo respondeu texto em vez de JSON: pedir de novo
            history.push(ChatMessage::user(
                r#"JSON only. Example: {"action":"move","x":640,"y":360}"#.to_string(),
            ));
            continue;
        };
        let action = v.get("action").and_then(|x| x.as_str()).unwrap_or("done");
        let sx = (shot.width as f64 / 1280.0).max(0.1);
        let sy = (shot.height as f64 / 720.0).max(0.1);
        match action {
            "move" => {
                let x = ((v.get("x").and_then(|n| n.as_f64()).unwrap_or(0.0)) * sx) as i32;
                let y = ((v.get("y").and_then(|n| n.as_f64()).unwrap_or(0.0)) * sy) as i32;
                session.move_mouse(x, y)?;
            }
            "click" => {
                let b = v.get("button").and_then(|s| s.as_str()).unwrap_or("left");
                session.click(parse_btn(b))?;
            }
            "double_click" => {
                session.double_click()?;
            }
            "type" => {
                let t = v.get("text").and_then(|s| s.as_str()).unwrap_or("");
                session.type_text(t)?;
            }
            "key" => {
                let k = v.get("key").and_then(|s| s.as_str()).unwrap_or("Enter");
                session.press_key(k)?;
            }
            "scroll" => {
                let amount = v
                    .get("amount")
                    .and_then(|n| n.as_i64())
                    .unwrap_or(v.get("dy").and_then(|n| n.as_i64()).unwrap_or(-120))
                    as i32;
                session.scroll(amount)?;
            }
            "wait" => {
                let ms = v.get("ms").and_then(|n| n.as_u64()).unwrap_or(800);
                tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
            }
            "windows" => {
                let wins = list_open_windows();
                println!("[skydive windows]\n{wins}");
                history.push(ChatMessage::user(format!(
                    "Janelas abertas:\n{wins}\nEscolha a pr?xima a??o em JSON."
                )));
                continue;
            }
            "focus_window" => {
                let title = v.get("title").and_then(|s| s.as_str()).unwrap_or("");
                let ok = focus_window_by_title(title);
                println!("[skydive focus_window] {title} => {ok}");
                history.push(ChatMessage::user(format!(
                    "Resultado focus_window '{title}': {ok}. Pr?xima a??o em JSON."
                )));
                continue;
            }
            "open_url" => {
                let url = v.get("url").and_then(|s| s.as_str()).unwrap_or("");
                if !url.is_empty() {
                    let _ = std::process::Command::new("cmd")
                        .args(["/C", "start", "", url])
                        .spawn();
                    println!("[skydive open_url] {url}");
                    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                }
                history.push(ChatMessage::user(format!(
                    "URL aberta: {url}. Pr?xima a??o em JSON."
                )));
                continue;
            }
            "done" => {
                println!(
                    "skydive conclu?do: {}",
                    v.get("summary").and_then(|s| s.as_str()).unwrap_or("ok")
                );
                return Ok(());
            }
            _ => {
                println!("a??o desconhecida: {action} (parando)");
                return Ok(());
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    println!("skydive: limite de passos atingido");
    Ok(())
}

fn extract_json(s: &str) -> &str {
    let t = s.trim();
    if let Some(a) = t.find('{') {
        if let Some(b) = t.rfind('}') {
            if b >= a {
                return &t[a..=b];
            }
        }
    }
    t
}
fn parse_btn(s: &str) -> aoryu_skydive::MouseButtonKind {
    match s.to_ascii_lowercase().as_str() {
        "right" => aoryu_skydive::MouseButtonKind::Right,
        "middle" => aoryu_skydive::MouseButtonKind::Middle,
        _ => aoryu_skydive::MouseButtonKind::Left,
    }
}

fn list_open_windows() -> String {
    #[cfg(windows)]
    {
        let script = r#"Get-Process | Where-Object { $_.MainWindowTitle -ne '' } | Select-Object -First 40 Id,ProcessName,MainWindowTitle | ForEach-Object { "{0}`t{1}`t{2}" -f $_.Id,$_.ProcessName,$_.MainWindowTitle }"#;
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output();
        match out {
            Ok(o) => {
                let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if s.is_empty() {
                    "(nenhuma janela encontrada)".to_string()
                } else {
                    s
                }
            }
            Err(e) => format!("(erro ao listar janelas: {e})"),
        }
    }
    #[cfg(not(windows))]
    {
        "(listagem de janelas suportada apenas no Windows por enquanto)".to_string()
    }
}

fn focus_window_by_title(title: &str) -> String {
    #[cfg(windows)]
    {
        let safe = title.replace('\'', "''");
        let script = format!(
            r#"$w = Get-Process | Where-Object {{$_.MainWindowTitle -like '*{safe}*' -and $_.MainWindowTitle -ne ''}} | Select-Object -First 1; if ($w) {{ $ws = New-Object -ComObject WScript.Shell; $null = $ws.AppActivate($w.Id); "ok:" + $w.MainWindowTitle }} else {{ "not_found" }}"#
        );
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            Err(e) => format!("erro: {e}"),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        "unsupported".to_string()
    }
}

fn cmd_skydive(action: SkydiveAction) -> Result<()> {
    use aoryu_skydive::{MouseButtonKind, SkydiveSession};
    let session = SkydiveSession::new().context("falha ao iniciar sessão Skydive")?;
    session.start();
    match action {
        SkydiveAction::Capture {
            out,
            monitor,
            base64,
        } => {
            if monitor > 0 {
                // recria captura com monitor selecionado via sessão simples: captura direta
            }
            // captura direta usando API do crate (monitor 0 por padrão)
            let frame = if monitor == 0 {
                session.capture_frame()?
            } else {
                let mut cap = aoryu_skydive::ScreenCapture::new()?;
                cap.set_monitor(monitor)?;
                let f = cap.capture_frame()?;
                // registra no log como captura manual
                f
            };
            let out_path = out.unwrap_or_else(|| ".aoryu/skydive-capture.png".to_string());
            let path = std::path::PathBuf::from(&out_path);
            frame.save_png(&path)?;
            println!("captura salva: {}", path.display());
            println!(
                "monitor={} tamanho={}x{} bytes={}",
                frame.monitor_index,
                frame.width,
                frame.height,
                frame.png_bytes.len()
            );
            if base64 {
                println!("{}", frame.base64_png());
            }
        }
        SkydiveAction::Status => {
            let info = session.status();
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        SkydiveAction::MouseMove { x, y } => {
            session.move_mouse(x, y)?;
            println!("mouse movido para ({x},{y})");
        }
        SkydiveAction::Click { button } => {
            let b = MouseButtonKind::from_str_loose(&button);
            session.click(b)?;
            println!("clique: {button}");
        }
        SkydiveAction::Type { text } => {
            session.type_text(&text)?;
            println!("texto digitado ({} chars)", text.chars().count());
        }
        SkydiveAction::Key { key } => {
            session.press_key(&key)?;
            println!("tecla pressionada: {key}");
        }
        SkydiveAction::Stop { reason } => {
            session.emergency_stop(&reason);
            println!("skydive parado: {reason}");
        }
        SkydiveAction::Agent {
            task,
            provider,
            model,
            max_steps,
        } => {
            let cfg = AoryuConfig::load_or_default()?;
            let fut =
                skydive_agent_loop_owned(cfg, session.clone(), task, provider, model, max_steps);
            if tokio::runtime::Handle::try_current().is_ok() {
                tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(fut))?;
            } else {
                let rt = tokio::runtime::Runtime::new().context("falha ao criar runtime")?;
                rt.block_on(fut)?;
            }
        }
    }
    Ok(())
}

fn cmd_tools(action: ToolsAction) -> Result<()> {
    let cfg = load_config()?;
    if let ToolsAction::List = action {
        println!("Ferramentas disponÃƒÂ­veis (destrutivas marcadas com Ã¢â€”â€ ):");
        for name in ToolEngine::tool_names() {
            let mark = if ToolEngine::is_destructive(name) {
                "Ã¢â€”â€ "
            } else {
                " "
            };
            println!("  {mark} {name}");
        }
        println!(
            "\nUso direto: aoryu tools <list-dir|read|search|git-status|git-diff|undo|http-get>"
        );
        return Ok(());
    }
    let mut ctx = ToolContext::new(workspace_root());
    ctx.approval_required = cfg.security.require_approval_for_destructive_tools;
    ctx.allow_external_network = cfg.security.allow_external_network;
    // CLI ÃƒÂ© interativa: aprova explicitamente (usuÃƒÂ¡rio invocou o comando).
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
        ToolsAction::GitCommit { message } => {
            ("git_commit", serde_json::json!({"message": message}))
        }
        ToolsAction::GitBranch { name } => ("git_branch", serde_json::json!({"name": name})),
        ToolsAction::GitLog { count } => ("git_log", serde_json::json!({"count": count})),
        ToolsAction::GitStash { action } => ("git_stash", serde_json::json!({"action": action})),
        ToolsAction::Undo { path } => ("undo_file", serde_json::json!({"path": path})),
        ToolsAction::HttpGet { url } => {
            // InvocaÃƒÂ§ÃƒÂ£o direta e explÃƒÂ­cita do usuÃƒÂ¡rio libera a rede sÃƒÂ³ aqui.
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

async fn cmd_workflow(action: WorkflowAction) -> Result<()> {
    match action {
        WorkflowAction::List => {
            let items = aoryu_core::workflows::list()?;
            if items.is_empty() {
                println!("Nenhum workflow salvo. Use: aoryu workflow save meu-fluxo");
                return Ok(());
            }
            println!("{:<24} {:>5}  DESCRICAO", "NOME", "PASSOS");
            for w in items {
                let desc = if w.description.is_empty() {
                    "-".to_string()
                } else {
                    w.description.clone()
                };
                println!("{:<24} {:>5}  {}", w.name, w.steps.len(), desc);
            }
        }
        WorkflowAction::Show { name } => {
            let wf = aoryu_core::workflows::get(&name)?
                .ok_or_else(|| anyhow::anyhow!("Workflow nao encontrado: {name}"))?;
            println!("{} ({} passos)", wf.name, wf.steps.len());
            if !wf.description.is_empty() {
                println!("descricao: {}", wf.description);
            }
            for (i, step) in wf.steps.iter().enumerate() {
                println!("  {}. {}", i + 1, step);
            }
        }
        WorkflowAction::Save { name, steps } => {
            let parsed: Vec<String> = if let Ok(v) = serde_json::from_str::<Vec<String>>(&steps) {
                v
            } else {
                // aceita texto separado por ; ou linhas
                steps
                    .split(&[';', '\n'][..])
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            };
            let wf = aoryu_core::workflows::save(&name, parsed, None)?;
            println!(
                "Workflow '{}' salvo ({} passos) em {}",
                wf.name,
                wf.steps.len(),
                aoryu_core::data_dir().join("workflows.json").display()
            );
        }
        WorkflowAction::Delete { name } => {
            aoryu_core::workflows::delete(&name)?;
            println!("Workflow '{name}' removido.");
        }
        WorkflowAction::Run {
            name,
            input,
            provider,
            model,
            tools,
            agent,
            yes,
        } => {
            let wf = aoryu_core::workflows::get(&name)?
                .ok_or_else(|| anyhow::anyhow!("Workflow nao encontrado: {name}"))?;
            let steps = aoryu_core::workflows::render_steps(&wf.steps, input.as_deref());
            println!(
                "> Executando workflow '{}' ({} passos)",
                wf.name,
                steps.len()
            );
            for (i, step) in steps.iter().enumerate() {
                println!("\n== Passo {}/{} ==", i + 1, steps.len());
                println!("> {}", step);
                if tools {
                    // roda como agente com ferramentas (um passo por vez)
                    let provider = provider.clone();
                    let model = model.clone();
                    let agent = agent.clone();
                    cmd_chat(
                        step.clone(),
                        provider,
                        model,
                        false,
                        None,
                        None,
                        Some("build".to_string()),
                        true,
                        agent,
                        yes,
                        None,
                    )
                    .await?;
                } else {
                    cmd_chat(
                        step.clone(),
                        provider.clone(),
                        model.clone(),
                        false,
                        None,
                        None,
                        None,
                        false,
                        agent.clone(),
                        yes,
                        None,
                    )
                    .await?;
                }
            }
            println!("\n< Workflow '{}' concluido.", wf.name);
        }
    }
    Ok(())
}

async fn cmd_update(action: UpdateAction) -> Result<()> {
    match action {
        UpdateAction::Check => {
            let current = env!("CARGO_PKG_VERSION");
            println!("Versao atual: {current}");
            println!("Verificando releases do AORYU no GitHub...");
            let client = reqwest::Client::builder()
                .user_agent(format!("aoryu/{current}"))
                .timeout(std::time::Duration::from_secs(10))
                .build()?;
            // Tenta repos provaveis; se nao existir, informa graciosamente.
            let urls = [
                "https://api.github.com/repos/AORYU-TECH/aoryu/releases/latest",
                "https://api.github.com/repos/saadkamal/aoryu/releases/latest",
            ];
            let mut found: Option<(String, String)> = None;
            for url in urls {
                let resp = client.get(url).send().await;
                if let Ok(r) = resp {
                    if r.status().is_success() {
                        let v: serde_json::Value = r.json().await.unwrap_or_default();
                        let tag = v
                            .get("tag_name")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string();
                        let html = v
                            .get("html_url")
                            .and_then(|x| x.as_str())
                            .unwrap_or(url)
                            .to_string();
                        if !tag.is_empty() {
                            found = Some((tag, html));
                            break;
                        }
                    }
                }
            }
            match found {
                Some((tag, url)) => {
                    let latest = tag.trim_start_matches('v');
                    if latest == current {
                        println!("Voce esta na versao mais recente ({tag}).");
                    } else {
                        println!("Nova versao disponivel: {tag} (atual: {current})");
                        println!("Release: {url}");
                        println!("Para atualizar: baixe o release ou rode `cargo build --release` no source.");
                    }
                }
                None => {
                    println!("Nao foi possivel consultar releases agora (repo privado/sem release/rede).");
                    println!("Dica: configure o repo correto ou verifique manualmente as releases do projeto.");
                }
            }
        }
    }
    Ok(())
}

fn cmd_costs(local_only: bool) -> Result<()> {
    use aoryu_providers::router::UsageTracker;
    println!("=== Custos / Uso ===");
    println!();
    if !local_only {
        println!("Referencia rapida (USD, aproximado - confirme no provedor):");
        println!("  OpenAI gpt-4.1-mini      input ~$0.40 /1M   output ~$1.60 /1M");
        println!("  OpenAI gpt-realtime-mini input ~$0.60 /1M   output ~$2.40 /1M (audio varia)");
        println!("  Gemini 2.5 Flash        input ~$0.30 /1M   output ~$2.50 /1M");
        println!("  DeepSeek chat           input ~$0.27 /1M   output ~$1.10 /1M (off-peak menor)");
        println!("  OpenRouter              varia por modelo (veja openrouter.ai/models)");
        println!("  Local (Ollama/llama.cpp/AORYU engine)  $0 API (custo = sua energia/hardware)");
        println!();
        println!("Dica: use `aoryu models compare` e `aoryu usage` para telemetria real.");
        println!();
    }
    let tracker = UsageTracker::default();
    let summary = tracker.summary();
    if summary.total_requests == 0 {
        println!("Sem telemetria local ainda. Faca algumas chamadas via `aoryu chat` ou daemon.");
    } else {
        println!("Telemetria local ({} registros):", summary.total_requests);
        println!("  tokens entrada: {}", summary.input_tokens);
        println!("  tokens saida:   {}", summary.output_tokens);
        println!("  custo estimado: ${:.6}", summary.estimated_cost_usd);
        println!("  latencia media: {:?} ms", summary.avg_latency_ms);
        println!("  falhas:         {}", summary.failed);
    }
    Ok(())
}

fn cmd_sessions(action: SessionsAction) -> Result<()> {
    match action {
        SessionsAction::List => {
            let sessions = session::list()?;
            if sessions.is_empty() {
                println!("Nenhuma sessÃƒÂ£o salva. Crie com `aoryu chat \"...\" --session <nome>` ou `aoryu sessions new`.");
                return Ok(());
            }
            for s in &sessions {
                println!(
                    "  {}  '{}'  {} Ã‚Â· {} Ã‚Â· {} msgs Ã‚Â· {}",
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
            println!("SessÃƒÂ£o criada: {} (id completo para --session)", s.id);
        }
        SessionsAction::Show { id } => {
            let s = session::load(&id)?;
            println!(
                "SessÃƒÂ£o '{}' ({}) Ã‚Â· {} Ã‚Â· {} Ã‚Â· {} msgs",
                s.title,
                s.id,
                s.provider_id,
                s.model_id,
                s.messages.len()
            );
            for m in &s.messages {
                let who = match m.role {
                    Role::System => "sistema",
                    Role::User => "vocÃƒÂª",
                    Role::Assistant => "aoryu",
                    Role::Tool => "ferramenta",
                };
                let text: String = m.content.chars().take(300).collect();
                println!("\n[{who}] {text}");
            }
        }
        SessionsAction::Delete { id } => {
            session::delete(&id)?;
            println!("SessÃƒÂ£o '{id}' apagada.");
        }
    }
    Ok(())
}

fn cmd_usage() -> Result<()> {
    let mut tracker = UsageTracker::default();
    let loaded = tracker.load_persisted();
    let sum = tracker.summary();
    println!(
        "USO REGISTRADO (persistido em {:?})",
        UsageTracker::persist_path()
    );
    println!(
        "  requisiÃƒÂ§ÃƒÂµes      {} ({} ok Ã‚Â· {} falhas)",
        sum.total_requests, sum.successful, sum.failed
    );
    println!("  tokens entrada   {}", sum.input_tokens);
    println!("  tokens saÃƒÂ­da     {}", sum.output_tokens);
    println!("  custo estimado   ${:.6} USD (calculado dos preÃƒÂ§os do catÃƒÂ¡logo; pode ser None por chamada)", sum.estimated_cost_usd);
    match sum.avg_latency_ms {
        Some(v) => println!("  latÃƒÂªncia mÃƒÂ©dia   {v:.0} ms"),
        None => println!("  latÃƒÂªncia mÃƒÂ©dia   Ã¢â‚¬â€"),
    }
    if loaded > 0 {
        println!("\nÃƒÅ¡ltimas chamadas:");
        for r in tracker.recent(5) {
            println!(
                "  {} {} {} {} in={:?} out={:?} custo={:?} {}",
                r.at,
                r.provider_id,
                r.model,
                r.account_id,
                r.input_tokens,
                r.output_tokens,
                r.estimated_cost_usd,
                if r.success { "ok" } else { "FALHA" }
            );
        }
    } else {
        println!("\nNenhum registro ainda. Rode `aoryu chat \"...\"` com um provedor conectado.");
    }
    Ok(())
}

async fn cmd_task(action: TaskAction) -> Result<()> {
    use aoryu_agent::autonomous::{completion, task_store, MissionTask, TaskState};
    match action {
        TaskAction::Create {
            mission,
            mode,
            agent,
            model,
        } => {
            let model_id = model.unwrap_or_else(|| "default".into());
            let mut task = MissionTask::new(mission, mode, agent, model_id);
            task.push_event("created", "task criada via CLI");
            task_store::save(&task)?;
            println!("Task criada: {}", task.id);
            println!("estado: {}", task.state.as_str());
            println!("missão: {}", task.mission);
        }
        TaskAction::List => {
            let tasks = task_store::list()?;
            if tasks.is_empty() {
                println!("Nenhuma task persistente.");
                return Ok(());
            }
            for t in tasks {
                println!(
                    "{}  {:<10}  attempts={}  {}",
                    t.id,
                    t.state.as_str(),
                    t.attempts,
                    t.mission.chars().take(80).collect::<String>()
                );
            }
        }
        TaskAction::Show { id } => {
            let t = task_store::load(&id)?;
            println!("{}", serde_json::to_string_pretty(&t).unwrap_or_default());
        }
        TaskAction::Pause { id } => {
            let mut t = task_store::load(&id)?;
            if t.state.is_terminal() {
                println!("Task já terminal: {}", t.state.as_str());
                return Ok(());
            }
            t.state = TaskState::Paused;
            t.push_event("pause", "pausada via CLI");
            task_store::save(&t)?;
            println!("Task pausada: {}", t.id);
        }
        TaskAction::Cancel { id } => {
            let mut t = task_store::load(&id)?;
            t.state = TaskState::Cancelled;
            t.push_event("cancel", "cancelada via CLI");
            task_store::save(&t)?;
            println!("Task cancelada: {}", t.id);
        }
        TaskAction::Verify { id, run_checks } => {
            let mut t = task_store::load(&id)?;
            let mut evidence = Vec::new();
            let mut check_ok = true;
            if run_checks {
                let out = std::process::Command::new("cargo")
                    .args([
                        "check",
                        "-p",
                        "aoryu-core",
                        "-p",
                        "aoryu-agent",
                        "-p",
                        "aoryu-cli",
                    ])
                    .output();
                match out {
                    Ok(o) => {
                        let okc = o.status.success();
                        let tail = String::from_utf8_lossy(&o.stderr)
                            .lines()
                            .rev()
                            .take(3)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect::<Vec<_>>()
                            .join(" | ");
                        evidence.push(format!("cargo check: {}", if okc { "ok" } else { "fail" }));
                        if !tail.trim().is_empty() {
                            evidence.push(tail);
                        }
                        if okc {
                            // mark criteria passed when checks pass
                            completion::mark_all_passed(&mut t, evidence.join(" ; "));
                        } else {
                            check_ok = false;
                            t.last_error = Some(evidence.join(" ; "));
                        }
                    }
                    Err(e) => {
                        check_ok = false;
                        t.last_error = Some(format!("cargo check erro: {e}"));
                        evidence.push(t.last_error.clone().unwrap_or_default());
                    }
                }
            }
            let (ok, issues) = completion::evaluate(&t);
            let final_ok = ok && check_ok;
            t.verification_summary = if final_ok {
                format!(
                    "verificação OK{}",
                    if evidence.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", evidence.join("; "))
                    }
                )
            } else {
                issues.join("; ")
            };
            t.push_event("verify", t.verification_summary.clone());
            task_store::save(&t)?;
            if final_ok {
                println!("VERIFY: PASS");
            } else {
                println!("VERIFY: FAIL");
                for i in issues {
                    println!("- {i}");
                }
                if !check_ok {
                    println!("- checks falharam");
                }
            }
        }
        TaskAction::Resume {
            id,
            model,
            yes,
            workspace,
        }
        | TaskAction::Run {
            id,
            model,
            yes,
            workspace,
        } => {
            let mut t = task_store::load(&id)?;
            if t.state.is_terminal() {
                println!("Task terminal: {}", t.state.as_str());
                return Ok(());
            }
            if let Some(m) = model.clone() {
                t.model_id = m;
            }
            t.state = TaskState::Queued;
            t.push_event("resume", "retomada/execução solicitada via CLI");
            task_store::save(&t)?;

            let cfg = AoryuConfig::load_or_default()?;
            let registry = aoryu_agent::agents::AgentRegistry::builtin();
            let profile = registry.get(&t.agent_id).cloned().unwrap_or_else(|| {
                aoryu_agent::agents::builtin_agents()
                    .into_iter()
                    .find(|a| a.id == "developer")
                    .unwrap()
            });
            let mode = AgentMode::from_str(&t.mode);
            let provider_arg = None;
            let model_arg = if t.model_id == "default" {
                None
            } else {
                Some(t.model_id.as_str())
            };

            // Run via existing agent loop; orchestrator-level continuation is handled in-loop + result check.
            let result = run_one_agent(
                &cfg,
                &profile,
                provider_arg,
                model_arg,
                mode,
                t.mission.clone(),
                Some(format!(
                    "Retomando task {} estado anterior={}",
                    t.id,
                    t.state.as_str()
                )),
                yes,
                workspace.as_deref(),
                None,
                None,
                None,
            )
            .await;

            match result {
                Ok(run) => {
                    t.last_output = run.final_text.clone();
                    t.tool_log.extend(run.tool_calls_made.clone());
                    t.attempts += 1;
                    t.push_event(
                        "run",
                        format!("steps={} tools={}", run.steps, run.tool_calls_made.len()),
                    );
                    let (ok, issues) = completion::evaluate(&t);
                    let lower = run.final_text.to_lowercase();
                    let looks_incomplete = run.final_text.contains("etapas atingido")
                        || lower.contains("ainda falta")
                        || lower.contains("próximo passo")
                        || lower.contains("proximo passo")
                        || lower.contains("preciso implementar")
                        || lower.contains("não implementei")
                        || lower.contains("nao implementei");
                    if !looks_incomplete && !run.final_text.trim().is_empty() {
                        t.state = TaskState::Verifying;
                        completion::mark_all_passed(
                            &mut t,
                            format!("steps={} tools={}", run.steps, run.tool_calls_made.len()),
                        );
                        t.state = TaskState::Completed;
                        t.push_event("completed", "concluída via CLI run");
                    } else {
                        t.last_error = Some(issues.join("; "));
                        t.state = TaskState::Paused;
                        t.push_event("paused", "não verificada/completa");
                    }
                    task_store::save(&t)?;
                    println!("Task {} => {}", t.id, t.state.as_str());
                    println!("{}", t.last_output);
                }
                Err(e) => {
                    t.last_error = Some(e.to_string());
                    t.state = TaskState::Failed;
                    t.push_event("error", e.to_string());
                    task_store::save(&t)?;
                    return Err(e);
                }
            }
        }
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
                println!(
                    "Crie um manifesto TOML (ver provider-registry/custom/ ou docs/plugins.md)."
                );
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
                    "  {} v{} [{}] Ã¢â‚¬â€ {} (chat={} streaming={} tools={} net={} fs={} proc={}){}{}",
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
            // ValidaÃƒÂ§ÃƒÂ£o cruzada profissional: plugin de provider sÃƒÂ³ ÃƒÂ© vÃƒÂ¡lido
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
                            "plugin.provider_id '{}' nÃƒÂ£o encontrado no registry Ã¢â‚¬â€ crie provider-registry/<categoria>/{}.toml ou corrija o manifesto",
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
                "Manifesto vÃƒÂ¡lido: {} ({}) v{} [{}] Ã¢â‚¬â€ capacidades: discovery={} chat={} streaming={} tools={}{}",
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
            let (mut client, _init) =
                aoryu_agent::mcp::McpClient::start(&server).context("handshake MCP")?;
            let tools = client.list_tools().context("tools/list")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&tools).unwrap_or_default()
            );
        }
        McpAction::Call { server, tool, args } => {
            let parsed: serde_json::Value =
                serde_json::from_str(&args).context("--args deve ser JSON vÃƒÂ¡lido")?;
            let (mut client, _init) =
                aoryu_agent::mcp::McpClient::start(&server).context("handshake MCP")?;
            let result = client.call_tool(&tool, parsed).context("tools/call")?;
            println!("{}", aoryu_agent::mcp::extract_text(&result));
        }
    }
    Ok(())
}

async fn cmd_tui() -> Result<()> {
    let cfg = load_config()?;
    // Contadores reais para a tela de boot (registry + cache do catÃƒÂ¡logo).
    let providers_count = load_registry().len();
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let models_count = catalog.len();

    // Modelo/contexto exibidos no cabeÃƒÂ§alho e na barra de contexto.
    let model_id = cfg.models.default_model.clone();
    let context_window = if model_id.is_empty() {
        None
    } else {
        catalog.get(&model_id).and_then(|m| m.context_window)
    };
    let model_label = match resolve_instance(&cfg, None) {
        Some(inst) if !model_id.is_empty() => format!("{}/{}", inst.provider, model_id),
        Some(inst) => format!("{}/Ã¢â‚¬â€", inst.provider),
        None => "Ã¢â‚¬â€".to_string(),
    };

    // Worker do motor em thread prÃƒÂ³pria: recebe comandos (submit/steer/cancel)
    // e publica eventos de streaming/ferramentas/diffs; a UI nunca bloqueia.
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<aoryu_tui::UiCommand>();
    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<aoryu_tui::TuiEvent>();
    let worker = tui_runner::spawn_worker(cfg.clone(), cmd_rx, ev_tx);

    println!("Iniciando AORYU AI Ã¢â‚¬â€ THE BLUE DRAGONÃ¢â‚¬Â¦");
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
