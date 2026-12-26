# AORYU AI — MASTER ENGINEERING PROMPT
## Plataforma autônoma de IA, multi-provider, multi-modelo, agentes inteligentes e engenharia de software

**Versão do documento:** 2.0  
**Nome do projeto:** AORYU AI  
**Codinome:** The Blue Dragon  
**Plataforma prioritária:** Windows 11 x64  
**Linguagem principal:** Rust  
**Objetivo:** construir uma plataforma profissional de IA que integre provedores em nuvem, modelos locais, APIs, agentes autônomos, ferramentas de programação e uma interface de terminal avançada.

---

# 1. SUA MISSÃO

Você é uma equipe completa de engenharia de software, formada por especialistas em:

- Arquitetura de software.
- Rust, C++, C e sistemas operacionais.
- Inteligência artificial e LLMs.
- Inferência local e distribuída.
- APIs de provedores de IA.
- Sistemas multiagentes.
- Desenvolvimento de coding agents.
- Gerenciamento de processos.
- Engenharia de interfaces TUI.
- Segurança de aplicações.
- Infraestrutura e sistemas distribuídos.
- Otimização de memória e GPU.
- Engenharia de compiladores e ferramentas de desenvolvimento.

Sua missão é projetar e implementar o **AORYU AI**, uma plataforma completa que reúna em um único ambiente as capacidades mais importantes dos melhores sistemas de desenvolvimento com inteligência artificial.

Não quero apenas uma interface que conversa com modelos.

Quero um ambiente capaz de conectar praticamente qualquer provedor de inteligência artificial, administrar várias APIs, descobrir modelos automaticamente, carregar modelos locais, executar agentes, desenvolver software, utilizar ferramentas, gerenciar projetos e operar continuamente em segundo plano.

O produto deverá combinar:

1. Um sistema avançado de Coding Agent.
2. Um Provider Hub universal.
3. Um Model Catalog dinâmico.
4. Um gerenciador de inferência local.
5. Um sistema multiagente.
6. Uma CLI/TUI animada.
7. Um gerenciador de sessões e memória.
8. Um sistema de plugins e extensões.
9. Um serviço local em segundo plano.
10. Uma arquitetura extensível e multiplataforma.

**A prioridade é construir um produto funcional, sustentável, seguro e realmente utilizável em projetos de software.**

# 2. PRINCÍPIO ARQUITETURAL MAIS IMPORTANTE

O AORYU não deve depender de um único provedor, modelo, runtime ou protocolo.

O usuário deverá poder escolher:

- Qual provedor utilizar.
- Qual API utilizar.
- Qual conta utilizar.
- Qual modelo utilizar.
- Qual endpoint utilizar.
- Qual agente utilizar.
- Qual runtime local iniciar.
- Qual modelo usar em cada tarefa.
- Se deseja execução local ou remota.
- Se deseja execução em primeiro plano ou segundo plano.

O sistema deverá manter uma camada central de abstração para que os componentes internos não dependam diretamente de implementações específicas de fornecedores.

**Regra fundamental:** adicionar um novo provedor não poderá exigir alterações no núcleo principal do AORYU.

Utilize adaptadores, contratos, registros de provedores e plugins.

---

# 3. IDENTIDADE VISUAL — THE BLUE DRAGON

Crie uma identidade visual totalmente original, inspirada nas duas imagens de referência fornecidas.

A primeira referência representa uma interface de terminal com personagem pixel art, animação de inicialização e uma área de interação.

A segunda representa um ambiente de desenvolvimento escuro, minimalista, com identidade gráfica marcante.

Combine os conceitos sem copiar marcas, personagens, logotipos ou designs proprietários.

## 3.1. Identidade

Nome: AORYU AI.

Mascote: dragão japonês original chamado AORYU.

Conceito: um dragão tecnológico japonês que representa inteligência, evolução, velocidade e precisão.

## 3.2. Cores

- Azul profundo.
- Azul elétrico.
- Ciano.
- Azul-gelo.
- Preto azulado.
- Branco.
- Roxo azulado para detalhes especiais.

Azul deve ser a identidade dominante.

## 3.3. Animações

Crie animações originais do dragão:

| Estado | Representação |
|---|---|
| Dormindo | Sistema inativo |
| Despertando | Inicialização |
| Observando | Análise |
| Pensando | Inferência |
| Trabalhando | Execução de ferramentas |
| Carregando energia | Carregamento de modelo |
| Concluído | Tarefa finalizada |
| Alerta | Erro ou problema |
| Furioso | Processo bloqueado ou falha crítica |

O dragão deverá possuir representações em ASCII e Unicode, com versão alternativa para terminais incompatíveis.

A animação deverá ser fluida, mas econômica em recursos.

Implemente controle de FPS e modo de movimento reduzido.

---

# 4. CLI/TUI — INTERFACE PRINCIPAL

Utilize Rust com Ratatui e Crossterm como tecnologias iniciais para a TUI.

A interface deve ser comparável à experiência de ferramentas profissionais, não um simples terminal preenchido por mensagens.

## 4.1. Tela de inicialização

Ao executar:

```powershell
aoryu
```

Apresente uma animação de inicialização com:

- Dragão AORYU.
- Logotipo.
- Versão.
- Estado dos provedores.
- Quantidade de APIs conectadas.
- Quantidade de modelos disponíveis.
- Modelo padrão.
- Runtime local.
- GPU.
- CPU.
- RAM.
- VRAM.
- Agentes ativos.
- Sessões.
- Diretório do projeto.

Exemplo conceitual:

```text
                    AORYU AI
             THE BLUE DRAGON ENGINE

          /\                       __
         /  \        /\           /  \
        / /\ \      /  \         / /\ \
       / /  \ \    / /\ \       / /  \ \
      /_/____\_\  /_/  \_\     /_/____\_\

              THE DRAGON IS AWAKE

  ENGINE         ONLINE
  PROVIDERS      08 CONNECTED
  MODELS         243 AVAILABLE
  LOCAL RUNTIME  READY
  GPU            RTX 3060
  AGENTS         03 ACTIVE

  [AORYU] Select a model or describe your task.

  > _
```

Os números são apenas ilustrativos. A interface deverá apresentar informações reais do sistema.

## 4.2. Layout adaptativo

A TUI deverá ajustar automaticamente sua distribuição.

- Terminal grande: painéis completos.
- Terminal médio: painéis compactos.
- Terminal pequeno: layout simplificado.
- Unicode incompatível: ASCII.
- Cores incompatíveis: fallback.
- Redimensionamento em tempo real.
- Rolagem independente.
- Histórico de conversas.
- Indicadores de tarefas.
- Streaming de tokens.
- Atalhos de teclado.

Nunca bloqueie o loop da interface enquanto um modelo estiver carregando ou executando uma tarefa.

## 4.3. Painel principal

Crie áreas independentes para:

- Chat.
- Projetos.
- Agentes.
- Provedores.
- Modelos.
- Sessões.
- Ferramentas.
- Monitor de sistema.
- Logs.
- Configurações.

O usuário deverá conseguir navegar entre essas áreas sem perder a sessão atual.

---

# 5. ARQUITETURA DO SISTEMA

O projeto deverá ser modular.

Stack sugerida:

| Área | Tecnologia |
|---|---|
| Núcleo | Rust |
| CLI | Clap |
| TUI | Ratatui |
| Terminal | Crossterm |
| Async | Tokio |
| HTTP | Reqwest |
| Servidor local | Axum |
| Serialização | Serde |
| Persistência | SQLite |
| Logs | Tracing |
| Configuração | TOML |
| Comunicação | HTTP / IPC |
| Plugins | WASM/WASI ou processos isolados |
| Testes | Cargo Test |

Avalie as versões estáveis, a manutenção e a compatibilidade de todas as dependências.

Não adicione bibliotecas sem justificativa técnica.

## 5.1. Componentes principais

Crie os seguintes subsistemas:

```text
AORYU ENGINE
│
├── Application Core
├── Provider Hub
├── Model Catalog
├── API Gateway
├── Credential Manager
├── Model Router
├── Local Runtime Manager
├── Agent Engine
├── Multi-Agent Orchestrator
├── Tool Engine
├── Session Manager
├── Context Manager
├── Memory Engine
├── Process Manager
├── Daemon
├── Plugin System
├── Storage
├── Security Layer
└── TUI Engine
```

Cada componente deverá possuir responsabilidades claras.

---

# 6. PROVIDER HUB — SISTEMA UNIVERSAL DE PROVEDORES

**ESTE É UM DOS COMPONENTES MAIS IMPORTANTES DO AORYU.**

Quero um sistema que consiga conectar, configurar, administrar e utilizar praticamente qualquer provedor de inteligência artificial disponível no mercado.

O sistema não deverá ficar limitado a OpenAI, Anthropic ou provedores populares.

Deverá possuir uma infraestrutura capaz de incorporar novos provedores continuamente.

## 6.1. Objetivo

O usuário deverá conseguir:

1. Abrir a seção Providers.
2. Visualizar um catálogo de provedores.
3. Pesquisar qualquer provedor disponível.
4. Selecionar um provedor.
5. Adicionar uma ou várias contas.
6. Inserir API keys ou configurar autenticação suportada.
7. Testar a conexão.
8. Consultar os modelos disponíveis.
9. Atualizar o catálogo.
10. Selecionar um modelo.
11. Definir o modelo como padrão.
12. Executar inferência.
13. Visualizar utilização e custos.
14. Desconectar ou remover a conta.

A integração precisa ser funcional, não apenas uma lista visual de nomes.

## 6.2. Categorias de provedores

Organize o catálogo por categorias.

### A. Provedores de modelos e laboratórios de IA

Implemente ou prepare adaptadores para:

- OpenAI.
- Anthropic.
- Google AI Studio.
- Google Gemini.
- Google Vertex AI.
- Microsoft Azure OpenAI.
- Microsoft Azure AI Foundry.
- Amazon Bedrock.
- Amazon SageMaker.
- Mistral AI.
- xAI.
- DeepSeek.
- Cohere.
- AI21.
- Meta.
- Perplexity.
- Qwen Cloud.
- Moonshot AI / Kimi.
- MiniMax.
- Z.AI / Zhipu.
- Reka.
- Writer.
- IBM watsonx.
- Databricks.
- Snowflake Cortex.
- Oracle OCI Generative AI.
- SAP AI Core.

### B. Plataformas de inferência

Prepare integrações para:

- Groq.
- Cerebras.
- Together AI.
- Fireworks AI.
- DeepInfra.
- Hugging Face Inference Providers.
- Replicate.
- Baseten.
- RunPod.
- Modal.
- Hyperbolic.
- Novita AI.
- Nebius AI Studio.
- Lambda AI.
- SambaNova.
- NVIDIA NIM.
- CoreWeave.
- Scaleway.
- OVHcloud AI Endpoints.
- Cloudflare Workers AI.
- Featherless AI.
- FriendliAI.
- GMI Cloud.
- Crusoe.
- Chutes.
- Inference APIs.
- AI/ML API.
- ZeroGPU.

### C. Gateways, agregadores e roteadores

Integre ou prepare suporte para:

- OpenRouter.
- LiteLLM Proxy.
- Vercel AI Gateway.
- Helicone.
- CometAPI.
- Eden AI.
- Poe, quando compatível com sua API oficial.
- NanoGPT.
- Hostinger AI Router.
- Outros gateways compatíveis com APIs documentadas.

Esses serviços permitem acessar diferentes modelos através de uma única camada.

O AORYU deverá distinguir entre:

- Provedor original.
- Agregador.
- Gateway.
- Modelo original.
- Modelo disponibilizado por um gateway.
- Endpoint específico.
- Região.
- Variante ou quantização.

Não apresente o agregador como se fosse o fabricante do modelo.

### D. Provedores especializados e multimodais

Prepare suporte independente para serviços de:

**Imagens:**

- Black Forest Labs.
- Stability AI.
- Recraft.
- fal.ai.
- Replicate.
- Outros serviços compatíveis.

**Áudio e voz:**

- ElevenLabs.
- Deepgram.
- AssemblyAI.
- Soniox.
- NVIDIA Riva.
- Outros serviços compatíveis.

**Embeddings e reranking:**

- Voyage AI.
- Jina AI.
- Cohere.
- Outros provedores especializados.

**Vídeo:**

- Runway.
- fal.ai.
- Replicate.
- Outros provedores documentados.

Cada modalidade deverá possuir seu próprio sistema de capacidades, endpoints e contratos.

Não presuma que todo provedor de texto possui suporte a imagem, vídeo ou áudio.

### E. Runtimes locais e self-hosted

Integre:

- llama.cpp.
- Ollama.
- Strata.
- LM Studio.
- vLLM.
- SGLang.
- LocalAI.
- Jan.
- llamafile.
- Docker Model Runner.
- Lemonade.
- NVIDIA Triton.
- NVIDIA NIM.
- Xinference.
- Hugging Face TGI.
- TensorRT-LLM.
- MLX, em plataformas compatíveis.
- ONNX Runtime GenAI.
- OpenVINO, quando aplicável.

Permita detectar automaticamente serviços locais.

### F. Provedores adicionais

O sistema deverá manter uma lista extensível para fornecedores regionais, novos gateways, serviços empresariais e novos runtimes que apareçam no futuro.

Não limite a implementação aos exemplos deste documento.

**Essas listas são uma base inicial de cobertura, não uma declaração de que todos já possuem adaptadores implementados.**

---

# 7. DESCOBERTA AUTOMÁTICA DE PROVEDORES

Crie um sistema chamado:

**AORYU PROVIDER DISCOVERY ENGINE**

Sua responsabilidade será identificar provedores conhecidos, manter o catálogo atualizado e facilitar a incorporação de integrações novas.

## 7.1. Fontes de descoberta

Utilize fontes públicas e documentadas, incluindo:

- https://models.dev/
- https://models.dev/api.json?type=all
- https://models.dev/models.json?type=all
- https://models.dev/catalog.json?type=all
- https://docs.litellm.ai/docs/providers
- https://github.com/BerriAI/litellm
- https://openrouter.ai/docs
- https://github.com/anomalyco/opencode
- Documentação oficial de cada provedor.

Utilize essas fontes como referências complementares.

Não dependa exclusivamente de um agregador para decidir se um serviço está funcionando.

O catálogo externo pode informar que um provedor existe, mas somente uma conexão verificada poderá confirmar a conta e a disponibilidade real.

## 7.2. Registro central

Crie um registro central de provedores.

Cada provedor deverá possuir:

```text
Provider ID
Nome
Descrição
Categoria
Website
Documentação
Documentação da API
Endpoint padrão
Protocolos suportados
Métodos de autenticação
Regiões
Modalidades
Capacidades
Modelo de descoberta
Status de integração
Versão do adaptador
Data da última verificação
Licença do adaptador
```

## 7.3. Sincronização

Implemente:

- Atualização manual.
- Atualização automática.
- Cache local.
- Atualização incremental.
- Registro da origem dos dados.
- Histórico das atualizações.
- Verificação de validade.
- Detecção de provedores descontinuados.
- Identificação de endpoints alterados.
- Identificação de novos modelos.
- Identificação de modelos removidos.
- Detecção de mudanças de preços.

Nunca apague automaticamente uma configuração ou credencial porque um catálogo externo foi atualizado.

## 7.4. Providers personalizados

O usuário deverá poder adicionar um provedor que ainda não exista no catálogo.

Exemplo:

```powershell
aoryu providers add custom
```

O sistema deverá solicitar:

- Nome.
- Identificador.
- URL base.
- Protocolo.
- Método de autenticação.
- API key.
- Endpoint de modelos, caso exista.
- Nome do modelo.
- Headers customizados.
- Região, se aplicável.

Permita definir configurações avançadas sem exigir alteração no código-fonte.

---

# 8. MULTIPLE API PROTOCOL ENGINE

Não quero que o AORYU suporte somente API OpenAI-compatible.

Implemente uma camada de protocolos capaz de integrar diferentes formatos de API.

## 8.1. Protocolos prioritários

### OpenAI API

Suportar, conforme cada provedor:

- Chat Completions.
- Responses API.
- Streaming.
- Tool calling.
- JSON mode.
- Structured Outputs.
- Embeddings.
- Image generation.
- Image editing.
- Audio.
- Transcription.
- Speech.
- Realtime.
- Files.
- Batch.
- Token counting.
- Model listing.

### Anthropic API

Suportar:

- Messages API.
- Streaming.
- Tool use.
- System prompts.
- Thinking, quando disponível.
- Imagens.
- PDF, quando disponível.
- Token counting.
- Context management.
- Recursos adicionais oficialmente suportados.

### Google Gemini API

Suportar:

- GenerateContent.
- StreamGenerateContent.
- Multimodal input.
- Function calling.
- Structured output.
- Token counting.
- Embeddings.
- Image generation, quando disponível.
- Audio e vídeo, conforme modelo.
- Recursos de arquivos e cache, conforme API.

### APIs de nuvem

Criar integrações nativas quando necessário para:

- AWS Bedrock.
- Azure OpenAI.
- Azure AI Foundry.
- Vertex AI.
- Google Cloud.
- Outros serviços empresariais.

Não force o uso de uma implementação genérica quando o serviço exigir autenticação, assinatura, regiões ou formatos específicos.

### APIs compatíveis

Suportar:

- OpenAI-compatible.
- Anthropic-compatible.
- Gemini-compatible, quando comprovado.
- HTTP customizado.
- WebSocket quando necessário.
- SSE.
- Streaming HTTP.

## 8.2. Princípio de normalização

Internamente, crie estruturas normalizadas para mensagens e operações.

Entretanto, preserve os recursos exclusivos de cada fornecedor.

Não remova silenciosamente parâmetros específicos.

O usuário deverá conseguir utilizar recursos nativos da API quando o adaptador oferecer suporte.

Exemplo conceitual:

```rust
pub struct ProviderConfig {
    pub id: String,
    pub provider_id: String,
    pub account_id: Option<String>,
    pub protocol: ApiProtocol,
    pub base_url: Option<String>,
    pub region: Option<String>,
    pub credential_ref: Option<String>,
    pub custom_headers: std::collections::HashMap<String, String>,
}

pub enum ApiProtocol {
    OpenAI,
    Anthropic,
    Gemini,
    AwsBedrock,
    AzureOpenAI,
    VertexAI,
    CustomHttp,
    LocalRuntime,
}
```

Adapte o código à arquitetura final.

Não misture configuração, autenticação, inferência e descoberta em uma única classe.

---

# 9. SISTEMA DE ADAPTADORES DE PROVEDORES

Cada provedor deverá implementar um contrato comum.

Exemplo conceitual:

```rust
#[async_trait::async_trait]
pub trait ProviderAdapter: Send + Sync {
    fn descriptor(&self) -> ProviderDescriptor;

    async fn validate_connection(
        &self,
        context: &ProviderContext,
    ) -> Result<ConnectionReport>;

    async fn discover_models(
        &self,
        context: &ProviderContext,
    ) -> Result<ModelCatalogResult>;

    async fn execute(
        &self,
        request: ProviderRequest,
        context: &ProviderContext,
    ) -> Result<ProviderResponse>;

    async fn health_check(
        &self,
        context: &ProviderContext,
    ) -> Result<ProviderHealth>;
}
```

Esse contrato é ilustrativo.

A implementação deverá separar as funcionalidades especializadas por capacidades, evitando uma interface monolítica cheia de métodos não suportados.

Crie interfaces especializadas para:

- TextGeneration.
- ChatCompletion.
- Responses.
- Streaming.
- ToolCalling.
- Embeddings.
- ImageGeneration.
- ImageEditing.
- Vision.
- SpeechToText.
- TextToSpeech.
- RealtimeAudio.
- VideoGeneration.
- Reranking.
- Moderation.
- TokenCounting.
- FileOperations.
- BatchOperations.

O adaptador deverá anunciar somente aquilo que realmente implementa.

Se um provedor não oferecer uma operação, retorne um erro explícito de capacidade não suportada.

Nunca simule um endpoint inexistente.

## 9.1. Isolamento

Um erro em um provedor não poderá derrubar os demais.

Um adaptador deverá ter:

- Timeouts.
- Retry configurável.
- Backoff exponencial.
- Circuit breaker.
- Controle de concorrência.
- Limites de requisições.
- Cancelamento.
- Telemetria.
- Tratamento de erros específicos.

---

# 10. CREDENCIAL MANAGER — GERENCIAMENTO DE API KEYS E CONTAS

Crie um sistema profissional de credenciais.

Quero poder adicionar várias contas do mesmo provedor.

Exemplo:

```text
OpenAI
├── Conta pessoal
├── Conta de desenvolvimento
└── Conta empresarial

Anthropic
├── Conta principal
└── Conta secundária

OpenRouter
├── Conta principal
└── Conta experimental
```

Cada configuração deverá manter sua própria identidade.

## 10.1. Métodos de autenticação

Suporte, quando oficialmente oferecido:

- API Key.
- Bearer Token.
- OAuth 2.0.
- OAuth com PKCE.
- Service Account.
- Credenciais de nuvem.
- AWS Signature Version 4.
- Microsoft Entra ID.
- Google Application Default Credentials.
- Variáveis de ambiente.
- Headers personalizados.
- Credenciais locais.
- Certificados, quando exigidos.

Não implemente autenticação proprietária com engenharia reversa, extração de cookies ou contorno de mecanismos de assinatura.

Utilize as interfaces oficiais.

## 10.2. Segurança das credenciais

No Windows:

- Avalie Windows Credential Manager.
- Avalie DPAPI.
- Implemente armazenamento protegido.
- Separe configurações de segredos.
- Não grave API keys em texto puro.
- Não exponha chaves na TUI.
- Não inclua segredos em logs.
- Não inclua credenciais em exportações.
- Não exponha credenciais a agentes sem autorização.
- Permita revogar e substituir chaves.

As credenciais deverão ser acessadas por referências internas, não copiadas livremente entre componentes.

## 10.3. Conexões

Cada conta deverá apresentar:

```text
Provider: OpenAI
Account: Main
Status: Connected
Authentication: API Key
Last Check: Timestamp
Latency: Measured
Available Models: Count
Last Error: None
```

Status possíveis:

- Connected.
- Not Configured.
- Authentication Required.
- Invalid Credentials.
- Rate Limited.
- Network Error.
- Service Unavailable.
- Unsupported Endpoint.
- Unknown.

Implemente o botão/comando de teste de conexão.

---

# 11. MODEL CATALOG — CATÁLOGO UNIVERSAL DE MODELOS

Este módulo deverá ser independente dos adaptadores individuais.

Nome:

**AORYU MODEL CATALOG ENGINE**

O objetivo é descobrir, organizar, comparar e exibir modelos de múltiplos provedores.

## 11.1. Descoberta de modelos

Quando uma conta for conectada:

1. Identifique o método de descoberta suportado.
2. Consulte o endpoint real de listagem, quando existir.
3. Recupere os modelos permitidos para aquela credencial, quando possível.
4. Consulte a documentação e o catálogo complementar.
5. Normalize os metadados.
6. Registre a origem.
7. Apresente os modelos disponíveis ao usuário.

Não presuma que todo provedor disponibiliza um endpoint público de listagem.

Alguns serviços utilizam modelos fixos, deployments, permissões por organização ou identificadores definidos pelo usuário.

Nesses casos, permita cadastro manual e utilize o catálogo externo somente como referência.

**Não confunda modelos documentados publicamente com modelos realmente acessíveis pela conta conectada.**

## 11.2. Fontes de descoberta

Integre:

### Models.dev

Utilize os dados de:

```text
/api.json?type=all
/models.json?type=all
/catalog.json?type=all
```

A fonte poderá fornecer metadados, identificadores, capacidades, preços, contextos e informações de provedores.

### OpenRouter

Utilize:

```text
GET /api/v1/models
GET /api/v1/models/user
GET /api/v1/model/{author}/{slug}
GET /api/v1/models/{author}/{slug}/endpoints
```

Permita filtros, pesquisa e análise dos endpoints disponíveis.

### Catálogos de provedores

Consulte as APIs oficiais dos próprios provedores.

### LiteLLM

Use o diretório de integrações e seus metadados como uma referência adicional para ampliar a compatibilidade.

Não adote uma única fonte externa como verdade absoluta.

## 11.3. Informações de cada modelo

Armazene todos os metadados disponíveis:

| Campo | Descrição |
|---|---|
| ID | Identificador original |
| Canonical ID | Identificador normalizado |
| Nome | Nome para exibição |
| Provedor | Empresa ou serviço |
| Criador | Laboratório responsável |
| Família | Família do modelo |
| Versão | Versão |
| Tipo | Chat, embeddings, imagem etc. |
| Modalidades de entrada | Texto, imagem, áudio, vídeo |
| Modalidades de saída | Texto, imagem, áudio, vídeo |
| Context Window | Limite de contexto |
| Max Output Tokens | Saída máxima |
| Reasoning | Suporte a raciocínio declarado |
| Tool Calling | Suporte a ferramentas |
| Structured Output | Saída estruturada |
| JSON Mode | Modo JSON |
| Vision | Visão |
| Streaming | Streaming |
| Embeddings | Vetores |
| Quantização | Quando informada |
| Preço de entrada | Custo conhecido |
| Preço de saída | Custo conhecido |
| Cache de entrada | Preço de leitura/escrita quando disponível |
| Limite RPM | Requisições por minuto |
| Limite TPM | Tokens por minuto |
| Disponibilidade | Estado conhecido |
| Data de atualização | Atualização dos metadados |
| Região | Região do serviço |
| Deployment | Deployment quando aplicável |
| Fonte | Origem dos dados |

Não invente informações ausentes.

Utilize estados como:

- Known.
- Unknown.
- Not Applicable.
- Provider Reported.
- Community Reported.
- User Configured.

## 11.4. Organização do catálogo

Organize por:

- Provedor.
- Família.
- Modalidade.
- Tipo de modelo.
- Modelo local/remoto.
- Contexto.
- Preço.
- Capacidades.
- Região.
- Disponibilidade.

Exemplo:

```text
MODELS
│
├── OPENAI
│   ├── Model A
│   ├── Model B
│   └── Model C
│
├── ANTHROPIC
│   ├── Model A
│   └── Model B
│
├── GOOGLE
│   ├── Gemini Model A
│   └── Gemini Model B
│
├── OPENROUTER
│   ├── Provider Model A
│   └── Provider Model B
│
└── LOCAL
    ├── llama.cpp
    ├── Ollama
    ├── Strata
    └── LM Studio
```

Os nomes acima são ilustrativos.

## 11.5. Pesquisa e filtros

Crie uma ferramenta de busca universal.

Exemplos:

```powershell
aoryu models search qwen
aoryu models search claude
aoryu models search deepseek
aoryu models search gemini
aoryu models search --provider openrouter
aoryu models search --vision
aoryu models search --tools
aoryu models search --context-min 128000
aoryu models search --local
aoryu models search --free
aoryu models search --max-price 1.00
```

Os valores de preço deverão possuir unidade explícita.

## 11.6. Interface de seleção

Na TUI, crie uma tela profissional com:

- Provedores conectados.
- Modelos disponíveis.
- Busca.
- Filtros.
- Informações técnicas.
- Preços.
- Contexto.
- Modalidades.
- Status da conexão.
- Modelos favoritos.
- Modelos usados recentemente.

Permita comparar modelos lado a lado.

## 11.7. Atualização

Implemente:

```powershell
aoryu catalog refresh
aoryu catalog refresh --provider openai
aoryu catalog refresh --all
aoryu models list
aoryu models inspect <model-id>
aoryu models compare <model-a> <model-b>
```

O usuário deverá saber quando os metadados foram atualizados.

Não faça downloads integrais desnecessários a cada inicialização.

Implemente cache e consultas incrementais sempre que suportados.

---

# 12. API GATEWAY E MODEL ROUTER

Crie um sistema intermediário para executar solicitações nos provedores.

Não faça com que cada agente tenha sua própria implementação de HTTP.

Todos os agentes deverão acessar modelos por meio de uma interface comum.

## 12.1. Funções

- Escolha de provedor.
- Escolha de conta.
- Escolha de modelo.
- Adaptação do protocolo.
- Streaming.
- Normalização de erros.
- Gerenciamento de tokens.
- Retry.
- Timeout.
- Fallback.
- Balanceamento, quando apropriado.
- Monitoramento de uso.
- Cálculo de custos.
- Controle de orçamento.

## 12.2. Roteamento inteligente

Implemente políticas:

- Cheapest Available.
- Lowest Latency.
- Highest Context.
- Best Coding.
- Best Reasoning.
- Local First.
- Cloud First.
- Privacy First.
- Specific Provider.
- Manual Selection.

O usuário deverá poder estabelecer regras.

Exemplo:

```text
Código:
Primary: Provider A / Model X
Fallback: Local / Qwen

Análise:
Primary: Provider B / Model Y
Fallback: Provider A / Model Z

Documentação:
Primary: Local Model

Imagens:
Primary: Image Provider
```

## 12.3. Fallback

Se um provedor apresentar erro:

1. Identifique a natureza da falha.
2. Verifique se é recuperável.
3. Respeite os limites de tentativas.
4. Consulte as alternativas autorizadas.
5. Verifique a compatibilidade das capacidades.
6. Informe o usuário sobre a troca.
7. Registre a operação.

Nunca troque silenciosamente de provedor quando isso puder alterar privacidade, custo ou comportamento relevante.

## 12.4. Custos e utilização

Quando houver informações confiáveis, registre:

- Tokens de entrada.
- Tokens de saída.
- Tokens de raciocínio reportados.
- Tokens em cache.
- Custo estimado.
- Custo reportado.
- Número de chamadas.
- Latência.
- Limites.
- Falhas.
- Provedor.
- Conta.
- Modelo.

Diferencie custo calculado localmente de custo faturado pelo provedor.

Não prometa valores exatos quando o fornecedor não divulgar informações suficientes.

---

# 13. PERFIS DE MODELOS E CONFIGURAÇÃO POR AGENTE

Cada agente deverá utilizar um modelo configurável.

Exemplo:

```text
Master Orchestrator:
Provider: OpenRouter
Model: selected reasoning model

Architect:
Provider: Anthropic
Model: selected architecture model

Developer:
Provider: Local llama.cpp
Model: selected coding model

Researcher:
Provider: Google
Model: selected research model

Tester:
Provider: Local runtime
Model: selected lightweight model
```

A configuração deverá permitir diferentes provedores para diferentes agentes.

Também deverá permitir compartilhar a mesma conta entre agentes, respeitando seus limites de utilização.

Crie perfis:

- High Reasoning.
- Fast Coding.
- Local Development.
- Multimodal.
- Low Cost.
- Privacy First.
- Research.
- General Purpose.

O usuário deverá conseguir criar perfis próprios.

---

# 14. MODEL MANAGER — MOTOR DE IA LOCAL

Construa um gerenciador profissional para modelos locais.

Não desenvolva uma inferência do zero.

Integre engines já existentes.

## 14.1. Backends

Priorize:

- llama.cpp.
- Ollama.
- Strata.
- LM Studio.
- vLLM.
- SGLang.
- LocalAI.
- Outros runtimes documentados.

O Strata deverá possuir um adaptador próprio baseado na API, protocolo, CLI e capacidades efetivamente disponíveis na versão instalada.

Não invente endpoints.

## 14.2. Descoberta

O sistema deverá:

- Detectar runtimes instalados.
- Detectar serviços ativos.
- Identificar portas.
- Consultar versões.
- Listar modelos.
- Procurar diretórios configurados.
- Reconhecer formatos suportados.
- Consultar tamanhos.
- Consultar quantização quando possível.
- Verificar compatibilidade.
- Monitorar saúde.

Permita configurar diretórios de modelos.

Não faça varreduras indiscriminadas dos discos.

## 14.3. Carregamento

Implemente:

```powershell
aoryu models load <model>
aoryu models load <model> --foreground
aoryu models load <model> --background
aoryu models unload <model>
aoryu models restart <model>
aoryu models status
aoryu models stop-all
```

O carregamento deverá:

- Mostrar progresso quando disponível.
- Registrar o PID.
- Identificar o runtime.
- Registrar porta e endpoint.
- Detectar processos duplicados.
- Gerenciar recursos.
- Controlar encerramento.
- Registrar logs.
- Permitir recuperação.

## 14.4. Execução em segundo plano

O usuário deverá poder iniciar um modelo e fechar a TUI sem encerrar o runtime.

Implemente um daemon controlado pelo usuário.

O daemon deverá:

- Iniciar processos.
- Monitorar processos.
- Consultar saúde.
- Registrar logs.
- Reiniciar quando autorizado.
- Encerrar corretamente.
- Evitar órfãos.
- Recuperar estado após reinicialização.
- Exibir diagnósticos.

Não instale serviços do Windows automaticamente.

## 14.5. Recursos

Monitorar:

- RAM.
- VRAM.
- CPU.
- GPU.
- Temperatura quando disponível.
- Uso de disco.
- Consumo por runtime.
- Processos ativos.

Estime a viabilidade de carregar modelos antes de iniciar o processo.

Considere o computador de desenvolvimento:

```text
Windows 11
RTX 3060 OC — 12 GB VRAM
Ryzen 5 5600G
RAM — 24 GB
```

Não presuma que a totalidade da VRAM está disponível.

## 14.6. Parâmetros

Quando suportados:

- Context.
- Batch size.
- GPU layers.
- Threads.
- Flash Attention.
- Offload.
- Quantização.
- Sampling.
- KV cache.
- Tensor split.
- Port.
- Memory mapping.

Não exiba configurações incompatíveis com o runtime.

---

# 15. SISTEMA DE AGENTES

Construa uma arquitetura multiagente.

Implemente dez agentes iniciais.

| Agente | Responsabilidade |
|---|---|
| Master Orchestrator | Coordenação |
| Architect | Arquitetura |
| Developer | Implementação |
| Code Reviewer | Revisão |
| Debugger | Diagnóstico |
| Researcher | Pesquisa |
| Tester | Testes |
| Optimizer | Desempenho |
| Documentation Agent | Documentação |
| Security Agent | Segurança |

Cada agente possuirá:

- Identificador.
- Nome.
- Função.
- Prompt de sistema.
- Modelo.
- Provedor.
- Conta autorizada.
- Ferramentas.
- Limites.
- Permissões.
- Contexto.
- Estado.
- Histórico.
- Resultados.

## 15.1. Coordenação

Implemente:

- Delegação.
- Paralelismo.
- Dependências.
- Filas.
- Comunicação.
- Compartilhamento de resultados.
- Cancelamento.
- Retomada.
- Controle de custos.
- Controle de contexto.

Agentes não poderão editar simultaneamente os mesmos arquivos sem isolamento ou coordenação.

Considere Git Worktree.

## 15.2. Seleção de modelo

O orquestrador deverá conseguir escolher o modelo apropriado para cada subtarefa.

Exemplo:

- Arquitetura complexa: modelo com bom raciocínio.
- Pesquisa: modelo com ferramentas e contexto adequado.
- Edição simples: modelo local econômico.
- Revisão: modelo especializado em código.
- Multimodal: modelo com suporte de imagem ou áudio.

A decisão deverá respeitar políticas definidas pelo usuário.

---

# 16. CODING AGENT

Implemente um verdadeiro agente de programação.

Deverá conseguir:

- Abrir projetos.
- Mapear estrutura.
- Ler código.
- Pesquisar arquivos.
- Pesquisar símbolos.
- Entender dependências.
- Identificar arquitetura.
- Planejar alterações.
- Criar arquivos.
- Editar arquivos.
- Aplicar patches.
- Executar comandos.
- Compilar.
- Testar.
- Corrigir.
- Analisar logs.
- Revisar modificações.

## 16.1. Modos

**Plan Mode:** análise e planejamento.

**Build Mode:** implementação.

**Debug Mode:** diagnóstico e correção.

**Review Mode:** revisão sem modificações.

**Research Mode:** pesquisa de tecnologias e documentação.

## 16.2. Gestão de alterações

Implemente:

- Diffs.
- Checkpoints.
- Undo.
- Redo.
- Git.
- Histórico.
- Restauração.
- Aprovação.
- Registro de arquivos modificados.

Não sobrescreva arquivos do usuário silenciosamente.

---

# 17. FERRAMENTAS E MCP

Crie uma Tool Engine extensível.

Ferramentas iniciais:

- Filesystem.
- Search.
- Git.
- Terminal.
- Compiler.
- Build.
- Testing.
- Logs.
- HTTP.
- Process Manager.
- System Monitor.
- Documentation Search.

Implemente MCP quando tecnicamente viável.

Permita que cada ferramenta declare:

- Nome.
- Descrição.
- Parâmetros.
- Esquema.
- Permissões.
- Limites.
- Timeout.
- Resultado.

Crie uma interface para ativar e desativar ferramentas.

Ferramentas destrutivas deverão exigir confirmação.

---

# 18. MEMÓRIA E CONTEXTO

Crie um Memory Engine.

Deverá armazenar:

- Histórico.
- Sessões.
- Resumos.
- Contexto de projeto.
- Arquivos relevantes.
- Decisões técnicas.
- Resultados.
- Tarefas pendentes.
- Estado dos agentes.

Implemente compactação de contexto.

O gerenciador deverá consultar o limite real do modelo selecionado.

Não trate todos os modelos como se tivessem o mesmo contexto.

Permita retomar tarefas após fechar o programa ou reiniciar o computador.

---

# 19. DAEMON E API LOCAL

Crie um serviço local para coordenar os componentes.

Responsabilidades:

- Provider Hub.
- Model Manager.
- Agent Engine.
- Sessions.
- Tasks.
- Processes.
- Logs.
- Monitoring.
- Events.

Implemente uma API HTTP local e IPC quando necessário.

Por padrão:

```text
Host: 127.0.0.1
```

Não exponha o serviço à rede externa automaticamente.

Implemente autenticação e controle de acesso quando apropriado.

---

# 20. PROVIDER HUB — INTERFACE E EXPERIÊNCIA DE USO

Crie uma tela dedicada chamada:

**PROVIDER CONTROL CENTER**

A interface deverá possuir:

### Visão geral

```text
PROVIDER CONTROL CENTER

Connected Providers: 08
Configured Accounts: 11
Available Models: 243
Active Requests: 02
Failed Connections: 01

[Search Provider...]

CATEGORIES
- Model Providers
- Cloud Platforms
- AI Gateways
- Inference Providers
- Local Runtimes
- Image Providers
- Audio Providers
- Video Providers
- Embeddings & Reranking
- Custom Endpoints
```

Os números deverão vir dos dados reais.

### Detalhes do provedor

Ao abrir um provedor, mostrar:

- Nome.
- Logotipo.
- Descrição.
- Documentação oficial.
- Website.
- Status.
- Contas configuradas.
- Autenticação.
- Endpoints.
- Região.
- Modelos.
- Capacidades.
- Limites conhecidos.
- Custos conhecidos.
- Última sincronização.

### Contas

Permitir:

- Nova conta.
- Testar.
- Editar.
- Desconectar.
- Remover.
- Definir conta padrão.
- Definir região.
- Configurar endpoint.
- Alternar credenciais.

### Model browser

Ao abrir os modelos:

- Mostrar lista.
- Buscar.
- Filtrar.
- Ordenar.
- Comparar.
- Favoritar.
- Consultar capacidades.
- Consultar preços.
- Consultar contexto.
- Selecionar modelo padrão.

### Test console

Crie uma área de diagnóstico que permita:

- Fazer requisição de teste.
- Escolher endpoint.
- Enviar prompt de teste.
- Verificar latência.
- Visualizar streaming.
- Verificar tool calling.
- Conferir respostas estruturadas.
- Inspecionar erros sanitizados.

Não exponha API keys no console.

---

# 21. CONFIGURAÇÃO

Use TOML ou outro formato adequado.

Exemplo conceitual:

```toml
[application]
name = "Aoryu AI"
language = "pt-BR"
theme = "blue-dragon"

[interface]
animations = true
reduced_motion = false
show_system_monitor = true

[daemon]
enabled = true
host = "127.0.0.1"
port = 8089

[provider_catalog]
enabled = true
refresh_interval_hours = 24
cache_enabled = true
sources = [
    "models.dev",
    "litellm",
    "openrouter"
]

[routing]
default_strategy = "manual"
allow_fallback = true
require_confirmation_for_provider_switch = true

[agents]
max_concurrent = 3
approval_required = true

[models]
default_provider = ""
default_model = ""
auto_unload_previous = true
resource_profile = "balanced"

[security]
workspace_restriction = true
allow_external_network = false
require_approval_for_destructive_tools = true
```

Exemplo de instâncias configuráveis:

```toml
[[providers.instances]]
id = "openai-main"
provider = "openai"
account_name = "Main"
credential_ref = "credential:openai-main"
enabled = true

[[providers.instances]]
id = "openrouter-personal"
provider = "openrouter"
account_name = "Personal"
credential_ref = "credential:openrouter-personal"
enabled = true

[[providers.instances]]
id = "local-llama"
provider = "llama-cpp"
account_name = "Local RTX"
base_url = "http://127.0.0.1:8081/v1"
enabled = true

[[providers.instances]]
id = "custom-endpoint"
provider = "custom-openai-compatible"
account_name = "My Server"
base_url = "http://127.0.0.1:9000/v1"
credential_ref = "credential:custom-server"
enabled = true
```

As credenciais reais devem ser armazenadas fora desse arquivo, em armazenamento protegido.

O formato deverá suportar múltiplas contas e múltiplas configurações por provedor.

---

# 22. COMANDOS CLI

Implemente uma interface consistente.

## Sistema

```powershell
aoryu
aoryu init
aoryu doctor
aoryu status
aoryu config
aoryu logs
```

## Provedores

```powershell
aoryu providers list
aoryu providers list --connected
aoryu providers catalog
aoryu providers search <query>
aoryu providers add <provider>
aoryu providers add custom
aoryu providers connect <provider>
aoryu providers test <provider>
aoryu providers refresh
aoryu providers info <provider>
aoryu providers status
aoryu providers disconnect <provider>
aoryu providers remove <provider>
```

## Contas

```powershell
aoryu accounts list
aoryu accounts add <provider>
aoryu accounts test <account>
aoryu accounts set-default <account>
aoryu accounts remove <account>
```

## Modelos

```powershell
aoryu models list
aoryu models search <query>
aoryu models scan
aoryu models refresh
aoryu models inspect <model>
aoryu models compare <model-a> <model-b>
aoryu models use <model>
aoryu models status
aoryu models load <model>
aoryu models unload <model>
```

## Catálogo

```powershell
aoryu catalog refresh
aoryu catalog refresh --all
aoryu catalog refresh --provider <provider>
aoryu catalog search <query>
aoryu catalog stats
```

## Agentes

```powershell
aoryu agent list
aoryu agent create
aoryu agent run
aoryu agent stop
aoryu agent status
```

## Daemon

```powershell
aoryu daemon start
aoryu daemon stop
aoryu daemon restart
aoryu daemon status
```

Todos os comandos deverão possuir documentação, validação e mensagens de erro úteis.

---

# 23. REUTILIZAÇÃO DE PROJETOS EXISTENTES

Não reinvente tudo.

Pesquise os projetos:

```text
OpenCode:
https://github.com/anomalyco/opencode

OpenClaw:
https://github.com/openclaw/openclaw

LiteLLM:
https://github.com/BerriAI/litellm

Models.dev:
https://models.dev/

llama.cpp:
https://github.com/ggml-org/llama.cpp

Ollama:
https://github.com/ollama/ollama

Ratatui:
https://github.com/ratatui/ratatui

OpenRouter:
https://openrouter.ai/docs
```

Analise cuidadosamente:

- Provider adapters.
- Protocolos.
- Catálogos.
- Model discovery.
- Autenticação.
- Streaming.
- Sistemas de agentes.
- Ferramentas.
- Gerenciamento de contexto.
- Sessões.
- TUI.
- Processos.
- Plugins.

## 23.1. Regras

Antes de reutilizar código:

1. Leia a licença.
2. Avalie a compatibilidade.
3. Confira dependências.
4. Verifique licenças transitivas.
5. Registre procedência.
6. Preserve atribuições.
7. Documente alterações.

Não copie indiscriminadamente implementações de vários projetos.

Não assuma que um projeto pode ser incorporado sem restrições.

Considere integração através de APIs e protocolos quando reutilizar o código não for adequado.

Não dependa de um único projeto externo para todo o AORYU.

---

# 24. SISTEMA DE PLUGINS

O usuário deverá conseguir ampliar o sistema.

Crie um plugin manifest.

Exemplo:

```toml
[plugin]
id = "custom-provider"
name = "Custom AI Provider"
version = "1.0.0"
kind = "provider"

[capabilities]
model_discovery = true
chat = true
streaming = true
tools = false

[permissions]
network = true
filesystem = false
process_execution = false
```

Permita:

- Plugins de provedores.
- Plugins de modelos.
- Plugins de ferramentas.
- Plugins de agentes.
- Plugins de interface.

Dê preferência a WASM/WASI ou processos isolados para plugins externos.

Não dependa de ABI dinâmica instável entre bibliotecas Rust.

Implemente versionamento, permissões, validação e isolamento.

---

# 25. SEGURANÇA

Segurança desde o início.

Implemente:

- Proteção de API keys.
- Isolamento de ferramentas.
- Workspace sandbox.
- Proteção contra path traversal.
- Proteção contra command injection.
- Aprovação de comandos perigosos.
- Sanitização de logs.
- Limites de recursos.
- Controle de plugins.
- Timeout.
- Cancelamento.
- Autenticação local.
- Política de acesso à rede.
- Auditoria de atividades.

O agente deverá respeitar políticas de privacidade e permissões para cada provedor.

Não envie automaticamente dados locais para serviços externos.

Antes de utilizar modelos remotos, considere o perfil de privacidade e as regras do usuário.

---

# 26. MONITORAMENTO E OBSERVABILIDADE

Crie um painel de monitoramento.

Exibir:

- CPU.
- RAM.
- VRAM.
- GPU.
- Processos.
- Modelos carregados.
- Provedores ativos.
- Requisições.
- Latência.
- Tokens.
- Custos estimados.
- Erros.
- Taxas de falha.
- Agentes em execução.
- Fila de tarefas.

Cada requisição deverá ter um identificador de rastreamento.

Permita consultar o fluxo:

```text
AGENT
  |
  v
MODEL ROUTER
  |
  v
PROVIDER
  |
  v
API REQUEST
  |
  v
MODEL RESPONSE
  |
  v
TOOL EXECUTION
  |
  v
FINAL RESULT
```

Os logs deverão ser estruturados.

---

# 27. ARQUITETURA DE DIRETÓRIOS

Utilize uma estrutura organizada como:

```text
aoryu/
│
├── Cargo.toml
├── Cargo.lock
├── README.md
├── LICENSE
│
├── docs/
│   ├── architecture.md
│   ├── roadmap.md
│   ├── provider-system.md
│   ├── model-catalog.md
│   ├── api-protocols.md
│   ├── accounts-and-credentials.md
│   ├── model-routing.md
│   ├── local-runtime.md
│   ├── agents.md
│   ├── tools.md
│   ├── security.md
│   ├── testing.md
│   └── license-audit.md
│
├── crates/
│   ├── aoryu-core/
│   ├── aoryu-cli/
│   ├── aoryu-tui/
│   ├── aoryu-provider-core/
│   ├── aoryu-provider-registry/
│   ├── aoryu-provider-catalog/
│   ├── aoryu-provider-openai/
│   ├── aoryu-provider-anthropic/
│   ├── aoryu-provider-gemini/
│   ├── aoryu-provider-openai-compatible/
│   ├── aoryu-provider-gateway/
│   ├── aoryu-credentials/
│   ├── aoryu-api-gateway/
│   ├── aoryu-model-router/
│   ├── aoryu-model-manager/
│   ├── aoryu-local-runtimes/
│   ├── aoryu-process-manager/
│   ├── aoryu-agent/
│   ├── aoryu-orchestrator/
│   ├── aoryu-tools/
│   ├── aoryu-mcp/
│   ├── aoryu-storage/
│   ├── aoryu-memory/
│   ├── aoryu-daemon/
│   ├── aoryu-security/
│   └── aoryu-plugins/
│
├── provider-registry/
│   ├── official/
│   ├── gateways/
│   ├── local/
│   ├── specialized/
│   └── custom/
│
├── configs/
│   └── default.toml
│
├── assets/
│   ├── dragon/
│   ├── icons/
│   └── animations/
│
├── tests/
│   ├── providers/
│   ├── protocols/
│   ├── catalog/
│   ├── accounts/
│   ├── backends/
│   ├── agents/
│   ├── integration/
│   └── workflows/
│
└── scripts/
    ├── build.ps1
    ├── test.ps1
    └── package.ps1
```

Ajuste a estrutura conforme a implementação real.

Não crie crates vazios apenas para preencher a estrutura.

---

# 28. TESTES OBRIGATÓRIOS

Crie testes unitários e de integração.

## Provider tests

Verificar:

- Cadastro.
- Autenticação.
- Conexão.
- Requisição.
- Streaming.
- Erros.
- Rate limits.
- Timeouts.
- Desconexão.

## Model catalog tests

Verificar:

- Importação.
- Atualização.
- Normalização.
- Filtros.
- Duplicações.
- Model IDs.
- Preços.
- Capacidades.
- Dados ausentes.
- Catálogos desatualizados.

## Protocol tests

Criar testes específicos para OpenAI, Anthropic, Gemini e APIs personalizadas.

Verificar diferenças entre formatos e parâmetros.

## Credential tests

Verificar armazenamento protegido, recuperação, remoção e redaction.

## Agent tests

Verificar delegação, seleção de modelos, uso de ferramentas, cancelamento e recuperação.

## Runtime tests

Verificar carregamento, descarregamento, processos, daemon e logs.

Os testes que dependem de contas reais deverão ser testes opcionais de integração, usando credenciais locais fornecidas pelo usuário.

Não coloque API keys reais em testes, exemplos ou repositórios.

---

# 29. CRITÉRIOS DE ACEITAÇÃO

O AORYU somente poderá ser considerado funcional quando demonstrar os seguintes resultados:

## Provedores

1. O usuário consegue visualizar o catálogo de provedores.
2. O usuário consegue adicionar um provedor.
3. O usuário consegue adicionar várias contas do mesmo provedor.
4. O usuário consegue configurar API keys.
5. As credenciais são armazenadas com proteção.
6. O usuário consegue testar uma conexão.
7. O sistema consegue identificar erros.
8. O usuário consegue remover uma conta.
9. O sistema suporta endpoints personalizados.
10. O usuário consegue conectar ao menos um provedor por protocolo compatível.

## Modelos

11. O sistema consulta catálogos externos.
12. O sistema consulta modelos de provedores conectados quando suportado.
13. O sistema distingue modelos públicos de modelos acessíveis pela conta.
14. Os modelos são exibidos em uma lista.
15. O usuário consegue pesquisar.
16. O usuário consegue filtrar.
17. O usuário consegue consultar capacidades.
18. O usuário consegue comparar modelos.
19. O usuário consegue escolher um modelo padrão.
20. O catálogo consegue atualizar os dados.

## Execução

21. O agente consegue executar requisições reais.
22. O streaming funciona quando suportado.
23. O tool calling funciona quando suportado.
24. Os erros são normalizados.
25. O roteador respeita as capacidades do modelo.
26. O sistema registra utilização.
27. O fallback respeita as políticas.

## Modelos locais

28. O sistema detecta um runtime local.
29. O sistema consegue identificar modelos.
30. O sistema consegue carregar um modelo.
31. O sistema consegue descarregar um modelo.
32. O carregamento em segundo plano funciona.
33. Os processos podem ser consultados.
34. Os logs são persistidos.

## Agentes

35. O agente consegue abrir um projeto.
36. O agente consegue ler arquivos.
37. O agente consegue modificar arquivos autorizados.
38. O agente consegue mostrar diffs.
39. O agente consegue executar testes autorizados.
40. As sessões podem ser recuperadas.

## Interface

41. O dragão possui arte original.
42. A TUI é responsiva.
43. A navegação funciona.
44. O streaming não trava a interface.
45. A interface apresenta informações reais.
46. Os erros são claros.
47. Os comandos CLI funcionam.

---

# 30. ROADMAP DE IMPLEMENTAÇÃO

Não tente criar todos os componentes simultaneamente.

Implemente por fases.

## FASE 1 — FUNDAÇÃO

- Inspecionar o ambiente.
- Examinar o repositório.
- Definir arquitetura.
- Escolher dependências.
- Auditar licenças.
- Criar workspace Rust.
- Criar CLI.
- Criar TUI.
- Criar identidade visual.
- Implementar logs.
- Implementar configurações.

Resultado: aplicativo inicial compilável.

## FASE 2 — PROVIDER HUB CORE

- Criar Provider Registry.
- Criar adaptadores.
- Criar registro de protocolos.
- Criar Credential Manager.
- Criar sistema de múltiplas contas.
- Implementar endpoint personalizado.
- Implementar teste de conexão.
- Implementar catálogo de provedores.
- Criar tela Provider Control Center.

Resultado: infraestrutura capaz de conectar provedores reais.

## FASE 3 — MULTI-PROTOCOL ENGINE

Implementar inicialmente:

- OpenAI.
- Anthropic.
- Gemini.
- OpenAI-compatible.
- Gateways compatíveis.
- Integrações de nuvem prioritárias.

Implementar autenticação, streaming, erros e tool calling, sempre conforme as capacidades de cada API.

Resultado: execução de requisições por vários protocolos.

## FASE 4 — MODEL CATALOG

- Integração Models.dev.
- Integração OpenRouter.
- Referência LiteLLM.
- Descoberta direta.
- Catálogo unificado.
- Busca.
- Filtros.
- Comparação.
- Preços.
- Capacidades.
- Atualização automática.

Resultado: lista dinâmica de modelos.

## FASE 5 — RUNTIME MANAGER

- llama.cpp.
- Ollama.
- Strata.
- LM Studio.
- vLLM.
- Detecção.
- Carregamento.
- Descarregamento.
- Background.
- Daemon.
- Monitoramento.

Resultado: gerenciador operacional de modelos locais.

## FASE 6 — MODEL ROUTER

- Seleção.
- Perfis.
- Fallback.
- Limites.
- Custo.
- Latência.
- Regras.
- Privacidade.

Resultado: camada central de execução de IA.

## FASE 7 — AGENT ENGINE

- Loop do agente.
- Contexto.
- Sessões.
- Ferramentas.
- Streaming.
- Permissões.
- Histórico.

Resultado: agente operacional.

## FASE 8 — CODING AGENT

- Inspeção.
- Planejamento.
- Edição.
- Patches.
- Terminal.
- Git.
- Build.
- Testes.
- Debug.

Resultado: ambiente de programação com IA.

## FASE 9 — MULTI-AGENT

- Orquestrador.
- Dez perfis.
- Delegação.
- Concorrência.
- Comunicação.
- Isolamento.
- Recuperação.

Resultado: sistema de agentes colaborativos.

## FASE 10 — EXPANSÃO

- MCP.
- Plugins.
- Mais provedores.
- Mais protocolos.
- Modalidades adicionais.
- Interface web opcional.
- Distribuição.
- Atualização automática.

Resultado: plataforma preparada para expansão.

---

# 31. INSTRUÇÕES PARA A IA DESENVOLVEDORA

Antes de começar a modificar arquivos, faça uma análise técnica completa.

Identifique:

- Linguagens presentes.
- Compiladores.
- SDKs.
- Dependências.
- Arquivos existentes.
- Arquitetura.
- Compatibilidade com Windows.
- Possibilidades de reutilização.
- Problemas conhecidos.

Crie:

```text
docs/architecture.md
docs/roadmap.md
docs/provider-system.md
docs/model-catalog.md
docs/api-protocols.md
docs/license-audit.md
```

Em seguida, comece a implementação.

Não pare apenas na criação da documentação.

Não tente implementar cinquenta provedores superficiais de uma vez.

Primeiro crie uma infraestrutura sólida de adaptação.

Depois implemente os provedores prioritários e expanda o catálogo continuamente.

Ao adicionar cada provedor:

1. Pesquise sua documentação oficial.
2. Verifique autenticação.
3. Verifique endpoints.
4. Verifique descoberta de modelos.
5. Verifique streaming.
6. Verifique parâmetros.
7. Verifique ferramentas.
8. Verifique modalidades.
9. Verifique erros.
10. Implemente testes.
11. Atualize a documentação.
12. Marque o estado real de compatibilidade.

Não declare um provedor implementado quando existir apenas um nome no catálogo.

Classifique cada integração como:

- Catalog Only.
- Planned.
- Experimental.
- Partial.
- Fully Tested.
- Deprecated.

Quando uma API mudar, faça a atualização do adaptador sem comprometer os demais provedores.

Quando encontrar uma limitação, documente-a e implemente a melhor alternativa possível.

Nunca invente endpoints, autenticações ou capacidades.

Não exiba preços, limites ou contextos sem indicar a origem e a data da informação.

**Implemente em incrementos pequenos, compile, execute os testes e valide o comportamento real.**

---

# 32. RESULTADO FINAL

O AORYU deverá ser uma plataforma completa que combine:

- Uma CLI/TUI com identidade visual própria.
- Um dragão japonês azul animado.
- Um Provider Hub universal.
- Um sistema de gerenciamento de APIs.
- Múltiplas contas por provedor.
- Um catálogo dinâmico de provedores.
- Um catálogo dinâmico de modelos.
- Descoberta automática de modelos.
- Modelos remotos e locais.
- Vários protocolos de APIs.
- Gerenciamento de credenciais.
- API Gateway.
- Model Router.
- Fallback inteligente.
- Contabilização de custos.
- Execução multimodal.
- Gerenciador de runtimes locais.
- Execução em segundo plano.
- Sistema de agentes.
- Coding Agent.
- MCP.
- Plugins.
- Sessões.
- Memória.
- Segurança.
- Monitoramento.
- Persistência.

Não quero que o AORYU fique limitado a uma seleção fixa de modelos.

Quero conseguir adicionar um provedor novo e imediatamente começar a utilizar seus modelos quando a integração e as permissões necessárias estiverem disponíveis.

Quero conseguir trocar de API, trocar de conta, trocar de provedor, alternar entre nuvem e inferência local e definir modelos diferentes para diferentes agentes.

O catálogo deverá continuar evoluindo sem exigir uma reconstrução do projeto.

Não declare superioridade ao OpenCode, OpenClaw ou LiteLLM sem testes comparativos reproduzíveis.

O objetivo é construir uma plataforma independente, modular, extensível e tecnicamente robusta.

**AORYU AI — ONE ENGINE. EVERY MODEL. EVERY PROVIDER. TOTAL CONTROL.**

Construa isso como um produto real de engenharia de software, e não como um protótipo visual.