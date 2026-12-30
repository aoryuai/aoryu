//! AORYU Ops: sistema de testes em massa + ferramentas do sistema/agentes.
//! Módulos: `prompts` (banco >10k), `runner` (execução com limites anti-crash/OOM),
//! `tools` (navegador/busca/apps/spotify/email/linkedin/video/audio via SO),
//! `agents` (cooperativos com autocorreção até concluir),
//! `progbench` (testes de programação avançados com juiz real),
//! `browser` (detecção de navegador/apps + serviços logados: Gmail/YouTube/OneDrive),
//! `skills` (pacote de 20 mil skills), `train` (pipeline de treino de modelos),
//! `overlay` (overlay de controle com cursor nomeado por agente).

pub mod prompts;
pub mod runner;
pub mod tools;
pub mod agents;
pub mod progbench;
pub mod browser;
pub mod skills;
pub mod train;
pub mod overlay;

pub use prompts::{PromptCase, PromptBank, Category, Difficulty, generate_bank, bank_stats};
pub use runner::{TestRunner, RunConfig, CaseResult, RunReport, Status};
pub use tools::{Tool, ToolRegistry, default_registry, ToolResult, ToolError};
pub use agents::{AgentTeam, AgentRole, Task, TaskResult, run_task_with_repair};
pub use progbench::{prog_tasks, run_progbench, ProgReport, ProgResult, ProgTask, ProgStatus};
pub use browser::{detect_browsers, env_report, open_service, EnvReport};
pub use skills::{generate_skills, Skill, SkillPack};
pub use train::{TrainSpec, Modality, validate_dataset, render_train_script, plan_exports, DatasetReport};
pub use overlay::{OverlayState, AgentCursor, render_overlay_html, render_overlay_png};
