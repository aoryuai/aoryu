//! Pacote de skills do Aoryu: catálogo determinístico de 20.000+ skills
//! completas (nome, descrição, gatilhos, passos, ferramentas, exemplos),
//! gerado por domínio × ferramenta × nível × variante — sem rede.
//!
//! Cada skill é um documento estruturado que o agente pode carregar sob
//! demanda (`skill_load`) em vez de inflar o prompt com tudo de uma vez.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub domain: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub steps: Vec<String>,
    pub tools: Vec<String>,
    pub example_prompt: String,
    pub level: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillPack {
    pub version: u32,
    pub total: usize,
    pub skills: Vec<Skill>,
    pub by_domain: BTreeMap<String, usize>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[(self.next() as usize) % items.len()]
    }
}

const LEVELS: &[&str] = &["iniciante", "intermediário", "avançado", "especialista"];

/// Domínios com (nome, ferramentas-base, ações típicas, objetos típicos).
const DOMAINS: &[(&str, &[&str], &[&str], &[&str])] = &[
    (
        "programacao",
        &["editor de código", "terminal", "git", "debugger"],
        &["escrever", "depular", "refatorar", "testar", "documentar", "otimizar"],
        &["funções", "classes", "APIs REST", "testes unitários", "queries SQL", "pipelines CI/CD"],
    ),
    (
        "video",
        &["ffmpeg", "editor de vídeo", "OBS Studio"],
        &["cortar", "concatenar", "comprimir", "legendar", "transcodificar", "extrair áudio de"],
        &["vídeos verticais para Reels/Shorts", "clipes de gameplay", "aulas gravadas", "trailers curtos"],
    ),
    (
        "audio",
        &["gerador TTS", "Whisper", "DAW", "ffmpeg"],
        &["narrar", "transcrever", "mixar", "normalizar", "remover ruído de", "gerar trilha para"],
        &["narrações", "podcasts", "audiolivros", "jingles", "dublagens"],
    ),
    (
        "imagem-design",
        &["gerador de imagem", "Photoshop", "GIMP", "Figma", "Canva"],
        &["criar", "editar", "vetorizar", "recortar", "restaurar", "gerar mockup de"],
        &["logotipos", "thumbnails", "banners", "posts de redes sociais", "ilustrações"],
    ),
    (
        "3d-blender",
        &["Blender", "script Python bpy", "renderizador"],
        &["modelar", "rigar", "animar", "iluminar", "renderizar", "exportar"],
        &["personagens low-poly", "produtos", "ambientes", "animações curtas"],
    ),
    (
        "produtividade",
        &["navegador", "e-mail", "agenda", "planilhas"],
        &["organizar", "agendar", "resumir", "automatizar", "documentar"],
        &["caixas de e-mail", "reuniões", "tarefas diárias", "relatórios"],
    ),
    (
        "dados-ia",
        &["Python", "pandas", "Jupyter", "bibliotecas de ML"],
        &["limpar", "analisar", "treinar", "avaliar", "visualizar"],
        &["datasets", "modelos de classificação", "dashboards", "previsões"],
    ),
    (
        "redes-sociais",
        &["navegador", "agendador de posts", "editor de imagem/vídeo"],
        &["planejar", "criar", "agendar", "publicar", "analisar métricas de"],
        &["posts para LinkedIn", "Reels", "Shorts", "threads"],
    ),
    (
        "treino-modelos",
        &["Aoryu Train", "PyTorch", "GGUF converter"],
        &["preparar dataset de", "fazer SFT/LoRA de", "destilar", "quantizar", "exportar GGUF de"],
        &["modelos de linguagem", "modelos de visão", "modelos de áudio", "modelos 3D/vídeo"],
    ),
    (
        "automacao-sistema",
        &["terminal", "scripts", "agendador de tarefas"],
        &["automatizar", "monitorar", "fazer backup de", "agendar"],
        &["tarefas repetitivas", "backups", "relatórios automáticos", "limpeza de arquivos"],
    ),
];

const OUTPUT_FORMATS: &[&str] = &[
    "passo a passo numerado",
    "comandos prontos para copiar e colar",
    "checklist de verificação final",
    "tabela de parâmetros recomendados",
    "script completo comentado",
    "roteiro com tempos estimados",
];

/// Gera o pacote completo de skills (determinístico, seed fixa).
pub fn generate_skills(target: usize) -> SkillPack {
    let mut rng = Rng(20261229);
    let mut skills: Vec<Skill> = Vec::with_capacity(target + 512);
    let mut by_domain: BTreeMap<String, usize> = BTreeMap::new();
    let mut seq = 0usize;

    'outer: while skills.len() < target {
        for (domain, tools, actions, objects) in DOMAINS {
            for _ in 0..220 {
                if skills.len() >= target {
                    break 'outer;
                }
                seq += 1;
                let action = rng.pick(actions).to_string();
                let object = rng.pick(objects).to_string();
                let level = LEVELS[seq % LEVELS.len()].to_string();
                let fmt = rng.pick(OUTPUT_FORMATS).to_string();
                let variant = seq;

                let name = format!("{action} {object} ({level})");
                let description = format!(
                    "Skill de nível {level} para {action} {object} usando {}. Entrega em formato: {}.",
                    tools.join(", "),
                    fmt
                );
                let triggers = vec![
                    format!("{action} {object}"),
                    object.clone(),
                    format!("como {action} {object}"),
                ];
                let steps = vec![
                    format!("1. Entender o objetivo: {action} {object} (nível {level}, variante {variant})."),
                    format!("2. Preparar as ferramentas: {}.", tools.join("; ")),
                    format!("3. Executar a ação principal: {action} {object} seguindo boas práticas."),
                    "4. Validar o resultado (visualizar/ouvir/inspecionar saída).".to_string(),
                    "5. Corrigir problemas encontrados e repetir a validação.".to_string(),
                    format!("6. Entregar o resultado final no formato: {fmt}."),
                ];
                let example_prompt = format!("Me ajude a {action} {object}. Sou nível {level}.");

                *by_domain.entry(domain.to_string()).or_insert(0) += 1;
                skills.push(Skill {
                    id: format!("skill-{domain}-{seq:05}"),
                    name,
                    domain: domain.to_string(),
                    description,
                    triggers,
                    steps,
                    tools: tools.iter().map(|s| s.to_string()).collect(),
                    example_prompt,
                    level,
                });
            }
        }
    }

    SkillPack {
        version: 1,
        total: skills.len(),
        skills,
        by_domain,
    }
}

impl SkillPack {
    /// Busca skills por termo (nome/descrição/gatilhos), respeitando o limite.
    pub fn search(&self, query: &str, limit: usize) -> Vec<&Skill> {
        let q = query.to_lowercase();
        self.skills
            .iter()
            .filter(|s| {
                s.name.to_lowercase().contains(&q)
                    || s.description.to_lowercase().contains(&q)
                    || s.triggers.iter().any(|t| t.to_lowercase().contains(&q))
                    || s.domain.contains(&q)
            })
            .take(limit.max(1))
            .collect()
    }

    pub fn by_domain(&self, domain: &str) -> Vec<&Skill> {
        self.skills.iter().filter(|s| s.domain == domain).collect()
    }

    pub fn save_json(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pack_has_20k() {
        let pack = generate_skills(20_000);
        assert!(pack.total >= 20_000);
        assert_eq!(pack.skills.len(), pack.total);
        assert!(pack.by_domain.len() >= 10);
        let found = pack.search("blender", 5);
        assert!(!found.is_empty());
    }
    #[test]
    fn deterministic_ids() {
        let a = generate_skills(300);
        let b = generate_skills(300);
        assert_eq!(a.skills[0].id, b.skills[0].id);
        assert_eq!(a.skills[0].name, b.skills[0].name);
    }
}
