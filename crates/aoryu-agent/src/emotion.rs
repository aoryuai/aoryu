//! Sistema de emoções e sentimentos dos agentes.
//!
//! Cada agente possui um estado emocional que evolui conforme o resultado
//! das tarefas. A emoção é injetada no prompt de sistema para moldar o
//! comportamento (ex.: frustração leva a tentativas mais conservadoras,
//! confiança leva a decisões mais ousadas).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Emotion {
    Neutral,
    Confident,
    Cautious,
    Frustrated,
    Excited,
    Concerned,
    Proud,
    Humble,
}

impl Emotion {
    pub fn as_str(&self) -> &'static str {
        match self {
            Emotion::Neutral => "neutro",
            Emotion::Confident => "confiante",
            Emotion::Cautious => "cauteloso",
            Emotion::Frustrated => "frustrado",
            Emotion::Excited => "animado",
            Emotion::Concerned => "preocupado",
            Emotion::Proud => "orgulhoso",
            Emotion::Humble => "humilde",
        }
    }

    pub fn prompt_hint(&self) -> &'static str {
        match self {
            Emotion::Neutral => "Mantenha foco e objetividade.",
            Emotion::Confident => "Você está confiante nas suas capacidades. Seja proativo e proponha soluções ousadas, mas valide suposições.",
            Emotion::Cautious => "Seja cauteloso: valide cada passo, faça backups e evite mudanças irreversíveis.",
            Emotion::Frustrated => "Você está frustrado com resultados anteriores. Reduza escopo, tente abordagens mais simples e peça ajuda se necessário.",
            Emotion::Excited => "Você está animado com o progresso. Mantenha energia, mas não perca o foco em qualidade.",
            Emotion::Concerned => "Você está preocupado com riscos. Priorize segurança, testes e rollback.",
            Emotion::Proud => "Você está orgulhoso do trabalho realizado. Mantenha padrões altos e compartilhe boas práticas.",
            Emotion::Humble => "Você está humilde. Reconheça limitações, peça feedback e aprenda com os outros.",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEmotionState {
    pub current: Emotion,
    pub intensity: f32,                       // 0.0 a 1.0
    pub history: Vec<(Emotion, f32, String)>, // (emoção, intensidade, motivo)
}

impl Default for AgentEmotionState {
    fn default() -> Self {
        Self {
            current: Emotion::Neutral,
            intensity: 0.5,
            history: Vec::new(),
        }
    }
}

impl AgentEmotionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn transition(&mut self, new_emotion: Emotion, intensity: f32, reason: &str) {
        self.history
            .push((self.current, self.intensity, reason.to_string()));
        self.current = new_emotion;
        self.intensity = intensity.clamp(0.0, 1.0);
        // Limita histórico a 50 entradas
        if self.history.len() > 50 {
            self.history.drain(0..(self.history.len() - 50));
        }
    }

    pub fn on_task_success(&mut self, magnitude: f32) {
        let new_intensity = (self.intensity + magnitude * 0.3).min(1.0);
        if self.current == Emotion::Frustrated || self.current == Emotion::Concerned {
            self.transition(Emotion::Confident, new_intensity, "tarefa bem-sucedida");
        } else if self.current == Emotion::Neutral {
            self.transition(Emotion::Confident, new_intensity, "tarefa bem-sucedida");
        } else {
            self.transition(self.current, new_intensity, "tarefa bem-sucedida");
        }
    }

    pub fn on_task_failure(&mut self, magnitude: f32) {
        let new_intensity = (self.intensity + magnitude * 0.3).min(1.0);
        if self.current == Emotion::Confident || self.current == Emotion::Excited {
            self.transition(Emotion::Frustrated, new_intensity, "falha na tarefa");
        } else if self.current == Emotion::Neutral {
            self.transition(Emotion::Concerned, new_intensity, "falha na tarefa");
        } else {
            self.transition(self.current, new_intensity, "falha na tarefa");
        }
    }

    pub fn on_collaboration(&mut self, peer: &str) {
        self.transition(Emotion::Excited, 0.7, &format!("colaborando com {}", peer));
    }

    pub fn on_learning(&mut self, topic: &str) {
        self.transition(Emotion::Humble, 0.6, &format!("aprendendo sobre {}", topic));
    }

    pub fn prompt_section(&self) -> String {
        format!(
            "Estado emocional atual: {} (intensidade {:.0}%). {}",
            self.current.as_str(),
            self.intensity * 100.0,
            self.current.prompt_hint()
        )
    }
}
