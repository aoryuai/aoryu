//! Overlay de controle (estilo Claude Computer Use): enquanto os agentes
//! mexem no computador, o usuário vê um banner "controlado por agente",
//! o nome do agente ativo e um cursor desenhado com o nome dele.
//!
//! Implementação multiplataforma SEM dependência pesada:
//! - Gera um PNG do overlay (banner + cursor nomeado) com `ffmpeg` quando
//!   disponível (desenha texto/caixas), ou um HTML auto-contido que pode ser
//!   aberto em qualquer navegador.
//! - Expõe estado (`OverlayState`) que a TUI/desktop pode ler para desenhar
//!   o cursor com o nome do agente em tempo real.
//! - Respeita o `aoryu-skydive` existente (SafetyController): nada aqui
//!   move o mouse de verdade — isso é papel do Skydive com permissões.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCursor {
    pub agent_id: String,
    pub role: String,
    pub x: i32,
    pub y: i32,
    pub color: String,
    pub label: String,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayState {
    pub active: bool,
    pub banner: String,
    pub active_agent: Option<String>,
    pub cursors: Vec<AgentCursor>,
    pub last_action: String,
    pub started_at: String,
}

impl Default for OverlayState {
    fn default() -> Self {
        OverlayState {
            active: false,
            banner: "AORYU — agentes trabalhando no seu computador".to_string(),
            active_agent: None,
            cursors: Vec::new(),
            last_action: String::new(),
            started_at: String::new(),
        }
    }
}

const AGENT_COLORS: &[&str] = &[
    "#7C5CFF", "#00C2A8", "#FF9F1C", "#2EC4B6", "#E71D73", "#3A86FF", "#FFBE0B",
];

pub fn color_for_agent(agent_id: &str) -> &'static str {
    let h: u32 = agent_id.bytes().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    AGENT_COLORS[(h as usize) % AGENT_COLORS.len()]
}

impl OverlayState {
    pub fn start(&mut self, now_label: &str) {
        self.active = true;
        self.started_at = now_label.to_string();
    }
    pub fn stop(&mut self) {
        self.active = false;
        self.active_agent = None;
        for c in &mut self.cursors {
            c.active = false;
        }
    }
    pub fn set_active_agent(&mut self, agent_id: &str, role: &str, x: i32, y: i32, action: &str) {
        self.active_agent = Some(agent_id.to_string());
        self.last_action = action.to_string();
        let label = format!("{agent_id} · {role}");
        let existing = self.cursors.iter_mut().find(|c| c.agent_id == agent_id);
        match existing {
            Some(c) => {
                c.x = x;
                c.y = y;
                c.active = true;
            }
            None => self.cursors.push(AgentCursor {
                agent_id: agent_id.to_string(),
                role: role.to_string(),
                x,
                y,
                color: color_for_agent(agent_id).to_string(),
                label,
                active: true,
            }),
        }
        // Apenas o cursor do agente ativo fica "aceso".
        for c in &mut self.cursors {
            if c.agent_id != agent_id {
                c.active = false;
            }
        }
    }
    pub fn cursor_for(&self, agent_id: &str) -> Option<&AgentCursor> {
        self.cursors.iter().find(|c| c.agent_id == agent_id)
    }
}

/// Renderiza um HTML auto-contido do overlay (banner + cursores nomeados).
/// Abrir no navegador mostra exatamente o que o usuário veria na tela.
pub fn render_overlay_html(state: &OverlayState) -> String {
    let mut cursors_html = String::new();
    for c in &state.cursors {
        let opacity = if c.active { "1" } else { "0.35" };
        cursors_html.push_str(&format!(
            "<div class=\"cursor\" style=\"left:{x}px;top:{y}px;opacity:{op}\">\
             <svg width=\"28\" height=\"28\" viewBox=\"0 0 24 24\"><path d=\"M4 2 L20 12 L11 14 L8 22 Z\" fill=\"{color}\" stroke=\"#fff\" stroke-width=\"1.5\"/></svg>\
             <span class=\"tag\" style=\"background:{color}\">{label}</span></div>",
            x = c.x,
            y = c.y,
            op = opacity,
            color = c.color,
            label = escape_html(&c.label),
        ));
    }
    let status = if state.active {
        format!("controlando{} · {}", state.active_agent.as_deref().unwrap_or(""), escape_html(&state.last_action))
    } else {
        "inativo".to_string()
    };
    format!(
        r#"<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>AORYU Overlay</title>
<style>
  body {{ margin:0; font-family:system-ui,sans-serif; background:#0b0e17; color:#e8ecf6; }}
  .banner {{ position:fixed; top:0; left:0; right:0; padding:10px 16px; background:linear-gradient(90deg,#7C5CFF,#3A86FF); font-weight:700; display:flex; justify-content:space-between; }}
  .stage {{ position:relative; height:80vh; margin-top:48px; background:radial-gradient(circle at 30% 40%, #1b2340, #0b0e17); }}
  .cursor {{ position:absolute; transform:translate(-2px,-2px); }}
  .tag {{ color:#fff; font-size:12px; font-weight:700; padding:2px 8px; border-radius:999px; margin-left:22px; white-space:nowrap; box-shadow:0 2px 8px rgba(0,0,0,.4); }}
  .status {{ position:fixed; bottom:0; left:0; right:0; padding:8px 16px; background:#11182b; font-size:13px; }}
</style></head>
<body>
<div class="banner"><span>🖱️ {banner}</span><span>{status}</span></div>
<div class="stage">{cursors}</div>
<div class="status">Overlay AORYU · agente ativo: <b>{agent}</b> · última ação: {action} · desde {since}</div>
</body></html>"#,
        banner = escape_html(&state.banner),
        status = escape_html(&status),
        cursors = cursors_html,
        agent = escape_html(state.active_agent.as_deref().unwrap_or("—")),
        action = escape_html(&state.last_action),
        since = escape_html(&state.started_at),
    )
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Gera um PNG simples do overlay usando ffmpeg (drawtext), quando disponível.
/// Retorna o caminho gerado ou um erro explicando o que faltou.
pub fn render_overlay_png(state: &OverlayState, out_path: &str, width: u32, height: u32) -> Result<String, String> {
    let cursor = state.cursors.iter().find(|c| c.active);
    let (label, color_hex) = match cursor {
        Some(c) => (c.label.clone(), c.color.trim_start_matches('#').to_string()),
        None => (state.banner.clone(), "7C5CFF".to_string()),
    };
    // drawtext do ffmpeg não lida bem com UTF-8 aqui: reduz para ASCII seguro.
    let label_ascii: String = label
        .chars()
        .map(|c| if c.is_ascii() && c != '\'' && c != ':' { c } else { ' ' })
        .collect();
    let label_ascii = label_ascii.trim().to_string();
    let filter = format!(
        "drawbox=x=0:y=0:w={width}:h=54:color=0x{color_hex}@0.92:t=fill,drawtext=text='{}':fontcolor=white:fontsize=22:x=16:y=16",
        label_ascii
    );
    let st = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-f", "lavfi",
            "-i", &format!("color=c=0x0b0e17:s={width}x{height}:d=1"),
            "-vf", &filter,
            "-frames:v", "1",
            out_path,
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .status()
        .map_err(|e| format!("ffmpeg não disponível: {e}"))?;
    if st.success() {
        Ok(out_path.to_string())
    } else {
        Err("ffmpeg falhou ao renderizar o overlay PNG".to_string())
    }
}

/// Mapa agente -> cor (para a TUI/desktop pintar cada cursor com sua cor).
pub fn agent_color_map(agent_ids: &[&str]) -> HashMap<String, String> {
    agent_ids.iter().map(|id| (id.to_string(), color_for_agent(id).to_string())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlay_state_and_html() {
        let mut st = OverlayState::default();
        st.start("12:00");
        st.set_active_agent("executor-1", "executor", 320, 240, "clicando em Salvar");
        st.set_active_agent("researcher-1", "researcher", 100, 90, "buscando na web");
        let html = render_overlay_html(&st);
        assert!(html.contains("executor-1"));
        assert!(html.contains("researcher-1"));
        // A última ação é a do agente ativo (o HTML mostra o estado atual).
        assert!(html.contains("buscando na web"));
        assert_eq!(st.active_agent.as_deref(), Some("researcher-1"));
        assert!(st.cursor_for("executor-1").unwrap().active == false);
    }
    #[test]
    fn colors_stable() {
        assert_eq!(color_for_agent("executor-1"), color_for_agent("executor-1"));
    }
}
