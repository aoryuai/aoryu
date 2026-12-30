use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrainingSample {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub meta: serde_json::Value,
}

/// Lê dataset JSONL (um objeto por linha).
pub fn read_jsonl(path: &std::path::Path) -> anyhow::Result<Vec<TrainingSample>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let sample: TrainingSample =
            serde_json::from_str(line).map_err(|e| anyhow::anyhow!("linha {}: {e}", i + 1))?;
        out.push(sample);
    }
    Ok(out)
}
