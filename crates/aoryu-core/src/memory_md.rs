//! Memória persistente do AORYU em Markdown (`MEMORY.md`).
//!
//! Todo fato que o usuário pedir para o agente guardar fica neste `.md`
//! (`%LOCALAPPDATA%\aoryu\MEMORY.md` no Windows, `~/.local/share/aoryu/MEMORY.md`
//! no Linux) e é lido/injetado no prompt em **todas** as sessões (TUI e CLI).
//!
//! Override para testes: variável de ambiente `AORYU_MEMORY_FILE`.

use crate::{AoryuError, Result};
use std::io::Write;
use std::path::{Path, PathBuf};

const MAX_PROMPT_CHARS: usize = 12_000;
const MAX_SHOW_CHARS: usize = 6_000;

/// Caminho padrão do `MEMORY.md`.
pub fn memory_file() -> PathBuf {
    if let Ok(p) = std::env::var("AORYU_MEMORY_FILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p.trim());
        }
    }
    // Preferência: global ~/.config/aoryu/MEMORY.md (mesmo do motor)
    let global = crate::global_dir().join("MEMORY.md");
    if global.exists() {
        return global;
    }
    let legacy = dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("aoryu")
        .join("MEMORY.md");
    if legacy.exists() {
        return legacy;
    }
    global
}

pub fn load_memory() -> String {
    load_memory_at(&memory_file())
}

pub fn load_memory_at(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// Apaga a memória global (MEMORY.md).
pub fn clear_memory() -> Result<PathBuf> {
    clear_memory_at(&memory_file())
}

pub fn clear_memory_at(path: &Path) -> Result<PathBuf> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, "# Memória do AORYU\n\nEntradas guardadas a pedido do usuário. Carregadas em todas as sessões.\n")?;
    Ok(path.to_path_buf())
}

/// Acrescenta uma entrada datada ao `MEMORY.md` padrão.
pub fn append_memory(text: &str) -> Result<PathBuf> {
    append_memory_at(&memory_file(), text)
}

/// Acrescenta uma entrada datada ao arquivo `.md` indicado (cria pasta e
/// cabeçalho se preciso). Preserva o conteúdo existente (append atômico lógico).
pub fn append_memory_at(path: &Path, text: &str) -> Result<PathBuf> {
    let t = text.trim();
    if t.is_empty() {
        return Err(AoryuError::BadRequest("texto da memória está vazio".into()));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let existed = std::fs::metadata(path)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    if !existed {
        writeln!(file, "# Memória do AORYU\n")?;
        writeln!(
            file,
            "Entradas guardadas a pedido do usuário. Carregadas em todas as sessões.\n"
        )?;
    }
    let now = chrono::Local::now().format("%Y-%m-%d %H:%M");
    let mut lines = t.lines();
    if let Some(first) = lines.next() {
        writeln!(file, "- [{now}] {first}")?;
    }
    for l in lines {
        writeln!(file, "  {l}")?;
    }
    writeln!(file)?;
    Ok(path.to_path_buf())
}

/// Seção do prompt de sistema com a memória persistente (ou instrução para
/// usar `remember` se ainda estiver vazia).
pub fn prompt_section() -> String {
    let path = memory_file();
    let content = load_memory();
    if content.trim().is_empty() {
        format!(
            "## Memória persistente ({})\n\
             Ainda vazia. Quando o usuário pedir para guardar ou lembrar de algo, chame a ferramenta \
             `remember` com o texto: ele fica gravado nesse arquivo .md e é carregado em todas as sessões.",
            path.display()
        )
    } else {
        let shown: String = content.chars().take(MAX_PROMPT_CHARS).collect();
        format!(
            "## Memória persistente ({}) — o usuário pediu para guardar e você DEVE lembrar e usar isto em todas as sessões:\n\
             {}\n\
             Quando o usuário pedir para guardar mais alguma coisa, chame a ferramenta `remember`. \
             Nunca diga que não lembra do que está escrito acima.",
            path.display(),
            shown.trim()
        )
    }
}

/// Conteúdo para exibir na TUI (`/memory`), limitado em tamanho.

pub fn for_display() -> String {
    let content = load_memory();
    if content.trim().is_empty() {
        return format!(
            "Memória persistente vazia. Use /remember <texto> (ou peça ao agente para lembrar) — fica gravada em {}.",
            memory_file().display()
        );
    }
    let shown: String = content.chars().take(MAX_SHOW_CHARS).collect();
    if content.chars().count() > MAX_SHOW_CHARS {
        format!(
            "Memória persistente ({}):\n{}\n…[truncado]",
            memory_file().display(),
            shown.trim()
        )
    } else {
        format!(
            "Memória persistente ({}):\n{}",
            memory_file().display(),
            shown.trim()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_creates_header_and_preserves_entries() {
        let dir = std::env::temp_dir().join(format!("aoryu-mem-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("MEMORY.md");
        append_memory_at(&path, "Prefiro respostas curtas").unwrap();
        append_memory_at(&path, "Linha 1\nLinha 2").unwrap();
        let content = load_memory_at(&path);
        assert!(content.starts_with("# Memória do AORYU"));
        assert!(content.contains("Prefiro respostas curtas"));
        assert!(content.contains("Linha 1"));
        assert!(content.contains("  Linha 2"));
        assert!(append_memory_at(&path, "   ").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
