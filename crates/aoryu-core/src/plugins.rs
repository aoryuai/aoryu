//! Plugin manifest (§24): validação de manifestos TOML de plugins.
//!
//! Nesta fase o AORYU valida e registra manifestos (provider/model/tool/
//! agent/interface) sem carregamento dinâmico de código: plugins externos
//! devem rodar como processos isolados/WASM (a ABI Rust dinâmica é instável
//! entre versões, por isso não dependemos dela). O manifesto declara
//! capacidades e permissões para decisão informada do usuário.

use crate::{config_dir, AoryuError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginManifest {
    pub plugin: PluginMeta,
    #[serde(default)]
    pub capabilities: PluginCapabilities,
    #[serde(default)]
    pub permissions: PluginPermissions,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginMeta {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// Semver-like: `MAJOR.MINOR.PATCH` (segmentos começando em dígito).
    #[serde(default)]
    pub version: String,
    /// provider | model | tool | agent | interface
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub author: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub license: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub homepage: String,
    /// Versão mínima do motor exigida (ex.: "0.1.0"); vazio = sem exigência.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub min_engine_version: String,
    /// Provedor do registry ao qual o plugin se refere (obrigatório p/ kind=provider).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_id: String,
    /// Comando/processo isolado que executa o plugin (nunca executado a partir
    /// do manifesto; vazio = adaptador builtin do motor).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub entrypoint: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginCapabilities {
    #[serde(default)]
    pub model_discovery: bool,
    #[serde(default)]
    pub chat: bool,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub embeddings: bool,
    #[serde(default)]
    pub images: bool,
    #[serde(default)]
    pub audio: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginPermissions {
    #[serde(default)]
    pub network: bool,
    #[serde(default)]
    pub filesystem: bool,
    #[serde(default)]
    pub process_execution: bool,
}

pub const PLUGIN_KINDS: &[&str] = &["provider", "model", "tool", "agent", "interface"];

fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn valid_version(s: &str) -> bool {
    let core = s.split('-').next().unwrap_or(s);
    core.split('.').count() >= 2
        && core
            .split('.')
            .all(|p| !p.is_empty() && p.chars().next().is_some_and(|c| c.is_ascii_digit()))
}

impl PluginManifest {
    /// Provedor do registry referenciado (vazio quando não aplicável).
    pub fn provider_id(&self) -> &str {
        &self.plugin.provider_id
    }

    /// Valida campos obrigatórios e valores conhecidos.
    pub fn validate(&self) -> Result<()> {
        let m = &self.plugin;
        if !valid_id(m.id.trim()) {
            return Err(AoryuError::BadRequest(format!(
                "plugin.id inválido (use [a-z0-9-_]): '{}'",
                m.id
            )));
        }
        if m.name.trim().is_empty() {
            return Err(AoryuError::BadRequest("plugin.name obrigatório".into()));
        }
        if !valid_version(m.version.trim()) {
            return Err(AoryuError::BadRequest(format!(
                "plugin.version inválida (esperado MAJOR.MINOR[.PATCH]): '{}'",
                m.version
            )));
        }
        if !m.min_engine_version.trim().is_empty() && !valid_version(m.min_engine_version.trim()) {
            return Err(AoryuError::BadRequest(format!(
                "plugin.min_engine_version inválida: '{}'",
                m.min_engine_version
            )));
        }
        if !PLUGIN_KINDS.contains(&m.kind.as_str()) {
            return Err(AoryuError::BadRequest(format!(
                "plugin.kind inválido: '{}' (esperado um de {})",
                m.kind,
                PLUGIN_KINDS.join(" | ")
            )));
        }
        if !m.provider_id.trim().is_empty() && !valid_id(m.provider_id.trim()) {
            return Err(AoryuError::BadRequest(format!(
                "plugin.provider_id inválido (use [a-z0-9-_]): '{}'",
                m.provider_id
            )));
        }
        // Consistência profissional manifesto ↔ execução declarada.
        if self.permissions.process_execution && m.entrypoint.trim().is_empty() {
            return Err(AoryuError::BadRequest(
                "permissions.process_execution=true exige plugin.entrypoint (processo isolado)"
                    .into(),
            ));
        }
        if !self.permissions.process_execution && !m.entrypoint.trim().is_empty() {
            return Err(AoryuError::BadRequest(
                "plugin.entrypoint declarado sem permissions.process_execution=true".into(),
            ));
        }
        if m.kind == "provider" {
            if m.provider_id.trim().is_empty() {
                return Err(AoryuError::BadRequest(
                    "plugin.provider_id obrigatório para kind=provider (provedor do registry)"
                        .into(),
                ));
            }
            if !self.permissions.network {
                return Err(AoryuError::BadRequest(
                    "kind=provider exige permissions.network=true".into(),
                ));
            }
            if !self.capabilities.chat && !self.capabilities.model_discovery {
                return Err(AoryuError::BadRequest(
                    "kind=provider exige capabilities.chat ou model_discovery".into(),
                ));
            }
        }
        if m.kind == "tool" && m.entrypoint.trim().is_empty() {
            return Err(AoryuError::BadRequest(
                "kind=tool exige plugin.entrypoint (processo isolado/MCP stdio)".into(),
            ));
        }
        Ok(())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let manifest: PluginManifest = toml::from_str(&text).map_err(|e| {
            AoryuError::Config(format!("{}: manifesto inválido: {e}", path.display()))
        })?;
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Diretórios onde manifestos de plugins são procurados (sem recompilar),
/// recursivamente: config do usuário, `./plugins` (cwd) e raízes relativas
/// ao executável (para `target/debug/aoryu.exe` achar `<repo>/plugins`).
pub fn plugin_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![config_dir().join("plugins"), PathBuf::from("plugins")];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..3 {
            match cur {
                Some(d) => {
                    let cand = d.join("plugins");
                    if !dirs.contains(&cand) {
                        dirs.push(cand);
                    }
                    cur = d.parent().map(|p| p.to_path_buf());
                }
                None => break,
            }
        }
    }
    dirs
}

fn collect_toml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_toml_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            out.push(path);
        }
    }
}

/// Lista manifestos válidos em um diretório (recursivo; inválidos ignorados
/// aqui — use `PluginManifest::load_from` para o erro detalhado de um arquivo).
pub fn list_manifests_in(dir: &Path) -> Vec<(PathBuf, PluginManifest)> {
    let mut files = Vec::new();
    collect_toml_files(dir, &mut files);
    let mut out: Vec<(PathBuf, PluginManifest)> = Vec::new();
    for path in files {
        if let Ok(m) = PluginManifest::load_from(&path) {
            out.push((path, m));
        }
    }
    out
}

/// Lista manifestos válidos encontrados em todos os `plugin_dirs()`
/// (recursivo, deduplicado por caminho canônico).
pub fn list_manifests() -> Vec<(PathBuf, PluginManifest)> {
    let mut out: Vec<(PathBuf, PluginManifest)> = Vec::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for dir in plugin_dirs() {
        for (path, m) in list_manifests_in(&dir) {
            let key = std::fs::canonicalize(&path).unwrap_or(path.clone());
            if seen.insert(key) {
                out.push((path, m));
            }
        }
    }
    out.sort_by(|a, b| a.1.plugin.id.cmp(&b.1.plugin.id));
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredPlugin {
    pub name: String,
    pub kind: String, // claude-plugin | opencode-plugin | opencode-config
    pub path: PathBuf,
    pub description: String,
}

fn read_json_name_desc(path: &Path) -> (String, String) {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
    let name = v
        .get("name")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let desc = v
        .get("description")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    (name, desc)
}

fn push_discovered(
    out: &mut Vec<DiscoveredPlugin>,
    name: String,
    kind: &str,
    path: PathBuf,
    description: String,
) {
    if name.trim().is_empty() {
        return;
    }
    let key = std::fs::canonicalize(&path).unwrap_or(path.clone());
    if out
        .iter()
        .any(|p| std::fs::canonicalize(&p.path).unwrap_or(p.path.clone()) == key)
    {
        return;
    }
    out.push(DiscoveredPlugin {
        name,
        kind: kind.to_string(),
        path,
        description,
    });
}

fn scan_claude_plugin_dir(dir: &Path, out: &mut Vec<DiscoveredPlugin>) {
    if !dir.is_dir() {
        return;
    }
    // direct plugin.json / .claude-plugin/plugin.json
    let candidates = [
        dir.join(".claude-plugin").join("plugin.json"),
        dir.join("plugin.json"),
    ];
    for c in candidates {
        if c.is_file() {
            let (name, desc) = read_json_name_desc(&c);
            let name = if name.is_empty() {
                dir.file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default()
            } else {
                name
            };
            push_discovered(out, name, "claude-plugin", dir.to_path_buf(), desc);
            return;
        }
    }
    // scan children (marketplaces/plugins/*)
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            scan_claude_plugin_dir(&p, out);
        }
    }
}

fn scan_opencode_plugins_dir(dir: &Path, out: &mut Vec<DiscoveredPlugin>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let name = p
            .file_stem()
            .or_else(|| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        if p.is_dir() {
            // package.json name
            let pkg = p.join("package.json");
            let (n, desc) = if pkg.is_file() {
                read_json_name_desc(&pkg)
            } else {
                (String::new(), String::new())
            };
            push_discovered(
                out,
                if n.is_empty() { name } else { n },
                "opencode-plugin",
                p,
                desc,
            );
        } else if p.is_file() {
            let ext = p
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "js" | "ts" | "mjs" | "cjs") {
                push_discovered(out, name, "opencode-plugin", p, String::new());
            }
        }
    }
}

/// Descobre plugins em formatos OpenCode/Claude (somente listagem/compat).
pub fn discover_external_plugins() -> Vec<DiscoveredPlugin> {
    let mut out: Vec<DiscoveredPlugin> = Vec::new();
    let home = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from));
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    // Claude
    if let Some(home) = &home {
        scan_claude_plugin_dir(&home.join(".claude").join("plugins"), &mut out);
    }
    scan_claude_plugin_dir(&cwd.join(".claude").join("plugins"), &mut out);

    // OpenCode
    if let Some(home) = &home {
        scan_opencode_plugins_dir(
            &home.join(".config").join("opencode").join("plugins"),
            &mut out,
        );
        scan_opencode_plugins_dir(
            &home.join(".config").join("opencode").join("node_modules"),
            &mut out,
        );
    }
    scan_opencode_plugins_dir(&cwd.join(".opencode").join("plugins"), &mut out);

    // opencode.json plugin entries (names only)
    for cfg in [
        cwd.join("opencode.json"),
        cwd.join(".opencode").join("opencode.json"),
        home.clone()
            .unwrap_or_default()
            .join(".config")
            .join("opencode")
            .join("opencode.json"),
    ] {
        if !cfg.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&cfg).unwrap_or_default();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(arr) = v.get("plugin").and_then(|x| x.as_array()) {
                for item in arr {
                    if let Some(name) = item.as_str() {
                        push_discovered(
                            &mut out,
                            name.to_string(),
                            "opencode-config",
                            cfg.clone(),
                            "declarado em opencode.json".into(),
                        );
                    }
                }
            }
        }
    }

    out.sort_by(|a, b| {
        a.kind.cmp(&b.kind).then(
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase()),
        )
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(kind: &str) -> PluginManifest {
        PluginManifest {
            plugin: PluginMeta {
                id: "meu-plugin".into(),
                name: "Meu Plugin".into(),
                version: "1.0.0".into(),
                kind: kind.into(),
                description: String::new(),
                provider_id: if kind == "provider" {
                    "openai".into()
                } else {
                    String::new()
                },
                entrypoint: if kind == "tool" {
                    "meu-plugin-bin".into()
                } else {
                    String::new()
                },
                ..Default::default()
            },
            capabilities: PluginCapabilities {
                chat: true,
                ..Default::default()
            },
            permissions: PluginPermissions {
                network: kind == "provider",
                process_execution: kind == "tool",
                ..Default::default()
            },
        }
    }

    #[test]
    fn valid_manifest_passes() {
        assert!(manifest("provider").validate().is_ok());
        assert!(manifest("tool").validate().is_ok());
    }

    #[test]
    fn invalid_kind_rejected() {
        assert!(manifest("hacker").validate().is_err());
    }

    #[test]
    fn missing_id_rejected() {
        let mut m = manifest("provider");
        m.plugin.id = String::new();
        assert!(m.plugin.id.is_empty() && m.validate().is_err());
    }

    #[test]
    fn parse_toml_roundtrip() {
        let text = r#"
[plugin]
id = "custom-provider"
name = "Custom AI Provider"
version = "1.0.0"
kind = "provider"
provider_id = "custom-provider"

[capabilities]
model_discovery = true
chat = true
streaming = true
tools = false

[permissions]
network = true
filesystem = false
process_execution = false
"#;
        let m: PluginManifest = toml::from_str(text).unwrap();
        m.validate().unwrap();
        assert!(m.capabilities.chat && !m.capabilities.tools);
        assert!(m.permissions.network);
        assert_eq!(m.provider_id(), "custom-provider");
    }

    #[test]
    fn provider_without_provider_id_rejected() {
        let mut m = manifest("provider");
        m.plugin.provider_id = String::new();
        assert!(m.validate().is_err());
    }

    #[test]
    fn process_execution_requires_entrypoint() {
        let mut m = manifest("agent");
        m.permissions.process_execution = true;
        assert!(m.validate().is_err());
        m.plugin.entrypoint = "agente-bin".into();
        assert!(m.validate().is_ok());
    }

    #[test]
    fn invalid_version_rejected() {
        let mut m = manifest("provider");
        m.plugin.version = "latest".into();
        assert!(m.validate().is_err());
    }

    fn temp_root(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("aoryu-plugins-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("provider")).unwrap();
        dir
    }

    #[test]
    fn list_manifests_in_is_recursive() {
        let root = temp_root("recursive");
        let nested = root.join("provider").join("openai.toml");
        std::fs::write(
            &nested,
            "[plugin]\nid=\"p-openai\"\nname=\"P\"\nversion=\"1.0.0\"\nkind=\"provider\"\nprovider_id=\"openai\"\n\n[capabilities]\nchat=true\n\n[permissions]\nnetwork=true\n",
        )
        .unwrap();
        std::fs::write(root.join("broken.toml"), "isto nao e toml [[[[").unwrap();
        let found = list_manifests_in(&root);
        assert_eq!(
            found.len(),
            1,
            "somente o manifesto aninhado válido: {found:?}"
        );
        assert_eq!(found[0].1.plugin.id, "p-openai");
        let _ = std::fs::remove_dir_all(&root);
    }
}
