//! Testes de integração mínimos do binário `aoryu` (offline, sem chaves).
//!
//! Rodam com `AORYU_DATA_DIR`/`AORYU_CONFIG_DIR` temporários para nunca
//! tocar a configuração real do usuário.

use std::process::Command;

struct SmokeEnv {
    dir: std::path::PathBuf,
}

impl SmokeEnv {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("aoryu-smoke-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).unwrap();
        std::fs::create_dir_all(dir.join("cfg")).unwrap();
        Self { dir }
    }

    fn run(&self, args: &[&str]) -> (bool, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_aoryu"))
            .args(args)
            .env("AORYU_DATA_DIR", self.dir.join("data"))
            .env("AORYU_CONFIG_DIR", self.dir.join("cfg"))
            .output()
            .expect("executar aoryu");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        (out.status.success(), text)
    }
}

impl Drop for SmokeEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn version_and_help() {
    let env = SmokeEnv::new("version");
    let (ok, text) = env.run(&["--version"]);
    assert!(ok && text.contains("aoryu"), "version: {text}");
    let (ok, text) = env.run(&["--help"]);
    assert!(ok, "help falhou: {text}");
    for cmd in [
        "providers",
        "models",
        "catalog",
        "agent",
        "daemon",
        "sessions",
        "usage",
        "plugins",
        "mcp",
    ] {
        assert!(text.contains(cmd), "help sem '{cmd}':\n{text}");
    }
}

#[test]
fn init_status_and_lists() {
    let env = SmokeEnv::new("lists");
    let (ok, text) = env.run(&["init"]);
    assert!(ok, "init: {text}");
    let (ok, text) = env.run(&["status"]);
    assert!(ok && text.contains("ONLINE"), "status: {text}");
    let (ok, text) = env.run(&["agent", "list"]);
    assert!(
        ok && text.contains("developer") && text.contains("master-orchestrator"),
        "agent list: {text}"
    );
    let (ok, text) = env.run(&["tools", "list"]);
    assert!(
        ok && text.contains("undo_file") && text.contains("http_get"),
        "tools list: {text}"
    );
    let (ok, text) = env.run(&["providers", "list"]);
    assert!(ok && text.contains("openrouter"), "providers list: {text}");
    let (ok, text) = env.run(&["usage"]);
    assert!(ok && text.contains("USO REGISTRADO"), "usage: {text}");
}

#[test]
fn sessions_roundtrip() {
    let env = SmokeEnv::new("sessions");
    let (ok, _) = env.run(&["init"]);
    assert!(ok);
    let (ok, text) = env.run(&["sessions", "new", "--title", "teste-integracao"]);
    assert!(ok, "sessions new: {text}");
    let (ok, text) = env.run(&["sessions", "list"]);
    assert!(
        ok && text.contains("teste-integracao"),
        "sessions list: {text}"
    );
    let (ok, text) = env.run(&["sessions", "show", "teste-integracao"]);
    assert!(
        ok && text.contains("teste-integracao"),
        "sessions show: {text}"
    );
    let (ok, _) = env.run(&["sessions", "delete", "teste-integracao"]);
    assert!(ok);
    let (ok, text) = env.run(&["sessions", "show", "teste-integracao"]);
    assert!(!ok, "sessão apagada não deveria abrir: {text}");
}

#[test]
fn chat_without_account_fails_cleanly() {
    let env = SmokeEnv::new("chatfail");
    let (ok, _) = env.run(&["init"]);
    assert!(ok);
    let (ok, text) = env.run(&["chat", "olá"]);
    assert!(!ok, "chat sem conta deveria falhar");
    assert!(
        text.contains("accounts add"),
        "erro deveria orientar: {text}"
    );
}

#[test]
fn custom_provider_registry_loads() {
    let env = SmokeEnv::new("customprov");
    let (ok, _) = env.run(&["init"]);
    assert!(ok);
    // provider-registry/custom/exemplo-provider.toml é carregado via cwd do
    // workspace; o teste roda com cwd = raiz do crate, então sobe dois níveis.
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("provider-registry/custom");
    if manifest_dir.is_dir() {
        let out = Command::new(env!("CARGO_BIN_EXE_aoryu"))
            .args(["providers", "info", "meu-provedor"])
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .env("AORYU_DATA_DIR", env.dir.join("data"))
            .env("AORYU_CONFIG_DIR", env.dir.join("cfg"))
            .output()
            .expect("executar aoryu");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.status.success() && text.contains("Meu Provedor"),
            "custom provider: {text}"
        );
    }
}
