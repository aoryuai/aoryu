//! Credential Manager — múltiplas contas por provedor.
//!
//! Segurança:
//! - Segredos nunca vão para `config.toml` (apenas `credential_ref`).
//! - Preferência: keyring do SO (Windows Credential Manager / macOS Keychain /
//!   Secret Service). Sem keyring disponível, grava em arquivo com permissão
//!   restrita (0600 no Unix) fora do diretório de configuração versionável.
//! - Chaves nunca são exibidas na TUI nem incluídas em logs/exportações.

use aoryu_core::{data_dir, AoryuError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;

// Usado apenas nos blocos macOS/Linux do keyring; no Windows fica disponível
// para o backend DPAPI futuro (por isso allow(dead_code) na plataforma).
#[allow(dead_code)]
const SERVICE: &str = "aoryu-ai";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialEntry {
    /// Referência interna (ex.: "credential:openai-main"). Nunca o segredo.
    pub credential_ref: String,
    pub provider_id: String,
    pub account_name: String,
    pub instance_id: String,
    /// Método: api_key | bearer | oauth2 | env_var | cloud_default | custom_header
    pub auth_method: String,
    /// Nome da variável de ambiente quando auth_method == "env_var".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_var: Option<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<String>,
    /// Hash SHA-256 truncado apenas para fingerprint visual (não reversível).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

/// Armazenamento de metadados (sem segredos).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct MetadataStore {
    entries: HashMap<String, CredentialEntry>,
}

pub struct CredentialManager {
    meta: MetadataStore,
    meta_path: PathBuf,
    /// Backend ativo: "keyring" ou "protected-file".
    pub backend: String,
    /// Cache em memória dos segredos (vida curta, nunca persistido em claro).
    secrets_cache: HashMap<String, String>,
}

impl CredentialManager {
    pub fn new() -> Result<Self> {
        ensure_dirs_public()?;
        let meta_path = data_dir().join("credentials.toml");
        let meta = if meta_path.exists() {
            let text = std::fs::read_to_string(&meta_path)?;
            toml::from_str(&text).unwrap_or_default()
        } else {
            MetadataStore::default()
        };
        // Detecta backend: keyring do SO; no Windows, DPAPI (cifra simétrica
        // do escopo do usuário) sobre o arquivo protegido; senão, arquivo.
        let backend = if keyring_available() {
            "keyring".to_string()
        } else if dpapi_backend_preferred() {
            "dpapi-file".to_string()
        } else {
            "protected-file".to_string()
        };
        Ok(Self {
            meta,
            meta_path,
            backend,
            secrets_cache: HashMap::new(),
        })
    }

    fn save_meta(&self) -> Result<()> {
        let text = toml::to_string_pretty(&self.meta)
            .map_err(|e| AoryuError::Config(format!("serializar credenciais: {e}")))?;
        write_restricted(&self.meta_path, &text)
    }

    /// Registra uma conta. `secret` é armazenado no backend protegido.
    pub fn add(
        &mut self,
        provider_id: &str,
        account_name: &str,
        instance_id: &str,
        auth_method: &str,
        secret: Option<&str>,
        env_var: Option<&str>,
    ) -> Result<CredentialEntry> {
        let credential_ref = format!("credential:{instance_id}");
        let now = chrono::Utc::now().to_rfc3339();
        let fingerprint = secret.map(|s| {
            let mut h = Sha256::new();
            h.update(s.as_bytes());
            let digest = h.finalize();
            hex::encode(&digest[..4])
        });
        let entry = CredentialEntry {
            credential_ref: credential_ref.clone(),
            provider_id: provider_id.to_string(),
            account_name: account_name.to_string(),
            instance_id: instance_id.to_string(),
            auth_method: auth_method.to_string(),
            env_var: env_var.map(|s| s.to_string()),
            created_at: now,
            last_used_at: None,
            fingerprint,
        };
        if let Some(sec) = secret {
            self.store_secret(&credential_ref, sec)?;
            self.secrets_cache
                .insert(credential_ref.clone(), sec.to_string());
        }
        self.meta
            .entries
            .insert(credential_ref.clone(), entry.clone());
        self.save_meta()?;
        Ok(entry)
    }

    pub fn get_entry(&self, credential_ref: &str) -> Option<&CredentialEntry> {
        self.meta.entries.get(credential_ref)
    }

    pub fn list(&self) -> Vec<&CredentialEntry> {
        self.meta.entries.values().collect()
    }

    pub fn list_for_provider(&self, provider_id: &str) -> Vec<&CredentialEntry> {
        self.meta
            .entries
            .values()
            .filter(|e| e.provider_id == provider_id)
            .collect()
    }

    /// Recupera o segredo (uso interno dos adaptadores). Nunca logar o retorno.
    pub fn get_secret(&mut self, credential_ref: &str) -> Result<Option<String>> {
        if let Some(s) = self.secrets_cache.get(credential_ref) {
            return Ok(Some(s.clone()));
        }
        let entry = self
            .meta
            .entries
            .get(credential_ref)
            .ok_or_else(|| AoryuError::AccountNotFound(credential_ref.to_string()))?;
        if entry.auth_method == "env_var" {
            if let Some(var) = &entry.env_var {
                return Ok(std::env::var(var).ok());
            }
            return Ok(None);
        }
        let secret = self.load_secret(credential_ref)?;
        if let Some(s) = &secret {
            self.secrets_cache
                .insert(credential_ref.to_string(), s.clone());
        }
        Ok(secret)
    }

    pub fn remove(&mut self, credential_ref: &str) -> Result<()> {
        self.meta.entries.remove(credential_ref);
        self.secrets_cache.remove(credential_ref);
        self.delete_secret(credential_ref)?;
        self.save_meta()
    }

    pub fn touch_used(&mut self, credential_ref: &str) {
        if let Some(e) = self.meta.entries.get_mut(credential_ref) {
            e.last_used_at = Some(chrono::Utc::now().to_rfc3339());
        }
        let _ = self.save_meta();
    }

    fn secrets_file(&self) -> PathBuf {
        data_dir().join("secrets.enc")
    }

    fn store_secret(&self, credential_ref: &str, secret: &str) -> Result<()> {
        if self.backend == "keyring" {
            match keyring_set(credential_ref, secret) {
                Ok(()) => return Ok(()),
                Err(_) => { /* cai para arquivo protegido */ }
            }
        }
        // Fallback: arquivo com permissão restrita. No Windows com backend
        // "dpapi-file", o valor gravado é a cifra DPAPI (base64), nunca o claro.
        let stored_value = if self.backend == "dpapi-file" {
            let cipher = dpapi_encrypt(secret).map_err(|e| {
                AoryuError::other(format!("DPAPI indisponível para gravar o segredo: {e}"))
            })?;
            format!("{DPAPI_PREFIX}{cipher}")
        } else {
            secret.to_string()
        };
        let path = self.secrets_file();
        let mut map: HashMap<String, String> = if path.exists() {
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_default())
                .unwrap_or_default()
        } else {
            HashMap::new()
        };
        map.insert(credential_ref.to_string(), stored_value);
        let text = serde_json::to_string(&map).map_err(|e| AoryuError::Json(e))?;
        write_restricted(&path, &text)
    }

    fn load_secret(&self, credential_ref: &str) -> Result<Option<String>> {
        if self.backend == "keyring" {
            if let Ok(Some(s)) = keyring_get(credential_ref) {
                return Ok(Some(s));
            }
        }
        let path = self.secrets_file();
        if !path.exists() {
            return Ok(None);
        }
        let map: HashMap<String, String> =
            serde_json::from_str(&std::fs::read_to_string(&path)?).unwrap_or_default();
        match map.get(credential_ref) {
            // Valor cifrado via DPAPI (Windows): decifra no acesso.
            Some(v) if v.starts_with(DPAPI_PREFIX) => {
                let cipher = &v[DPAPI_PREFIX.len()..];
                match dpapi_decrypt(cipher) {
                    Ok(plain) => Ok(Some(plain)),
                    Err(e) => Err(AoryuError::other(format!(
                        "DPAPI: falha ao decifrar o segredo: {e}"
                    ))),
                }
            }
            // Valores legados em claro (anteriores ao backend DPAPI) seguem legíveis.
            other => Ok(other.cloned()),
        }
    }

    fn delete_secret(&self, credential_ref: &str) -> Result<()> {
        if self.backend == "keyring" {
            let _ = keyring_delete(credential_ref);
        }
        let path = self.secrets_file();
        if path.exists() {
            let mut map: HashMap<String, String> =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_default())
                    .unwrap_or_default();
            map.remove(credential_ref);
            let text = serde_json::to_string(&map).map_err(|e| AoryuError::Json(e))?;
            write_restricted(&path, &text)?;
        }
        Ok(())
    }
}

fn write_restricted(path: &std::path::Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

// ---- DPAPI (Windows): cifra do escopo do usuário atual via PowerShell ----
// Sem crate nativo novo: usa System.Security.Cryptography.ProtectedData do
// .NET presente no Windows PowerShell. O segredo trafega por stdin do
// processo filho (nunca pela linha de comando) e o resultado volta em base64.

const DPAPI_PREFIX: &str = "dpapi:";

fn dpapi_backend_preferred() -> bool {
    cfg!(target_os = "windows") && dpapi_available()
}

fn dpapi_available() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| match dpapi_encrypt("aoryu-dpapi-probe") {
        Ok(cipher) => dpapi_decrypt(&cipher)
            .map(|p| p == "aoryu-dpapi-probe")
            .unwrap_or(false),
        Err(_) => false,
    })
}

#[cfg(target_os = "windows")]
fn dpapi_run(script: &str, input: &str) -> std::result::Result<String, String> {
    use std::io::Write;
    let mut child = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input.as_bytes());
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(not(target_os = "windows"))]
fn dpapi_run(_script: &str, _input: &str) -> std::result::Result<String, String> {
    Err("DPAPI disponível apenas no Windows".to_string())
}

fn dpapi_encrypt(plain: &str) -> std::result::Result<String, String> {
    let script = concat!(
        "$ErrorActionPreference='Stop';",
        "Add-Type -AssemblyName System.Security;",
        "$s=[Console]::In.ReadToEnd();",
        "$b=[Text.Encoding]::UTF8.GetBytes($s);",
        "$e=[System.Security.Cryptography.ProtectedData]::Protect($b,$null,",
        "[System.Security.Cryptography.DataProtectionScope]::CurrentUser);",
        "[Console]::Out.Write([Convert]::ToBase64String($e))"
    );
    dpapi_run(script, plain)
}

fn dpapi_decrypt(cipher_b64: &str) -> std::result::Result<String, String> {
    let script = concat!(
        "$ErrorActionPreference='Stop';",
        "Add-Type -AssemblyName System.Security;",
        "$s=[Console]::In.ReadToEnd().Trim();",
        "$b=[Convert]::FromBase64String($s);",
        "$d=[System.Security.Cryptography.ProtectedData]::Unprotect($b,$null,",
        "[System.Security.Cryptography.DataProtectionScope]::CurrentUser);",
        "[Console]::Out.Write([Text.Encoding]::UTF8.GetString($d))"
    );
    dpapi_run(script, cipher_b64)
}

// ---- Keyring via CLI do sistema (sem depender de crate nativo pesado) ----

fn keyring_available() -> bool {
    // Tenta um set/get de teste com timeout curto via comandos do SO.
    keyring_set("__aoryu_probe__", "probe").is_ok() && keyring_delete("__aoryu_probe__").is_ok()
}

fn keyring_set(account: &str, secret: &str) -> std::result::Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        // No Windows o backend efetivo é "dpapi-file" (ver dpapi_encrypt):
        // o keyring genérico não é usado, por isso retornamos Err aqui.
        let _ = (account, secret);
        return Err("windows: backend dpapi-file".to_string());
    }
    #[cfg(target_os = "macos")]
    {
        let st = std::process::Command::new("security")
            .args([
                "add-generic-password",
                "-a",
                account,
                "-s",
                SERVICE,
                "-w",
                secret,
                "-U",
            ])
            .status()
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err("security add failed".to_string())
        }
    }
    #[cfg(target_os = "linux")]
    {
        let st = std::process::Command::new("secret-tool")
            .args([
                "store",
                "--label=AORYU",
                "service",
                SERVICE,
                "account",
                account,
            ])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                use std::io::Write;
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(secret.as_bytes());
                }
                child.wait()
            })
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err("secret-tool store failed".to_string())
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = (account, secret);
        Err("unsupported platform".to_string())
    }
}

fn keyring_get(account: &str) -> std::result::Result<Option<String>, String> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("security")
            .args(["find-generic-password", "-a", account, "-s", SERVICE, "-w"])
            .output()
            .map_err(|e| e.to_string())?;
        if out.status.success() {
            Ok(Some(
                String::from_utf8_lossy(&out.stdout).trim().to_string(),
            ))
        } else {
            Ok(None)
        }
    }
    #[cfg(target_os = "linux")]
    {
        let out = std::process::Command::new("secret-tool")
            .args(["lookup", "service", SERVICE, "account", account])
            .output()
            .map_err(|e| e.to_string())?;
        if out.status.success() {
            Ok(Some(
                String::from_utf8_lossy(&out.stdout).trim().to_string(),
            ))
        } else {
            Ok(None)
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = account;
        Err("unsupported".to_string())
    }
}

fn keyring_delete(account: &str) -> std::result::Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let st = std::process::Command::new("security")
            .args(["delete-generic-password", "-a", account, "-s", SERVICE])
            .status()
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err("delete failed".to_string())
        }
    }
    #[cfg(target_os = "linux")]
    {
        let st = std::process::Command::new("secret-tool")
            .args(["clear", "service", SERVICE, "account", account])
            .status()
            .map_err(|e| e.to_string())?;
        if st.success() {
            Ok(())
        } else {
            Err("clear failed".to_string())
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = account;
        Err("unsupported".to_string())
    }
}

/// Helper público para outros crates chamarem ensure_dirs sem depender de core direto.
pub fn ensure_dirs_public() -> Result<()> {
    aoryu_core::ensure_dirs().map_err(AoryuError::Io)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_does_not_leak_secret() {
        let mut h = Sha256::new();
        h.update(b"sk-test");
        let fp = hex::encode(&h.finalize()[..4]);
        assert_eq!(fp.len(), 8);
        assert!(!fp.contains("sk-test"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn dpapi_roundtrip_hides_plaintext() {
        let cipher =
            dpapi_encrypt("sk-test-secret-123").expect("DPAPI encrypt deve funcionar no Windows");
        assert!(
            !cipher.contains("sk-test-secret-123"),
            "cifra vazou o claro"
        );
        let plain = dpapi_decrypt(&cipher).expect("DPAPI decrypt deve funcionar");
        assert_eq!(plain, "sk-test-secret-123");
        assert!(dpapi_available());
    }
}
