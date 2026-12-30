//! Process Manager — carrega/descarrega runtimes locais como processos
//! filhos gerenciados (foreground/background), registrando PID, porta e logs.
//!
//! Windows: Job Objects são o ideal para evitar órfãos; nesta fase usamos
//! encerramento explícito via PID registrado + `taskkill` controlado.
//! Nunca instalamos serviços do Windows automaticamente.

use aoryu_core::{data_dir, AoryuError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedProcess {
    pub id: String,
    pub runtime: String,
    pub model: Option<String>,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub base_url: String,
    pub command: String,
    /// Programa e args originais (para `restart`); vazios em registros antigos.
    #[serde(default)]
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    pub started_at: String,
    pub log_path: String,
    pub background: bool,
}

#[derive(Default)]
pub struct ProcessManager {
    children: Arc<Mutex<HashMap<String, Child>>>,
    registry: Arc<Mutex<HashMap<String, ManagedProcess>>>,
}

impl ProcessManager {
    /// Cria com o registry persistido já carregado: processos iniciados por
    /// invocações anteriores do CLI (ex.: `models load`) continuam visíveis
    /// e descarregáveis (`unload`/`restart`/`status`) em processos novos.
    /// Os handles `Child` ficam vazios — o encerramento usa o PID registrado.
    pub fn new() -> Self {
        let mut map: HashMap<String, ManagedProcess> = HashMap::new();
        let path = Self::registry_path();
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(list) = serde_json::from_str::<Vec<ManagedProcess>>(&text) {
                for mp in list {
                    map.insert(mp.id.clone(), mp);
                }
            }
        }
        Self {
            children: Arc::new(Mutex::new(HashMap::new())),
            registry: Arc::new(Mutex::new(map)),
        }
    }

    fn registry_path() -> PathBuf {
        data_dir().join("processes.json")
    }

    fn log_dir() -> PathBuf {
        data_dir().join("logs").join("runtimes")
    }

    /// Inicia um runtime local (ex.: llama-server) em background/foreground.
    pub async fn start(
        &self,
        id: &str,
        runtime: &str,
        model: Option<&str>,
        program: &str,
        args: &[String],
        port: Option<u16>,
        base_url: &str,
        background: bool,
    ) -> Result<ManagedProcess> {
        // Evita duplicados pelo mesmo id.
        {
            let reg = self.registry.lock().await;
            if reg.contains_key(id) {
                return Err(AoryuError::other(format!(
                    "processo '{id}' já está registrado/ativo"
                )));
            }
        }
        std::fs::create_dir_all(Self::log_dir())?;
        let log_path = Self::log_dir().join(format!("{id}.log"));
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(AoryuError::Io)?;

        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdout(Stdio::from(log_file.try_clone().map_err(AoryuError::Io)?))
            .stderr(Stdio::from(log_file))
            .stdin(Stdio::null());
        #[cfg(windows)]
        {
            // CREATE_NO_WINDOW para background não abrir console extra.
            use std::os::windows::process::CommandExt;
            if background {
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
        }
        let child = cmd.spawn().map_err(|e| {
            AoryuError::RuntimeUnavailable(format!("falha ao iniciar '{program}': {e}"))
        })?;
        let pid = child.id();
        let mp = ManagedProcess {
            id: id.to_string(),
            runtime: runtime.to_string(),
            model: model.map(|s| s.to_string()),
            pid: Some(pid),
            port,
            base_url: base_url.to_string(),
            command: format!("{program} {}", args.join(" ")),
            program: program.to_string(),
            args: args.to_vec(),
            started_at: chrono::Utc::now().to_rfc3339(),
            log_path: log_path.display().to_string(),
            background,
        };
        self.children.lock().await.insert(id.to_string(), child);
        self.registry
            .lock()
            .await
            .insert(id.to_string(), mp.clone());
        self.persist_registry().await;
        Ok(mp)
    }

    pub async fn stop(&self, id: &str) -> Result<()> {
        let mut children = self.children.lock().await;
        if let Some(mut child) = children.remove(id) {
            // Tenta encerramento gracioso; força apenas se necessário.
            let _ = child.kill();
            let _ = child.wait();
        } else if let Some(mp) = self.registry.lock().await.get(id).cloned() {
            if let Some(pid) = mp.pid {
                kill_pid(pid);
            }
        } else {
            return Err(AoryuError::other(format!("processo '{id}' não encontrado")));
        }
        self.registry.lock().await.remove(id);
        self.persist_registry().await;
        Ok(())
    }

    pub async fn list(&self) -> Vec<ManagedProcess> {
        self.registry.lock().await.values().cloned().collect()
    }

    pub async fn status(&self, id: &str) -> Result<ManagedProcess> {
        self.registry
            .lock()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| AoryuError::other(format!("processo '{id}' não encontrado")))
    }

    /// Reinicia reutilizando programa/args registrados (erro honesto em
    /// registros antigos sem comando estruturado).
    pub async fn restart(&self, id: &str) -> Result<ManagedProcess> {
        let mp = self.status(id).await?;
        if mp.program.is_empty() {
            return Err(AoryuError::other(format!(
                "processo '{id}' foi registrado antes do suporte a restart; descarregue e carregue novamente"
            )));
        }
        let (program, args, runtime, model, port, base_url, background) = (
            mp.program.clone(),
            mp.args.clone(),
            mp.runtime.clone(),
            mp.model.clone(),
            mp.port,
            mp.base_url.clone(),
            mp.background,
        );
        self.stop(id).await?;
        self.start(
            id,
            &runtime,
            model.as_deref(),
            &program,
            &args,
            port,
            &base_url,
            background,
        )
        .await
    }

    pub async fn stop_all(&self) -> usize {
        let ids: Vec<String> = self.registry.lock().await.keys().cloned().collect();
        let n = ids.len();
        for id in &ids {
            let _ = self.stop(id).await;
        }
        n
    }

    async fn persist_registry(&self) {
        let reg = self.registry.lock().await;
        let text =
            serde_json::to_string_pretty(&reg.values().collect::<Vec<_>>()).unwrap_or_default();
        let _ = std::fs::write(Self::registry_path(), text);
    }

    /// Recupera o registry persistido (sem os handles Child) após restart.
    pub async fn recover(&self) -> usize {
        let path = Self::registry_path();
        if !path.exists() {
            return 0;
        }
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(list) = serde_json::from_str::<Vec<ManagedProcess>>(&text) {
                let mut reg = self.registry.lock().await;
                for mp in list {
                    reg.insert(mp.id.clone(), mp);
                }
                return reg.len();
            }
        }
        0
    }
}

fn kill_pid(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill").args([&pid.to_string()]).status();
    }
}

/// Estima se um modelo GGUF cabe na VRAM/RAM disponíveis (heurística honesta).
/// Retorna (cabe, mensagem). Não presume que toda a VRAM está livre.
pub fn estimate_fit(
    model_size_mb: u64,
    vram_mb: Option<u64>,
    ram_mb: u64,
    reserve_fraction: f64,
) -> (bool, String) {
    // Reserva de sistema/overhead KV cache: ~20% além dos pesos.
    let needed = (model_size_mb as f64 * 1.2) as u64;
    if let Some(vram) = vram_mb {
        let usable = (vram as f64 * (1.0 - reserve_fraction)) as u64;
        if needed <= usable {
            return (
                true,
                format!("cabe na VRAM ({needed} MB estimados vs {usable} MB utilizáveis)"),
            );
        }
        // Offload parcial pode funcionar com RAM; avisamos em vez de bloquear.
        if needed <= ram_mb {
            return (false, format!(
                "não cabe totalmente na VRAM ({needed} MB vs {usable} MB utilizáveis); considere offload parcial para RAM ({} MB)",
                ram_mb
            ));
        }
        return (
            false,
            format!("modelo grande demais: {needed} MB estimados, RAM total {ram_mb} MB"),
        );
    }
    if needed <= ram_mb {
        (
            true,
            format!("cabe na RAM ({needed} MB estimados vs {ram_mb} MB) — execução em CPU"),
        )
    } else {
        (
            false,
            format!("modelo grande demais para a RAM: {needed} MB vs {ram_mb} MB"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_estimate() {
        let (ok, msg) = estimate_fit(8000, Some(12288), 24576, 0.15);
        assert!(ok, "{msg}");
        let (ok2, _) = estimate_fit(20000, Some(12288), 24576, 0.15);
        assert!(!ok2);
    }
}
