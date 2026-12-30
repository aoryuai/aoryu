//! Cliente MCP (Model Context Protocol) mínimo via stdio (§17).
//!
//! Implementa o ciclo essencial e documentado do protocolo:
//! `initialize` → notificação `notifications/initialized` → `tools/list` →
//! `tools/call`, falando JSON-RPC 2.0 (uma mensagem por linha) com um
//! servidor MCP lançado como processo filho. Sem dependência de rede:
//! o servidor é local e morre com o cliente (`kill_on_drop` via Child::kill
//! explícito em `Drop`).

use aoryu_core::{AoryuError, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct McpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

fn split_command(command_line: &str) -> Vec<String> {
    // Divisão simples por espaços (aspas não são interpretadas; documentado
    // na ajuda do CLI). Mantém o comando executável como primeiro token.
    command_line
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

impl McpClient {
    /// Lança o servidor e executa o handshake `initialize`.
    pub fn start(command_line: &str) -> Result<(Self, Value)> {
        let parts = split_command(command_line);
        let (program, args) = parts
            .split_first()
            .ok_or_else(|| AoryuError::BadRequest("comando MCP vazio".into()))?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                AoryuError::RuntimeUnavailable(format!(
                    "falha ao iniciar servidor MCP '{program}': {e}"
                ))
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AoryuError::other("stdin do MCP indisponível"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AoryuError::other("stdout do MCP indisponível"))?;
        let mut client = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 0,
        };
        let init = client.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "aoryu-ai", "version": env!("CARGO_PKG_VERSION") }
            }),
        )?;
        client.notify("notifications/initialized", json!({}))?;
        Ok((client, init))
    }

    fn send_line(&mut self, value: &Value) -> Result<()> {
        let line = serde_json::to_string(value).map_err(AoryuError::Json)?;
        self.stdin
            .write_all(format!("{line}\n").as_bytes())
            .map_err(|e| AoryuError::Network(format!("MCP stdin: {e}")))?;
        self.stdin.flush().ok();
        Ok(())
    }

    /// Lê mensagens até encontrar a resposta com o `id` esperado
    /// (servidores podem enviar notificações antes da resposta).
    fn read_response(&mut self, id: u64) -> Result<Value> {
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| AoryuError::Network(format!("MCP stdout: {e}")))?;
            if n == 0 {
                return Err(AoryuError::RuntimeUnavailable(
                    "servidor MCP encerrou a conexão".into(),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => continue, // linha não-JSON (log do servidor): ignora
            };
            if msg.get("id").and_then(|v| v.as_u64()) == Some(id) {
                if let Some(err) = msg.get("error") {
                    return Err(AoryuError::other(format!("MCP erro: {err}")));
                }
                return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
            }
            // Notificação ou resposta de outro id: continua lendo.
        }
    }

    pub fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        self.send_line(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        self.read_response(id)
    }

    pub fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        self.send_line(&json!({"jsonrpc": "2.0", "method": method, "params": params}))
    }

    /// `tools/list`: retorna a lista bruta de ferramentas do servidor.
    pub fn list_tools(&mut self) -> Result<Value> {
        self.request("tools/list", json!({}))
    }

    /// `tools/call`: executa uma ferramenta e retorna o resultado bruto.
    pub fn call_tool(&mut self, name: &str, arguments: Value) -> Result<Value> {
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Extrai texto legível de um resultado `tools/call` do MCP
/// (`content[].text` quando o servidor o devolve nesse formato).
/// Descobre tools MCP com cache em disco (TTL). Evita spawn a cada iteração.
pub fn list_tools_cached(server_name: &str, command_line: &str, ttl_secs: u64) -> Result<Value> {
    let cache_dir = aoryu_core::data_dir().join("cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let safe = server_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    let cache_path = cache_dir.join(format!("mcp-tools-{safe}.json"));
    if let Ok(meta) = std::fs::metadata(&cache_path) {
        if let Ok(modified) = meta.modified() {
            if modified.elapsed().unwrap_or_default().as_secs() < ttl_secs {
                if let Ok(text) = std::fs::read_to_string(&cache_path) {
                    if let Ok(v) = serde_json::from_str::<Value>(&text) {
                        return Ok(v);
                    }
                }
            }
        }
    }
    let (mut client, _init) = McpClient::start(command_line)?;
    let tools = client.list_tools()?;
    let _ = std::fs::write(
        &cache_path,
        serde_json::to_string_pretty(&tools).unwrap_or_else(|_| "{}".into()),
    );
    Ok(tools)
}

pub fn extract_text(result: &Value) -> String {
    if let Some(content) = result.get("content").and_then(|c| c.as_array()) {
        let parts: Vec<String> = content
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(|t| t.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| Some(part.to_string()))
            })
            .collect();
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    result.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_command_simple() {
        assert_eq!(
            split_command("npx -y server-mcp"),
            vec!["npx", "-y", "server-mcp"]
        );
        assert!(split_command("  ").is_empty());
    }

    #[test]
    fn extract_text_from_content() {
        let v = json!({"content":[{"type":"text","text":"olá"}]});
        assert_eq!(extract_text(&v), "olá");
    }
}
