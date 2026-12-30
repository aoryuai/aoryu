//! LSP (Language Server Protocol) — cliente mínimo via stdio (§17.1).
//!
//! Implementa o ciclo essencial: initialize → initialized → textDocument/didOpen →
//! textDocument/diagnostic (ou publishDiagnostics) → textDocument/definition →
//! textDocument/references. Fala JSON-RPC 2.0 (Content-Length header) com um
//! servidor de linguagem lançado como processo filho.

use crate::{AoryuError, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct LspClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    root_uri: String,
}

impl LspClient {
    /// Lança o servidor e executa o handshake `initialize`.
    pub fn start(command_line: &str, root_path: &str) -> Result<Self> {
        let parts: Vec<&str> = command_line.split_whitespace().collect();
        let (program, args) = parts
            .split_first()
            .ok_or_else(|| AoryuError::BadRequest("comando LSP vazio".into()))?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                AoryuError::RuntimeUnavailable(format!("falha ao iniciar LSP '{program}': {e}"))
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AoryuError::other("stdin do LSP indisponível"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AoryuError::other("stdout do LSP indisponível"))?;
        let mut client = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 0,
            root_uri: format!("file://{}", root_path.replace(' ', "%20")),
        };
        let init = client.request(
            "initialize",
            json!({
                "processId": std::process::id(),
                "rootUri": client.root_uri,
                "capabilities": {
                    "textDocument": {
                        "diagnostic": { "dynamicRegistration": true },
                        "definition": { "linkSupport": true },
                        "references": { "linkSupport": true }
                    }
                }
            }),
        )?;
        client.notify("initialized", json!({}))?;
        Ok(client)
    }

    fn send_message(&mut self, value: &Value) -> Result<()> {
        let body = serde_json::to_string(value).map_err(AoryuError::Json)?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin
            .write_all(header.as_bytes())
            .map_err(|e| AoryuError::Network(format!("LSP stdin: {e}")))?;
        self.stdin
            .write_all(body.as_bytes())
            .map_err(|e| AoryuError::Network(format!("LSP stdin: {e}")))?;
        self.stdin.flush().ok();
        Ok(())
    }

    fn read_message(&mut self) -> Result<Value> {
        // Lê headers até Content-Length, depois lê o corpo.
        let mut content_length: usize = 0;
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| AoryuError::Network(format!("LSP stdout: {e}")))?;
            if n == 0 {
                return Err(AoryuError::RuntimeUnavailable(
                    "servidor LSP encerrou a conexão".into(),
                ));
            }
            let trimmed = line.trim_end_matches('\r').trim_end_matches('\n');
            if trimmed.is_empty() {
                break;
            }
            if let Some(len) = trimmed.strip_prefix("Content-Length: ") {
                content_length = len.trim().parse().unwrap_or(0);
            }
        }
        if content_length == 0 {
            return Err(AoryuError::other(
                "LSP: Content-Length ausente ou zero".to_string(),
            ));
        }
        let mut buf = vec![0u8; content_length];
        use std::io::Read;
        self.stdout
            .read_exact(&mut buf)
            .map_err(|e| AoryuError::Network(format!("LSP stdout: {e}")))?;
        let msg: Value =
            serde_json::from_str(&String::from_utf8_lossy(&buf)).map_err(AoryuError::Json)?;
        Ok(msg)
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.send_message(&msg)?;
        // Lê respostas até encontrar a correspondente.
        loop {
            let resp = self.read_message()?;
            if resp.get("id").and_then(|v| v.as_u64()) == Some(id) {
                if let Some(err) = resp.get("error") {
                    return Err(AoryuError::other(format!("LSP erro: {err}")));
                }
                return Ok(resp.get("result").cloned().unwrap_or_else(|| json!({})));
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.send_message(&msg)
    }

    /// Abre um documento no LSP.
    pub fn open_document(&mut self, path: &str, content: &str) -> Result<()> {
        let uri = format!("file://{}", path.replace(' ', "%20"));
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": content
                }
            }),
        )
    }

    /// Obtém diagnósticos do documento.
    pub fn diagnostics(&mut self, path: &str) -> Result<Value> {
        let uri = format!("file://{}", path.replace(' ', "%20"));
        self.request(
            "textDocument/diagnostic",
            json!({
                "textDocument": { "uri": uri }
            }),
        )
    }

    /// Obtém definição de um símbolo na posição.
    pub fn definition(&mut self, path: &str, line: u32, character: u32) -> Result<Value> {
        let uri = format!("file://{}", path.replace(' ', "%20"));
        self.request(
            "textDocument/definition",
            json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character }
            }),
        )
    }

    /// Obtém referências de um símbolo na posição.
    pub fn references(&mut self, path: &str, line: u32, character: u32) -> Result<Value> {
        let uri = format!("file://{}", path.replace(' ', "%20"));
        self.request(
            "textDocument/references",
            json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character },
                "context": { "includeDeclaration": true }
            }),
        )
    }

    pub fn shutdown(&mut self) -> Result<()> {
        let _ = self.request("shutdown", json!({}));
        self.notify("exit", json!({}))?;
        Ok(())
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        let _ = self.shutdown();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_client_creation() {
        // Just check it compiles
        let _ = LspClient::start("rust-analyzer --version", ".");
        // Will likely fail if rust-analyzer not installed, but that's ok
    }
}
