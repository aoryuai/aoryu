//! Erros do AORYU. Erros de provedores são normalizados para estes tipos
//! sem nunca incluir credenciais ou payloads sensíveis.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, AoryuError>;

#[derive(Debug, Error)]
pub enum AoryuError {
    #[error("configuração inválida: {0}")]
    Config(String),

    #[error("provedor não encontrado: {0}")]
    ProviderNotFound(String),

    #[error("conta não encontrada: {0}")]
    AccountNotFound(String),

    #[error("credencial ausente ou inválida para: {0}")]
    InvalidCredential(String),

    #[error("autenticação necessária: {0}")]
    AuthRequired(String),

    #[error("capacidade não suportada: {0}")]
    UnsupportedCapability(String),

    #[error("endpoint não suportado: {0}")]
    UnsupportedEndpoint(String),

    #[error("limite de requisições atingido (rate limit): {0}")]
    RateLimited(String),

    #[error("serviço indisponível: {0}")]
    ServiceUnavailable(String),

    #[error("erro de rede: {0}")]
    Network(String),

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("requisição inválida: {0}")]
    BadRequest(String),

    #[error("modelo não encontrado: {0}")]
    ModelNotFound(String),

    #[error("runtime local não encontrado ou não responde: {0}")]
    RuntimeUnavailable(String),

    #[error("operação cancelada")]
    Cancelled,

    #[error("permissão negada: {0}")]
    PermissionDenied(String),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Other(String),
}

impl AoryuError {
    pub fn other(msg: impl Into<String>) -> Self {
        AoryuError::Other(msg.into())
    }

    /// Classifica um erro HTTP de provedor sem vazar segredos.
    pub fn from_http_status(provider: &str, status: u16, body_hint: &str) -> Self {
        let hint = sanitize(body_hint, 300);
        match status {
            400 => AoryuError::BadRequest(format!("{provider}: HTTP 400 {hint}")),
            401 | 403 => AoryuError::InvalidCredential(format!("{provider}: HTTP {status} {hint}")),
            404 => AoryuError::ModelNotFound(format!("{provider}: HTTP 404 {hint}")),
            408 => AoryuError::Timeout(format!("{provider}: HTTP 408 {hint}")),
            429 => AoryuError::RateLimited(format!("{provider}: HTTP 429 {hint}")),
            500..=599 => {
                AoryuError::ServiceUnavailable(format!("{provider}: HTTP {status} {hint}"))
            }
            _ => AoryuError::Other(format!("{provider}: HTTP {status} {hint}")),
        }
    }

    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            AoryuError::RateLimited(_)
                | AoryuError::ServiceUnavailable(_)
                | AoryuError::Network(_)
                | AoryuError::Timeout(_)
        )
    }
}

/// Remove possíveis segredos de uma string de erro antes de exibir/logar.
pub fn sanitize(input: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_chars));
    let lower = input.to_ascii_lowercase();
    let mut skip_next = false;
    for (i, tok) in input.split_whitespace().enumerate() {
        let _ = i;
        if skip_next {
            skip_next = false;
            continue;
        }
        let t = tok.to_ascii_lowercase();
        if t.contains("authorization")
            || t.contains("api-key")
            || t.contains("apikey")
            || t.contains("bearer")
        {
            out.push_str("[REDACTED]");
            skip_next = true;
            continue;
        }
        if tok.starts_with("sk-")
            || tok.starts_with("Bearer ")
            || tok.len() > 64
                && tok
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                && (lower.contains("key") || lower.contains("token"))
        {
            out.push_str("[REDACTED]");
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
        if out.chars().count() >= max_chars {
            break;
        }
    }
    out.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_redacts_bearer() {
        let s = sanitize("erro Authorization: Bearer sk-secret123 fim", 200);
        assert!(!s.contains("sk-secret123"), "segredo vazou: {s}");
    }

    #[test]
    fn http_classification() {
        assert!(matches!(
            AoryuError::from_http_status("openai", 429, "slow down"),
            AoryuError::RateLimited(_)
        ));
        assert!(matches!(
            AoryuError::from_http_status("openai", 401, "bad key"),
            AoryuError::InvalidCredential(_)
        ));
    }
}
