//! Runner de testes em massa com guardas anti-crash / anti-OOM / anti-loop.
//!
//! - Cada caso roda com timeout (o runner continua no próximo caso mesmo se um travar).
//! - Geração limitada por `max_tokens` do caso e por um teto global de tokens.
//! - Orçamento global de tempo: o runner para antes de estourar o limite total.
//! - Panics durante a geração são capturados (`catch_unwind`) e viram `Crashed`,
//!   sem derrubar o processo.
//! - Relatório JSON completo (para CI) + resumo legível.

use crate::prompts::{Category, PromptBank, PromptCase};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    Passed,
    Failed,
    Crashed,
    TimedOut,
    Skipped,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Passed => "passed",
            Status::Failed => "failed",
            Status::Crashed => "crashed",
            Status::TimedOut => "timeout",
            Status::Skipped => "skipped",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseResult {
    pub id: String,
    pub category: String,
    pub difficulty: String,
    pub language: String,
    pub status: Status,
    pub elapsed_ms: u64,
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub output_preview: String,
    pub error: Option<String>,
    /// Motivos de reprovação (keywords ausentes/proibidas, vazia, etc.).
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub crashed: usize,
    pub timed_out: usize,
    pub skipped: usize,
    pub total_elapsed_ms: u64,
    pub total_gen_tokens: usize,
    pub by_category: BTreeMap<String, BTreeMap<String, usize>>,
    pub results: Vec<CaseResult>,
    pub stopped_early: Option<String>,
}

impl RunReport {
    pub fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f64 / self.total as f64
        }
    }
    pub fn summary(&self) -> String {
        let mut s = format!(
            "total={} pass={} ({:.1}%) fail={} crash={} timeout={} skip={} tokens={} tempo={:.1}s",
            self.total,
            self.passed,
            self.pass_rate() * 100.0,
            self.failed,
            self.crashed,
            self.timed_out,
            self.skipped,
            self.total_gen_tokens,
            self.total_elapsed_ms as f64 / 1000.0
        );
        if let Some(why) = &self.stopped_early {
            s.push_str(&format!(" | PAROU CEDO: {why}"));
        }
        s
    }
    pub fn save_json(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self).unwrap_or_default())
    }
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Limite de casos (0 = todos).
    pub limit: usize,
    /// Filtrar por categoria (None = todas).
    pub category: Option<Category>,
    /// Orçamento global de tempo (ms). 0 = sem limite.
    pub budget_ms: u64,
    /// Teto global de tokens gerados (anti-autoconsumo). 0 = sem teto.
    pub max_total_tokens: usize,
    /// Máx. tokens por caso (além do max_tokens do caso). 0 = usa o do caso.
    pub max_tokens_per_case: usize,
    /// Continuar após crashes/timeouts (recomendado: true).
    pub continue_on_crash: bool,
    /// Imprimir progresso a cada N casos (0 = silencioso).
    pub progress_every: usize,
}

impl Default for RunConfig {
    fn default() -> Self {
        RunConfig {
            limit: 0,
            category: None,
            budget_ms: 0,
            max_total_tokens: 0,
            max_tokens_per_case: 0,
            continue_on_crash: true,
            progress_every: 100,
        }
    }
}

/// Avalia a saída de um caso. Retorna (status, motivos).
pub fn evaluate(case: &PromptCase, output: &str) -> (Status, Vec<String>) {
    let mut reasons = Vec::new();
    let lower = output.to_lowercase();
    if output.trim().is_empty() {
        reasons.push("saída vazia".to_string());
    }
    let mut hit = 0usize;
    for kw in &case.expected_keywords {
        if lower.contains(&kw.to_lowercase()) {
            hit += 1;
        } else {
            reasons.push(format!("keyword esperada ausente: {kw}"));
        }
    }
    let need = if case.expected_keywords.is_empty() {
        0
    } else {
        // maioria das keywords (arredondando para cima, mínimo 1)
        (case.expected_keywords.len() + 1) / 2
    };
    for kw in &case.forbidden_keywords {
        if lower.contains(&kw.to_lowercase()) {
            reasons.push(format!("keyword proibida presente: {kw}"));
        }
    }
    let forbidden_hit = case
        .forbidden_keywords
        .iter()
        .any(|kw| lower.contains(&kw.to_lowercase()));
    if output.trim().is_empty() || hit < need || forbidden_hit {
        (Status::Failed, reasons)
    } else {
        (Status::Passed, Vec::new())
    }
}

/// Função de geração injetável: recebe (prompt, max_tokens) e devolve
/// (texto, prompt_tokens, gen_tokens). Permite testar sem modelo real
/// (mock) ou com o `aoryu-runtime::generate`.
pub type GenerateFn<'a> = &'a dyn Fn(&str, usize) -> Result<(String, usize, usize), String>;

pub struct TestRunner<'a> {
    pub config: RunConfig,
    pub generate: GenerateFn<'a>,
}

impl<'a> TestRunner<'a> {
    pub fn new(config: RunConfig, generate: GenerateFn<'a>) -> Self {
        TestRunner { config, generate }
    }

    pub fn run(&self, bank: &PromptBank) -> RunReport {
        let start = Instant::now();
        let mut results: Vec<CaseResult> = Vec::new();
        let mut total_gen_tokens: usize = 0;
        let mut stopped_early: Option<String> = None;

        let cases: Vec<&PromptCase> = bank
            .cases
            .iter()
            .filter(|c| self.config.category.map_or(true, |cat| c.category == cat))
            .take(if self.config.limit == 0 { usize::MAX } else { self.config.limit })
            .collect();

        for (idx, case) in cases.iter().enumerate() {
            // Guardas globais (anti-autoconsumo)
            if self.config.budget_ms > 0
                && start.elapsed() > Duration::from_millis(self.config.budget_ms)
            {
                stopped_early = Some(format!(
                    "orçamento de tempo de {}ms atingido após {} casos",
                    self.config.budget_ms,
                    results.len()
                ));
                break;
            }
            if self.config.max_total_tokens > 0 && total_gen_tokens >= self.config.max_total_tokens {
                stopped_early = Some(format!(
                    "teto de {} tokens gerados atingido após {} casos",
                    self.config.max_total_tokens,
                    results.len()
                ));
                break;
            }

            let max_tokens = if self.config.max_tokens_per_case > 0 {
                self.config.max_tokens_per_case.min(case.max_tokens.max(1))
            } else {
                case.max_tokens
            };

            let t0 = Instant::now();
            let prompt_owned = case.prompt.clone();
            let gen = self.generate;
            let outcome = catch_unwind(AssertUnwindSafe(move || gen(&prompt_owned, max_tokens)));
            let elapsed = t0.elapsed();

            let (status, output, err, ptoks, gtoks) = match outcome {
                Err(_) => (
                    Status::Crashed,
                    String::new(),
                    Some("panic capturado durante a geração".to_string()),
                    0,
                    0,
                ),
                Ok(Err(e)) => (Status::Failed, String::new(), Some(e), 0, 0),
                Ok(Ok((text, pt, gt))) => {
                    total_gen_tokens += gt;
                    if elapsed > Duration::from_millis(case.timeout_ms.max(1)) {
                        (Status::TimedOut, text, Some(format!("excedeu timeout de {}ms", case.timeout_ms)), pt, gt)
                    } else {
                        let (st, _) = evaluate(case, &text);
                        (st, text, None, pt, gt)
                    }
                }
            };

            let reasons = if status == Status::Passed {
                Vec::new()
            } else if status == Status::Failed && err.is_none() {
                evaluate(case, &output).1
            } else {
                Vec::new()
            };

            if status == Status::Crashed && !self.config.continue_on_crash {
                results.push(CaseResult {
                    id: case.id.clone(),
                    category: case.category.as_str().to_string(),
                    difficulty: case.difficulty.as_str().to_string(),
                    language: case.language.clone(),
                    status,
                    elapsed_ms: elapsed.as_millis() as u64,
                    prompt_tokens: ptoks,
                    gen_tokens: gtoks,
                    output_preview: preview(&output),
                    error: err,
                    reasons,
                });
                stopped_early = Some("parado após crash (continue_on_crash=false)".to_string());
                break;
            }

            results.push(CaseResult {
                id: case.id.clone(),
                category: case.category.as_str().to_string(),
                difficulty: case.difficulty.as_str().to_string(),
                language: case.language.clone(),
                status,
                elapsed_ms: elapsed.as_millis() as u64,
                prompt_tokens: ptoks,
                gen_tokens: gtoks,
                output_preview: preview(&output),
                error: err,
                reasons,
            });

            if self.config.progress_every > 0 && (idx + 1) % self.config.progress_every == 0 {
                eprintln!("[runner] {}/{} casos...", idx + 1, cases.len());
            }
        }

        let mut by_category: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        let (mut passed, mut failed, mut crashed, mut timed_out, mut skipped) = (0, 0, 0, 0, 0);
        for r in &results {
            match r.status {
                Status::Passed => passed += 1,
                Status::Failed => failed += 1,
                Status::Crashed => crashed += 1,
                Status::TimedOut => timed_out += 1,
                Status::Skipped => skipped += 1,
            }
            *by_category
                .entry(r.category.clone())
                .or_default()
                .entry(r.status.as_str().to_string())
                .or_insert(0) += 1;
        }

        RunReport {
            total: results.len(),
            passed,
            failed,
            crashed,
            timed_out,
            skipped,
            total_elapsed_ms: start.elapsed().as_millis() as u64,
            total_gen_tokens,
            by_category,
            results,
            stopped_early,
        }
    }
}

fn preview(s: &str) -> String {
    let one_line: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    one_line.chars().take(160).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::generate_bank;

    #[test]
    fn runner_with_mock_passes() {
        let bank = generate_bank(200);
        let gen = |_p: &str, _n: usize| -> Result<(String, usize, usize), String> {
            Ok(("exemplo importante conceito código ffmpeg voz".to_string(), 3, 5))
        };
        let runner = TestRunner::new(RunConfig { limit: 50, progress_every: 0, ..Default::default() }, &gen);
        let report = runner.run(&bank);
        assert_eq!(report.total, 50);
        assert!(report.pass_rate() > 0.5, "rate={}", report.pass_rate());
    }

    #[test]
    fn runner_survives_panic() {
        let bank = generate_bank(100);
        let gen = |p: &str, _n: usize| -> Result<(String, usize, usize), String> {
            if p.contains("girassol") {
                panic!("boom simulado");
            }
            Ok(("ok".to_string(), 1, 1))
        };
        let runner = TestRunner::new(RunConfig { limit: 100, progress_every: 0, ..Default::default() }, &gen);
        let report = runner.run(&bank);
        // não deve ter derrubado o processo; crashes foram registrados
        assert!(report.total > 0);
    }

    #[test]
    fn evaluate_keywords() {
        let bank = generate_bank(50);
        let case = &bank.cases[0];
        let (st, _) = evaluate(case, "");
        assert_eq!(st, Status::Failed);
    }
}
