//! ProgBench: testes de programação AVANÇADOS com juiz real.
//!
//! Para cada tarefa: pede código ao modelo, extrai o bloco de código,
//! compila/executa (rustc/python3/node quando disponíveis) e roda casos
//! de entrada/saída conhecidos. Classifica o erro:
//! `NoCode` (não gerou código), `CompileError`, `RuntimeError`, `WrongAnswer`,
//! `Timeout`, `Passed`. Gera contagem de erros por categoria e por tarefa.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lang {
    Rust,
    Python,
    JavaScript,
}

impl Lang {
    pub fn as_str(&self) -> &'static str {
        match self {
            Lang::Rust => "rust",
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
        }
    }
    pub fn tool(&self) -> Option<&'static str> {
        match self {
            Lang::Rust => Some("rustc"),
            Lang::Python => Some("python3"),
            Lang::JavaScript => Some("node"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgTask {
    pub id: String,
    pub title: String,
    pub lang: Lang,
    pub prompt: String,
    /// Função/assinatura esperada (pista no prompt).
    pub signature: String,
    /// (entrada stdin, saída esperada trim) — programa completo lê stdin e imprime.
    pub tests: Vec<(String, String)>,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgStatus {
    Passed,
    WrongAnswer,
    CompileError,
    RuntimeError,
    NoCode,
    Timeout,
    ToolMissing,
}

impl ProgStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProgStatus::Passed => "passed",
            ProgStatus::WrongAnswer => "wrong_answer",
            ProgStatus::CompileError => "compile_error",
            ProgStatus::RuntimeError => "runtime_error",
            ProgStatus::NoCode => "no_code",
            ProgStatus::Timeout => "timeout",
            ProgStatus::ToolMissing => "tool_missing",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgResult {
    pub task_id: String,
    pub title: String,
    pub lang: String,
    pub status: ProgStatus,
    pub tests_passed: usize,
    pub tests_total: usize,
    pub elapsed_ms: u64,
    pub code_preview: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgReport {
    pub total_tasks: usize,
    pub passed: usize,
    pub by_status: BTreeMap<String, usize>,
    pub by_lang: BTreeMap<String, BTreeMap<String, usize>>,
    pub total_elapsed_ms: u64,
    pub results: Vec<ProgResult>,
}

impl ProgReport {
    pub fn pass_rate(&self) -> f64 {
        if self.total_tasks == 0 { 0.0 } else { self.passed as f64 / self.total_tasks as f64 }
    }
    pub fn summary(&self) -> String {
        let mut s = format!(
            "tarefas={} passaram={} ({:.1}%) tempo={:.1}s | erros: ",
            self.total_tasks,
            self.passed,
            self.pass_rate() * 100.0,
            self.total_elapsed_ms as f64 / 1000.0
        );
        let parts: Vec<String> = self
            .by_status
            .iter()
            .filter(|(k, _)| *k != "passed")
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        if parts.is_empty() {
            s.push_str("nenhum");
        } else {
            s.push_str(&parts.join(" "));
        }
        s
    }
    pub fn save_json(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self).unwrap_or_default())
    }
}

/// Extrai o primeiro bloco de código cercado (```lang ... ```) ou, na falta,
/// o primeiro bloco ``` ... ```. Se não houver cerca, retorna o texto todo
/// apenas se ele parecer código (contém chaves/def/fn).
pub fn extract_code(text: &str) -> Option<String> {
    let mut best: Option<String> = None;
    let mut cur: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            if let Some(done) = cur.take() {
                if best.is_none() && !done.trim().is_empty() {
                    best = Some(done);
                }
            } else {
                cur = Some(String::new());
            }
            continue;
        }
        if let Some(buf) = cur.as_mut() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    if let Some(done) = cur {
        if best.is_none() && !done.trim().is_empty() {
            best = Some(done);
        }
    }
    if let Some(code) = best {
        return Some(code);
    }
    let looks_like_code = text.contains("fn main") || text.contains("def ") || text.contains("=>") || text.contains("console.log");
    if looks_like_code {
        Some(text.to_string())
    } else {
        None
    }
}

fn tool_available(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_with_timeout(mut cmd: Command, stdin_data: &str, timeout: Duration) -> Result<(String, bool), String> {
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn: {e}"))?;
    // Escreve o stdin em thread separada (evita deadlock e garante EOF ao fechar).
    let mut stdin_handle = child.stdin.take();
    let data = stdin_data.to_string();
    let writer = std::thread::spawn(move || {
        use std::io::Write;
        if let Some(si) = stdin_handle.as_mut() {
            let _ = si.write_all(data.as_bytes());
            let _ = si.flush();
        }
        // stdin_handle é dropado aqui -> EOF para o filho.
    });
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                let _ = writer.join();
                // Lê stdout/stderr restantes via wait_with_output (child já terminou).
                let out = child.wait_with_output().map_err(|e| e.to_string())?;
                let mut text = String::from_utf8_lossy(&out.stdout).to_string();
                if !out.status.success() {
                    let err = String::from_utf8_lossy(&out.stderr).to_string();
                    text.push_str(&err);
                }
                return Ok((text, out.status.success()));
            }
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    return Err("timeout".to_string());
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// Julga a saída do modelo para uma tarefa: extrai código, compila e testa.
pub fn judge(task: &ProgTask, model_output: &str) -> ProgResult {
    let t0 = Instant::now();
    let base = ProgResult {
        task_id: task.id.clone(),
        title: task.title.clone(),
        lang: task.lang.as_str().to_string(),
        status: ProgStatus::NoCode,
        tests_passed: 0,
        tests_total: task.tests.len(),
        elapsed_ms: 0,
        code_preview: String::new(),
        detail: String::new(),
    };

    let tool = match task.lang.tool() {
        Some(t) => t,
        None => return ProgResult { status: ProgStatus::ToolMissing, detail: "linguagem sem toolchain".into(), ..base },
    };
    if !tool_available(tool) {
        return ProgResult {
            status: ProgStatus::ToolMissing,
            detail: format!("'{tool}' não encontrado neste computador"),
            ..base
        };
    }

    let code = match extract_code(model_output) {
        Some(c) => c,
        None => {
            return ProgResult {
                status: ProgStatus::NoCode,
                detail: "o modelo não colocou código em bloco ```".into(),
                code_preview: model_output.chars().take(160).collect(),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ..base
            }
        }
    };
    let code_preview: String = code.chars().take(240).collect();

    // Prepara arquivos temporários únicos (processo + contador atômico: testes paralelos não colidem).
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let uniq = format!("{}_{}_{}", std::process::id(), n, task.id.replace('-', "_"));
    let dir = std::env::temp_dir().join(format!("aoryu_progbench_{uniq}"));
    let _ = std::fs::create_dir_all(&dir);
    let timeout = Duration::from_millis(task.timeout_ms.max(500));

    let (run_cmd_factory, compile_ok): (Box<dyn Fn(&str) -> Command>, bool) = match task.lang {
        Lang::Python => {
            let src = dir.join("main.py");
            let _ = std::fs::write(&src, &code);
            let src_c = src.clone();
            (Box::new(move |_input: &str| {
                let mut c = Command::new("python3");
                c.arg(&src_c);
                c
            }), true)
        }
        Lang::JavaScript => {
            let src = dir.join("main.js");
            let _ = std::fs::write(&src, &code);
            let src_c = src.clone();
            (Box::new(move |_input: &str| {
                let mut c = Command::new("node");
                c.arg(&src_c);
                c
            }), true)
        }
        Lang::Rust => {
            let src = dir.join("main.rs");
            let exe = dir.join("prog");
            let _ = std::fs::write(&src, &code);
            let mut cc = Command::new("rustc");
            cc.arg("-O").arg(&src).arg("-o").arg(&exe);
            let compiled = run_with_timeout(cc, "", Duration::from_secs(60));
            match compiled {
                Ok((_, true)) => {
                    let exe_c = exe.clone();
                    (Box::new(move |_input: &str| Command::new(&exe_c)), true)
                }
                Ok((out, false)) => {
                    let _ = std::fs::remove_dir_all(&dir);
                    return ProgResult {
                        status: ProgStatus::CompileError,
                        detail: out.chars().take(600).collect(),
                        code_preview,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ..base
                    };
                }
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&dir);
                    return ProgResult {
                        status: ProgStatus::CompileError,
                        detail: format!("rustc falhou: {e}"),
                        code_preview,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ..base
                    };
                }
            }
        }
    };
    let _ = compile_ok;

    let mut passed = 0usize;
    let mut first_failure = String::new();
    let mut saw_runtime_error = false;
    let mut saw_timeout = false;
    for (input, expected) in &task.tests {
        let cmd = run_cmd_factory(input);
        match run_with_timeout(cmd, input, timeout) {
            Err(_) => {
                saw_timeout = true;
                if first_failure.is_empty() {
                    first_failure = format!("timeout ao processar entrada: {}", input.trim());
                }
            }
            Ok((out, success)) => {
                if !success {
                    saw_runtime_error = true;
                    if first_failure.is_empty() {
                        first_failure = format!("erro de execução: {}", out.chars().take(300).collect::<String>());
                    }
                    continue;
                }
                if out.trim() == expected.trim() {
                    passed += 1;
                } else if first_failure.is_empty() {
                    first_failure = format!(
                        "entrada '{}' -> esperado '{}', obteve '{}'",
                        input.trim(),
                        expected.trim(),
                        out.trim()
                    );
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);

    let status = if passed == task.tests.len() && !task.tests.is_empty() {
        ProgStatus::Passed
    } else if saw_timeout && passed == 0 {
        ProgStatus::Timeout
    } else if saw_runtime_error && passed == 0 {
        ProgStatus::RuntimeError
    } else {
        ProgStatus::WrongAnswer
    };

    ProgResult {
        status,
        tests_passed: passed,
        detail: if status == ProgStatus::Passed { "todos os casos passaram".to_string() } else { first_failure },
        code_preview,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        ..base
    }
}

/// Banco de tarefas avançadas de programação (programa completo: lê stdin, imprime resposta).
pub fn prog_tasks() -> Vec<ProgTask> {
    let mut v: Vec<ProgTask> = Vec::new();
    let mut add = |id: &str, title: &str, lang: Lang, prompt: &str, sig: &str, tests: Vec<(&str, &str)>| {
        v.push(ProgTask {
            id: id.to_string(),
            title: title.to_string(),
            lang,
            prompt: prompt.to_string(),
            signature: sig.to_string(),
            tests: tests.into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            timeout_ms: 10_000,
        });
    };

    // ---- Rust ----
    add("rust-fizzbuzz", "FizzBuzz até N (Rust)", Lang::Rust,
        "Escreva um programa Rust completo (com fn main) que lê um inteiro N da stdin e imprime os números de 1 até N, um por linha: múltiplos de 3 viram \"Fizz\", de 5 viram \"Buzz\", de ambos \"FizzBuzz\". Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê N da stdin",
        vec![("15\n", "1\n2\nFizz\n4\nBuzz\nFizz\n7\n8\nFizz\nBuzz\n11\nFizz\n13\n14\nFizzBuzz"), ("5\n", "1\n2\nFizz\n4\nBuzz"), ("1\n", "1")]);
    add("rust-reverse", "Inverter string (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê uma linha da stdin e imprime a linha invertida (sem o \\n final). Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê linha, imprime reverso",
        vec![("hello\n", "olleh"), ("Rust 2021\n", "1202 tsuR"), ("\n", "")]);
    add("rust-prime", "Primos até N (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê N da stdin e imprime, separados por espaço em uma única linha, todos os números primos de 2 até N. Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê N, imprime primos",
        vec![("20\n", "2 3 5 7 11 13 17 19"), ("10\n", "2 3 5 7"), ("2\n", "2")]);
    add("rust-palindrome", "Palíndromo (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê uma palavra da stdin e imprime \"SIM\" se for palíndroma (ignorando maiúsculas) e \"NAO\" caso contrário. Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê palavra",
        vec![("ovo\n", "SIM"), ("casa\n", "NAO"), ("Ana\n", "SIM")]);
    add("rust-gcd", "MDC de dois números (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê dois inteiros A B da stdin (separados por espaço) e imprime o máximo divisor comum. Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê A B",
        vec![("48 18\n", "6"), ("17 5\n", "1"), ("100 75\n", "25")]);
    add("rust-wordcount", "Contar palavras (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê uma linha da stdin e imprime quantas palavras ela tem (separadas por espaços). Linha vazia = 0. Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê linha",
        vec![("um dois tres quatro\n", "4"), ("ola\n", "1"), ("\n", "0")]);
    add("rust-sortdesc", "Ordenar decrescente (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê números inteiros separados por espaço de uma linha da stdin e imprime-os em ordem decrescente, separados por espaço. Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê números",
        vec![("3 1 4 1 5 9\n", "9 5 4 3 1 1"), ("10 2 7\n", "10 7 2")]);
    add("rust-fib", "Fibonacci (Rust)", Lang::Rust,
        "Escreva um programa Rust completo que lê N da stdin e imprime o N-ésimo número de Fibonacci (F(0)=0, F(1)=1). Responda SOMENTE com o código em um bloco ```rust.",
        "fn main() // lê N",
        vec![("10\n", "55"), ("0\n", "0"), ("7\n", "13")]);

    // ---- Python ----
    add("py-anagram", "Anagrama (Python)", Lang::Python,
        "Escreva um programa Python completo que lê duas linhas da stdin (palavras) e imprime \"SIM\" se forem anagramas (ignorando maiúsculas e espaços) e \"NAO\" caso contrário. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê 2 linhas",
        vec![("amor\nroma\n", "SIM"), ("casa\nsaca\n", "SIM"), ("hello\nworld\n", "NAO")]);
    add("py-sum-even", "Soma de pares (Python)", Lang::Python,
        "Escreva um programa Python completo que lê inteiros separados por espaço de uma linha da stdin e imprime a soma apenas dos números pares. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê números",
        vec![("1 2 3 4 5 6\n", "12"), ("1 3 5\n", "0"), ("10\n", "10")]);
    add("py-caesar", "Cifra de César (Python)", Lang::Python,
        "Escreva um programa Python completo que lê uma linha da stdin, aplica a cifra de César com deslocamento 3 (apenas letras, preservando maiúsculas/minúsculas) e imprime o resultado. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê linha, shift 3",
        vec![("abc XYZ\n", "def ABC"), ("Zebra\n", "Cheud")]);
    add("py-binary-search", "Busca binária (Python)", Lang::Python,
        "Escreva um programa Python completo que lê da stdin: linha 1 = lista ordenada de inteiros separados por espaço; linha 2 = alvo. Imprima o índice do alvo ou -1 se não existir. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê lista e alvo",
        vec![("1 3 5 7 9\n7\n", "3"), ("1 3 5 7 9\n4\n", "-1"), ("2 4 6 8\n2\n", "0")]);
    add("py-merge", "Mesclar listas ordenadas (Python)", Lang::Python,
        "Escreva um programa Python completo que lê duas linhas da stdin, cada uma uma lista ordenada de inteiros separados por espaço, e imprime a lista mesclada em ordem crescente, separada por espaço. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê 2 listas",
        vec![("1 3 5\n2 4 6\n", "1 2 3 4 5 6"), ("1 2\n10 20 30\n", "1 2 10 20 30")]);
    add("py-vowels", "Contar vogais (Python)", Lang::Python,
        "Escreva um programa Python completo que lê uma linha da stdin e imprime quantas vogais (a e i o u, maiúsculas ou minúsculas) ela contém. Responda SOMENTE com o código em um bloco ```python.",
        "def main() // lê linha",
        vec![("programacao\n", "5"), ("xyz\n", "0"), ("AeIoU\n", "5")]);

    // ---- JavaScript ----
    add("js-unique", "Remover duplicados (JS)", Lang::JavaScript,
        "Escreva um programa Node.js completo que lê inteiros separados por espaço de uma linha da stdin e imprime a lista sem duplicados, preservando a primeira ocorrência de cada valor. Responda SOMENTE com o código em um bloco ```javascript.",
        "main() // lê números via fs.readFileSync(0)",
        vec![("1 2 2 3 1 4\n", "1 2 3 4"), ("5 5 5\n", "5"), ("3 1 3 2 1\n", "3 1 2")]);
    add("js-factorial", "Fatorial (JS)", Lang::JavaScript,
        "Escreva um programa Node.js completo que lê um inteiro N da stdin e imprime N! (fatorial). Responda SOMENTE com o código em um bloco ```javascript.",
        "main() // lê N via fs.readFileSync(0)",
        vec![("5\n", "120"), ("0\n", "1"), ("10\n", "3628800")]);
    add("js-titlecase", "Title Case (JS)", Lang::JavaScript,
        "Escreva um programa Node.js completo que lê uma frase da stdin e imprime a frase com a primeira letra de cada palavra em maiúscula e o resto em minúscula. Responda SOMENTE com o código em um bloco ```javascript.",
        "main() // lê frase via fs.readFileSync(0)",
        vec![("ola MUNDO cruel\n", "Ola Mundo Cruel"), ("aoryu engine rust\n", "Aoryu Engine Rust")]);

    v
}

/// Roda o ProgBench: `generate(prompt) -> texto do modelo` é injetado.
pub fn run_progbench<F>(generate: F) -> ProgReport
where
    F: Fn(&str) -> String,
{
    let start = Instant::now();
    let tasks = prog_tasks();
    let mut results = Vec::new();
    let mut by_status: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_lang: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut passed = 0usize;

    for task in &tasks {
        let output = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(&task.prompt)))
            .unwrap_or_else(|_| "/* panic na geração */".to_string());
        let res = judge(task, &output);
        if res.status == ProgStatus::Passed {
            passed += 1;
        }
        *by_status.entry(res.status.as_str().to_string()).or_insert(0) += 1;
        *by_lang
            .entry(res.lang.clone())
            .or_default()
            .entry(res.status.as_str().to_string())
            .or_insert(0) += 1;
        results.push(res);
    }

    ProgReport {
        total_tasks: tasks.len(),
        passed,
        by_status,
        by_lang,
        total_elapsed_ms: start.elapsed().as_millis() as u64,
        results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_fenced_code() {
        let t = "Aqui está:\n```rust\nfn main() {}\n```\nPronto!";
        assert!(extract_code(t).unwrap().contains("fn main"));
        assert!(extract_code("só texto, sem código nenhum aqui").is_none());
    }

    #[test]
    fn judge_python_correct() {
        let tasks = prog_tasks();
        let task = tasks.iter().find(|t| t.id == "py-sum-even").unwrap();
        let good = "```python\nimport sys\ndata = sys.stdin.read().strip().split()\nnums = [int(x) for x in data]\nprint(sum(n for n in nums if n % 2 == 0))\n```";
        let r = judge(task, good);
        assert_eq!(r.status, ProgStatus::Passed, "detail={}", r.detail);
    }

    #[test]
    fn judge_wrong_answer_detected() {
        let tasks = prog_tasks();
        let task = tasks.iter().find(|t| t.id == "py-sum-even").unwrap();
        let bad = "```python\nimport sys\nprint(0)\n```";
        let r = judge(task, bad);
        assert_eq!(r.status, ProgStatus::WrongAnswer);
    }

    #[test]
    fn judge_no_code_detected() {
        let tasks = prog_tasks();
        let task = tasks.iter().find(|t| t.id == "py-sum-even").unwrap();
        let r = judge(task, "Desculpe, não sei programar.");
        assert_eq!(r.status, ProgStatus::NoCode);
    }

    #[test]
    fn progbench_with_mock_generators() {
        // Mock que sempre devolve código correto mínimo para python soma-pares via tabela.
        let report = run_progbench(|prompt: &str| {
            if prompt.contains("pares") {
                "```python\nimport sys\ndata=sys.stdin.read().strip().split()\nprint(sum(int(x) for x in data if int(x)%2==0))\n```".to_string()
            } else {
                "não sei".to_string()
            }
        });
        assert!(report.total_tasks >= 17);
        assert!(report.passed >= 1);
    }
}
