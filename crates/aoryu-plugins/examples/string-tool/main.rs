//! Native Rust plugin example: string-tool
//!
//! Provides string operations: uppercase, lowercase, reverse, length, trim, etc.
//!
//! Usage: {"op": "uppercase", "text": "hello"} → {"result": "HELLO"}

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn main() {
    let stdin = io::stdin();
    let mut input = String::new();
    let _ = stdin.lock().read_line(&mut input);

    let req: Value = serde_json::from_str(&input).unwrap_or_else(|_| json!({}));

    let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");

    let result: Value = match op {
        "uppercase" => json!({"result": text.to_uppercase()}),
        "lowercase" => json!({"result": text.to_lowercase()}),
        "trim" => json!({"result": text.trim()}),
        "reverse" => json!({"result": text.chars().rev().collect::<String>()}),
        "length" => json!({"result": text.len(), "chars": text.chars().count()}),
        "contains" => {
            let sub = req.get("sub").and_then(|v| v.as_str()).unwrap_or("");
            json!({"result": text.contains(sub)})
        }
        "replace" => {
            let from = req.get("from").and_then(|v| v.as_str()).unwrap_or("");
            let to = req.get("to").and_then(|v| v.as_str()).unwrap_or("");
            json!({"result": text.replace(from, to)})
        }
        "split" => {
            let delim = req.get("delim").and_then(|v| v.as_str()).unwrap_or(" ");
            let parts: Vec<&str> = text.split(delim).collect();
            json!({"result": parts})
        }
        "join" => {
            let parts: Vec<String> = req
                .get("parts")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let delim = req.get("delim").and_then(|v| v.as_str()).unwrap_or("");
            json!({"result": parts.join(delim)})
        }
        "repeat" => {
            let n = req.get("n").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            json!({"result": text.repeat(n)})
        }
        _ => json!({"error": format!("unknown operation: {}", op)}),
    };

    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = handle.write_all(result.to_string().as_bytes());
    let _ = handle.write_all(b"\n");
}
