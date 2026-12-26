//! Native Rust plugin example: math-tool
//!
//! This plugin provides basic math operations:
//! - add, subtract, multiply, divide
//! - sqrt, pow, abs
//! - trig: sin, cos, tan
//!
//! Usage: receives JSON via stdin, outputs JSON via stdout.
//! Format: {"op": "add", "a": 1.0, "b": 2.0} → {"result": 3.0}

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn main() {
    let stdin = io::stdin();
    let mut input = String::new();
    let _ = stdin.lock().read_line(&mut input);

    let req: Value = serde_json::from_str(&input).unwrap_or_else(|_| json!({}));

    let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let a = req.get("a").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let b = req.get("b").and_then(|v| v.as_f64()).unwrap_or(0.0);

    let result: Value = match op {
        "add" => json!({"result": a + b}),
        "subtract" => json!({"result": a - b}),
        "multiply" => json!({"result": a * b}),
        "divide" => {
            if b == 0.0 {
                json!({"error": "division by zero"})
            } else {
                json!({"result": a / b})
            }
        }
        "sqrt" => json!({"result": a.sqrt()}),
        "pow" => json!({"result": a.powf(b)}),
        "abs" => json!({"result": a.abs()}),
        "sin" => json!({"result": a.sin()}),
        "cos" => json!({"result": a.cos()}),
        "tan" => json!({"result": a.tan()}),
        "max" => json!({"result": a.max(b)}),
        "min" => json!({"result": a.min(b)}),
        "floor" => json!({"result": a.floor()}),
        "ceil" => json!({"result": a.ceil()}),
        "round" => json!({"result": a.round()}),
        _ => json!({"error": format!("unknown operation: {}", op)}),
    };

    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = handle.write_all(result.to_string().as_bytes());
    let _ = handle.write_all(b"\n");
}
