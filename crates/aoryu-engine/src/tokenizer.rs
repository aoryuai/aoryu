//! Tokenizer BPE (byte-level, estilo GPT-2/Qwen2) lido do próprio GGUF.
//!
//! Usa `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type` e
//! `tokenizer.ggml.merges`. Tokens especiais (controle/definidos pelo
//! usuário) são reconhecidos literalmente no texto e nunca passam pelo BPE.

use crate::gguf::GgufFile;
use aoryu_core::{AoryuError, Result};
use std::collections::HashMap;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_types: Vec<u32>,
    id_of: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    specials: Vec<(String, u32)>,
    pub eos_id: u32,
    pub bos_id: Option<u32>,
    pub im_start_id: Option<u32>,
    pub im_end_id: Option<u32>,
    greedy: bool,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::new();
    let mut n = 0u32;
    for b in 0..=255u8 {
        let direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if direct {
            b as char
        } else {
            let c = char::from_u32(256 + n).expect("unicode válido");
            n += 1;
            c
        };
        enc[b as usize] = c;
        dec.insert(c, b);
    }
    (enc, dec)
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let model = g
            .meta_str("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();
        if model != "gpt2" && model != "llama" {
            return Err(AoryuError::other(format!(
                "motor nativo: tokenizer '{model}' ainda não suportado (apenas BPE byte-level 'gpt2' de Qwen2/Llama3)"
            )));
        }
        let tokens = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_strings())
            .ok_or_else(|| AoryuError::other("GGUF sem tokenizer.ggml.tokens"))?;
        let token_types: Vec<u32> = g
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i64s())
            .map(|v| v.into_iter().map(|x| x as u32).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let merges_raw = g
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_strings())
            .unwrap_or_default();
        let (byte_enc, byte_dec) = build_byte_tables();
        let mut id_of = HashMap::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            id_of.insert(tok.clone(), i as u32);
            let ty = token_types.get(i).copied().unwrap_or(1);
            if ty == 3 || ty == 4 {
                specials.push((tok.clone(), i as u32));
            }
        }
        // Especiais mais longos primeiro (evita prefixo curto vencer).
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }
        let eos_id = g
            .meta_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .or_else(|| id_of.get("<|im_end|>").copied())
            .unwrap_or(0);
        let bos_id = g.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let im_start_id = id_of.get("<|im_start|>").copied();
        let im_end_id = id_of.get("<|im_end|>").copied();
        if merges.is_empty() && model == "gpt2" {
            return Err(AoryuError::other("GGUF sem tokenizer.ggml.merges (BPE)"));
        }
        // llama sem merges: usa fallback greedy por token mais longo (best-effort).
        let greedy = merges.is_empty() && model == "llama";
        Ok(Self {
            tokens,
            token_types,
            id_of,
            merges,
            byte_enc,
            byte_dec,
            specials,
            eos_id,
            bos_id,
            im_start_id,
            im_end_id,
            greedy,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.id_of.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        matches!(
            self.token_types.get(id as usize).copied().unwrap_or(1),
            3 | 4
        )
    }

    fn match_special<'a>(&self, text: &'a str) -> Option<(u32, usize)> {
        for (s, id) in &self.specials {
            if text.starts_with(s.as_str()) {
                return Some((*id, s.len()));
            }
        }
        None
    }

    /// Codifica texto em tokens; tokens especiais conhecidos são reconhecidos
    /// literalmente (ex.: `<|im_start|>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut normal_start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            if text.is_char_boundary(i) {
                if let Some((id, len)) = self.match_special(&text[i..]) {
                    if normal_start < i {
                        self.encode_normal(&text[normal_start..i], &mut out);
                    }
                    out.push(id);
                    i += len;
                    normal_start = i;
                    continue;
                }
            }
            i += text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        }
        if normal_start < text.len() {
            self.encode_normal(&text[normal_start..], &mut out);
        }
        out
    }

    fn encode_normal(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if self.greedy {
            self.encode_greedy(text, out);
            return;
        }
        let mut symbols: Vec<String> = text
            .bytes()
            .map(|b| self.byte_enc[b as usize].to_string())
            .collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            if symbols.len() >= 2 {
                for i in 0..symbols.len() - 1 {
                    let pair = (symbols[i].clone(), symbols[i + 1].clone());
                    if let Some(&rank) = self.merges.get(&pair) {
                        if best.map_or(true, |(r, _)| rank < r) {
                            best = Some((rank, i));
                        }
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let merged = format!("{}{}", symbols[pos], symbols[pos + 1]);
            symbols.splice(pos..pos + 2, [merged]);
        }
        for s in &symbols {
            if let Some(&id) = self.id_of.get(s) {
                out.push(id);
            } else {
                // Fallback: codifica byte a byte.
                for c in s.chars() {
                    if let Some(&b) = self.byte_dec.get(&c) {
                        if let Some(&id) = self.id_of.get(&self.byte_enc[b as usize].to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn encode_greedy(&self, text: &str, out: &mut Vec<u32>) {
        // Fallback simples para tokenizer llama/sentencepiece sem merges.
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let mut matched = false;
            let max_len = std::cmp::min(chars.len() - i, 32);
            let mut len = max_len;
            while len > 0 {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.id_of.get(&cand) {
                    out.push(id);
                    i += len;
                    matched = true;
                    break;
                }
                let cand2 = format!("▁{}", cand);
                if let Some(&id) = self.id_of.get(&cand2) {
                    out.push(id);
                    i += len;
                    matched = true;
                    break;
                }
                len -= 1;
            }
            if !matched {
                let ch = chars[i];
                let mut buf = [0u8; 4];
                let bytes = ch.encode_utf8(&mut buf).as_bytes().to_vec();
                for b in bytes {
                    let tok = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.id_of.get(&tok) {
                        out.push(id);
                    } else {
                        let s = self.byte_enc[b as usize].to_string();
                        if let Some(&id) = self.id_of.get(&s) {
                            out.push(id);
                        }
                    }
                }
                i += 1;
            }
        }
    }

    /// Decodifica ids em texto (tokens de controle/usuário são omitidos).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self.token_types.get(id as usize).copied().unwrap_or(1);
            if ty == 3 || ty == 4 {
                continue;
            }
            for c in tok.chars() {
                if let Some(&b) = self.byte_dec.get(&c) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Formata uma conversa no template ChatML do Qwen e devolve os tokens do
    /// prompt até `<|im_start|>assistant\n`.
    pub fn chatml_encode(&self, system: Option<&str>, user: &str) -> Vec<u32> {
        let (Some(im_start), Some(im_end)) = (self.im_start_id, self.im_end_id) else {
            return self.encode(user);
        };
        let mut ids: Vec<u32> = Vec::new();
        let nl = self.encode("\n");
        if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
            ids.push(im_start);
            ids.extend(self.encode("system\n"));
            ids.extend(self.encode(sys));
            ids.push(im_end);
            ids.extend_from_slice(&nl);
        }
        ids.push(im_start);
        ids.extend(self.encode("user\n"));
        ids.extend(self.encode(user));
        ids.push(im_end);
        ids.extend_from_slice(&nl);
        ids.push(im_start);
        ids.extend(self.encode("assistant\n"));
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tables_are_bijective() {
        let (enc, dec) = build_byte_tables();
        for b in 0..=255u8 {
            assert_eq!(dec.get(&enc[b as usize]).copied(), Some(b));
        }
        assert_eq!(enc[b' ' as usize], 'Ġ');
        assert_eq!(enc[b'!' as usize], '!');
    }
}
