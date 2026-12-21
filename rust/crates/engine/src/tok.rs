//! GPT-2 byte-level BPE tokenizer — the format used by SmolLM-family GGUF
//! files (`tokenizer.ggml.model = "gpt2"`). Vocab + merge ranks come straight
//! from the GGUF metadata; encoding is exact BPE merge simulation.

use std::collections::HashMap;

use crate::gguf::Gguf;

/// GPT-2 `bytes_to_unicode`: maps every byte to a distinct unicode char, so
/// token strings like "Ġthe" represent byte sequences losslessly.
fn bytes_to_unicode() -> Vec<char> {
    let mut table = vec!['\0'; 256];
    let mut taken = vec![false; 256];
    for b in [33u8..=126, 161..=172, 174..=255] {
        for bb in b {
            table[bb as usize] = bb as char;
            taken[bb as usize] = true;
        }
    }
    let mut n = 0u32;
    for b in 0u16..=255 {
        if !taken[b as usize] {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

#[derive(Clone)]
pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, usize>,
    pub merges: HashMap<(String, String), usize>, // pair -> rank
    pub bos_id: usize,
    pub eos_id: usize,
    byte_map: Vec<char>,        // byte -> char
    char_to_byte: HashMap<char, u8>,
    pub specials: Vec<(String, usize)>, // literal special strings
}

impl Tokenizer {
    /// Build from GGUF `tokenizer.ggml.*` metadata.
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.meta_str("tokenizer.ggml.model").unwrap_or("gpt2");
        if model != "gpt2" {
            return Err(format!("tokenizer model '{model}' not supported yet (gpt2 BPE only)"));
        }
        let tokens_v = g.meta_arr("tokenizer.ggml.tokens").ok_or("missing tokenizer.ggml.tokens")?;
        let mut vocab = Vec::with_capacity(tokens_v.len());
        for t in tokens_v {
            vocab.push(t.as_str().unwrap_or("").to_string());
        }
        let merges_v = g.meta_arr("tokenizer.ggml.merges").ok_or("missing tokenizer.ggml.merges")?;
        let mut merges = HashMap::new();
        for (rank, m) in merges_v.iter().enumerate() {
            let s = m.as_str().unwrap_or("");
            if let Some((a, b)) = s.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }
        let mut token_to_id = HashMap::new();
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i);
        }
        let byte_map = bytes_to_unicode();
        let char_to_byte = byte_map.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let bos_id = g.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(1) as usize;
        let eos_id = g.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(2) as usize;
        let specials: Vec<(String, usize)> = vocab
            .iter()
            .enumerate()
            .filter(|(_, t)| t.len() >= 3 && t.starts_with('<') && t.ends_with('>'))
            .map(|(i, t)| (t.clone(), i))
            .collect();
        Ok(Tokenizer { vocab, token_to_id, merges, bos_id, eos_id, byte_map, char_to_byte, specials })
    }

    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        // Split out literal special tokens first so they survive intact.
        let mut chunks: Vec<String> = vec![text.to_string()];
        for (sp, _) in &self.specials {
            let mut next = Vec::new();
            for chunk in chunks {
                if !chunk.contains(sp.as_str()) {
                    next.push(chunk);
                    continue;
                }
                let mut rest = chunk.as_str();
                while let Some(i) = rest.find(sp.as_str()) {
                    if i > 0 {
                        next.push(rest[..i].to_string());
                    }
                    next.push(sp.clone());
                    rest = &rest[i + sp.len()..];
                }
                if !rest.is_empty() {
                    next.push(rest.to_string());
                }
            }
            chunks = next;
        }

        let mut words = Vec::new();
        for chunk in chunks {
            if chunk.len() > 1 && chunk.starts_with('<') && chunk.ends_with('>') {
                words.push(chunk);
                continue;
            }
            let chars: Vec<char> = chunk.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                // contractions (case-insensitive): 's 't 're 've 'm 'll 'd
                let mut consumed = 0;
                if chars[i] == '\'' && i + 1 < chars.len() {
                    let tail: String = chars[(i + 1)..(i + 9).min(chars.len())]
                        .iter()
                        .collect::<String>()
                        .to_lowercase();
                    for suf in ["re", "ve", "ll", "s", "t", "m", "d"] {
                        if tail.starts_with(suf) {
                            words.push(chars[i..i + 1 + suf.len()].iter().collect());
                            consumed = 1 + suf.len();
                            break;
                        }
                    }
                }
                if consumed > 0 {
                    i += consumed;
                    continue;
                }
                let c = chars[i];
                if c.is_alphabetic() {
                    let mut j = i;
                    while j < chars.len() && chars[j].is_alphabetic() {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                } else if c.is_numeric() {
                    let mut j = i;
                    while j < chars.len() && chars[j].is_numeric() {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                } else if c.is_whitespace() {
                    let mut j = i;
                    while j < chars.len() && chars[j].is_whitespace() {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                } else {
                    let mut j = i;
                    while j < chars.len() && !chars[j].is_alphanumeric() && !chars[j].is_whitespace() {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                }
            }
        }
        words.into_iter().filter(|w| !w.is_empty()).collect()
    }

    fn bpe_word(&self, word: &str) -> Vec<usize> {
        if let Some(&id) = self.token_to_id.get(word) {
            return vec![id];
        }
        let mut parts: Vec<String> = word
            .as_bytes()
            .iter()
            .map(|&b| self.byte_map[b as usize].to_string())
            .collect();
        if parts.len() == 1 {
            return vec![self.token_to_id.get(&parts[0]).copied().unwrap_or(self.bos_id)];
        }
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, index)
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map(|(r, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        parts
            .iter()
            .map(|p| self.token_to_id.get(p).copied().unwrap_or(self.eos_id))
            .collect()
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        for word in self.pre_tokenize(text) {
            // special/control tokens (e.g. <|system|>) map directly to their id
            if word.starts_with('<') && word.ends_with('>') {
                if let Some(&id) = self.token_to_id.get(&word) {
                    ids.push(id);
                    continue;
                }
            }
            ids.extend(self.bpe_word(&word));
        }
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id) else { continue };
            for c in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&c) {
                    bytes.push(b);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
