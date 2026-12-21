//! Llama-architecture inference over GGUF tensors (llama.cpp-class engine).
//!
//! Real forward pass: RMSNorm, GQA attention with RoPE, SwiGLU MLP — running
//! directly on quantized weights (Q8_1/Q8_0/Q4_0/Q4_1/F16/F32 block matvec,
//! the same math llama.cpp uses). Weights can be split into per-layer-range
//! shards that run on different devices; activations flow between shards.

use serde::{Deserialize, Serialize};

use crate::gguf::{Gguf, GgmlType};
use crate::tok::Tokenizer;
use crate::Tensor;

// ---------------------------------------------------------------- quantized

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as f32 * -2.0 + 1.0;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * frac * 2f32.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 { sign * f32::INFINITY } else { f32::NAN }
    } else {
        sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// A weight matrix kept in its original GGUF quantization.
#[derive(Clone, Serialize, Deserialize)]
pub struct QTensor {
    pub rows: usize,
    pub cols: usize,
    pub dtype: u32, // GgmlType as u32 for serde
    pub bytes: Vec<u8>,
}

impl QTensor {
    pub fn dtype(&self) -> GgmlType {
        GgmlType::from_u32(self.dtype)
    }

    /// Dequantize one row to f32.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let (bs, be) = self.dtype().block();
        let cols = self.cols;
        match self.dtype() {
            GgmlType::F32 => {
                let s = r * cols * 4;
                for i in 0..cols {
                    out[i] = f32::from_le_bytes(self.bytes[s + i * 4..s + i * 4 + 4].try_into().unwrap());
                }
            }
            GgmlType::F16 => {
                let s = r * cols * 2;
                for i in 0..cols {
                    out[i] = f16_to_f32(u16::from_le_bytes(self.bytes[s + i * 2..s + i * 2 + 2].try_into().unwrap()));
                }
            }
            GgmlType::Q8_0 | GgmlType::Q8_1 => {
                let n_blocks = cols / be;
                let skip = if self.dtype() == GgmlType::Q8_1 { 4 } else { 2 };
                for b in 0..n_blocks {
                    let s = r * n_blocks * bs + b * bs;
                    let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                    for i in 0..be {
                        out[b * be + i] = d * self.bytes[s + skip + i] as i8 as f32;
                    }
                }
            }
            GgmlType::Q4_0 => {
                let n_blocks = cols / be;
                for b in 0..n_blocks {
                    let s = r * n_blocks * bs + b * bs;
                    let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                    for i in 0..be / 2 {
                        let byte = self.bytes[s + 2 + i];
                        out[b * be + i] = d * ((byte & 0x0f) as f32 - 8.0);
                        out[b * be + i + be / 2] = d * ((byte >> 4) as f32 - 8.0);
                    }
                }
            }
            GgmlType::Q4_1 => {
                let n_blocks = cols / be;
                for b in 0..n_blocks {
                    let s = r * n_blocks * bs + b * bs;
                    let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                    let m = f16_to_f32(u16::from_le_bytes(self.bytes[s + 2..s + 4].try_into().unwrap()));
                    for i in 0..be / 2 {
                        let byte = self.bytes[s + 4 + i];
                        out[b * be + i] = d * (byte & 0x0f) as f32 + m;
                        out[b * be + i + be / 2] = d * (byte >> 4) as f32 + m;
                    }
                }
            }
            GgmlType::Unsupported(_) => {}
        }
    }

    /// out[r] = dot(row_r, x) — block-quantized matvec.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        let (bs, be) = self.dtype().block();
        let cols = self.cols;
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            match self.dtype() {
                GgmlType::F32 => {
                    let s = r * cols * 4;
                    for i in 0..cols {
                        let w = f32::from_le_bytes(self.bytes[s + i * 4..s + i * 4 + 4].try_into().unwrap());
                        acc += w * x[i];
                    }
                }
                GgmlType::F16 => {
                    let s = r * cols * 2;
                    for i in 0..cols {
                        let w = f16_to_f32(u16::from_le_bytes(self.bytes[s + i * 2..s + i * 2 + 2].try_into().unwrap()));
                        acc += w * x[i];
                    }
                }
                GgmlType::Q8_0 | GgmlType::Q8_1 => {
                    let n_blocks = cols / be;
                    let skip = if self.dtype() == GgmlType::Q8_1 { 4 } else { 2 };
                    for b in 0..n_blocks {
                        let s = r * n_blocks * bs + b * bs;
                        let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                        let mut dot = 0.0f32;
                        for i in 0..be {
                            dot += self.bytes[s + skip + i] as i8 as f32 * x[b * be + i];
                        }
                        acc += d * dot;
                    }
                }
                GgmlType::Q4_0 => {
                    let n_blocks = cols / be;
                    for b in 0..n_blocks {
                        let s = r * n_blocks * bs + b * bs;
                        let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                        let mut dot = 0.0f32;
                        for i in 0..be / 2 {
                            let byte = self.bytes[s + 2 + i];
                            dot += ((byte & 0x0f) as f32 - 8.0) * x[b * be + i];
                            dot += ((byte >> 4) as f32 - 8.0) * x[b * be + i + be / 2];
                        }
                        acc += d * dot;
                    }
                }
                GgmlType::Q4_1 => {
                    let n_blocks = cols / be;
                    for b in 0..n_blocks {
                        let s = r * n_blocks * bs + b * bs;
                        let d = f16_to_f32(u16::from_le_bytes(self.bytes[s..s + 2].try_into().unwrap()));
                        let m = f16_to_f32(u16::from_le_bytes(self.bytes[s + 2..s + 4].try_into().unwrap()));
                        let mut dot = 0.0f32;
                        for i in 0..be / 2 {
                            let byte = self.bytes[s + 4 + i];
                            dot += (byte & 0x0f) as f32 * x[b * be + i];
                            dot += (byte >> 4) as f32 * x[b * be + i + be / 2];
                        }
                        acc += d * dot + m * x[b * be..(b + 1) * be].iter().sum::<f32>();
                    }
                }
                GgmlType::Unsupported(_) => {}
            }
            out[r] = acc;
        }
    }
}

// ------------------------------------------------------------------- model

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LlamaConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ffn: usize,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rms_eps: f32,
    pub n_vocab: usize,
    pub ctx: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LlamaLayer {
    pub attn_norm: Vec<f32>,
    pub wq: QTensor,
    pub wk: QTensor,
    pub wv: QTensor,
    pub wo: QTensor,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QTensor,
    pub w_up: QTensor,
    pub w_down: QTensor,
}

/// A pipeline shard: a contiguous range of layers. The host additionally holds
/// the embedding, final norm and the (tied) output head.
#[derive(Clone, Serialize, Deserialize)]
pub struct LlamaShard {
    pub cfg: LlamaConfig,
    pub layer_start: usize,
    pub layers: Vec<LlamaLayer>,
}

#[derive(Clone)]
pub struct LlamaModel {
    pub cfg: LlamaConfig,
    pub embed: QTensor,
    pub out_norm: Vec<f32>,
    pub layers: Vec<LlamaLayer>,
    pub name: String,
    pub param_bytes: usize,
}

/// Per-layer KV cache (only the layers a shard owns get filled). Grows
/// lazily — memory is proportional to actual sequence length.
pub struct ShardCache {
    pub k: Vec<Vec<f32>>, // per layer: [n_pos * kv_dim]
    pub v: Vec<Vec<f32>>,
    pub kv_dim: usize,
}

impl ShardCache {
    pub fn new(n_layer: usize, kv_dim: usize) -> Self {
        ShardCache {
            k: vec![Vec::new(); n_layer],
            v: vec![Vec::new(); n_layer],
            kv_dim: kv_dim.max(1),
        }
    }
    pub fn reset(&mut self) {
        for l in &mut self.k {
            l.clear();
        }
        for l in &mut self.v {
            l.clear();
        }
    }
    pub fn entry_count(&self, layer: usize) -> usize {
        self.k[layer].len() / self.kv_dim
    }
    /// Store k/v for absolute position `pos` (rolls back any later positions).
    pub fn place(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let d = self.kv_dim;
        if self.k[layer].len() > pos * d {
            self.k[layer].truncate(pos * d);
            self.v[layer].truncate(pos * d);
        }
        self.k[layer].extend_from_slice(k);
        self.v[layer].extend_from_slice(v);
    }
}

fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len() as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n;
    let inv = 1.0 / (ms + eps).sqrt();
    for (xi, wi) in x.iter_mut().zip(w.iter()) {
        *xi *= inv * wi;
    }
}

fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// llama.cpp-style interleaved-pairs RoPE, in place, on one row laid out as
/// [n_head * head_dim].
fn rope_inplace(row: &mut [f32], pos: usize, n_heads: usize, head_dim: usize, theta: f32, rope_dim: usize) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = (pos as f32) * theta.powf(-(2.0 * i as f32) / rope_dim as f32);
            let (cs, sn) = (freq.cos(), freq.sin());
            let a = base + 2 * i;
            let b = base + 2 * i + 1;
            let (va, vb) = (row[a], row[b]);
            row[a] = va * cs - vb * sn;
            row[b] = va * sn + vb * cs;
        }
    }
}

impl LlamaShard {
    /// Run this shard's layers over incoming activations `[T x n_embd]`.
    /// `pos` = absolute position of the first row. Returns `[T x n_embd]`.
    pub fn step(&self, cache: &mut ShardCache, x_in: &Tensor, pos: usize) -> Tensor {
        let cfg = &self.cfg;
        let (t, d) = (x_in.rows, cfg.n_embd);
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let mut x = x_in.clone();

        for (li, layer) in self.layers.iter().enumerate() {
            let l_idx = self.layer_start + li;
            // ---- attention block (pre-norm) ----
            let mut q = vec![0.0f32; cfg.n_embd];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            let mut out = Tensor::new(t, d);
            for r in 0..t {
                let mut xn = vec![0.0f32; d];
                xn.copy_from_slice(&x.data[r * d..(r + 1) * d]);
                rmsnorm(&mut xn, &layer.attn_norm, cfg.rms_eps);
                layer.wq.matvec(&xn, &mut q);
                layer.wk.matvec(&xn, &mut k);
                layer.wv.matvec(&xn, &mut v);
                let p = pos + r;
                rope_inplace(&mut q, p, cfg.n_head, cfg.head_dim, cfg.rope_theta, cfg.rope_dim);
                rope_inplace(&mut k, p, cfg.n_head_kv, cfg.head_dim, cfg.rope_theta, cfg.rope_dim);
                // append k/v to cache
                cache.place(l_idx, p, &k, &v);

                let n_pos = cache.entry_count(l_idx);
                let mut heads = vec![0.0f32; cfg.n_embd];
                let group = cfg.n_head / cfg.n_head_kv;
                for h in 0..cfg.n_head {
                    let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    let kv_h = h / group;
                    let mut scores = vec![0.0f32; n_pos];
                    for tpos in 0..n_pos {
                        let kk = &cache.k[l_idx][tpos * kv_dim + kv_h * cfg.head_dim..tpos * kv_dim + (kv_h + 1) * cfg.head_dim];
                        let mut s = 0.0f32;
                        for i in 0..cfg.head_dim {
                            s += qh[i] * kk[i];
                        }
                        scores[tpos] = s / (cfg.head_dim as f32).sqrt();
                    }
                    // causal softmax (row r may see positions up to pos+r = slot)
                    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    for tpos in 0..n_pos {
                        let w = scores[tpos] / sum;
                        let vv = &cache.v[l_idx][tpos * kv_dim + kv_h * cfg.head_dim..tpos * kv_dim + (kv_h + 1) * cfg.head_dim];
                        for i in 0..cfg.head_dim {
                            heads[h * cfg.head_dim + i] += w * vv[i];
                        }
                    }
                }
                let mut proj = vec![0.0f32; d];
                layer.wo.matvec(&heads, &mut proj);
                for i in 0..d {
                    out.data[r * d + i] = x.data[r * d + i] + proj[i];
                }
            }
            // ---- MLP block (pre-norm, SwiGLU) ----
            for r in 0..t {
                let mut xn = vec![0.0f32; d];
                xn.copy_from_slice(&out.data[r * d..(r + 1) * d]);
                rmsnorm(&mut xn, &layer.ffn_norm, cfg.rms_eps);
                let mut gate = vec![0.0f32; cfg.n_ffn];
                let mut up = vec![0.0f32; cfg.n_ffn];
                layer.w_gate.matvec(&xn, &mut gate);
                layer.w_up.matvec(&xn, &mut up);
                silu(&mut gate);
                for i in 0..cfg.n_ffn {
                    gate[i] *= up[i];
                }
                let mut down = vec![0.0f32; d];
                layer.w_down.matvec(&gate, &mut down);
                for i in 0..d {
                    x.data[r * d + i] = out.data[r * d + i] + down[i];
                }
            }
        }
        x
    }
}

impl LlamaModel {
    /// Split into `parts` contiguous layer shards (host keeps part 0 locally).
    pub fn split(&self, parts: usize) -> Vec<LlamaShard> {
        let parts = parts.clamp(1, self.layers.len());
        let per = self.layers.len() / parts;
        (0..parts)
            .map(|p| {
                let lo = p * per;
                let hi = if p == parts - 1 { self.layers.len() } else { (p + 1) * per };
                LlamaShard {
                    cfg: self.cfg.clone(),
                    layer_start: lo,
                    layers: self.layers[lo..hi].to_vec(),
                }
            })
            .collect()
    }

    /// Logits `[n_vocab]` for the last row of activations.
    pub fn head(&self, x: &Tensor) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut xn = vec![0.0f32; d];
        xn.copy_from_slice(&x.data[(x.rows - 1) * d..x.rows * d]);
        rmsnorm(&mut xn, &self.out_norm, self.cfg.rms_eps);
        let mut logits = vec![0.0f32; self.cfg.n_vocab];
        self.embed.matvec(&xn, &mut logits);
        logits
    }

    pub fn embed_row(&self, tok: usize) -> Vec<f32> {
        let mut row = vec![0.0f32; self.cfg.n_embd];
        self.embed.row(tok, &mut row);
        row
    }

    /// Full single-device forward over `tokens` (prompt prefill) -> logits for
    /// the final position.
    pub fn forward(&self, tokens: &[usize], cache: &mut ShardCache) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut x = Tensor::new(tokens.len(), d);
        for (r, &tok) in tokens.iter().enumerate() {
            x.data[r * d..(r + 1) * d].copy_from_slice(&self.embed_row(tok));
        }
        let shard = LlamaShard {
            cfg: self.cfg.clone(),
            layer_start: 0,
            layers: self.layers.clone(),
        };
        let start = cache.entry_count(0);
        let y = shard.step(cache, &x, start);
        self.head(&y)
    }
}

// ----------------------------------------------------------------- loading

pub struct LoadedModel {
    pub model: LlamaModel,
    pub tokenizer: Tokenizer,
    pub meta_name: String,
    pub meta_license: String,
    pub load_ms: u128,
}

pub fn load_gguf(path: &str) -> Result<LoadedModel, String> {
    let t0 = std::time::Instant::now();
    let g = Gguf::load(path).map_err(|e| format!("gguf: {e}"))?;
    let arch = g.meta_str("general.architecture").unwrap_or("?").to_string();
    if arch != "llama" {
        return Err(format!("architecture '{arch}' not supported yet (llama only)"));
    }
    let cfg = LlamaConfig {
        n_layer: g.meta_u32("llama.block_count").ok_or("llama.block_count")? as usize,
        n_embd: g.meta_u32("llama.embedding_length").ok_or("llama.embedding_length")? as usize,
        n_head: g.meta_u32("llama.attention.head_count").ok_or("llama.attention.head_count")? as usize,
        n_head_kv: g.meta_u32("llama.attention.head_count_kv").unwrap_or(0) as usize,
        head_dim: g.meta_u32("llama.embedding_length").ok_or("llama.embedding_length")? as usize
            / g.meta_u32("llama.attention.head_count").ok_or("llama.attention.head_count")? as usize,
        n_ffn: g.meta_u32("llama.feed_forward_length").ok_or("llama.feed_forward_length")? as usize,
        rope_theta: g.meta_f32("llama.rope.freq_base").unwrap_or(10000.0),
        rope_dim: g.meta_u32("llama.rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(0),
        rms_eps: g.meta_f32("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        n_vocab: g.meta_u32("llama.vocab_size").unwrap_or(0) as usize,
        ctx: g.meta_u32("llama.context_length").unwrap_or(2048) as usize,
    };
    let cfg = LlamaConfig {
        n_head_kv: if cfg.n_head_kv == 0 { cfg.n_head } else { cfg.n_head_kv },
        rope_dim: if cfg.rope_dim == 0 { cfg.head_dim } else { cfg.rope_dim },
        n_vocab: if cfg.n_vocab == 0 { 0 } else { cfg.n_vocab },
        ..cfg
    };

    let load_tensor = |name: &str| -> Result<QTensor, String> {
        let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok(QTensor {
            rows: info.rows,
            cols: info.cols,
            dtype: info.dtype.to_u32(),
            bytes: g.tensor_bytes(name).ok_or_else(|| format!("missing bytes {name}"))?.to_vec(),
        })
    };
    let load_norm = |name: &str| -> Result<Vec<f32>, String> {
        let t = load_tensor(name)?;
        let mut v = vec![0.0; t.rows.max(t.cols)];
        t.row(0, &mut v);
        Ok(v)
    };

    let embed = load_tensor("token_embd.weight")?;
    let out_norm = load_norm("output_norm.weight")?;
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        layers.push(LlamaLayer {
            attn_norm: load_norm(&format!("blk.{i}.attn_norm.weight"))?,
            wq: load_tensor(&format!("blk.{i}.attn_q.weight"))?,
            wk: load_tensor(&format!("blk.{i}.attn_k.weight"))?,
            wv: load_tensor(&format!("blk.{i}.attn_v.weight"))?,
            wo: load_tensor(&format!("blk.{i}.attn_output.weight"))?,
            ffn_norm: load_norm(&format!("blk.{i}.ffn_norm.weight"))?,
            w_gate: load_tensor(&format!("blk.{i}.ffn_gate.weight"))?,
            w_up: load_tensor(&format!("blk.{i}.ffn_up.weight"))?,
            w_down: load_tensor(&format!("blk.{i}.ffn_down.weight"))?,
        });
    }
    let param_bytes = layers
        .iter()
        .map(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down]
                .iter()
                .map(|t| t.bytes.len())
                .sum::<usize>()
                + (l.attn_norm.len() + l.ffn_norm.len()) * 4
        })
        .sum::<usize>()
        + embed.bytes.len()
        + out_norm.len() * 4;

    let tokenizer = Tokenizer::from_gguf(&g)?;
    let model = LlamaModel {
        cfg,
        embed,
        out_norm,
        layers,
        name: g.meta_str("general.name").unwrap_or("unknown").to_string(),
        param_bytes,
    };
    Ok(LoadedModel {
        model,
        tokenizer,
        meta_name: g.meta_str("general.name").unwrap_or("unknown").to_string(),
        meta_license: g.meta_str("general.license").unwrap_or("?").to_string(),
        load_ms: t0.elapsed().as_millis(),
    })
}

// -------------------------------------------------------------- generation

/// Greedy (temperature 0) or seeded-temperature sampling from logits.
pub fn sample_token(logits: &[f32], temperature: f32, rng_state: &mut u64) -> usize {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    // xorshift64* sampling over softmax(logits / T)
    let inv_t = 1.0 / temperature;
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let p = ((l - max) * inv_t).exp();
            sum += p;
            p
        })
        .collect();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let r = (x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p as f64;
        if r < acc {
            return i;
        }
    }
    probs.len() - 1
}
