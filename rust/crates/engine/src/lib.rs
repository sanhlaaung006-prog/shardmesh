//! ShardMesh engine — a tiny GPT-style transformer whose layers can be
//! executed as *shards* on different devices (layer-wise pipeline
//! parallelism). Pure Rust, no external deps except serde for wire transfer.

use serde::{Deserialize, Serialize};

pub mod gguf;
pub mod llama;
pub mod tok;

pub struct Config {
    pub vocab: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
}

/// Row-major matrix `[out_dim x in_dim]` + bias.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Linear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub qkv: Linear,
    pub proj: Linear,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1: Linear,
    pub fc2: Linear,
}

/// One pipeline shard: a contiguous layer range + the shared embedding and
/// final head pieces it needs. (The head normally travels with the last
/// shard; the embedding with the first.)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardWeights {
    pub d_model: usize,
    pub n_heads: usize,
    pub vocab: usize,
    pub layers: Vec<Layer>,
    pub embed: Vec<f32>, // [vocab x d_model]
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Vec<f32>, // [vocab x d_model]
}

/// Activations: `[seq x d_model]` row-major.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(rows: usize, cols: usize) -> Self {
        Tensor { rows, cols, data: vec![0.0; rows * cols] }
    }
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (xorshift64*) — seeded model init, no external crate.
// ---------------------------------------------------------------------------
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let r = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((r >> 40) as f32 / 16_777_216.0 - 0.5) * 0.16
    }
}

fn linear(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Linear {
    let mut w = Vec::with_capacity(out_dim * in_dim);
    for _ in 0..out_dim * in_dim {
        w.push(rng.next_f32());
    }
    Linear { out_dim, in_dim, w, b: vec![0.0; out_dim] }
}

pub fn make_model(seed: u64, vocab: usize, d_model: usize, n_heads: usize, n_layers: usize) -> ShardWeights {
    let mut rng = Rng::new(seed);
    let mut layers = Vec::new();
    for _ in 0..n_layers {
        layers.push(Layer {
            ln1_w: vec![1.0; d_model],
            ln1_b: vec![0.0; d_model],
            qkv: linear(3 * d_model, d_model, &mut rng),
            proj: linear(d_model, d_model, &mut rng),
            ln2_w: vec![1.0; d_model],
            ln2_b: vec![0.0; d_model],
            fc1: linear(4 * d_model, d_model, &mut rng),
            fc2: linear(d_model, 4 * d_model, &mut rng),
        });
    }
    let mut embed = Vec::with_capacity(vocab * d_model);
    for _ in 0..vocab * d_model {
        embed.push(rng.next_f32());
    }
    let lm_head = embed.clone();
    ShardWeights {
        d_model,
        n_heads,
        vocab,
        layers,
        embed,
        ln_f_w: vec![1.0; d_model],
        ln_f_b: vec![0.0; d_model],
        lm_head,
    }
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

fn matmul(x: &[f32], l: &Linear, out: &mut [f32]) {
    // x: [in_dim], out: [out_dim]
    for o in 0..l.out_dim {
        let wrow = &l.w[o * l.in_dim..(o + 1) * l.in_dim];
        let mut acc = l.b[o];
        for i in 0..l.in_dim {
            acc += x[i] * wrow[i];
        }
        out[o] = acc;
    }
}

fn layernorm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        let c = 0.7978845608028654; // sqrt(2/pi)
        let t = c * (*v + 0.044715 * *v * *v * *v);
        *v = 0.5 * *v * (1.0 + t.tanh());
    }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

/// Run one transformer layer over `[seq x d]` in place.
fn run_layer(x: &mut Tensor, l: &Layer, n_heads: usize) {
    let (seq, d) = (x.rows, x.cols);
    let hd = d / n_heads;

    // pre-LN + QKV once per row
    let mut qkvs = vec![vec![0.0f32; 3 * d]; seq];
    for r in 0..seq {
        let mut tmp = vec![0.0; d];
        tmp.copy_from_slice(x.row(r));
        layernorm(&mut tmp, &l.ln1_w, &l.ln1_b);
        matmul(&tmp, &l.qkv, &mut qkvs[r]);
    }

    // causal attention + proj (residual)
    let mut h = Tensor::new(seq, d);
    for r in 0..seq {
        let qkv = &qkvs[r];
        let mut head_out = vec![0.0; d];
        for h_i in 0..n_heads {
            let q = &qkv[h_i * hd..(h_i + 1) * hd];
            let mut scores = vec![0.0; r + 1];
            for t in 0..=r {
                let k = &qkvs[t][d + h_i * hd..d + (h_i + 1) * hd];
                let mut s = 0.0;
                for i in 0..hd {
                    s += q[i] * k[i];
                }
                scores[t] = s / (hd as f32).sqrt();
            }
            softmax(&mut scores);
            for t in 0..=r {
                let v = &qkvs[t][2 * d + h_i * hd..2 * d + (h_i + 1) * hd];
                for i in 0..hd {
                    head_out[h_i * hd + i] += scores[t] * v[i];
                }
            }
        }
        let mut proj = vec![0.0; d];
        matmul(&head_out, &l.proj, &mut proj);
        for i in 0..d {
            h.data[r * d + i] = x.data[r * d + i] + proj[i];
        }
    }
    // pre-LN + MLP (residual)
    for r in 0..seq {
        let mut tmp = vec![0.0; d];
        tmp.copy_from_slice(h.row(r));
        layernorm(&mut tmp, &l.ln2_w, &l.ln2_b);
        let mut f = vec![0.0; 4 * d];
        matmul(&tmp, &l.fc1, &mut f);
        gelu(&mut f);
        let mut out = vec![0.0; d];
        matmul(&f, &l.fc2, &mut out);
        for i in 0..d {
            x.data[r * d + i] = h.data[r * d + i] + out[i];
        }
    }
}

impl ShardWeights {
    /// Embed tokens → `[seq x d]` (first shard only).
    pub fn embed_tokens(&self, tokens: &[usize]) -> Tensor {
        let d = self.d_model;
        let mut t = Tensor::new(tokens.len(), d);
        for (r, &tok) in tokens.iter().enumerate() {
            t.data[r * d..(r + 1) * d].copy_from_slice(&self.embed[tok * d..(tok + 1) * d]);
        }
        t
    }

    /// Run this shard's layers over the incoming activations.
    /// This is the function a *volunteer* executes for its assigned piece.
    pub fn run_shard(&self, x: &mut Tensor) {
        for l in &self.layers {
            run_layer(x, l, self.n_heads);
        }
    }

    /// Final layer-norm + LM head → logits `[seq x vocab]` (last shard only).
    pub fn head(&self, x: &Tensor) -> Tensor {
        let (seq, d) = (x.rows, x.cols);
        let mut logits = Tensor::new(seq, self.vocab);
        for r in 0..seq {
            let mut tmp = vec![0.0; d];
            tmp.copy_from_slice(x.row(r));
            layernorm(&mut tmp, &self.ln_f_w, &self.ln_f_b);
            let mut out = vec![0.0; self.vocab];
            for o in 0..self.vocab {
                let wrow = &self.lm_head[o * d..(o + 1) * d];
                let mut acc = 0.0;
                for i in 0..d {
                    acc += tmp[i] * wrow[i];
                }
                out[o] = acc;
            }
            logits.data[r * self.vocab..(r + 1) * self.vocab].copy_from_slice(&out);
        }
        logits
    }

    /// Full single-device forward (reference path).
    pub fn forward(&self, tokens: &[usize]) -> Tensor {
        let mut x = self.embed_tokens(tokens);
        self.run_shard(&mut x);
        self.head(&x)
    }

    /// Split this model into `parts` contiguous layer shards. Embedding and
    /// head ride with the first/last shard respectively.
    pub fn split(&self, parts: usize) -> Vec<ShardWeights> {
        let parts = parts.clamp(1, self.layers.len());
        let per = self.layers.len() / parts;
        let mut out = Vec::new();
        for p in 0..parts {
            let lo = p * per;
            let hi = if p == parts - 1 { self.layers.len() } else { (p + 1) * per };
            out.push(ShardWeights {
                d_model: self.d_model,
                n_heads: self.n_heads,
                vocab: self.vocab,
                layers: self.layers[lo..hi].to_vec(),
                embed: if p == 0 { self.embed.clone() } else { vec![] },
                ln_f_w: if p == parts - 1 { self.ln_f_w.clone() } else { vec![] },
                ln_f_b: if p == parts - 1 { self.ln_f_b.clone() } else { vec![] },
                lm_head: if p == parts - 1 { self.lm_head.clone() } else { vec![] },
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_forward_equals_full_forward() {
        let m = make_model(42, 32, 32, 4, 4);
        let tokens = vec![1usize, 5, 9, 3, 7];
        let full = m.forward(&tokens);

        // Split 4 layers into 2+2 — exact same op order per layer, so the
        // result must be bitwise identical.
        let shards = m.split(2);
        let mut x = shards[0].embed_tokens(&tokens);
        shards[0].run_shard(&mut x);
        shards[1].run_shard(&mut x);
        let split = shards[1].head(&x);

        assert_eq!(full.data, split.data);
    }

    #[test]
    fn split_three_ways_with_uneven_layers() {
        let m = make_model(7, 16, 16, 2, 5);
        let tokens = vec![0usize, 2, 4];
        let full = m.forward(&tokens);
        let shards = m.split(3);
        assert_eq!(shards.iter().map(|s| s.layers.len()).collect::<Vec<_>>(), vec![1, 1, 3]);
        let mut x = shards[0].embed_tokens(&tokens);
        for s in &shards {
            s.run_shard(&mut x);
        }
        let split = shards.last().unwrap().head(&x);
        assert_eq!(full.data, split.data);
    }

    #[test]
    fn deterministic_seed() {
        let a = make_model(3, 8, 8, 2, 2);
        let b = make_model(3, 8, 8, 2, 2);
        assert_eq!(a.layers[0].qkv.w, b.layers[0].qkv.w);
    }
}
