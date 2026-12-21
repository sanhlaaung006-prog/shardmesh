//! Real-model smoke test: load a GGUF, round-trip the tokenizer, generate
//! text. Usage: run <model.gguf> [prompt] [max_new] [temperature]

use engine::llama::{load_gguf, sample_token, ShardCache};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: run <model.gguf> [prompt] [max_new] [temperature]");
        std::process::exit(2);
    }
    let prompt = args.get(1).cloned().unwrap_or_else(|| "Once upon a time".into());
    let max_new: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let temperature: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);

    let loaded = load_gguf(&args[0]).expect("load gguf");
    let m = &loaded.model;
    println!("model   : {} ({})", loaded.meta_name, loaded.meta_license);
    println!(
        "arch    : llama · {} layers · d{} · heads {}/{} · ffn {} · vocab {}",
        m.cfg.n_layer, m.cfg.n_embd, m.cfg.n_head, m.cfg.n_head_kv, m.cfg.n_ffn, m.cfg.n_vocab
    );
    println!(
        "weights : {:.1} MB · load {} ms · tokenizer {} tokens",
        m.param_bytes as f64 / 1e6,
        loaded.load_ms,
        loaded.tokenizer.vocab.len()
    );

    // tokenizer round-trip (real check)
    let ids = loaded.tokenizer.encode(&prompt);
    let back = loaded.tokenizer.decode(&ids);
    println!("tokens  : {:?} -> roundtrip_ok={}", &ids[..ids.len().min(12)], back == prompt);
    if back != prompt {
        println!("        : got {:?}", back);
    }

    // generation
    let mut cache = ShardCache::new(m.cfg.n_layer, m.cfg.n_head_kv * m.cfg.head_dim);
    let mut tokens = ids.clone();
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    println!("---");
    let t0 = Instant::now();
    let mut logits = m.forward(&tokens, &mut cache);
    let mut new_ids = Vec::new();
    for _ in 0..max_new {
        let next = sample_token(&logits, temperature, &mut rng);
        new_ids.push(next);
        tokens.push(next);
        if next == loaded.tokenizer.eos_id {
            break;
        }
        logits = m.forward(&[next], &mut cache);
    }
    let dt = t0.elapsed();
    let text = loaded.tokenizer.decode(&new_ids);
    println!("{text}");
    println!("---");
    println!(
        "generated {} tokens in {:.2}s ({:.0} ms/token)",
        new_ids.len(),
        dt.as_secs_f64(),
        dt.as_millis() as f64 / new_ids.len().max(1) as f64
    );
}
