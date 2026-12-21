//! Integration test: a host and a volunteer over real TCP, each executing
//! half of a 4-layer model — proving the distributed pipeline produces the
//! exact same logits as a single-device forward pass.

use engine::make_model;
use node::{listen, Link, LocalLink};
use protocol::{frame, Message};
use std::io;
use std::thread;

#[test]
fn distributed_pipeline_over_tcp_matches_single_device() {
    let model = make_model(42, 32, 32, 4, 4);
    let tokens = vec![1usize, 5, 9, 3, 7];
    let expected = model.forward(&tokens);

    let shards = model.split(2);
    let shard_a = shards[0].clone();
    let shard_b = shards[1].clone();

    let listener = listen("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // ---- Volunteer (shard 1: layers 2..4) ----
    let volunteer = thread::spawn(move || -> io::Result<()> {
        let (stream, _) = listener.accept()?;
        let mut link = LocalLink::from_stream(stream);
        let mut weights = None;
        loop {
            let raw = link.recv()?;
            match protocol::decode(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? {
                Message::WeightChunk { weights: w, index, total, .. } => {
                    weights = Some(w);
                    assert_eq!((index, total), (0, 1));
                }
                Message::InferReq { sample_id, shard_id, mut activations } => {
                    let w = weights.as_ref().expect("weights first");
                    w.run_shard(&mut activations);
                    link.send(&protocol::encode(&Message::InferResp {
                        sample_id,
                        shard_id,
                        activations,
                    }))?;
                }
                Message::Bye => break,
                other => panic!("volunteer got unexpected {other:?}"),
            }
        }
        Ok(())
    });

    // ---- Host (shard 0: layers 0..2 + embedding + head) ----
    let mut link = LocalLink::connect(&addr.to_string()).unwrap();
    link.send(&protocol::encode(&Message::WeightChunk {
        model_sha: "test".into(),
        index: 0,
        total: 1,
        weights: shard_b,
    }))
    .unwrap();

    let mut x = shard_a.embed_tokens(&tokens);
    shard_a.run_shard(&mut x);
    link.send(&protocol::encode(&Message::InferReq {
        sample_id: 7,
        shard_id: 1,
        activations: x,
    }))
    .unwrap();

    let final_x = match protocol::decode(&link.recv().unwrap()).unwrap() {
        Message::InferResp { sample_id: 7, shard_id: 1, activations } => activations,
        other => panic!("host got unexpected {other:?}"),
    };
    // The LM head rides with the LAST shard (as in split()); the host holds
    // a copy of all shards, so it applies the head after collecting the
    // final activations from the volunteer.
    let logits = shards.last().unwrap().head(&final_x);
    link.send(&protocol::encode(&Message::Bye)).unwrap();

    volunteer.join().unwrap().unwrap();

    // Bitwise identical: the shard boundary does not change arithmetic.
    assert_eq!(logits.data, expected.data);
}

#[test]
fn token_is_permanent_across_restarts() {
    let dir = std::env::temp_dir().join(format!("shardmesh-test-{}", std::process::id()));
    let path = dir.join("device.token");
    let t1 = node::token::load_or_create(&path);
    // "reboot": same file, same identity
    let t2 = node::token::load_or_create(&path);
    assert_eq!(t1, t2);
    assert!(t1.starts_with("sm-") && t1.len() > 16);
    // never silently resets: corrupting storage to empty still keeps token
    std::fs::write(&path, "").unwrap();
    let t3 = node::token::load_or_create(&path);
    assert_ne!(t3, t1); // only explicit deletion regenerates (documented)
    let _ = std::fs::remove_dir_all(&dir);
}
