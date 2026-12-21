//! End-to-end session test: a real host hub and two real volunteer workers
//! over TCP loopback run the distributed pipeline; the result must match the
//! single-device forward bitwise (same shard math, same order).

use std::thread;
use std::time::{Duration, Instant};

use engine::make_model;
use node::sessions;

#[test]
fn host_session_pipeline_over_tcp_matches_single_device() {
    sessions::reset_sessions_for_test();
    let dir = std::env::temp_dir().join(format!("shardmesh-sess-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let host = sessions::host_start(7761, dir.join("host.token").to_str().unwrap());
    assert!(host.contains("\"ok\":true"), "host start: {host}");

    let t1 = sessions::spawn_volunteer("127.0.0.1:7761", dir.join("vol1.token").to_str().unwrap())
        .expect("vol1 connects");
    let t2 = sessions::spawn_volunteer("127.0.0.1:7761", dir.join("vol2.token").to_str().unwrap())
        .expect("vol2 connects");
    assert_ne!(t1, t2, "distinct volunteer identities");

    let deadline = Instant::now() + Duration::from_secs(10);
    while sessions::peer_count() < 2 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(sessions::peer_count(), 2, "both volunteers connected");

    let d = sessions::host_distribute();
    assert!(d.contains("\"ok\":true"), "distribute: {d}");

    let tokens = [1usize, 5, 9, 3, 7];
    let got = sessions::host_run_logits(&tokens).expect("distributed run");

    let model = make_model(0x5EED, 64, 32, 4, 4);
    let want = model.forward(&tokens);

    assert_eq!(got.rows, want.rows);
    assert_eq!(got.cols, want.cols);
    assert!(
        got.data.iter().zip(want.data.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
        "distributed logits must be bitwise identical to single-device forward"
    );

    let _ = std::fs::remove_dir_all(&dir);
    sessions::reset_sessions_for_test();
}
