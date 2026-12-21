//! ShardMesh Android bridge — JNI exports for the mobile shell.
//!
//! Loaded by `io.shardmesh.Engine` (System.loadLibrary("shardmesh")).
//! The WebView UI calls these through MainActivity's `shardmesh` JS object.

use jni::objects::{JClass, JString};
use jni::JNIEnv;
use std::path::Path;

/// Permanent device token — same store as the desktop node, never resets.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_tokenLoad<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    path: JString<'local>,
) -> jni::sys::jstring {
    let path: String = match env.get_string(&path) {
        Ok(s) => s.into(),
        Err(e) => return err(&mut env, &format!("bad path: {e}")),
    };
    let token = node::token::load_or_create(Path::new(&path));
    match env.new_string(token) {
        Ok(s) => s.into_raw(),
        Err(e) => err(&mut env, &format!("string: {e}")),
    }
}

/// Prove the full inference engine runs on-device: build a seeded model,
/// run a forward pass, return the top-5 logits summary.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_demoInfer<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::sys::jstring {
    let model = engine::make_model(42, 32, 32, 4, 4);
    let tokens = vec![1usize, 5, 9, 3, 7];
    let logits = model.forward(&tokens);
    let last = logits.row(logits.rows - 1);

    let mut top: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let summary = format!(
        "engine ok · model 4L/32d · top-5 next-token: {}",
        top[..5]
            .iter()
            .map(|(i, v)| format!("{i}:{v:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    match env.new_string(summary) {
        Ok(s) => s.into_raw(),
        Err(e) => err(&mut env, &format!("string: {e}")),
    }
}

#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_version<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::sys::jstring {
    match env.new_string(concat!("shardmesh-rust ", env!("CARGO_PKG_VERSION"))) {
        Ok(s) => s.into_raw(),
        Err(e) => err(&mut env, &format!("string: {e}")),
    }
}

fn err(env: &mut JNIEnv, msg: &str) -> jni::sys::jstring {
    env.new_string(format!("ERROR: {msg}"))
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}
