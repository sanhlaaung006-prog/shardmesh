//! JNI surface for the ShardMesh Android shell.
//!
//! Every function returns a JSON string so the WebView bridge stays a single
//! `invoke(method, args) -> json` channel. The real work happens in `node`
//! (sessions + permanent token) and `engine` (inference math).

use jni::objects::{JClass, JString};
use jni::JNIEnv;
use std::path::Path;

fn jstr<'local>(env: &JNIEnv<'local>, s: &str) -> jni::objects::JString<'local> {
    env.new_string(s).expect("jstring")
}

/// The device's permanent token. Creates it once at `path`, then returns the
/// same value forever (reboot-proof; never resets).
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_tokenLoad<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    path: JString<'local>,
) -> jni::objects::JString<'local> {
    let path: String = env.get_string(&path).unwrap().into();
    let token = node::token::load_or_create(Path::new(&path));
    jstr(&env, &format!("{{\"ok\":true,\"value\":\"{token}\"}}"))
}

#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_version<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::objects::JString<'local> {
    jstr(&env, "{\"ok\":true,\"value\":\"shardmesh 0.5.0 (rust engine)\"}")
}

/// Small real-engine forward pass on a built-in 4-layer demo model.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_demoInfer<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::objects::JString<'local> {
    let model = engine::make_model(42, 32, 32, 4, 4);
    let tokens = [1usize, 5, 9, 3, 7];
    let logits = model.forward(&tokens);
    let last = logits.row(logits.rows - 1);
    let mut ranked: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|(i, v)| format!("tok{} ({:.3})", i, v))
        .collect();
    jstr(
        &env,
        &format!(
            "{{\"ok\":true,\"summary\":\"demo forward top-5: {}\"}}",
            top.join(", ")
        ),
    )
}

/// Start the host hub: `{"ok":true,"session":..,"port":..,"token":..}`.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_nodeHostStart<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    port: i32,
    token_path: JString<'local>,
) -> jni::objects::JString<'local> {
    let token_path: String = env.get_string(&token_path).unwrap().into();
    jstr(&env, &node::sessions::host_start(port as u16, &token_path))
}

/// Partition + distribute weights to connected volunteers.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_nodeDistribute<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::objects::JString<'local> {
    jstr(&env, &node::sessions::host_distribute())
}

/// Run the distributed pipeline over `prompt` (whitespace-tokenized demo).
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_nodeRun<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    prompt: JString<'local>,
) -> jni::objects::JString<'local> {
    let prompt: String = env.get_string(&prompt).unwrap().into();
    let tokens: Vec<usize> = prompt
        .split_whitespace()
        .map(|w| {
            (w.bytes()
                .fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64))
                % 64) as usize
        })
        .collect();
    let tokens = if tokens.is_empty() { vec![1usize] } else { tokens };
    jstr(&env, &node::sessions::host_run(&tokens))
}

/// Dial the host and serve shards as a volunteer.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_nodeVolunteerStart<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    addr: JString<'local>,
    token_path: JString<'local>,
) -> jni::objects::JString<'local> {
    let addr: String = env.get_string(&addr).unwrap().into();
    let token_path: String = env.get_string(&token_path).unwrap().into();
    jstr(&env, &node::sessions::volunteer_start(&addr, &token_path))
}

/// Node/session status for host and volunteer alike.
#[no_mangle]
pub extern "system" fn Java_io_shardmesh_Engine_nodeStatus<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jni::objects::JString<'local> {
    jstr(&env, &node::sessions::node_status())
}
