//! ShardMesh wire protocol — postcard-encoded messages in `u32`-length
//! frames. Transport-agnostic: works over TCP (LocalLink) or an encrypted
//! WebSocket tunnel (RemoteLink).

use engine::{ShardWeights, Tensor};
use serde::{Deserialize, Serialize};

pub const FRAME_MAX: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Caps {
    pub mem_mb: u32,
    pub abi: String,
    pub throughput_hint: u32, // relative units, calibrated at runtime
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Message {
    /// First frame on any link. `device_token` is the permanent volunteer
    /// identity (also used by hosts as their session identity).
    Hello { device_token: String, role: Role, caps: Caps },
    HelloAck { session_id: String, shard_map: Vec<ShardAssignment> },
    /// Host → volunteer: the volunteer's shard weights (chunked by layer).
    WeightChunk { model_sha: String, index: u32, total: u32, weights: ShardWeights },
    /// Host → volunteer: one raw tensor of the volunteer's layer shard
    /// (real GGUF weights, original quantization preserved).
    ModelChunk {
        model_id: String,
        name: String,
        dtype: u32,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    },
    /// Pipeline execution: activations in, activations out. `pos` is the
    /// absolute position of the first row (for RoPE + KV cache).
    InferReq { sample_id: u64, shard_id: u32, pos: u32, activations: Tensor },
    InferResp { sample_id: u64, shard_id: u32, activations: Tensor },
    Stats { device_token: String, busy: bool, done_samples: u64 },
    Error { message: String },
    Bye,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub enum Role {
    Host,
    Volunteer,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardAssignment {
    pub device_token: String,
    pub shard_id: u32,
    pub layer_start: u32,
    pub layer_end: u32, // exclusive
}

pub fn encode(msg: &Message) -> Vec<u8> {
    postcard::to_allocvec(msg).expect("protocol encode")
}

pub fn decode(bytes: &[u8]) -> Result<Message, String> {
    postcard::from_bytes(bytes).map_err(|e| format!("decode: {e}"))
}

/// Length-prefixed framing over any byte stream.
pub mod frame {
    use super::FRAME_MAX;
    use std::io::{self, Read, Write};

    pub fn write<W: Write>(w: &mut W, payload: &[u8]) -> io::Result<()> {
        assert!(payload.len() <= FRAME_MAX);
        w.write_all(&(payload.len() as u32).to_le_bytes())?;
        w.write_all(payload)?;
        w.flush()
    }

    pub fn read<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
        let mut len = [0u8; 4];
        r.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        if len > FRAME_MAX {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large"));
        }
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let m = Message::Hello {
            device_token: "tok-123".into(),
            role: Role::Volunteer,
            caps: Caps { mem_mb: 4096, abi: "arm64-v8a".into(), throughput_hint: 100 },
        };
        let bytes = encode(&m);
        match decode(&bytes).unwrap() {
            Message::Hello { device_token, role, .. } => {
                assert_eq!(device_token, "tok-123");
                assert_eq!(role, Role::Volunteer);
            }
            other => panic!("wrong message: {other:?}"),
        }
    }

    #[test]
    fn frame_roundtrip() {
        let payload = b"hello shardmesh".to_vec();
        let mut buf = Vec::new();
        frame::write(&mut buf, &payload).unwrap();
        let mut cursor = std::io::Cursor::new(buf);
        assert_eq!(frame::read(&mut cursor).unwrap(), payload);
    }
}
