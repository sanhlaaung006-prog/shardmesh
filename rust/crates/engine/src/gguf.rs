//! GGUF v3 parser (llama.cpp format) — metadata + tensor directory over a
//! single in-memory file buffer. Zero deps; real files from HF/GitHub.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::sync::Arc;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32),
    F32(f32), Bool(bool), Str(String), U64(u64), I64(i64), F64(f64),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Value::U8(v) => Some(*v as u32),
            Value::U16(v) => Some(*v as u32),
            Value::U32(v) => Some(*v),
            Value::U64(v) => Some(*v as u32),
            Value::I32(v) => Some(*v as u32),
            Value::I64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GgmlType {
    F32, F16, Q4_0, Q4_1, Q8_0, Q8_1,
    Unsupported(u32),
}

impl GgmlType {
    pub fn from_u32(t: u32) -> Self {
        match t {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            other => GgmlType::Unsupported(other),
        }
    }
    pub fn to_u32(&self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q8_0 => 8,
            GgmlType::Q8_1 => 9,
            GgmlType::Unsupported(t) => *t,
        }
    }
    pub fn name(&self) -> String {
        match self {
            GgmlType::F32 => "F32".into(),
            GgmlType::F16 => "F16".into(),
            GgmlType::Q4_0 => "Q4_0".into(),
            GgmlType::Q4_1 => "Q4_1".into(),
            GgmlType::Q8_0 => "Q8_0".into(),
            GgmlType::Q8_1 => "Q8_1".into(),
            GgmlType::Unsupported(t) => format!("ggml_type_{t}"),
        }
    }
    /// Bytes per block and elements per block for quantized types.
    pub fn block(&self) -> (usize, usize) {
        match self {
            GgmlType::F32 => (4, 1),
            GgmlType::F16 => (2, 1),
            GgmlType::Q4_0 => (18, 32), // f16 d + 16 bytes nibbles
            GgmlType::Q4_1 => (20, 32), // f16 d + f16 m + 16 bytes
            GgmlType::Q8_0 => (34, 32), // f16 d + 32 int8
            GgmlType::Q8_1 => (36, 32), // f16 d + f16 s + 32 int8
            GgmlType::Unsupported(_) => (0, 0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// [rows, cols]: `rows` = ne[1], `cols` = ne[0] (GGUF is row-major with
    /// innermost dim first). A weight of shape [out x in] has rows=out, cols=in.
    pub rows: usize,
    pub cols: usize,
    pub dtype: GgmlType,
    /// Byte range of this tensor inside [`Gguf::data`].
    pub start: usize,
    pub len: usize,
}

pub struct Gguf {
    pub version: u32,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data: Arc<Vec<u8>>,
    pub alignment: usize,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gguf truncated"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> io::Result<Value> {
        Ok(match t {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("gguf value type {other}"))),
        })
    }
}

impl Gguf {
    pub fn load(path: &str) -> io::Result<Gguf> {
        let data = fs::read(path)?;
        Gguf::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> io::Result<Gguf> {
        let mut r = Reader { buf: &data, pos: 0 };
        let magic = r.u32()?;
        if magic != GGUF_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        let version = r.u32()?;
        if version != 3 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("gguf version {version}")));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let t = r.u32()?;
            let v = r.value(t)?;
            meta.insert(key, v);
        }
        let alignment = meta
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as usize;

        let mut tensors = HashMap::new();
        let mut tensor_order = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ne.push(r.u64()? as usize);
            }
            let dtype = GgmlType::from_u32(r.u32()?);
            let _offset_in_data = r.u64()?;
            if matches!(dtype, GgmlType::Unsupported(_)) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported ggml dtype on tensor {name}"),
                ));
            }
            let cols = ne.first().copied().unwrap_or(0);
            let rows = ne.get(1).copied().unwrap_or(1);
            let (b_bytes, b_elems) = dtype.block();
            let elems = rows * cols;
            let len = if b_elems == 1 {
                elems * b_bytes
            } else {
                elems / b_elems * b_bytes
            };
            tensor_order.push(name.clone());
            tensors.insert(name.clone(), TensorInfo { name, rows, cols, dtype, start: 0, len });
        }
        // data section: align the cursor, then lay tensors out in order
        let base = (r.pos + alignment - 1) / alignment * alignment;
        let mut cursor = base;
        for name in &tensor_order {
            let t = tensors.get_mut(name).unwrap();
            t.start = cursor;
            cursor += t.len;
        }
        if cursor > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gguf data section truncated"));
        }
        Ok(Gguf { version, meta, tensors, tensor_order, data: Arc::new(data), alignment })
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta.get(key).and_then(|v| v.as_u32())
    }
    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta.get(key).and_then(|v| v.as_f32())
    }
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta.get(key).and_then(|v| v.as_str())
    }
    pub fn meta_arr(&self, key: &str) -> Option<&Vec<Value>> {
        match self.meta.get(key) {
            Some(Value::Arr(a)) => Some(a),
            _ => None,
        }
    }
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|t| &self.data[t.start..t.start + t.len])
    }
}
