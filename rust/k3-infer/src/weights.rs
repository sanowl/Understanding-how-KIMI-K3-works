//! Reader for the `.k3w` weight file written by `scripts/export_rust.py`.
//!
//! Layout (little-endian): `b"K3W1"`, `u32` header length, a UTF-8 header of `key=value`
//! lines, `u32` tensor count, then per tensor: `u16` name length, name, `u8` dtype
//! (0 = f32, 1 = i32), `u8` ndim, `u32` × ndim shape, raw data.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

/// Any problem loading or using a weight file, with a human-readable message.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

/// A dense, row-major `f32` tensor (PyTorch layout).
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    /// Row `i` of a 2-D tensor.
    pub fn row(&self, i: usize) -> &[f32] {
        let cols = self.shape[1];
        &self.data[i * cols..(i + 1) * cols]
    }
}

/// The parsed file: configuration plus named tensors. Tensors are *taken* (moved out) by
/// the model loader so that nothing is copied and unused tensors can be detected.
pub struct WeightFile {
    config: HashMap<String, String>,
    floats: HashMap<String, Tensor>,
    ints: HashMap<String, (Vec<usize>, Vec<i32>)>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.pos.checked_add(n) {
            Some(end) if end <= self.buf.len() => {
                let s = &self.buf[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            _ => err("weight file is truncated"),
        }
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

impl WeightFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { buf: bytes, pos: 0 };
        if r.take(4)? != b"K3W1" {
            return err("not a .k3w file (bad magic bytes)");
        }
        let header_len = r.u32()? as usize;
        let header = std::str::from_utf8(r.take(header_len)?).map_err(|_| Error("header is not UTF-8".into()))?;
        let mut config = HashMap::new();
        for line in header.lines().filter(|l| !l.is_empty()) {
            let (k, v) = line.split_once('=').ok_or_else(|| Error(format!("bad header line {line:?}")))?;
            config.insert(k.to_string(), v.to_string());
        }
        let (mut floats, mut ints) = (HashMap::new(), HashMap::new());
        for _ in 0..r.u32()? {
            let name_len = r.u16()? as usize;
            let name = String::from_utf8(r.take(name_len)?.to_vec()).map_err(|_| Error("tensor name is not UTF-8".into()))?;
            let dtype = r.u8()?;
            let ndim = r.u8()? as usize;
            let shape = (0..ndim).map(|_| r.u32().map(|d| d as usize)).collect::<Result<Vec<_>>>()?;
            let raw = r.take(shape.iter().product::<usize>() * 4)?;
            let words = raw.chunks_exact(4).map(|c| <[u8; 4]>::try_from(c).unwrap());
            match dtype {
                0 => {
                    floats.insert(name, Tensor { shape, data: words.map(f32::from_le_bytes).collect() });
                }
                1 => {
                    ints.insert(name, (shape, words.map(i32::from_le_bytes).collect()));
                }
                other => return err(format!("tensor {name}: unknown dtype {other}")),
            }
        }
        if r.pos != bytes.len() {
            return err("unexpected bytes after the last tensor");
        }
        Ok(Self { config, floats, ints })
    }

    /// A configuration value, parsed (e.g. `wf.config::<usize>("d")`).
    pub fn config<T: FromStr>(&self, key: &str) -> Result<T> {
        let v = self.config.get(key).ok_or_else(|| Error(format!("config is missing {key:?}")))?;
        v.parse().map_err(|_| Error(format!("config {key}={v:?} could not be parsed")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.floats.contains_key(name)
    }

    /// Move a float tensor out of the file, checking its shape when `shape` is given.
    pub fn take(&mut self, name: &str, shape: Option<&[usize]>) -> Result<Tensor> {
        let t = self.floats.remove(name).ok_or_else(|| Error(format!("missing tensor {name:?}")))?;
        if let Some(expected) = shape {
            if t.shape != expected {
                return err(format!("tensor {name}: shape {:?}, expected {expected:?}", t.shape));
            }
        }
        Ok(t)
    }

    /// Move out a 1-D float tensor of length `len`.
    pub fn take_vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(self.take(name, Some(&[len]))?.data)
    }

    pub fn ints(&self, name: &str) -> Result<&[i32]> {
        self.ints.get(name).map(|(_, v)| v.as_slice()).ok_or_else(|| Error(format!("missing int tensor {name:?}")))
    }

    /// Names of float tensors nobody has taken yet (sorted).
    pub fn untaken(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.floats.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_file() -> Vec<u8> {
        let header = b"d=2\nact=situ";
        let mut b = b"K3W1".to_vec();
        b.extend((header.len() as u32).to_le_bytes());
        b.extend(header);
        b.extend(2u32.to_le_bytes());
        // f32 tensor "w" of shape [2]
        b.extend(1u16.to_le_bytes());
        b.extend(b"w");
        b.extend([0u8, 1u8]);
        b.extend(2u32.to_le_bytes());
        b.extend(1.5f32.to_le_bytes());
        b.extend((-2.0f32).to_le_bytes());
        // i32 tensor "t" of shape [1]
        b.extend(1u16.to_le_bytes());
        b.extend(b"t");
        b.extend([1u8, 1u8]);
        b.extend(1u32.to_le_bytes());
        b.extend(7i32.to_le_bytes());
        b
    }

    #[test]
    fn parses_header_and_both_dtypes() {
        let mut wf = WeightFile::parse(&tiny_file()).unwrap();
        assert_eq!(wf.config::<usize>("d").unwrap(), 2);
        assert_eq!(wf.config::<String>("act").unwrap(), "situ");
        assert_eq!(wf.ints("t").unwrap(), &[7]);
        assert_eq!(wf.take_vec("w", 2).unwrap(), vec![1.5, -2.0]);
        assert!(wf.untaken().is_empty());
    }

    #[test]
    fn rejects_bad_input() {
        let mut bytes = tiny_file();
        bytes[0] = b'X';
        assert!(WeightFile::parse(&bytes).is_err());
        let bytes = tiny_file();
        assert!(WeightFile::parse(&bytes[..bytes.len() - 1]).is_err()); // truncated
        let mut wf = WeightFile::parse(&tiny_file()).unwrap();
        assert!(wf.take("w", Some(&[3])).is_err()); // wrong shape
    }
}
