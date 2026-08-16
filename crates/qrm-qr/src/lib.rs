#![forbid(unsafe_code)]
//! Self-contained QR encoder (versions 1-40, all ECC levels, byte and
//! alphanumeric segments) plus a PNG/PBM writer. No external QR dependency,
//! because we need exact control over the segment mode to exploit radix-45.

mod rs;
mod matrix;
pub mod png;

pub use matrix::{Matrix, Mode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ecc { L = 0, M = 1, Q = 2, H = 3 }

impl Ecc {
    pub fn parse(s: &str) -> Option<Ecc> {
        Some(match s.to_ascii_uppercase().as_str() {
            "L" => Ecc::L, "M" => Ecc::M, "Q" => Ecc::Q, "H" => Ecc::H, _ => return None })
    }
    fn fmt_bits(self) -> u32 { match self { Ecc::L => 1, Ecc::M => 0, Ecc::Q => 3, Ecc::H => 2 } }
}

#[derive(Debug, thiserror::Error)]
pub enum QrError {
    #[error("payload too large: {0} units does not fit any version")]
    TooLarge(usize),
    #[error("invalid character for alphanumeric mode")]
    BadChar,
    #[error("no QR code found in image")]
    NotFound,
}

/// Maximum data codewords per (version, ecc).
pub fn data_codewords(ver: usize, ecc: Ecc) -> usize {
    let total = matrix::total_codewords(ver);
    let (blocks, ecw) = rs::block_layout(ver, ecc);
    total - blocks * ecw
}

/// Capacity in characters for a given mode.
pub fn capacity(ver: usize, ecc: Ecc, mode: Mode) -> usize {
    let bits = data_codewords(ver, ecc) * 8;
    let cc = matrix::count_bits(ver, mode);
    let avail = bits.saturating_sub(4 + cc);
    match mode {
        Mode::Byte => avail / 8,
        Mode::Alnum => (avail / 11) * 2 + if avail % 11 >= 6 { 1 } else { 0 },
        Mode::Numeric => (avail / 10) * 3,
    }
}

/// Smallest version that fits `n` units of `mode`.
pub fn min_version(n: usize, ecc: Ecc, mode: Mode) -> Option<usize> {
    (1..=40).find(|&v| capacity(v, ecc, mode) >= n)
}

pub struct EncodeOpts { pub ecc: Ecc, pub mode: Mode, pub version: Option<usize>, pub mask: Option<u8> }
impl Default for EncodeOpts {
    fn default() -> Self { EncodeOpts { ecc: Ecc::L, mode: Mode::Byte, version: None, mask: None } }
}

pub fn encode(data: &[u8], o: &EncodeOpts) -> Result<Matrix, QrError> {
    let ver = match o.version {
        Some(v) => v,
        None => min_version(data.len(), o.ecc, o.mode).ok_or(QrError::TooLarge(data.len()))?,
    };
    if capacity(ver, o.ecc, o.mode) < data.len() { return Err(QrError::TooLarge(data.len())); }
    let bits = matrix::build_bitstream(data, ver, o.ecc, o.mode)?;
    let cw = rs::interleave(&bits, ver, o.ecc);
    Ok(matrix::place(&cw, ver, o.ecc, o.mask))
}

pub fn decode_matrix(m: &Matrix) -> Result<Vec<u8>, QrError> { matrix::read(m) }

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(data: &[u8], ecc: Ecc, mode: Mode, ver: usize) {
        let m = encode(data, &EncodeOpts { ecc, mode, version: Some(ver), mask: Some(0) }).unwrap();
        assert_eq!(m.version, ver, "matrix version");
        let back = decode_matrix(&m).unwrap();
        assert_eq!(back, data, "payload must survive encode + matrix read for {ecc:?}/{mode:?} v{ver}");
    }

    #[test]
    fn roundtrip_alnum_v3() {
        // 52-char alphanumeric payload in a version-3 symbol.
        let data = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:012345";
        roundtrip(data, Ecc::L, Mode::Alnum, 3);
    }

    #[test]
    fn roundtrip_byte_v5() {
        let data: Vec<u8> = (0..60).map(|i| (i * 7) as u8).collect();
        roundtrip(&data, Ecc::M, Mode::Byte, 5);
    }

    #[test]
    fn roundtrip_all_masks() {
        // Alphanumeric mode is uppercase-only; use uppercase payload.
        let data = b"QRM-MASK-TEST";
        for k in 0..8 {
            let m = encode(data, &EncodeOpts { ecc: Ecc::Q, mode: Mode::Alnum, version: Some(2), mask: Some(k) }).unwrap();
            assert_eq!(decode_matrix(&m).unwrap(), data, "mask {k}");
        }
    }

    #[test]
    fn capacity_v40_l() {
        // v40-L byte must hold 2,953 bytes; alnum must hold 4,296 chars.
        assert!(capacity(40, Ecc::L, Mode::Byte) >= 2953);
        assert!(capacity(40, Ecc::L, Mode::Alnum) >= 4296);
    }

    #[test]
    fn iso_total_codewords() {
        // Known ISO/IEC 18004 totals for a few versions.
        let iso = [(1, 26), (2, 44), (5, 134), (10, 346), (20, 1085), (40, 3706)];
        for (v, n) in iso {
            let size = 17 + 4 * v;
            let got = matrix::total_codewords(v);
            println!("v{v}: total={got} iso={n} fnmods={} align={:?}", size * size - got * 8,
                     matrix::align_positions(v));
            assert_eq!(got, n, "v{v}");
        }
    }
}
