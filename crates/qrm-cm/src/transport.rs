//! Transport layer: bit string -> digits of an arbitrary radix.
//!
//! This is deliberately independent of the probability model. The conversion
//! treats the entire bit string as one big integer (with a leading sentinel to
//! preserve leading zeros) and converts base. Total loss is bounded by a
//! single digit, regardless of radix -- compare Base45's 5.33 bits/char
//! against log2(45) = 5.4919 bits/char, an 89-byte saving at QR v40 scale.

use alloc::vec;
use alloc::vec::Vec;

pub trait EntropySink {
    const RADIX: u32;
    const NAME: &'static str;
    /// Character used to render digit `d`, if this transport has an alphabet.
    fn digit_char(d: u32) -> u8;
    fn char_digit(c: u8) -> Option<u32>;
}

pub struct ByteSink;
impl EntropySink for ByteSink {
    const RADIX: u32 = 256;
    const NAME: &'static str = "byte";
    fn digit_char(d: u32) -> u8 { d as u8 }
    fn char_digit(c: u8) -> Option<u32> { Some(c as u32) }
}

/// The QR alphanumeric alphabet, in its normative ISO/IEC 18004 order.
pub const AN45: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

pub struct Radix45Sink;
impl EntropySink for Radix45Sink {
    const RADIX: u32 = 45;
    const NAME: &'static str = "alnum45";
    fn digit_char(d: u32) -> u8 { AN45[(d % 45) as usize] }
    fn char_digit(c: u8) -> Option<u32> { AN45.iter().position(|&x| x == c).map(|i| i as u32) }
}

pub const B62: &[u8; 62] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

pub struct Radix62Sink;
impl EntropySink for Radix62Sink {
    const RADIX: u32 = 62;
    const NAME: &'static str = "base62";
    fn digit_char(d: u32) -> u8 { B62[(d % 62) as usize] }
    fn char_digit(c: u8) -> Option<u32> { B62.iter().position(|&x| x == c).map(|i| i as u32) }
}

/// Big-integer base conversion. Little-endian u32 limbs.
fn bits_to_limbs(bits: &[u8]) -> Vec<u32> {
    // Prepend a sentinel 1 bit so leading zeros survive the round trip.
    let total = bits.len() + 1;
    let nlimbs = total.div_ceil(32);
    let mut limbs = vec![0u32; nlimbs];
    // Bit 0 of the number is the *last* bit of the stream.
    let put = |limbs: &mut Vec<u32>, i: usize, v: u8| {
        if v != 0 { limbs[i / 32] |= 1u32 << (i % 32); }
    };
    for (i, &b) in bits.iter().rev().enumerate() { put(&mut limbs, i, b); }
    put(&mut limbs, bits.len(), 1); // sentinel
    limbs
}

fn limbs_to_bits(mut limbs: Vec<u32>) -> Vec<u8> {
    // Find the sentinel: the highest set bit.
    while limbs.last() == Some(&0) { limbs.pop(); }
    if limbs.is_empty() { return Vec::new(); }
    let top = limbs.len() * 32 - limbs.last().unwrap().leading_zeros() as usize - 1;
    let mut out = Vec::with_capacity(top);
    for i in (0..top).rev() {
        out.push(((limbs[i / 32] >> (i % 32)) & 1) as u8);
    }
    out
}

fn divmod_small(limbs: &mut Vec<u32>, d: u32) -> u32 {
    let mut rem: u64 = 0;
    for i in (0..limbs.len()).rev() {
        let cur = (rem << 32) | limbs[i] as u64;
        limbs[i] = (cur / d as u64) as u32;
        rem = cur % d as u64;
    }
    while limbs.last() == Some(&0) { limbs.pop(); }
    rem as u32
}

fn mul_add_small(limbs: &mut Vec<u32>, m: u32, a: u32) {
    let mut carry: u64 = a as u64;
    for l in limbs.iter_mut() {
        let cur = *l as u64 * m as u64 + carry;
        *l = cur as u32;
        carry = cur >> 32;
    }
    while carry > 0 { limbs.push(carry as u32); carry >>= 32; }
}

pub struct Transport;

impl Transport {
    /// Convert a finalised bit string into `radix` digits, most significant
    /// digit first.
    pub fn pack(bits: &[u8], radix: u32) -> Vec<u32> {
        assert!(radix >= 2);
        if radix == 256 {
            // Fast path: plain bit packing, MSB-first, zero-padded.
            let mut out = Vec::with_capacity(bits.len().div_ceil(8));
            let mut acc = 0u32; let mut n = 0;
            for &b in bits {
                acc = (acc << 1) | b as u32; n += 1;
                if n == 8 { out.push(acc); acc = 0; n = 0; }
            }
            if n > 0 { out.push(acc << (8 - n)); }
            return out;
        }
        let mut limbs = bits_to_limbs(bits);
        let mut digits = Vec::new();
        while !limbs.is_empty() { digits.push(divmod_small(&mut limbs, radix)); }
        digits.reverse();
        digits
    }

    /// Inverse of `pack`. `nbits` is required only for radix 256, where the
    /// bit length is not recoverable from the digits alone.
    pub fn unpack(digits: &[u32], radix: u32, nbits: Option<usize>) -> Vec<u8> {
        if radix == 256 {
            let mut out = Vec::with_capacity(digits.len() * 8);
            for &d in digits {
                for i in (0..8).rev() { out.push(((d >> i) & 1) as u8); }
            }
            if let Some(n) = nbits { out.truncate(n); }
            return out;
        }
        let mut limbs: Vec<u32> = Vec::new();
        for &d in digits { mul_add_small(&mut limbs, radix, d); }
        limbs_to_bits(limbs)
    }

    /// Render digits using a sink's alphabet.
    pub fn to_string<S: EntropySink>(digits: &[u32]) -> Vec<u8> {
        digits.iter().map(|&d| S::digit_char(d)).collect()
    }

    pub fn from_string<S: EntropySink>(s: &[u8]) -> Option<Vec<u32>> {
        s.iter().map(|&c| S::char_digit(c)).collect()
    }

    /// Number of payload bits that fit in `n` digits of the given radix.
    pub fn capacity_bits(n_digits: usize, radix: u32) -> usize {
        // floor(n * log2(radix)) - 1 for the sentinel, all in integer
        // fixed-point so the crate stays no_std (no f64 methods here).
        (((n_digits as u64 * log2_q16(radix) as u64) >> 16) as usize).saturating_sub(1)
    }
}

/// floor(log2(r)) in Q16, for r >= 1, via the repeated-squaring method.
/// Integer-only: no floats anywhere in the transport.
pub fn log2_q16(r: u32) -> u32 {
    if r < 2 { return 0; }
    let mut e = 0u32;
    let mut x = r;
    while x >= 2 { x >>= 1; e += 1; }
    // mantissa m = r / 2^e in [1, 2), scaled to Q16.
    let mut m: u64 = ((r as u64) << 16) >> e;
    let mut res = e << 16;
    let mut bit: u32 = 1 << 15;
    while bit != 0 {
        m = (m * m) >> 16;              // [1, 4)
        if m >= (2u64 << 16) {          // m >= 2
            res |= bit;
            m >>= 1;                    // back to [1, 2)
        }
        bit >>= 1;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_45() {
        for len in [1usize, 7, 63, 100, 1000, 23_000] {
            let bits: Vec<u8> = (0..len).map(|i| ((i * 2654435761) >> 13 & 1) as u8).collect();
            let d = Transport::pack(&bits, 45);
            let back = Transport::unpack(&d, 45, None);
            assert_eq!(bits, back, "len {len}");
        }
    }
    #[test]
    fn roundtrip_256() {
        let bits: Vec<u8> = (0..1234).map(|i| (i % 3 == 0) as u8).collect();
        let d = Transport::pack(&bits, 256);
        let back = Transport::unpack(&d, 256, Some(bits.len()));
        assert_eq!(bits, back);
    }
    #[test]
    fn efficiency() {
        // 4296 alphanumeric characters must carry >= 23_580 bits.
        assert!(Transport::capacity_bits(4296, 45) >= 23_580);
    }
}
