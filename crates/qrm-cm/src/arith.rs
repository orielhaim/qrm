//! Witten-Neal-Cleary binary arithmetic coder with pending-bit carry handling.
//! 32-bit window, 12-bit probabilities. Chosen over a range coder because its
//! output is a pure bit string with no byte-alignment assumptions, which is
//! exactly what the radix transport layer needs.

use crate::bitio::{BitReader, BitWriter};

const TOPBITS: u32 = 32;
const TOP: u64 = (1u64 << TOPBITS) - 1;
const HALF: u64 = 1u64 << (TOPBITS - 1);
const QTR: u64 = 1u64 << (TOPBITS - 2);
const TQTR: u64 = QTR * 3;

pub struct Encoder {
    low: u64,
    high: u64,
    pending: u64,
    pub out: BitWriter,
}

impl Default for Encoder { fn default() -> Self { Self::new() } }

impl Encoder {
    pub fn new() -> Self { Encoder { low: 0, high: TOP, pending: 0, out: BitWriter::new() } }

    #[inline]
    fn emit(&mut self, b: u8) {
        self.out.put(b);
        while self.pending > 0 { self.out.put(1 - b); self.pending -= 1; }
    }

    /// `p1` is P(bit == 1) scaled to 12 bits, clamped by the caller to 1..=4095.
    #[inline]
    pub fn encode(&mut self, p1: u32, bit: u8) {
        let range = self.high - self.low + 1;
        let p0 = (crate::PSCALE - p1) as u64;
        let mut split = self.low + ((range * p0) >> 12);
        if split <= self.low { split = self.low + 1; }
        if split > self.high { split = self.high; }
        if bit == 0 { self.high = split - 1; } else { self.low = split; }
        loop {
            if self.high < HALF { self.emit(0); }
            else if self.low >= HALF { self.emit(1); self.low -= HALF; self.high -= HALF; }
            else if self.low >= QTR && self.high < TQTR {
                self.pending += 1; self.low -= QTR; self.high -= QTR;
            } else { break; }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.low &= TOP; self.high &= TOP;
        }
    }

    pub fn finish(mut self) -> alloc::vec::Vec<u8> {
        self.pending += 1;
        if self.low < QTR { self.emit(0); } else { self.emit(1); }
        // Flush enough bits for the decoder's 32-bit register.
        for _ in 0..TOPBITS { self.out.put(0); }
        self.out.into_bits()
    }

    #[inline] pub fn bits_written(&self) -> usize { self.out.len() + self.pending as usize }
}

pub struct Decoder<'a> {
    low: u64,
    high: u64,
    value: u64,
    inp: BitReader<'a>,
}

impl<'a> Decoder<'a> {
    pub fn new(bits: &'a [u8]) -> Self {
        let mut inp = BitReader::new(bits);
        let mut value = 0u64;
        for _ in 0..TOPBITS { value = (value << 1) | inp.get() as u64; }
        Decoder { low: 0, high: TOP, value, inp }
    }

    #[inline]
    pub fn decode(&mut self, p1: u32) -> u8 {
        let range = self.high - self.low + 1;
        let p0 = (crate::PSCALE - p1) as u64;
        let mut split = self.low + ((range * p0) >> 12);
        if split <= self.low { split = self.low + 1; }
        if split > self.high { split = self.high; }
        let bit = if self.value < split { self.high = split - 1; 0 } else { self.low = split; 1 };
        loop {
            if self.high < HALF { /* nothing */ }
            else if self.low >= HALF { self.low -= HALF; self.high -= HALF; self.value -= HALF; }
            else if self.low >= QTR && self.high < TQTR {
                self.low -= QTR; self.high -= QTR; self.value -= QTR;
            } else { break; }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.value = (self.value << 1) | self.inp.get() as u64;
            self.low &= TOP; self.high &= TOP; self.value &= TOP;
        }
        bit
    }

    pub fn overrun(&self) -> bool { self.inp.overrun() }
}
