use alloc::vec::Vec;

#[derive(Debug, Clone, Default)]
pub struct BitWriter { pub bits: Vec<u8> }

impl BitWriter {
    pub fn new() -> Self { BitWriter { bits: Vec::with_capacity(1 << 15) } }
    #[inline] pub fn put(&mut self, b: u8) { self.bits.push(b & 1); }
    #[inline] pub fn len(&self) -> usize { self.bits.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.bits.is_empty() }
    pub fn into_bits(self) -> Vec<u8> { self.bits }
}

#[derive(Debug, Clone)]
pub struct BitReader<'a> { bits: &'a [u8], pos: usize }

impl<'a> BitReader<'a> {
    pub fn new(bits: &'a [u8]) -> Self { BitReader { bits, pos: 0 } }
    /// Reading past the end yields zeros. This is required by the arithmetic
    /// decoder, which needs up to 32 bits of lookahead past the final flush.
    #[inline]
    pub fn get(&mut self) -> u8 {
        let v = if self.pos < self.bits.len() { self.bits[self.pos] } else { 0 };
        self.pos += 1;
        v
    }
    #[inline] pub fn pos(&self) -> usize { self.pos }
    #[inline] pub fn overrun(&self) -> bool { self.pos > self.bits.len() + 64 }
}
