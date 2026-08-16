#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
//! The QRM bitstream. Written once, generic over `Coder`, so the encoder and
//! the decoder can never drift apart.

extern crate alloc;

pub mod fields;
pub mod stream;

pub use stream::{decode_bits, encode_song, measure_song, Container};

use qrm_cm::transport::{Radix45Sink, Radix62Sink};

/// Container magic. Present only in the `.qrm` *file*; a QR payload omits it
/// so that the QR bytes and the file bytes can be identical when desired.
pub const MAGIC: [u8; 4] = *b"QRM1";
pub const FORMAT_VERSION: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Radix { Byte, An45, B62 }

impl Radix {
    pub fn value(self) -> u32 {
        match self { Radix::Byte => 256, Radix::An45 => 45, Radix::B62 => 62 }
    }
    pub fn name(self) -> &'static str {
        match self { Radix::Byte => "byte", Radix::An45 => "alnum45", Radix::B62 => "base62" }
    }
    pub fn render(self, digits: &[u32]) -> alloc::vec::Vec<u8> {
        use qrm_cm::transport::Transport;
        match self {
            Radix::Byte => digits.iter().map(|&d| d as u8).collect(),
            Radix::An45 => Transport::to_string::<Radix45Sink>(digits),
            Radix::B62 => Transport::to_string::<Radix62Sink>(digits),
        }
    }
    pub fn parse_digits(self, s: &[u8]) -> Option<alloc::vec::Vec<u32>> {
        use qrm_cm::transport::Transport;
        match self {
            Radix::Byte => Some(s.iter().map(|&c| c as u32).collect()),
            Radix::An45 => Transport::from_string::<Radix45Sink>(s),
            Radix::B62 => Transport::from_string::<Radix62Sink>(s),
        }
    }
}
