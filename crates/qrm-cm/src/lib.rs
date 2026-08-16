#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
//! QRM-CM: the probability model and the arithmetic coder.
//!
//! Layering, kept strictly separate as three independent concerns:
//!
//!   1. `Predictor`  -- context mixing, produces P(bit) only.
//!   2. `Encoder` / `Decoder` -- binary arithmetic coding over a *bit* stream.
//!   3. `transport`  -- converts the finalised bit string into digits of an
//!                      arbitrary radix (256, 45, 62, ...).
//!
//! The probability model has no knowledge of the transport, which is why the
//! same `.qrm` model can target a QR alphanumeric symbol, a binary file, a
//! Data Matrix or a URL-safe string without changing a single probability.

extern crate alloc;

pub mod bitio;
pub mod arith;
pub mod mix;
pub mod model;
pub mod priors;
pub mod transport;

pub use arith::{Decoder, Encoder};
pub use model::{Coder, Cw, DecCoder, EncCoder, Predictor};
pub use transport::{ByteSink, EntropySink, Radix45Sink, Radix62Sink, Transport};

/// Probability precision used everywhere: 12 bits.
pub const PSCALE: u32 = 1 << 12;
