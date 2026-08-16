#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
//! QRM core: the normative in-memory representation of a QRM song,
//! the scale system, SLP evaluation and the generative VM.
//!
//! Everything in this crate is integer-only and allocation-light so that the
//! decoder path can run on `no_std` targets.

extern crate alloc;

pub mod scale;
pub mod ir;
pub mod eval;
pub mod r#gen;
pub mod profile;
pub mod salience;

pub use eval::{eval_song, RenderedEvent, RenderedTrack, Timeline};
pub use ir::*;
pub use profile::{ModelProfile, RdoWeights};
pub use scale::{KeyCtx, Mode, ScaleTable};

/// Normative sample rate. A QRM decoder MUST render at exactly this rate.
pub const SAMPLE_RATE: u32 = 44_100;
/// Normative internal timebase. Chosen so every legal grid division divides it.
pub const TICKS_PER_BEAT: u32 = 96;
/// Maximum number of grid steps a single rhythm may contain.
pub const MAX_RHYTHM_STEPS: usize = 64;
/// Hard structural limits (guard against malicious / corrupt payloads).
pub const MAX_PATCHES: usize = 16;
pub const MAX_CELLS: usize = 512;
pub const MAX_NODES: usize = 1024;
pub const MAX_TRACKS: usize = 16;
pub const MAX_POOL: usize = 512;
pub const MAX_EVENTS: usize = 200_000;
pub const MAX_TICKS: u32 = TICKS_PER_BEAT * 4 * 2048;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QrmError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u8),
    LimitExceeded(&'static str),
    BadReference(&'static str),
    CyclicGraph,
    Overflow,
}

#[cfg(feature = "std")]
impl core::fmt::Display for QrmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            QrmError::Truncated => write!(f, "bitstream truncated"),
            QrmError::BadMagic => write!(f, "bad QRM magic"),
            QrmError::UnsupportedVersion(v) => write!(f, "unsupported QRM version {v}"),
            QrmError::LimitExceeded(w) => write!(f, "structural limit exceeded: {w}"),
            QrmError::BadReference(w) => write!(f, "dangling reference: {w}"),
            QrmError::CyclicGraph => write!(f, "cyclic SLP graph"),
            QrmError::Overflow => write!(f, "arithmetic overflow"),
        }
    }
}
#[cfg(feature = "std")]
impl std::error::Error for QrmError {}

pub type Result<T> = core::result::Result<T, QrmError>;
