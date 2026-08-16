#![forbid(unsafe_code)]
//! Audio and MIDI front-ends. Deliberately **not** part of the QRM standard:
//! the spec covers only bitstream -> symbolic program -> deterministic PCM.
//! How a program was obtained is out of scope.

pub mod audio;
pub mod dsp;
pub mod beat;
pub mod harmony;
pub mod transcribe;
pub mod midi;
pub mod assemble;

pub use assemble::analyze_to_song;
