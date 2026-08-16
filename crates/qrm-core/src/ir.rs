//! The QRM intermediate representation. Encoder and decoder share these types
//! verbatim; the bitstream in `qrm-codec` is a bijection onto this structure.

use crate::r#gen::GenProg;
use crate::scale::{ChordTrack, KeyCtx};
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Role {
    Kick = 0, Snare = 1, Hat = 2, Perc = 3,
    Bass = 4, #[default] Chord = 5, Lead = 6, Pad = 7, Arp = 8, Fx = 9,
}

impl Role {
    pub const COUNT: usize = 10;
    pub fn from_u8(v: u8) -> Role {
        use Role::*;
        match v % 10 {
            0=>Kick,1=>Snare,2=>Hat,3=>Perc,4=>Bass,5=>Chord,6=>Lead,7=>Pad,8=>Arp,_=>Fx,
        }
    }
    #[inline] pub fn is_drum(self) -> bool { (self as u8) < 4 }
    /// Default register (octave offset) so octave fields code near zero.
    pub fn default_octave(self) -> i8 {
        use Role::*;
        match self { Bass => -2, Chord => 0, Lead => 1, Pad => 0, Arp => 1, Fx => 1, _ => 0 }
    }
    pub fn name(self) -> &'static str {
        use Role::*;
        match self {
            Kick=>"kick",Snare=>"snare",Hat=>"hat",Perc=>"perc",Bass=>"bass",
            Chord=>"chord",Lead=>"lead",Pad=>"pad",Arp=>"arp",Fx=>"fx",
        }
    }
    pub fn parse(s: &str) -> Option<Role> {
        use Role::*;
        Some(match s.to_ascii_lowercase().as_str() {
            "kick" => Kick, "snare" => Snare, "hat" => Hat, "perc" => Perc,
            "bass" => Bass, "chord" => Chord, "lead" => Lead, "pad" => Pad,
            "arp" => Arp, "fx" => Fx, _ => return None,
        })
    }
}

/// Grid divisions per beat that the format permits. All divide TICKS_PER_BEAT.
pub const GRID_DIVS: [u8; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Base tempo in BPM, coded as (bpm - 40) in 8 bits => 40..295.
    pub bpm: u16,
    pub meter_num: u8,
    pub meter_den: u8,
    /// Index into GRID_DIVS.
    pub grid_div: u8,
    pub key: KeyCtx,
    /// 16 signed micro-timing offsets in 1/64 of a grid step, applied cyclically
    /// across each bar. This is what stops QRM sounding like a MIDI file.
    pub groove: [i8; 16],
    /// Swing amount, 0..15, 0 = straight, 8 = triplet feel.
    pub swing: u8,
    pub chords: ChordTrack,
    pub master: MasterBus,
    /// Total song length in bars.
    pub bars: u16,
    /// Immutable model profile bundle id (priors + RDO weights + synth defaults).
    pub profile: u8,
    /// Sparse tempo deviations: (bar, delta_bpm).
    pub tempo_curve: Vec<(u16, i8)>,
}

impl Default for Header {
    fn default() -> Self {
        Header {
            bpm: 120, meter_num: 4, meter_den: 4, grid_div: 3, // GRID_DIVS[3] = 4
            key: KeyCtx::default(), groove: [0; 16], swing: 0,
            chords: ChordTrack::default(), master: MasterBus::default(),
            bars: 0, profile: 0, tempo_curve: Vec::new(),
        }
    }
}

impl Header {
    #[inline] pub fn steps_per_beat(&self) -> u32 { GRID_DIVS[(self.grid_div & 7) as usize] as u32 }
    #[inline] pub fn ticks_per_step(&self) -> u32 { crate::TICKS_PER_BEAT / self.steps_per_beat() }
    #[inline] pub fn steps_per_bar(&self) -> u32 { self.steps_per_beat() * self.meter_num as u32 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasterBus {
    pub reverb_size: u8,   // 0..15
    pub reverb_mix: u8,    // 0..15
    pub delay_time: u8,    // 0..31, in grid steps
    pub delay_fb: u8,      // 0..15
    pub drive: u8,         // 0..15 master soft-clip drive
    pub gain: u8,          // 0..15
}
impl Default for MasterBus {
    fn default() -> Self {
        MasterBus { reverb_size: 6, reverb_mix: 3, delay_time: 6, delay_fb: 5, drive: 2, gain: 10 }
    }
}

// ---------------------------------------------------------------- pools ----

/// A rhythm is a bitmask over grid steps. Pooled and shared across cells.
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Rhythm {
    pub steps: u8,   // 1..=64
    pub mask: u64,   // bit i set => onset at step i
}
impl Rhythm {
    #[inline] pub fn onsets(&self) -> u32 { (self.mask & Self::limit(self.steps)).count_ones() }
    #[inline] pub fn limit(steps: u8) -> u64 {
        if steps >= 64 { u64::MAX } else { (1u64 << steps) - 1 }
    }
    pub fn onset_steps(&self) -> impl Iterator<Item = u32> + '_ {
        let lim = Self::limit(self.steps);
        (0..self.steps as u32).filter(move |i| (self.mask & lim) >> i & 1 == 1)
    }
}

/// A pitch sequence: consumed cyclically by whatever rhythm it is bound to.
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct PitchSeq {
    /// Scale degrees, relative to the key.
    pub deg: Vec<i8>,
    /// Octave offsets relative to the role's default register.
    pub oct: Vec<i8>,
    /// Optional chromatic alteration in semitones (mostly zeros).
    pub alt: Vec<i8>,
}
impl PitchSeq { #[inline] pub fn len(&self) -> usize { self.deg.len() } 
                #[inline] pub fn is_empty(&self) -> bool { self.deg.is_empty() } }

/// Articulation: durations and velocities, also consumed cyclically.
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Artic {
    /// Duration in grid steps, 0 => "until next onset" (free, most common).
    pub dur: Vec<u8>,
    /// Velocity, 0..15.
    pub vel: Vec<u8>,
}
impl Artic { #[inline] pub fn len(&self) -> usize { self.dur.len().max(self.vel.len()) }
             #[inline] pub fn is_empty(&self) -> bool { self.len() == 0 } }

/// A cell is the cartesian binding of three orthogonal streams.
/// This factorisation lets `Rhythm A × {Pitch A, B, C}` cost one rhythm.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cell {
    pub role: u8,
    pub rhythm: u16,
    pub pitch: u16,
    pub artic: u16,
    /// If set, the pitch sequence is read in reverse. One bit, big payoff.
    pub pitch_retro: bool,
    /// Rotation applied to the rhythm mask, in steps.
    pub rot: u8,
}

// ------------------------------------------------------------- the SLP ----

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// Delta from the previous edit's event index (always >= 1 after the first).
    PitchDelta { at: u16, amount: i8 },
    OctDelta   { at: u16, amount: i8 },
    TimeDelta  { at: u16, amount: i8 },
    DurDelta   { at: u16, amount: i8 },
    VelDelta   { at: u16, amount: i8 },
    Delete     { at: u16 },
    Insert     { at: u16, deg: i8, oct: i8, vel: u8, dur: u8 },
}

impl Edit {
    pub fn at(&self) -> u16 {
        match *self {
            Edit::PitchDelta { at, .. } | Edit::OctDelta { at, .. }
            | Edit::TimeDelta { at, .. } | Edit::DurDelta { at, .. }
            | Edit::VelDelta { at, .. } | Edit::Delete { at }
            | Edit::Insert { at, .. } => at,
        }
    }
    pub fn tag(&self) -> u8 {
        match self {
            Edit::PitchDelta { .. } => 0, Edit::OctDelta { .. } => 1,
            Edit::TimeDelta { .. } => 2, Edit::DurDelta { .. } => 3,
            Edit::VelDelta { .. } => 4, Edit::Delete { .. } => 5,
            Edit::Insert { .. } => 6,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Cell(u16),
    Seq(Vec<u16>),
    Repeat { n: u16, times: u8 },
    /// Chromatic transposition.
    Transpose { n: u16, semi: i8 },
    /// Diatonic transposition -- cheaper and musically far more often correct.
    Diatonic { n: u16, deg: i8 },
    /// Pitch inversion about `axis` (a scale degree).
    Invert { n: u16, axis: i8 },
    Retro(u16),
    TimeScale { n: u16, num: u8, den: u8 },
    /// Keep only the events whose index mod 32 has the corresponding bit set.
    Mask { n: u16, keep: u32 },
    Overlay(u16, u16),
    /// Deterministic pseudo-random micro-variation, decoder-reproducible.
    Humanize { n: u16, seed: u16, amt: u8 },
    Gen(GenProg),
    /// The workhorse: reuse a node and patch a handful of events.
    Variant { n: u16, edits: Vec<Edit> },
    Rest { steps: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Track {
    pub role: u8,
    pub patch: u8,
    pub root: u16,
    pub gain: u8,   // 0..15
    pub pan: i8,    // -8..7
    /// Send to the master reverb bus, 0..7.
    pub send: u8,
    /// Start offset in bars (lets a track enter late for free).
    pub start_bar: u16,
    pub mute_mask: u32,
}

// ----------------------------------------------------------- the patch ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Wave {
    #[default]
    Saw = 0, Square = 1, Tri = 2, Sine = 3,
    /// Pulse with the width taken from the unit's `p1`.
    Pulse = 4,
    /// Two hard-synced saws.
    Sync = 5,
    /// Deterministic white noise (per-voice LCG).
    Noise = 6,
    /// Metallic FM-ish ring of two sines.
    Metal = 7,
}
impl Wave {
    pub fn from_u8(v: u8) -> Wave {
        use Wave::*;
        match v & 7 { 0=>Saw,1=>Square,2=>Tri,3=>Sine,4=>Pulse,5=>Sync,6=>Noise,_=>Metal }
    }
}

/// Per-voice DSP units. Executed in order on a small signal stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Push an oscillator. `semi` detunes in semitones, `cents` in 1/64 semitone.
    Osc { wave: Wave, semi: i8, cents: i8, unison: u8, p1: u8, fm: u8 },
    /// Push an ADSR envelope value (0..1).
    Env { a: u8, d: u8, s: u8, r: u8 },
    /// Push an LFO value (-1..1).
    Lfo { rate: u8, shape: u8, delay: u8 },
    /// Push a constant.
    Const(u8),
    Mul, Add, Sub, Neg,
    /// State-variable filter over the top of the stack. mode: 0=LP,1=HP,2=BP,3=Notch
    Svf { cut: u8, q: u8, mode: u8, env_amt: i8, key_track: u8 },
    /// Waveshaper. kind: 0=tanh-ish, 1=fold, 2=hard clip, 3=bitwise
    Dist { kind: u8, drive: u8 },
    /// Sample-rate / bit-depth reduction.
    Crush { bits: u8, rate: u8 },
    /// Multiply the top of the stack by the second, then drop the second.
    Ring,
    /// Duplicate the top of the stack.
    Dup,
    /// Swap the two top stack entries.
    Swap,
    /// Write the top of the stack into a modulation port.
    Send { port: u8, amount: i8 },
    /// Push the value of a modulation port.
    Recv { port: u8 },
    /// Accumulate into the voice output and terminate.
    Out { gain: u8 },
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Patch {
    pub units: Vec<Unit>,
    /// Voice stealing limit, 1..16.
    pub poly: u8,
    /// Glide time in grid steps * 16, 0 = off.
    pub glide: u8,
    /// If true this patch is a drum kit: `deg` selects a preset drum voice.
    pub drumkit: bool,
}

// ------------------------------------------------------------- the song ----

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Song {
    pub header: Header,
    pub rhythms: Vec<Rhythm>,
    pub pitches: Vec<PitchSeq>,
    pub artics: Vec<Artic>,
    pub cells: Vec<Cell>,
    pub patches: Vec<Patch>,
    pub nodes: Vec<Node>,
    pub tracks: Vec<Track>,
}

impl Song {
    /// Structural validation. A decoder MUST call this before rendering.
    pub fn validate(&self) -> crate::Result<()> {
        use crate::*;
        if self.rhythms.len() > MAX_POOL { return Err(QrmError::LimitExceeded("rhythms")); }
        if self.pitches.len() > MAX_POOL { return Err(QrmError::LimitExceeded("pitches")); }
        if self.artics.len() > MAX_POOL { return Err(QrmError::LimitExceeded("artics")); }
        if self.cells.len() > MAX_CELLS { return Err(QrmError::LimitExceeded("cells")); }
        if self.nodes.len() > MAX_NODES { return Err(QrmError::LimitExceeded("nodes")); }
        if self.patches.len() > MAX_PATCHES { return Err(QrmError::LimitExceeded("patches")); }
        if self.tracks.len() > MAX_TRACKS { return Err(QrmError::LimitExceeded("tracks")); }

        for c in &self.cells {
            if c.rhythm as usize >= self.rhythms.len() { return Err(QrmError::BadReference("cell.rhythm")); }
            if c.pitch as usize >= self.pitches.len() { return Err(QrmError::BadReference("cell.pitch")); }
            if c.artic as usize >= self.artics.len() { return Err(QrmError::BadReference("cell.artic")); }
        }
        // The SLP must be a DAG with strictly decreasing references: node i may
        // only reference nodes < i. This makes cycles structurally impossible
        // and lets the decoder evaluate in a single forward pass.
        for (i, n) in self.nodes.iter().enumerate() {
            let i = i as u16;
            let chk = |r: u16| -> crate::Result<()> {
                if r >= i { Err(QrmError::CyclicGraph) } else { Ok(()) }
            };
            match n {
                Node::Cell(c) => {
                    if *c as usize >= self.cells.len() { return Err(QrmError::BadReference("node.cell")); }
                }
                Node::Seq(v) => for &r in v { chk(r)?; },
                Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
                | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
                | Node::Mask { n, .. } | Node::Humanize { n, .. }
                | Node::Variant { n, .. } => chk(*n)?,
                Node::Overlay(a, b) => { chk(*a)?; chk(*b)?; }
                Node::Gen(_) | Node::Rest { .. } => {}
            }
        }
        for t in &self.tracks {
            if t.root as usize >= self.nodes.len() { return Err(QrmError::BadReference("track.root")); }
            if t.patch as usize >= self.patches.len() { return Err(QrmError::BadReference("track.patch")); }
        }
        Ok(())
    }
}
