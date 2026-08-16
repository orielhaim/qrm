//! Scale / key system. Pitches are never stored as MIDI numbers in QRM; they
//! are stored as (degree, octave) pairs relative to a key context. This is the
//! single largest entropy saving in the whole format.

use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Major = 0,
    NaturalMinor = 1,
    HarmonicMinor = 2,
    Dorian = 3,
    Phrygian = 4,
    Lydian = 5,
    Mixolydian = 6,
    Locrian = 7,
    MajorPent = 8,
    MinorPent = 9,
    Blues = 10,
    Chromatic = 11,
    WholeTone = 12,
    Octatonic = 13,
    Hirajoshi = 14,
    Freygish = 15,
}

impl Mode {
    pub const COUNT: usize = 16;

    pub fn from_u8(v: u8) -> Mode {
        use Mode::*;
        match v & 15 {
            0 => Major, 1 => NaturalMinor, 2 => HarmonicMinor, 3 => Dorian,
            4 => Phrygian, 5 => Lydian, 6 => Mixolydian, 7 => Locrian,
            8 => MajorPent, 9 => MinorPent, 10 => Blues, 11 => Chromatic,
            12 => WholeTone, 13 => Octatonic, 14 => Hirajoshi, _ => Freygish,
        }
    }

    /// Semitone offsets from the tonic, ascending, within one octave.
    pub fn intervals(self) -> &'static [i8] {
        use Mode::*;
        match self {
            Major          => &[0, 2, 4, 5, 7, 9, 11],
            NaturalMinor   => &[0, 2, 3, 5, 7, 8, 10],
            HarmonicMinor  => &[0, 2, 3, 5, 7, 8, 11],
            Dorian         => &[0, 2, 3, 5, 7, 9, 10],
            Phrygian       => &[0, 1, 3, 5, 7, 8, 10],
            Lydian         => &[0, 2, 4, 6, 7, 9, 11],
            Mixolydian     => &[0, 2, 4, 5, 7, 9, 10],
            Locrian        => &[0, 1, 3, 5, 6, 8, 10],
            MajorPent      => &[0, 2, 4, 7, 9],
            MinorPent      => &[0, 3, 5, 7, 10],
            Blues          => &[0, 3, 5, 6, 7, 10],
            Chromatic      => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            WholeTone      => &[0, 2, 4, 6, 8, 10],
            Octatonic      => &[0, 2, 3, 5, 6, 8, 9, 11],
            Hirajoshi      => &[0, 2, 3, 7, 8],
            Freygish       => &[0, 1, 4, 5, 7, 8, 10],
        }
    }

    #[inline]
    pub fn len(self) -> i32 { self.intervals().len() as i32 }

    #[inline]
    pub fn is_empty(self) -> bool { self.intervals().is_empty() }

    /// Krumhansl-Schmuckler-style stability weight per degree, Q8.
    /// Used both as an entropy-coding prior and as an RDO salience term.
    pub fn stability(self) -> &'static [u8] {
        use Mode::*;
        match self {
            Major        => &[255, 120, 175, 110, 200, 165, 95],
            NaturalMinor => &[255, 115, 180, 150, 205, 140, 120],
            HarmonicMinor=> &[255, 115, 180, 150, 205, 140, 130],
            MajorPent    => &[255, 150, 190, 205, 160],
            MinorPent    => &[255, 175, 150, 210, 140],
            Blues        => &[255, 175, 140, 120, 210, 145],
            Chromatic    => &[255, 60, 130, 80, 150, 120, 70, 200, 75, 130, 90, 110],
            WholeTone    => &[255, 130, 130, 130, 130, 130],
            Octatonic    => &[255, 90, 140, 110, 140, 90, 150, 110],
            Hirajoshi    => &[255, 140, 180, 200, 130],
            Freygish     => &[255, 170, 150, 190, 205, 140, 120],
            _            => &[255, 120, 175, 110, 200, 165, 95],
        }
    }
}

/// Key context: everything needed to turn `(degree, octave)` into a MIDI pitch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCtx {
    /// Tonic pitch class, 0 = C.
    pub tonic: u8,
    pub mode: Mode,
    /// Global transposition applied after degree resolution, in semitones.
    pub global_transpose: i8,
}

impl Default for KeyCtx {
    fn default() -> Self {
        KeyCtx { tonic: 0, mode: Mode::Major, global_transpose: 0 }
    }
}

impl KeyCtx {
    /// Resolve a scale degree + octave to a MIDI note number.
    /// `degree` may be negative or exceed the scale length; it wraps with an
    /// automatic octave carry, which is what makes relative coding cheap.
    #[inline]
    pub fn resolve(&self, degree: i32, octave: i32) -> i32 {
        let iv = self.mode.intervals();
        let n = iv.len() as i32;
        let oct_carry = degree.div_euclid(n);
        let idx = degree.rem_euclid(n) as usize;
        let base = 60 + self.tonic as i32 + self.global_transpose as i32;
        base + iv[idx] as i32 + 12 * (octave + oct_carry)
    }

    /// Inverse of `resolve`: snap a MIDI pitch to the nearest scale degree.
    /// Returns `(degree, octave, chromatic_residual)`.
    pub fn quantize(&self, midi: i32) -> (i32, i32, i8) {
        let iv = self.mode.intervals();
        let base = 60 + self.tonic as i32 + self.global_transpose as i32;
        let rel = midi - base;
        let oct = rel.div_euclid(12);
        let pc = rel.rem_euclid(12) as i8;
        let mut best = 0usize;
        let mut bestd = i32::MAX;
        for (i, &s) in iv.iter().enumerate() {
            let d = (s as i32 - pc as i32).abs();
            if d < bestd { bestd = d; best = i; }
        }
        let residual = pc - iv[best];
        (best as i32, oct, residual)
    }

    /// Full chromatic scale table for the current key, used by the synth to
    /// avoid recomputation.
    pub fn table(&self) -> ScaleTable {
        let iv = self.mode.intervals();
        let mut t = ScaleTable { len: iv.len() as u8, steps: [0; 12] };
        for (i, &s) in iv.iter().enumerate() { t.steps[i] = s as u8; }
        t
    }

    /// Pitch classes present in the scale as a 12-bit mask.
    pub fn pc_mask(&self) -> u16 {
        let mut m = 0u16;
        for &s in self.mode.intervals() {
            m |= 1 << ((s as i32 + self.tonic as i32).rem_euclid(12));
        }
        m
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScaleTable { pub len: u8, pub steps: [u8; 12] }

/// Chord qualities recognised by the harmony model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ChordQuality {
    #[default]
    Maj = 0, Min = 1, Dom7 = 2, Maj7 = 3, Min7 = 4,
    Dim = 5, Aug = 6, Sus4 = 7, Sus2 = 8, Min7b5 = 9,
    Dim7 = 10, Six = 11, Min6 = 12, Add9 = 13, Five = 14, None = 15,
}

impl ChordQuality {
    pub const COUNT: usize = 16;
    pub fn from_u8(v: u8) -> Self {
        use ChordQuality::*;
        match v & 15 {
            0=>Maj,1=>Min,2=>Dom7,3=>Maj7,4=>Min7,5=>Dim,6=>Aug,7=>Sus4,
            8=>Sus2,9=>Min7b5,10=>Dim7,11=>Six,12=>Min6,13=>Add9,14=>Five,_=>None,
        }
    }
    /// Semitone offsets from the chord root.
    pub fn tones(self) -> &'static [i8] {
        use ChordQuality::*;
        match self {
            Maj => &[0,4,7], Min => &[0,3,7], Dom7 => &[0,4,7,10],
            Maj7 => &[0,4,7,11], Min7 => &[0,3,7,10], Dim => &[0,3,6],
            Aug => &[0,4,8], Sus4 => &[0,5,7], Sus2 => &[0,2,7],
            Min7b5 => &[0,3,6,10], Dim7 => &[0,3,6,9], Six => &[0,4,7,9],
            Min6 => &[0,3,7,9], Add9 => &[0,4,7,14], Five => &[0,7],
            None => &[],
        }
    }
    pub fn mask(self, root: u8) -> u16 {
        let mut m = 0u16;
        for &t in self.tones() { m |= 1 << ((t as i32 + root as i32).rem_euclid(12)); }
        m
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Chord { pub root: u8, pub quality: ChordQuality }

impl Chord {
    /// Chord-relative class of a pitch: 0 = root, 1 = third, 2 = fifth,
    /// 3 = extension, 4 = diatonic non-chord tone, 5 = chromatic.
    /// This is the single most predictive context word in the whole model.
    pub fn tone_class(&self, midi: i32, key: &KeyCtx) -> u8 {
        let pc = midi.rem_euclid(12) as i8;
        let tones = self.quality.tones();
        for (i, &t) in tones.iter().enumerate() {
            if (t as i32 + self.root as i32).rem_euclid(12) as i8 == pc {
                return match i { 0 => 0, 1 => 1, 2 => 2, _ => 3 };
            }
        }
        if key.pc_mask() & (1 << pc) != 0 { 4 } else { 5 }
    }
}

/// Beat-aligned chord track. Coded very cheaply because chord progressions
/// are extremely repetitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChordTrack {
    /// One entry per bar-quarter; run-length coded in the bitstream.
    pub slots: Vec<Chord>,
    /// Grid resolution of the chord track, in beats per slot.
    pub beats_per_slot: u8,
}

impl Default for ChordTrack {
    /// The codec canonicalises `beats_per_slot` to >= 1, so the in-memory
    /// default must agree or a round trip would not be identity.
    fn default() -> Self {
        ChordTrack { slots: Vec::new(), beats_per_slot: 1 }
    }
}

impl ChordTrack {
    pub fn at_tick(&self, tick: u32, tpb: u32) -> Chord {
        if self.slots.is_empty() { return Chord::default(); }
        let bps = self.beats_per_slot.max(1) as u32;
        let idx = (tick / (tpb * bps)) as usize;
        self.slots[idx.min(self.slots.len() - 1)]
    }
}
