//! Static musical priors.
//!
//! Two distinct kinds of knowledge feed the mixer, exactly as they should:
//!
//!   * the *static corpus prior*, frozen in the decoder binary and selected by
//!     the 3-bit profile id -- strong at bar 1, weak by bar 32;
//!   * the *song-adaptive* counters, which start empty and overtake the corpus
//!     prior after a few bars, because a single song is far more
//!     self-consistent than any corpus.
//!
//! The mixer discovers the crossover point on its own. A `PriorSet` is a pure
//! data object; `qrm train` produces one from a MIDI corpus, and the built-in
//! sets below are hand-designed defaults that ship with v1.

use alloc::vec;
use alloc::vec::Vec;

/// A cumulative distribution over a power-of-two alphabet, used to derive
/// exact conditional bit probabilities during MSB-first tree coding.
#[derive(Clone, Debug)]
pub struct PriorDist {
    /// cum[i] = sum of counts of symbols < i; length = 2^bits + 1.
    pub cum: Vec<u32>,
    pub bits: u32,
}

impl PriorDist {
    pub fn from_counts(counts: &[u32]) -> Self {
        let n = counts.len().next_power_of_two();
        let bits = n.trailing_zeros();
        let mut cum = vec![0u32; n + 1];
        for i in 0..n {
            // +1 Laplace smoothing keeps every symbol reachable.
            cum[i + 1] = cum[i] + counts.get(i).copied().unwrap_or(0) + 1;
        }
        PriorDist { cum, bits }
    }
    pub fn uniform(bits: u32) -> Self {
        PriorDist { cum: (0..=(1u32 << bits)).collect(), bits }
    }
    /// P(next bit == 1) given `depth` bits already coded as `path`.
    #[inline]
    pub fn bit_prob(&self, path: u32, depth: u32) -> u32 {
        if depth >= self.bits { return 2048; }
        let rem = self.bits - depth;
        let lo = (path << rem) as usize;
        let mid = lo + (1usize << (rem - 1));
        let hi = lo + (1usize << rem);
        let n = self.cum.len() - 1;
        if hi > n { return 2048; }
        let total = self.cum[hi] - self.cum[lo];
        if total == 0 { return 2048; }
        let upper = self.cum[hi] - self.cum[mid];
        (((upper as u64) * 4096) / total as u64).clamp(1, 4095) as u32
    }
}

/// Field slots that carry a static prior. Everything else uses uniform.
pub const PF_DEGREE: usize = 0;      // ctx: role(4) x tone-class-of-prev(3) x metric(2)
pub const PF_INTERVAL: usize = 1;    // ctx: role(4)
pub const PF_DUR: usize = 2;         // ctx: role(4)
pub const PF_VEL: usize = 3;         // ctx: metric(3)
pub const PF_STEP: usize = 4;        // ctx: role(4) x metric(3)  -- rhythm bit
pub const PF_OCT: usize = 5;
pub const PF_CHORDQ: usize = 6;
pub const PF_ROOTMOVE: usize = 7;
pub const PF_COUNT: usize = 8;

pub const PRIOR_CTX: [usize; PF_COUNT] = [10 * 6 * 5, 10, 10, 5, 10 * 5, 10, 16, 12];

#[derive(Clone, Debug)]
pub struct PriorSet {
    pub name: &'static str,
    pub dists: Vec<Vec<PriorDist>>,
}

impl PriorSet {
    #[inline]
    pub fn get(&self, field: usize, ctx: usize) -> &PriorDist {
        let f = &self.dists[field];
        &f[ctx % f.len()]
    }

    pub fn uniform(name: &'static str) -> Self {
        let bits = [5u32, 6, 4, 4, 1, 4, 4, 4];
        let mut dists = Vec::with_capacity(PF_COUNT);
        for f in 0..PF_COUNT {
            dists.push((0..PRIOR_CTX[f]).map(|_| PriorDist::uniform(bits[f])).collect());
        }
        PriorSet { name, dists }
    }
}

// -- hand-designed v1 defaults -------------------------------------------

/// Scale-degree distribution given (role, previous tone class, metric level).
/// Degrees are coded in a 5-bit signed-zigzag field centred on the previous
/// degree, so index 0 = "same as before", 1 = "+1", 2 = "-1", ...
fn degree_counts(role: usize, tone_cls: usize, metric: usize) -> Vec<u32> {
    let mut c = vec![0u32; 32];
    // Zigzag interval prior: stepwise motion dominates real melodies.
    let base: [u32; 16] = [900, 1400, 1350, 620, 590, 430, 410, 300,
                            280, 190, 180, 120, 110, 70, 60, 40];
    let leapy = matches!(role, 4 | 8); // bass and arps leap more
    for i in 0..16u32 {
        let mut v = base[i as usize];
        if leapy && (i == 6 || i == 7 || i == 8 || i == 9) { v = v * 5 / 2; }
        if metric >= 3 && i == 0 { v = v * 3 / 2; }
        // After a chord tone, staying on a chord tone is likely.
        if tone_cls <= 2 && i <= 1 { v = v * 4 / 3; }
        c[(2 * i) as usize] = v;
        if i > 0 { c[(2 * i - 1) as usize] = v * 9 / 10; }
    }
    c
}

fn dur_counts(role: usize) -> Vec<u32> {
    // Index = duration in grid steps, 0 = "free / until next onset".
    match role {
        0..=3 => vec![2400, 600, 180, 60, 90, 20, 20, 10, 40, 8, 8, 6, 20, 5, 5, 30],
        4     => vec![1300, 900, 700, 200, 500, 60, 90, 40, 300, 20, 30, 20, 160, 15, 20, 90],
        7     => vec![300, 90, 120, 60, 220, 40, 60, 40, 400, 30, 40, 30, 500, 25, 30, 700],
        _     => vec![1500, 800, 600, 200, 450, 70, 100, 50, 260, 25, 35, 25, 140, 18, 22, 80],
    }
}

fn vel_counts(metric: usize) -> Vec<u32> {
    let peak = match metric { 4 => 13, 3 => 12, 2 => 10, 1 => 9, _ => 8 };
    (0..16u32).map(|v| {
        let d = (v as i32 - peak).unsigned_abs();
        (900u32 >> d.min(9)) + 3
    }).collect()
}

fn step_counts(role: usize, metric: usize) -> Vec<u32> {
    // Probability that a grid step carries an onset, per role and metric level.
    let p: u32 = match (role, metric) {
        (0, 4) => 3400, (0, 3) => 900,  (0, 2) => 260, (0, _) => 120,
        (1, 4) => 300,  (1, 3) => 2600, (1, 2) => 240, (1, _) => 150,
        (2, 4) => 2600, (2, 3) => 2500, (2, 2) => 2300, (2, _) => 900,
        (3, _) => 700,
        (4, 4) => 2900, (4, 3) => 1700, (4, 2) => 900, (4, _) => 420,
        (5, 4) => 2400, (5, 3) => 900,  (5, 2) => 500, (5, _) => 260,
        (6, 4) => 1900, (6, 3) => 1500, (6, 2) => 1200, (6, _) => 700,
        (7, 4) => 1400, (7, _) => 130,
        (8, _) => 2200,
        _      => 600,
    };
    vec![4096 - p, p]
}

pub fn builtin(profile: u8) -> PriorSet {
    let names = ["generic", "pop", "edm", "rock", "classical", "jazz", "chiptune", "ambient"];
    let name = names[(profile & 7) as usize];
    let mut dists: Vec<Vec<PriorDist>> = Vec::with_capacity(PF_COUNT);

    // PF_DEGREE
    let mut v = Vec::with_capacity(PRIOR_CTX[PF_DEGREE]);
    for role in 0..10 { for tc in 0..6 { for m in 0..5 {
        v.push(PriorDist::from_counts(&degree_counts(role, tc, m)));
    }}}
    dists.push(v);

    // PF_INTERVAL (6-bit absolute degree fallback)
    dists.push((0..10).map(|r| {
        let mut c = vec![0u32; 64];
        for i in 0..64u32 {
            let d = (i as i32 - 32).unsigned_abs();
            c[i as usize] = 800u32 / (1 + d) + if matches!(r, 4) && d.is_multiple_of(4) { 200 } else { 0 };
        }
        PriorDist::from_counts(&c)
    }).collect());

    // PF_DUR
    dists.push((0..10).map(|r| PriorDist::from_counts(&dur_counts(r))).collect());
    // PF_VEL
    dists.push((0..5).map(|m| PriorDist::from_counts(&vel_counts(m))).collect());
    // PF_STEP
    let mut v = Vec::with_capacity(50);
    for role in 0..10 { for m in 0..5 { v.push(PriorDist::from_counts(&step_counts(role, m))); } }
    dists.push(v);
    // PF_OCT
    dists.push((0..10).map(|_| {
        PriorDist::from_counts(&[2600, 700, 650, 180, 160, 70, 60, 30, 30, 20, 20, 12, 12, 8, 8, 6])
    }).collect());
    // PF_CHORDQ -- profile dependent
    let q: Vec<u32> = match profile & 7 {
        4 | 5 => vec![900, 800, 620, 420, 560, 180, 60, 130, 90, 140, 70, 110, 80, 60, 40, 20],
        6     => vec![1500, 1300, 220, 110, 190, 90, 40, 130, 120, 40, 20, 60, 40, 60, 400, 30],
        _     => vec![1800, 1500, 320, 220, 420, 70, 30, 240, 180, 40, 15, 90, 60, 130, 300, 40],
    };
    dists.push((0..16).map(|_| PriorDist::from_counts(&q)).collect());
    // PF_ROOTMOVE -- circle-of-fifths bias
    dists.push((0..12).map(|_| {
        PriorDist::from_counts(&[600, 90, 180, 130, 250, 700, 70, 640, 200, 150, 260, 110,
                                 0, 0, 0, 0])
    }).collect());

    PriorSet { name, dists }
}

/// Serialise a trained prior set (used by `qrm train`).
#[cfg(feature = "std")]
pub fn serialize(ps: &PriorSet) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"QRMP1\0\0\0");
    out.extend_from_slice(&(ps.dists.len() as u32).to_le_bytes());
    for f in &ps.dists {
        out.extend_from_slice(&(f.len() as u32).to_le_bytes());
        for d in f {
            out.extend_from_slice(&d.bits.to_le_bytes());
            out.extend_from_slice(&(d.cum.len() as u32).to_le_bytes());
            for c in &d.cum { out.extend_from_slice(&c.to_le_bytes()); }
        }
    }
    out
}

#[cfg(feature = "std")]
pub fn deserialize(b: &[u8]) -> Option<PriorSet> {
    if b.len() < 12 || &b[0..5] != b"QRMP1" { return None; }
    let mut p = 8usize;
    let rd = |p: &mut usize| -> Option<u32> {
        if *p + 4 > b.len() { return None; }
        let v = u32::from_le_bytes([b[*p], b[*p+1], b[*p+2], b[*p+3]]);
        *p += 4; Some(v)
    };
    let nf = rd(&mut p)? as usize;
    let mut dists = Vec::with_capacity(nf);
    for _ in 0..nf {
        let nc = rd(&mut p)? as usize;
        let mut fv = Vec::with_capacity(nc);
        for _ in 0..nc {
            let bits = rd(&mut p)?;
            let n = rd(&mut p)? as usize;
            let mut cum = Vec::with_capacity(n);
            for _ in 0..n { cum.push(rd(&mut p)?); }
            fv.push(PriorDist { cum, bits });
        }
        dists.push(fv);
    }
    Some(PriorSet { name: "trained", dists })
}
