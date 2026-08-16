//! Logistic mixing, adaptive counters and an SSE/APM calibration stage.
//! Structurally this is lpaq-class. Crinkler had to use a semi-static model
//! because its decompressor budget was 220 bytes; ours is a shipped binary, so
//! we take the fully adaptive mixer that PAQ8 showed beats it.

use alloc::vec;
use alloc::vec::Vec;

/// Standard PAQ squash table (33 anchor points, interpolated).
const SQ_T: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
    2549, 2994, 3348, 3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085,
    4089, 4092, 4093, 4094,
];

/// logit -> probability, domain [-2047, 2047], range [1, 4095].
#[inline]
pub fn squash(d: i32) -> i32 {
    let d = d.clamp(-2047, 2047);
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQ_T[i] * (128 - w) + SQ_T[i + 1] * w + 64) >> 7
}

pub struct Stretch { t: Vec<i16> }

impl Default for Stretch { fn default() -> Self { Self::new() } }

impl Stretch {
    pub fn new() -> Self {
        let mut t = vec![0i16; 4096];
        let mut pi = 0usize;
        for x in -2047i32..=2047 {
            let v = squash(x) as usize;
            for p in pi..=v { if p < 4096 { t[p] = x as i16; } }
            pi = v + 1;
        }
        for p in pi..4096 { t[p] = 2047; }
        Stretch { t }
    }
    #[inline] pub fn get(&self, p: i32) -> i32 { self.t[p.clamp(0, 4095) as usize] as i32 }
}

/// A single adaptive probability counter with a confidence-dependent rate.
#[derive(Clone, Copy)]
pub struct Ctr { pub p: u16, pub n: u16 }

impl Default for Ctr { fn default() -> Self { Ctr { p: 2048, n: 0 } } }

impl Ctr {
    #[inline] pub fn prob(&self) -> i32 { self.p as i32 }
    #[inline]
    pub fn update(&mut self, bit: u8, limit: u16) {
        let target = if bit == 1 { 4095i32 } else { 0i32 };
        let sh = 2 + (self.n.min(6) as i32);
        let p = self.p as i32;
        self.p = (p + ((target - p) >> sh)).clamp(1, 4094) as u16;
        if self.n < limit { self.n += 1; }
    }
}

/// A hashed table of counters.
pub struct CtxTable { t: Vec<Ctr>, mask: u32, limit: u16 }

impl CtxTable {
    pub fn new(bits: u32, limit: u16) -> Self {
        CtxTable { t: vec![Ctr::default(); 1 << bits], mask: (1 << bits) - 1, limit }
    }
    #[inline] pub fn idx(&self, h: u32) -> usize { (h & self.mask) as usize }
    #[inline] pub fn get(&self, h: u32) -> i32 { self.t[self.idx(h)].prob() }
    #[inline] pub fn update(&mut self, h: u32, bit: u8) {
        let i = self.idx(h); let l = self.limit; self.t[i].update(bit, l);
    }
    /// Seed a slot from a trained prior.
    pub fn seed(&mut self, h: u32, p: u16, conf: u16) {
        let i = self.idx(h);
        self.t[i] = Ctr { p: p.clamp(1, 4094), n: conf };
    }
    pub fn reset(&mut self) { for c in self.t.iter_mut() { *c = Ctr::default(); } }
}

/// Gated logistic mixer: one weight vector per mixer-selector context.
pub struct Mixer {
    w: Vec<i32>,          // Q16
    n: usize,
    st: Vec<i32>,
    sel: usize,
    pr: i32,
    lr: i32,
}

impl Mixer {
    pub fn new(n_inputs: usize, n_ctx: usize, lr: i32) -> Self {
        // Start at 1/n so the initial mix is an average of the experts.
        let init = (1 << 16) / n_inputs as i32;
        Mixer { w: vec![init; n_inputs * n_ctx], n: n_inputs, st: vec![0; n_inputs], sel: 0, pr: 2048, lr }
    }
    #[inline] pub fn set_ctx(&mut self, c: usize) { self.sel = c % (self.w.len() / self.n); }
    #[inline]
    pub fn mix(&mut self, stretched: &[i32]) -> i32 {
        let base = self.sel * self.n;
        let mut dot: i64 = 0;
        for i in 0..self.n {
            self.st[i] = stretched[i];
            dot += self.w[base + i] as i64 * stretched[i] as i64;
        }
        self.pr = squash((dot >> 16) as i32);
        self.pr
    }
    #[inline]
    pub fn update(&mut self, bit: u8) {
        let err = ((bit as i32) << 12) - self.pr;
        let base = self.sel * self.n;
        for i in 0..self.n {
            let g = (self.st[i] * err * self.lr) >> 14;
            self.w[base + i] = (self.w[base + i] + g).clamp(-(1 << 22), 1 << 22);
        }
    }
}

/// Adaptive probability map (SSE). Refines the mixer output using a small
/// secondary context; typically worth another 1-2%.
pub struct Apm { t: Vec<u16>, idx: usize, n: usize }

impl Apm {
    pub fn new(n_ctx: usize) -> Self {
        let mut t = vec![0u16; n_ctx * 33];
        for c in 0..n_ctx {
            for i in 0..33 {
                t[c * 33 + i] = (squash(((i as i32) - 16) * 128) * 16) as u16;
            }
        }
        Apm { t, idx: 0, n: n_ctx }
    }
    #[inline]
    pub fn pp(&mut self, pr: i32, ctx: usize, str_tab: &Stretch) -> i32 {
        let ctx = ctx % self.n;
        let s = str_tab.get(pr) + 2048;           // 0..4095
        let w = s & 127;
        let i = (s >> 7) as usize;                // 0..31
        self.idx = ctx * 33 + i + ((w >> 6) as usize);
        ((self.t[ctx * 33 + i] as i32 * (128 - w) + self.t[ctx * 33 + i + 1] as i32 * w) >> 11)
            .clamp(1, 4095)
    }
    #[inline]
    pub fn update(&mut self, bit: u8, rate: i32) {
        let g = ((bit as i32) << 16) + ((bit as i32) << rate) - (bit as i32) - (bit as i32);
        let v = self.t[self.idx] as i32;
        self.t[self.idx] = (v + ((g - v) >> rate)) as u16;
    }
}
