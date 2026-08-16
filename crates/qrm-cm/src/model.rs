//! The context-mixing predictor and the symmetric `Coder` abstraction.
//!
//! `Coder` is the single most important correctness device in the project:
//! encoder and decoder are *the same code path*. `qrm-codec` writes one
//! function per field, generic over `Coder`; the encoder feeds real values and
//! discards the returns, the decoder feeds zeros and keeps them. It is
//! structurally impossible for the two sides to disagree.

use crate::arith::{Decoder, Encoder};
use crate::mix::{Apm, CtxTable, Mixer, Stretch};
use crate::priors::{PriorSet, PF_COUNT};
use alloc::vec;
use alloc::vec::Vec;

/// Number of adaptive expert models.
pub const N_ADAPTIVE: usize = 6;
/// +1 static prior expert, +1 bias input.
pub const N_INPUTS: usize = N_ADAPTIVE + 2;

const TBITS: [u32; N_ADAPTIVE] = [16, 18, 18, 20, 18, 20];
const TLIMIT: [u16; N_ADAPTIVE] = [255, 255, 160, 96, 160, 64];

#[inline]
pub fn hx(a: u32, b: u32) -> u32 {
    let mut h = a ^ b.wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h
}

/// A context word bundle handed to the coder for a single field.
///
/// `f` identifies the field. `a`, `b`, `c` are progressively wider semantic
/// contexts: `a` is the tightest (e.g. previous degree), `c` the broadest
/// (e.g. role + section). `pred` is the SLP's prediction for this field --
/// this is the hook that fuses the grammar layer into the entropy layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cw {
    pub f: u16,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub pred: u32,
    /// Optional static-prior selector: (field slot, ctx index). 255 = none.
    pub pf: u8,
    pub pctx: u32,
}

impl Cw {
    pub fn new(f: u16) -> Self { Cw { f, pf: 255, ..Default::default() } }
    pub fn a(mut self, v: u32) -> Self { self.a = v; self }
    pub fn b(mut self, v: u32) -> Self { self.b = v; self }
    pub fn c(mut self, v: u32) -> Self { self.c = v; self }
    pub fn pred(mut self, v: u32) -> Self { self.pred = v; self }
    pub fn prior(mut self, slot: usize, ctx: u32) -> Self { self.pf = slot as u8; self.pctx = ctx; self }
}

pub struct Predictor {
    tables: Vec<CtxTable>,
    mixer: Mixer,
    apm1: Apm,
    apm2: Apm,
    stretch: Stretch,
    priors: PriorSet,
    /// Rolling hash of recently coded symbols -- the song-adaptive long context.
    hist: u32,
    st: [i32; N_INPUTS],
    h: [u32; N_ADAPTIVE],
    pr: i32,
    pr_mix: i32,
    apm_ctx1: usize,
    apm_ctx2: usize,
    bit_count: u64,
}

impl Predictor {
    pub fn new(priors: PriorSet) -> Self {
        let tables = (0..N_ADAPTIVE).map(|i| CtxTable::new(TBITS[i], TLIMIT[i])).collect();
        Predictor {
            tables,
            mixer: Mixer::new(N_INPUTS, 4096, 6),
            apm1: Apm::new(1024),
            apm2: Apm::new(4096),
            stretch: Stretch::new(),
            priors,
            hist: 0,
            st: [0; N_INPUTS],
            h: [0; N_ADAPTIVE],
            pr: 2048,
            pr_mix: 2048,
            apm_ctx1: 0,
            apm_ctx2: 0,
            bit_count: 0,
        }
    }

    /// Build the per-bit contexts and produce P(bit == 1) in 12 bits.
    fn predict(&mut self, cw: &Cw, path: u32, depth: u32) -> i32 {
        let f = cw.f as u32;
        let node = hx(f.wrapping_mul(0x2545_F491), (path << 5) | depth);

        self.h[0] = node;
        self.h[1] = hx(node, cw.a);
        self.h[2] = hx(hx(node, cw.a), cw.b);
        self.h[3] = hx(hx(hx(node, cw.a), cw.b), cw.c);
        // Drop the tightest context: robust when `a` is noisy.
        self.h[4] = hx(hx(node, cw.b), cw.c);
        // Song-adaptive long-range context, fused with the SLP prediction.
        self.h[5] = hx(hx(node, self.hist), cw.pred);

        for i in 0..N_ADAPTIVE {
            let p = self.tables[i].get(self.h[i]);
            self.st[i] = self.stretch.get(p);
        }
        // Static corpus prior expert.
        self.st[N_ADAPTIVE] = if (cw.pf as usize) < PF_COUNT {
            let d = self.priors.get(cw.pf as usize, cw.pctx as usize);
            self.stretch.get(d.bit_prob(path, depth) as i32)
        } else { 0 };
        // Constant bias input.
        self.st[N_ADAPTIVE + 1] = 256;

        // Mixer selector: field identity + bit depth + a coarse context bucket.
        self.mixer.set_ctx(((f as usize) << 4 ^ (depth as usize) << 1 ^ (cw.a as usize & 1)) & 4095);
        self.pr_mix = self.mixer.mix(&self.st);

        self.apm_ctx1 = ((f as usize) << 3 ^ depth as usize) & 1023;
        self.apm_ctx2 = (hx(node, cw.a) as usize) & 4095;
        let p1 = self.apm1.pp(self.pr_mix, self.apm_ctx1, &self.stretch);
        let p2 = self.apm2.pp(self.pr_mix, self.apm_ctx2, &self.stretch);
        // Blend: 1/4 raw mixer, 3/4 SSE-refined.
        self.pr = ((self.pr_mix + p1 + 2 * p2) / 4).clamp(1, 4095);
        self.pr
    }

    fn update(&mut self, bit: u8) {
        for i in 0..N_ADAPTIVE { let h = self.h[i]; self.tables[i].update(h, bit); }
        self.mixer.update(bit);
        self.apm1.update(bit, 7);
        self.apm2.update(bit, 7);
        self.hist = hx(self.hist, bit as u32 + 2);
        self.bit_count += 1;
    }

    /// Cost of coding `bit` right now, in millibits. Used by the RDO loop to
    /// measure rate exactly rather than estimating it.
    ///
    /// `-log2(p / 4096)` in millibits, computed with the same Q16 integer log2
    /// used by the transport. The old piecewise table here carried a ~5000
    /// millibit constant offset that inflated every measured rate by roughly
    /// an order of magnitude, which made the RDO chase phantom reductions.
    #[inline]
    pub fn cost_mbits(&self, p1: i32, bit: u8) -> u32 {
        let p = (if bit == 1 { p1 } else { 4096 - p1 }).clamp(1, 4095) as u32;
        // bits = 12 - log2(p), in Q16.
        let bits_q16 = (12u32 << 16) - crate::transport::log2_q16(p);
        // millibits = round(bits * 1000).
        (bits_q16 * 1000 + 0x8000) >> 16
    }

    pub fn bits_seen(&self) -> u64 { self.bit_count }
    pub fn priors(&self) -> &PriorSet { &self.priors }
}

// ------------------------------------------------------------- Coder ------

/// The symmetric coding interface. One implementation encodes, one decodes.
pub trait Coder {
    fn is_encoding(&self) -> bool;
    /// Code a single bit in the given context. Returns the coded bit
    /// (identical to the input when encoding).
    fn bit(&mut self, cw: &Cw, path: u32, depth: u32, bit: u8) -> u8;
    /// Accumulated rate so far, in bits.
    fn rate_bits(&self) -> f64;

    // ---- derived helpers, shared verbatim by both directions ----

    /// Fixed-width MSB-first tree-coded unsigned integer.
    fn u(&mut self, cw: &Cw, nbits: u32, v: u32) -> u32 {
        let mut path = 0u32;
        for d in 0..nbits {
            let b = ((v >> (nbits - 1 - d)) & 1) as u8;
            let got = self.bit(cw, path, d, b);
            path = (path << 1) | got as u32;
        }
        path
    }

    fn flag(&mut self, cw: &Cw, v: bool) -> bool { self.u(cw, 1, v as u32) != 0 }

    /// Exp-Golomb coded unsigned integer -- unbounded, cheap for small values.
    fn ue(&mut self, cw: &Cw, v: u32) -> u32 {
        let n = v + 1;
        let k = 32 - n.leading_zeros();       // number of significant bits
        // Unary prefix of (k-1) ones then a zero.
        let mut len = 0u32;
        loop {
            let want = if self.is_encoding() { (len + 1 < k) as u8 } else { 0 };
            let got = self.bit(cw, 0xF000 | len, 30, want);
            if got == 0 { break; }
            len += 1;
            if len > 31 { break; }
        }
        let k = len + 1;
        let mut suffix = 0u32;
        if k > 1 {
            let s = n & ((1 << (k - 1)) - 1);
            for d in 0..(k - 1) {
                let b = ((s >> (k - 2 - d)) & 1) as u8;
                let got = self.bit(cw, 0xE000 | (suffix & 0xFFF), d, b);
                suffix = (suffix << 1) | got as u32;
            }
        }
        ((1u32 << (k - 1)) | suffix) - 1
    }

    /// Zigzag + Exp-Golomb signed integer.
    fn se(&mut self, cw: &Cw, v: i32) -> i32 {
        let z = ((v << 1) ^ (v >> 31)) as u32;
        let g = self.ue(cw, z);
        ((g >> 1) as i32) ^ -((g & 1) as i32)
    }

    /// Fixed-width signed value in [-(2^(n-1)), 2^(n-1)-1], zigzagged so that
    /// small magnitudes get short tree paths.
    fn i(&mut self, cw: &Cw, nbits: u32, v: i32) -> i32 {
        let lim = 1i32 << (nbits - 1);
        let vc = v.clamp(-lim, lim - 1);
        let z = ((vc << 1) ^ (vc >> 31)) as u32 & ((1 << nbits) - 1);
        let g = self.u(cw, nbits, z);
        ((g >> 1) as i32) ^ -((g & 1) as i32)
    }

    /// Length field: small lengths are common, so use a 2-tier scheme.
    fn len(&mut self, cw: &Cw, v: usize) -> usize { self.ue(cw, v as u32) as usize }
}

pub struct EncCoder {
    pub p: Predictor,
    pub e: Encoder,
    rate_mbits: u64,
}

impl EncCoder {
    pub fn new(priors: PriorSet) -> Self {
        EncCoder { p: Predictor::new(priors), e: Encoder::new(), rate_mbits: 0 }
    }
    pub fn finish(self) -> Vec<u8> { self.e.finish() }
}

impl Coder for EncCoder {
    fn is_encoding(&self) -> bool { true }
    #[inline]
    fn bit(&mut self, cw: &Cw, path: u32, depth: u32, bit: u8) -> u8 {
        let p1 = self.p.predict(cw, path, depth);
        self.rate_mbits += self.p.cost_mbits(p1, bit) as u64;
        self.e.encode(p1 as u32, bit);
        self.p.update(bit);
        bit
    }
    fn rate_bits(&self) -> f64 { self.e.bits_written() as f64 }
}

pub struct DecCoder<'a> {
    pub p: Predictor,
    pub d: Decoder<'a>,
    n: u64,
}

impl<'a> DecCoder<'a> {
    pub fn new(priors: PriorSet, bits: &'a [u8]) -> Self {
        DecCoder { p: Predictor::new(priors), d: Decoder::new(bits), n: 0 }
    }
    pub fn overrun(&self) -> bool { self.d.overrun() }
}

impl<'a> Coder for DecCoder<'a> {
    fn is_encoding(&self) -> bool { false }
    #[inline]
    fn bit(&mut self, cw: &Cw, path: u32, depth: u32, _bit: u8) -> u8 {
        let p1 = self.p.predict(cw, path, depth);
        let b = self.d.decode(p1 as u32);
        self.p.update(b);
        self.n += 1;
        b
    }
    fn rate_bits(&self) -> f64 { self.n as f64 }
}

/// A rate-only coder: runs the full model but emits nothing. This is what
/// makes the RDO loop's rate term exact instead of an estimate.
pub struct CostCoder {
    pub p: Predictor,
    pub mbits: u64,
}

impl CostCoder {
    pub fn new(priors: PriorSet) -> Self { CostCoder { p: Predictor::new(priors), mbits: 0 } }
    pub fn bytes(&self) -> f64 { self.mbits as f64 / 8000.0 }
}

impl Coder for CostCoder {
    fn is_encoding(&self) -> bool { true }
    #[inline]
    fn bit(&mut self, cw: &Cw, path: u32, depth: u32, bit: u8) -> u8 {
        let p1 = self.p.predict(cw, path, depth);
        self.mbits += self.p.cost_mbits(p1, bit) as u64;
        self.p.update(bit);
        bit
    }
    fn rate_bits(&self) -> f64 { self.mbits as f64 / 1000.0 }
}

/// Convenience: allocate a zeroed scratch vector of counters.
pub fn scratch(n: usize) -> Vec<u32> { vec![0u32; n] }
