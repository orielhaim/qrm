//! The generative sub-VM. Not Turing complete by construction: a fixed-length
//! program of at most 8 instructions, evaluated once per step, with no loops
//! and no unbounded state. Its only job is to be an infinite dictionary of
//! plausible musical structures for a few dozen bits.

use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GenOp {
    /// Push the current step index.
    Step = 0,
    /// Push a constant from the parameter array.
    Par = 1,
    Add = 2, Sub = 3, Mul = 4, Mod = 5, Xor = 6, And = 7,
    /// Rotate-left within the parameter's modulus.
    Rot = 8,
    /// Bjorklund / Euclidean rhythm test: E(k, n) at the current step.
    Euclid = 9,
    /// Map the top of the stack onto the current scale.
    Scale = 10,
    /// Deterministic LCG draw seeded by (seed, step).
    Rand = 11,
    /// Select between the two top values using the third as a predicate.
    Choice = 12,
    /// Push 1 if step is a multiple of the parameter.
    Every = 13,
    /// Shift right.
    Shr = 14,
    /// Duplicate.
    Dup = 15,
}

impl GenOp {
    pub fn from_u8(v: u8) -> GenOp {
        use GenOp::*;
        match v & 15 {
            0=>Step,1=>Par,2=>Add,3=>Sub,4=>Mul,5=>Mod,6=>Xor,7=>And,
            8=>Rot,9=>Euclid,10=>Scale,11=>Rand,12=>Choice,13=>Every,14=>Shr,_=>Dup,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GenProg {
    pub role: u8,
    /// Number of grid steps the program spans.
    pub steps: u8,
    pub seed: u16,
    /// Onset program: non-zero result => an onset at this step.
    pub rhythm_ops: Vec<GenOp>,
    /// Pitch program: result is taken as a scale degree.
    pub pitch_ops: Vec<GenOp>,
    pub params: Vec<u8>,
}

#[inline]
fn lcg(mut x: u32) -> u32 {
    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    x ^= x >> 16;
    x.wrapping_mul(0x45D9_F3B).rotate_left(11)
}

/// Bjorklund's algorithm, iterative bit-twiddling form. Returns whether step
/// `i` of `E(k, n)` is an onset. Exact, integer-only, O(1) per query.
#[inline]
pub fn euclid_hit(k: u32, n: u32, i: u32, rot: u32) -> bool {
    if n == 0 || k == 0 { return false; }
    let k = k.min(n);
    let i = (i + rot) % n;
    // The classic closed form: onset iff floor(i*k/n) != floor((i+1)*k/n) is
    // false; the standard Euclidean/Bresenham construction uses the complement.
    (i * k) % n < k
}

pub struct GenCtx<'a> {
    pub step: u32,
    pub seed: u16,
    pub params: &'a [u8],
    pub scale_len: u32,
}

fn run(ops: &[GenOp], ctx: &GenCtx<'_>) -> i32 {
    let mut st: [i32; 8] = [0; 8];
    let mut sp = 0usize;
    let mut pi = 0usize;
    macro_rules! push { ($v:expr) => { if sp < 8 { st[sp] = $v; sp += 1; } } }
    macro_rules! pop  { () => { if sp > 0 { sp -= 1; st[sp] } else { 0 } } }
    macro_rules! par  { () => {{ let v = *ctx.params.get(pi).unwrap_or(&1) as i32; pi += 1; v }} }

    for &op in ops.iter().take(8) {
        use GenOp::*;
        match op {
            Step => push!(ctx.step as i32),
            Par => { let p = par!(); push!(p); }
            Add => { let b = pop!(); let a = pop!(); push!(a.wrapping_add(b)); }
            Sub => { let b = pop!(); let a = pop!(); push!(a.wrapping_sub(b)); }
            Mul => { let b = pop!(); let a = pop!(); push!(a.wrapping_mul(b) & 0xFFFF); }
            Mod => { let b = pop!(); let a = pop!(); push!(if b == 0 { 0 } else { a.rem_euclid(b.abs()) }); }
            Xor => { let b = pop!(); let a = pop!(); push!(a ^ b); }
            And => { let b = pop!(); let a = pop!(); push!(a & b); }
            Shr => { let b = pop!(); let a = pop!(); push!(a >> (b.rem_euclid(16))); }
            Rot => { let m = par!().max(1); let a = pop!(); push!((a + ctx.step as i32).rem_euclid(m)); }
            Euclid => {
                let k = par!().max(1) as u32;
                let n = par!().max(1) as u32;
                let r = par!() as u32;
                push!(euclid_hit(k, n, ctx.step, r) as i32);
            }
            Scale => { let a = pop!(); push!(a.rem_euclid(ctx.scale_len.max(1) as i32)); }
            Rand => {
                let m = par!().max(1);
                let v = lcg(ctx.seed as u32 ^ (ctx.step.wrapping_mul(0x9E37)));
                push!((v % (m as u32)) as i32);
            }
            Choice => { let b = pop!(); let a = pop!(); let p = pop!(); push!(if p != 0 { a } else { b }); }
            Every => { let m = par!().max(1); push!((ctx.step as i32 % m == 0) as i32); }
            Dup => { let a = pop!(); push!(a); push!(a); }
        }
    }
    if sp > 0 { st[sp - 1] } else { 0 }
}

impl GenProg {
    /// Expand the program into (step, degree, velocity) triples.
    pub fn expand(&self, scale_len: u32) -> Vec<(u32, i8, u8)> {
        let mut out = Vec::new();
        for s in 0..self.steps as u32 {
            let ctx = GenCtx { step: s, seed: self.seed, params: &self.params, scale_len };
            if run(&self.rhythm_ops, &ctx) == 0 { continue; }
            let d = run(&self.pitch_ops, &ctx);
            let deg = d.clamp(-64, 63) as i8;
            // Velocity follows metric weight; costs zero bits.
            let vel = if s % 4 == 0 { 13 } else if s % 2 == 0 { 10 } else { 8 };
            out.push((s, deg, vel));
        }
        out
    }
}
