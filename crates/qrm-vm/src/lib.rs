#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
//! Bit-exact fixed-point synthesiser. No floating point appears anywhere in
//! this crate; `clippy::float_arithmetic` is denied so it cannot creep in.
//!
//! Formats: audio Q1.31 in i32, control Q16.16, phase a wrapping u32.
//! All transcendental functions come from const-built integer tables, so the
//! output is identical on x86_64, aarch64 and wasm32.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use qrm_core::eval::{RenderedEvent, Timeline};
use qrm_core::ir::{Patch, Role, Unit, Wave};
use qrm_core::scale::KeyCtx;
use qrm_core::{Song, SAMPLE_RATE, TICKS_PER_BEAT};

pub mod tables;
use tables::{EXP2_T, SIN_T};

const Q: i32 = 1 << 15;

#[inline] fn qmul(a: i32, b: i32) -> i32 { ((a as i64 * b as i64) >> 15) as i32 }
#[inline] fn qsat(a: i32) -> i32 { a.clamp(-(1 << 20), 1 << 20) }

/// sin(2*pi*phase/2^32) in Q15, linearly interpolated from a 1024-point table.
#[inline]
pub fn sin_q(phase: u32) -> i32 {
    let i = (phase >> 22) as usize & 1023;
    let f = ((phase >> 6) & 0xFFFF) as i32;
    let a = SIN_T[i] as i32;
    let b = SIN_T[(i + 1) & 1023] as i32;
    a + (((b - a) * f) >> 16)
}

/// 2^(x/4096) in Q15 for x in [-49152, 49152] -- used for pitch and gain.
#[inline]
pub fn exp2_q(x: i32) -> i32 {
    let oct = x >> 12;
    let frac = (x & 4095) as usize;
    let m = EXP2_T[frac >> 4];
    if oct >= 0 { m.saturating_shl_(oct.min(15)) } else { m >> (-oct).min(30) }
}
trait Shl_ { fn saturating_shl_(self, n: i32) -> i32; }
impl Shl_ for i32 {
    #[inline] fn saturating_shl_(self, n: i32) -> i32 {
        if n >= 24 { i32::MAX / 4 } else { self << n }
    }
}

/// Phase increment for a MIDI note, in u32 phase units per sample.
pub fn note_inc(midi: i32, cents: i32) -> u32 {
    // f = 440 * 2^((midi - 69)/12); inc = f * 2^32 / SR
    let x = ((midi - 69) * 4096) / 12 + (cents * 4096) / 1200;
    let ratio = exp2_q(x);                       // Q15
    // 440 * 2^32 / 44100 = 42_849_882 (rounded), then scale by ratio.
    ((42_849_882i64 * ratio as i64) >> 15) as u32
}

#[derive(Clone, Copy, Default)]
struct Env { stage: u8, v: i32, a: i32, d: i32, s: i32, r: i32 }

impl Env {
    fn setup(a: u8, d: u8, s: u8, r: u8) -> Env {
        // Rates are per-sample Q15 increments derived from a 4-bit index.
        let rate = |x: u8| -> i32 {
            let ms = 2i64 << (x as i64).min(14);       // 2..32768 ms
            let n = (ms * SAMPLE_RATE as i64) / 1000;
            (Q as i64 * 1024 / n.max(1)) as i32
        };
        Env { stage: 0, v: 0, a: rate(a), d: rate(d), s: (s as i32 * Q) / 15, r: rate(r) }
    }
    #[inline]
    fn tick(&mut self, gate: bool) -> i32 {
        if !gate { self.stage = 3; }
        match self.stage {
            0 => { self.v += self.a; if self.v >= Q * 1024 { self.v = Q * 1024; self.stage = 1; } }
            1 => { let t = self.s * 1024; self.v -= self.d; if self.v <= t { self.v = t; self.stage = 2; } }
            2 => {}
            _ => { self.v -= self.r; if self.v < 0 { self.v = 0; } }
        }
        self.v >> 10
    }
    #[inline] fn done(&self) -> bool { self.stage == 3 && self.v <= 0 }
}

#[derive(Clone, Copy, Default)]
struct SvfState { lp: i32, bp: i32 }

#[derive(Clone, Default)]
struct Voice {
    active: bool,
    midi: i32,
    vel: i32,
    end: u64,
    phase: [u32; 4],
    noise: u32,
    env: [Env; 4],
    nenv: usize,
    svf: [SvfState; 2],
    nsvf: usize,
    lfo: [u32; 2],
    lfo_del: [i32; 2],
    ports: [i32; 8],
    crush_hold: i32,
    crush_cnt: u32,
    drum: u8,
    age: u64,
}

fn osc(v: &mut Voice, slot: usize, wave: Wave, inc: u32, p1: u8, fm: u8, unison: u8, mod_in: i32) -> i32 {
    let fmv = if fm > 0 { (sin_q(v.phase[slot].wrapping_mul(2)) * fm as i32) >> 7 } else { 0 };
    let extra = (mod_in >> 6).wrapping_add(fmv) as u32;
    let mut acc = 0i32;
    let n = unison.max(1) as u32;
    for u in 0..n {
        let det = if n > 1 { (u as i32 - (n as i32 - 1) / 2) * (inc as i32 >> 11) } else { 0 };
        let ph = v.phase[slot].wrapping_add((u.wrapping_mul(0x3333_3333)).wrapping_mul(u))
                              .wrapping_add(extra).wrapping_add((det as u32).wrapping_mul(u));
        acc += match wave {
            Wave::Saw => (ph >> 16) as i32 - 32768,
            Wave::Square => if ph < 0x8000_0000 { 32767 } else { -32768 },
            Wave::Pulse => {
                let th = (p1 as u32) << 24;
                if ph < th.max(1 << 24) { 32767 } else { -32768 }
            }
            Wave::Tri => {
                let x = (ph >> 15) as i32;
                if x < 65536 { x - 32768 } else { 98304 - x }
            }
            Wave::Sine => sin_q(ph),
            Wave::Sync => {
                let s = ph.wrapping_mul(1 + (p1 as u32 >> 5));
                (s >> 16) as i32 - 32768
            }
            Wave::Noise => { v.noise = v.noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                             ((v.noise >> 16) as i32) - 32768 }
            Wave::Metal => (sin_q(ph) * sin_q(ph.wrapping_mul(3).wrapping_add(p1 as u32) << 3)) >> 15,
        };
    }
    v.phase[slot] = v.phase[slot].wrapping_add(inc);
    acc / n as i32
}

#[inline]
fn svf(s: &mut SvfState, x: i32, cut: i32, q: i32, mode: u8) -> i32 {
    // Chamberlin SVF, Q15 coefficients, clamped for unconditional stability.
    let f = cut.clamp(64, 30000);
    let qq = (Q * 2) / (1 + q).max(1);
    let hp = x - s.lp - qmul(qq, s.bp);
    s.bp = (s.bp + qmul(f, hp)).clamp(-(1 << 24), 1 << 24);
    s.lp = (s.lp + qmul(f, s.bp)).clamp(-(1 << 24), 1 << 24);
    match mode { 0 => s.lp, 1 => hp, 2 => s.bp, _ => hp + s.lp }
}

#[inline]
fn shape(x: i32, kind: u8, drive: u8) -> i32 {
    let d = 1 + drive as i32;
    let y = x * d;
    match kind {
        0 => { // rational tanh approximation, exact in integers
            let a = y.clamp(-(1 << 22), 1 << 22);
            let n = a.saturating_mul(27).saturating_add(0);
            let den = 27 + (((a as i64 * a as i64) >> 30) as i32) * 9 + 1;
            (n / den.max(1)).clamp(-32767, 32767)
        }
        1 => { // wavefolder
            let mut a = y;
            for _ in 0..3 {
                if a > 32767 { a = 65534 - a; } else if a < -32767 { a = -65534 - a; }
            }
            a
        }
        2 => y.clamp(-32767, 32767),
        _ => (y & 0xFFFF) - 32768,
    }
}

/// General-MIDI-free drum voices, generated procedurally. Zero samples.
fn drum_sample(kind: u8, t: u32, seed: &mut u32) -> i32 {
    let tt = t as i32;
    let decay = |rate: i32| -> i32 {
        let x = (tt * rate) >> 6;
        if x > 32767 { 0 } else { 32767 - x }
    };
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let noise = ((*seed >> 16) as i32) - 32768;
    match kind % 8 {
        0 => { // kick: pitch-swept sine
            let f = 60 - (tt >> 7).min(45);
            let ph = (tt as u32).wrapping_mul(note_inc(f + 12, 0)) ;
            (sin_q(ph) * decay(9)) >> 15
        }
        1 => { // snare: noise + body
            let ph = (tt as u32).wrapping_mul(note_inc(62, 0));
            ((noise * 3 / 5 + sin_q(ph) * 2 / 5) * decay(26)) >> 15
        }
        2 => (noise * decay(190)) >> 15,                       // closed hat
        3 => (noise * decay(34)) >> 15,                        // open hat
        4 => { let ph = (tt as u32).wrapping_mul(note_inc(52, 0));
               (sin_q(ph) * decay(30)) >> 15 }                 // tom
        5 => { let ph = (tt as u32).wrapping_mul(note_inc(84, 0));
               ((sin_q(ph) / 2 + noise / 2) * decay(120)) >> 15 } // rim
        6 => (noise * decay(9)) >> 15,                         // crash
        _ => { let ph = (tt as u32).wrapping_mul(note_inc(76, 0));
               (sin_q(ph) * decay(60)) >> 15 }                 // clave
    }
}

struct Delay { buf: Vec<i32>, idx: usize }
impl Delay {
    fn new(n: usize) -> Self { Delay { buf: vec![0; n.max(1)], idx: 0 } }
    #[inline]
    fn tick(&mut self, x: i32, fb: i32) -> i32 {
        let y = self.buf[self.idx];
        self.buf[self.idx] = (x + qmul(y, fb)).clamp(-(1 << 24), 1 << 24);
        self.idx = (self.idx + 1) % self.buf.len();
        y
    }
}

/// Schroeder reverb: 4 combs + 2 allpasses, all integer.
struct Reverb { combs: Vec<Delay>, aps: Vec<Delay>, fb: i32 }
impl Reverb {
    fn new(size: u8) -> Self {
        let s = 1 + size as usize;
        let cl = [1116, 1188, 1277, 1356];
        let al = [556, 441];
        Reverb {
            combs: cl.iter().map(|c| Delay::new(c * s / 4 + 64)).collect(),
            aps: al.iter().map(|c| Delay::new(c * s / 6 + 32)).collect(),
            fb: 22000 + size as i32 * 500,
        }
    }
    #[inline]
    fn tick(&mut self, x: i32) -> i32 {
        let mut acc = 0i32;
        for c in self.combs.iter_mut() { acc += c.tick(x, self.fb.min(30000)) / 4; }
        for a in self.aps.iter_mut() { let y = a.tick(acc, 16384); acc = y - acc / 2; }
        acc
    }
}

pub struct Renderer {
    voices: Vec<Voice>,
    counter: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOpts {
    pub stereo: bool,
    pub tail_ms: u32,
    /// If set, only this role is audible (and the harmony bed only when it is
    /// the chord role). Used for auditioning individual musical parts.
    pub solo: Option<u8>,
}
impl Default for RenderOpts {
    fn default() -> Self { RenderOpts { stereo: true, tail_ms: 2000, solo: None } }
}

/// Render a decoded song to interleaved i16 PCM at 44100 Hz.
pub fn render(song: &Song, tl: &Timeline, o: RenderOpts) -> Vec<i16> {
    let h = &song.header;
    let spt = (SAMPLE_RATE as u64 * 60) / (h.bpm as u64 * TICKS_PER_BEAT as u64);
    let total_samples = (tl.total_ticks as u64 * spt)
        + (o.tail_ms as u64 * SAMPLE_RATE as u64 / 1000);
    let n = total_samples.min(SAMPLE_RATE as u64 * 60 * 30) as usize;
    let ch = if o.stereo { 2 } else { 1 };
    let mut out = vec![0i16; n * ch];

    let mut rv = Reverb::new(h.master.reverb_size);
    let dsamp = (h.master.delay_time as u64 * spt * h.ticks_per_step() as u64).max(1) as usize;
    let mut dl = Delay::new(dsamp.min(SAMPLE_RATE as usize * 4));
    let mut rends: Vec<Renderer> = tl.tracks.iter().map(|t| {
        let poly = song.patches.get(t.patch as usize).map(|p| p.poly).unwrap_or(4).max(1) as usize;
        Renderer { voices: vec![Voice::default(); poly.min(16)], counter: 0 }
    }).collect();
    let mut cursor: Vec<usize> = vec![0; tl.tracks.len()];

    // Deterministic harmony bed: the accompaniment is *arranged* from the chord
    // track, so the harmonic progression survives even after the raw chord
    // notes are dropped by the RDO. A soft saw/tri voicing (root + 3rd + 5th
    // [+ 7th]) is held for the duration of each chord slot.
    let hbeats = h.chords.beats_per_slot.max(1) as u32;
    let slot_samp = (spt * TICKS_PER_BEAT as u64 * hbeats as u64) as usize;
    let mut harm_inc = [0u32; 4];
    let mut harm_n = 0usize;
    let mut harm_phase = [0u32; 4];
    let mut harm_slot = usize::MAX;

    for i in 0..n {
        let tick = (i as u64 / spt.max(1)) as u32;
        let mut mixl = 0i32;
        let mut mixr = 0i32;
        let mut send_acc = 0i32;

        // Harmony bed: (re)initialise on chord-slot changes. Gated by the solo
        // role: the bed belongs to the harmony (chord) role.
        let harmony_ok = o.solo.is_none() || o.solo == Some(Role::Chord as u8);
        if harmony_ok && !h.chords.slots.is_empty() {
            let hs = (i / slot_samp.max(1)) as usize;
            if hs != harm_slot {
                harm_slot = hs;
                harm_phase = [0; 4];
                let ch = h.chords.slots.get(hs).copied().unwrap_or_default();
                let root = ch.root as i32;
                // Root in octave 2, upper tones in octave 3.
                let root_midi = 36 + root;
                let tones = ch.quality.tones();
                harm_inc[0] = note_inc(root_midi, 0);
                harm_n = 1;
                for &t in tones.iter().skip(1).take(3) {
                    if harm_n < 4 {
                        harm_inc[harm_n] = note_inc(48 + (root + t as i32).rem_euclid(12), 0);
                        harm_n += 1;
                    }
                }
            }
            // Envelope: ~12ms attack, ~40ms release at the end of the slot.
            let pos = i % slot_samp.max(1);
            let slot_len = slot_samp.max(1);
            let atk = (12 * SAMPLE_RATE as usize) / 1000;
            let rel = (40 * SAMPLE_RATE as usize) / 1000;
            let mut env: i32 = if pos < atk {
                ((pos * 4096) / atk.max(1)) as i32
            } else if pos > slot_len.saturating_sub(rel) {
                (((slot_len - pos) * 4096) / rel.max(1)) as i32
            } else { 4096 };
            env = env.clamp(0, 4096);
            // Render the chord tones.
            let mut ha = 0i32;
            for k in 0..harm_n {
                harm_phase[k] = harm_phase[k].wrapping_add(harm_inc[k]);
                ha += sin_q(harm_phase[k]);
            }
            let hg = (ha * env) >> 12;
            let hgl = (hg * 40) >> 9;   // audible pad, supportive of the lead
            let hgr = (hg * 32) >> 9;
            mixl += hgl;
            mixr += hgr;
        }

        for (ti, t) in tl.tracks.iter().enumerate() {
            let patch = match song.patches.get(t.patch as usize) { Some(p) => p, None => continue };
            let r = &mut rends[ti];
            // Note on.
            while cursor[ti] < t.events.len() && t.events[cursor[ti]].tick <= tick {
                let e = t.events[cursor[ti]];
                trigger(r, patch, &e, &tl.key, tick, spt);
                cursor[ti] += 1;
            }
            let mut acc = 0i32;
            for v in r.voices.iter_mut() {
                if !v.active { continue; }
                let gate = (i as u64) < v.end;
                let s = run_patch(v, patch, gate);
                if v.env.first().map(|e| e.done()).unwrap_or(true) && !gate { v.active = false; }
                acc += (s * v.vel) >> 15;
            }
            acc = (acc * (1 + t.gain as i32)) >> 5;
            let pan = t.pan as i32;
            let (l, rr) = if o.stereo {
                (((acc * (16 - pan)) >> 5), ((acc * (16 + pan)) >> 5))
            } else { (acc, acc) };
            mixl += l; mixr += rr;
            send_acc += (acc * t.send as i32) >> 4;
            r.counter += 1;
        }

        // Master bus.
        let d = dl.tick(send_acc, (h.master.delay_fb as i32 * Q) / 18);
        let rvv = rv.tick(send_acc + d / 2);
        let wet = (rvv * h.master.reverb_mix as i32) >> 6;
        let gm = h.master.gain as i32 + 1;
        let mut l = ((mixl + wet + d / 3) * gm) >> 5;
        let mut r_ = ((mixr + wet + d / 3) * gm) >> 5;
        l = shape(l >> 1, 0, h.master.drive);
        r_ = shape(r_ >> 1, 0, h.master.drive);
        out[i * ch] = l.clamp(-32768, 32767) as i16;
        if o.stereo { out[i * ch + 1] = r_.clamp(-32768, 32767) as i16; }
    }
    out
}

fn trigger(r: &mut Renderer, p: &Patch, e: &RenderedEvent, key: &KeyCtx, tick: u32, spt: u64) {
    // Voice allocation: prefer a free voice, else steal the oldest.
    let mut idx = 0usize;
    let mut oldest = u64::MAX;
    let mut found = false;
    for (i, v) in r.voices.iter().enumerate() {
        if !v.active { idx = i; found = true; break; }
        if v.age < oldest { oldest = v.age; idx = i; }
    }
    let _ = found;
    let v = &mut r.voices[idx];
    let midi = key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32;
    *v = Voice {
        active: true,
        midi: midi.clamp(12, 120),
        vel: ((e.vel as i32 + 1) * Q) / 16,
        end: (tick as u64 + e.dur as u64) * spt,
        noise: 0x1234_5678 ^ (tick.wrapping_mul(2654435761)),
        drum: e.drum,
        age: r.counter,
        ..Default::default()
    };
    let mut ne = 0; let mut ns = 0;
    for u in &p.units {
        match u {
            Unit::Env { a, d, s, r: rr } => { if ne < 4 { v.env[ne] = Env::setup(*a, *d, *s, *rr); ne += 1; } }
            Unit::Svf { .. } if ns < 2 => { v.svf[ns] = SvfState::default(); ns += 1; }
            _ => {}
        }
    }
    v.nenv = ne; v.nsvf = ns;
}

fn run_patch(v: &mut Voice, p: &Patch, gate: bool) -> i32 {
    if p.drumkit {
        let t = (v.age as u32).wrapping_add(0);
        let dt = v.phase[0];
        v.phase[0] = v.phase[0].wrapping_add(1);
        let mut s = v.noise;
        let out = drum_sample(v.drum, dt, &mut s);
        v.noise = s;
        if dt > SAMPLE_RATE { v.active = false; }
        let _ = t;
        return out;
    }
    let mut st = [0i32; 8];
    let mut sp = 0usize;
    let mut ei = 0usize; let mut si = 0usize; let mut li = 0usize;
    let mut osc_slot = 0usize;
    let mut env0 = 0i32;
    macro_rules! push { ($x:expr) => { if sp < 8 { st[sp] = $x; sp += 1; } } }
    macro_rules! pop { () => { if sp > 0 { sp -= 1; st[sp] } else { 0 } } }

    for u in &p.units {
        match *u {
            Unit::Osc { wave, semi, cents, unison, p1, fm } => {
                let m = v.midi + semi as i32;
                let inc = note_inc(m, cents as i32 * 100 / 64);
                let md = v.ports[0];
                let s = osc(v, osc_slot & 3, wave, inc, p1, fm, unison, md);
                osc_slot += 1;
                push!(s);
            }
            Unit::Env { .. } => {
                if ei < v.nenv { let e = v.env[ei].tick(gate); if ei == 0 { env0 = e; } ei += 1; push!(e); }
                else { push!(Q); }
            }
            Unit::Lfo { rate, shape: sh, delay } => {
                if li < 2 {
                    let inc = ((rate as u32 + 1) * 0x0002_0000) / 8;
                    v.lfo[li] = v.lfo[li].wrapping_add(inc);
                    let raw = match sh {
                        0 => sin_q(v.lfo[li]),
                        1 => ((v.lfo[li] >> 16) as i32) - 32768,
                        2 => if v.lfo[li] < 0x8000_0000 { 32767 } else { -32768 },
                        _ => { let x = (v.lfo[li] >> 15) as i32;
                               if x < 65536 { x - 32768 } else { 98304 - x } }
                    };
                    if v.lfo_del[li] < delay as i32 * 256 { v.lfo_del[li] += 1; }
                    let g = (v.lfo_del[li] * Q) / ((delay as i32 * 256).max(1));
                    li += 1;
                    push!(qmul(raw, g.min(Q)));
                } else { push!(0); }
            }
            Unit::Const(c) => push!((c as i32 * Q) / 255),
            Unit::Mul => { let b = pop!(); let a = pop!(); push!(qmul(a, b)); }
            Unit::Add => { let b = pop!(); let a = pop!(); push!(qsat(a + b)); }
            Unit::Sub => { let b = pop!(); let a = pop!(); push!(qsat(a - b)); }
            Unit::Neg => { let a = pop!(); push!(-a); }
            Unit::Ring => { let b = pop!(); let a = pop!(); push!(qmul(a, b)); }
            Unit::Dup => { let a = pop!(); push!(a); push!(a); }
            Unit::Swap => { let b = pop!(); let a = pop!(); push!(b); push!(a); }
            Unit::Svf { cut, q, mode, env_amt, key_track } => {
                let a = pop!();
                let kt = ((v.midi - 60) * key_track as i32) * 24;
                let ea = (env0 * env_amt as i32) >> 5;
                let f = (cut as i32 * 300) + kt + ea + v.ports[1];
                if si < 2 {
                    let mut s = v.svf[si];
                    let y = svf(&mut s, a, f.clamp(64, 28000), q as i32, mode);
                    v.svf[si] = s; si += 1; push!(y);
                } else { push!(a); }
            }
            Unit::Dist { kind, drive } => { let a = pop!(); push!(shape(a, kind, drive)); }
            Unit::Crush { bits, rate } => {
                let a = pop!();
                let step = 1i32 << (15 - (bits.min(14) as i32));
                v.crush_cnt += 1;
                if v.crush_cnt >= (1 + rate as u32) { v.crush_cnt = 0; v.crush_hold = (a / step) * step; }
                push!(v.crush_hold);
            }
            Unit::Send { port, amount } => {
                let a = pop!();
                v.ports[(port & 7) as usize] = (a * amount as i32) >> 6;
                push!(a);
            }
            Unit::Recv { port } => push!(v.ports[(port & 7) as usize]),
            Unit::Out { gain } => { let a = pop!(); return (a * (gain as i32 + 1)) >> 4; }
        }
    }
    pop!()
}

/// Convenience: decode-free full render from a `Song`.
pub fn render_song(song: &Song, o: RenderOpts) -> qrm_core::Result<Vec<i16>> {
    let tl = qrm_core::eval_song(song)?;
    Ok(render(song, &tl, o))
}

/// Role hint used by the analyzer for default patch selection.
pub fn default_patch_for(role: Role) -> u8 {
    use Role::*;
    match role { Kick | Snare | Hat | Perc => 8, Bass => 1, Lead => 0,
                 Pad => 3, Arp => 4, Chord => 0, Fx => 15 }
}
