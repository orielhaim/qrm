#![forbid(unsafe_code)]
//! Analysis-by-synthesis patch fitting. The VM is fixed-point and quantised,
//! so it is not differentiable; instead we run a (1+lambda) evolution strategy
//! over the discrete parameter vector with a multi-resolution log-mel loss.

use qrm_core::ir::{Patch, Role, Unit, Wave};
use qrm_core::scale::KeyCtx;
use qrm_core::{eval::RenderedEvent, Song};

/// Multi-resolution log-magnitude spectral distance.
pub fn spectral_loss(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0f32;
    for &n in &[256usize, 1024, 4096] {
        let sa = qrm_analyze::dsp::stft(a, n, n / 4, 44_100);
        let sb = qrm_analyze::dsp::stft(b, n, n / 4, 44_100);
        let m = sa.frames.len().min(sb.frames.len());
        if m == 0 { continue; }
        let mut acc = 0f32;
        for t in 0..m {
            for k in 0..sa.frames[t].len().min(sb.frames[t].len()) {
                let x = (sa.frames[t][k] + 1e-6).ln();
                let y = (sb.frames[t][k] + 1e-6).ln();
                acc += (x - y).abs();
            }
        }
        total += acc / (m as f32 * sa.frames[0].len() as f32);
    }
    total / 3.0
}

/// Render a single note through a patch, for comparison against a target.
pub fn render_note(p: &Patch, midi: i32, dur_samples: usize) -> Vec<f32> {
    let mut song = Song::default();
    song.patches = vec![p.clone()];
    let key = KeyCtx::default();
    let ev = RenderedEvent {
        tick: 0, dur: 96 * 2, degree: 0, octave: 0, alt: (midi - 60) as i8, vel: 12, drum: 0,
    };
    let tl = qrm_core::eval::Timeline {
        tracks: vec![qrm_core::eval::RenderedTrack {
            role: Role::Lead as u8, patch: 0, gain: 12, pan: 0, send: 0, events: vec![ev] }],
        total_ticks: 96 * 3, key,
    };
    let pcm = qrm_vm::render(&song, &tl, qrm_vm::RenderOpts { stereo: false, tail_ms: 200, solo: None });
    pcm.iter().take(dur_samples).map(|s| *s as f32 / 32768.0).collect()
}

fn params_of(p: &Patch) -> Vec<i32> {
    let mut v = Vec::new();
    for u in &p.units {
        match *u {
            Unit::Osc { wave, semi, cents, unison, p1, fm } =>
                v.extend_from_slice(&[wave as i32, semi as i32, cents as i32, unison as i32, p1 as i32, fm as i32]),
            Unit::Env { a, d, s, r } => v.extend_from_slice(&[a as i32, d as i32, s as i32, r as i32]),
            Unit::Svf { cut, q, mode, env_amt, key_track } =>
                v.extend_from_slice(&[cut as i32, q as i32, mode as i32, env_amt as i32, key_track as i32]),
            Unit::Dist { kind, drive } => v.extend_from_slice(&[kind as i32, drive as i32]),
            Unit::Crush { bits, rate } => v.extend_from_slice(&[bits as i32, rate as i32]),
            Unit::Out { gain } => v.push(gain as i32),
            _ => {}
        }
    }
    v
}

fn apply_params(p: &Patch, v: &[i32]) -> Patch {
    let mut out = p.clone();
    let mut i = 0usize;
    let mut take = |n: usize| -> Vec<i32> { let s = v[i..(i + n).min(v.len())].to_vec(); i += n; s };
    for u in out.units.iter_mut() {
        match u {
            Unit::Osc { wave, semi, cents, unison, p1, fm } => {
                let a = take(6);
                if a.len() == 6 {
                    *wave = Wave::from_u8(a[0].rem_euclid(8) as u8);
                    *semi = a[1].clamp(-24, 24) as i8;
                    *cents = a[2].clamp(-64, 63) as i8;
                    *unison = a[3].clamp(1, 4) as u8;
                    *p1 = a[4].clamp(0, 127) as u8;
                    *fm = a[5].clamp(0, 127) as u8;
                }
            }
            Unit::Env { a, d, s, r } => {
                let x = take(4);
                if x.len() == 4 { *a = x[0].clamp(0, 15) as u8; *d = x[1].clamp(0, 15) as u8;
                                  *s = x[2].clamp(0, 15) as u8; *r = x[3].clamp(0, 15) as u8; }
            }
            Unit::Svf { cut, q, mode, env_amt, key_track } => {
                let x = take(5);
                if x.len() == 5 { *cut = x[0].clamp(0, 63) as u8; *q = x[1].clamp(0, 15) as u8;
                                  *mode = x[2].rem_euclid(4) as u8; *env_amt = x[3].clamp(-128, 127) as i8;
                                  *key_track = x[4].clamp(0, 15) as u8; }
            }
            Unit::Dist { kind, drive } => {
                let x = take(2);
                if x.len() == 2 { *kind = x[0].rem_euclid(4) as u8; *drive = x[1].clamp(0, 15) as u8; }
            }
            Unit::Crush { bits, rate } => {
                let x = take(2);
                if x.len() == 2 { *bits = x[0].clamp(1, 15) as u8; *rate = x[1].clamp(0, 15) as u8; }
            }
            Unit::Out { gain } => { let x = take(1); if !x.is_empty() { *gain = x[0].clamp(0, 15) as u8; } }
            _ => {}
        }
    }
    out
}

pub struct FitOpts { pub generations: usize, pub population: usize, pub seed: u64 }
impl Default for FitOpts { fn default() -> Self { FitOpts { generations: 40, population: 24, seed: 0x51ED } } }

/// Seeded ChaCha8. Any randomness that can influence QRM output must be seeded
/// deterministically; `thread_rng` is never acceptable on the encode path.
fn seeded(seed: u64) -> rand_chacha::ChaCha8Rng {
    use rand_chacha::rand_core::SeedableRng;
    rand_chacha::ChaCha8Rng::seed_from_u64(seed)
}

/// Approximate integer Gaussian: mean 0, sigma as passed, by summing four
/// uniform draws (the Irwin-Hall trick, integer-only).
fn bell(rng: &mut rand_chacha::ChaCha8Rng, sigma: i32) -> i32 {
    use rand::Rng;
    let s: i32 = (0..4).map(|_| rng.random_range(-512..512)).sum();
    s * sigma / 2048
}

/// Fit a patch to a target note recording. Topology is chosen from the preset
/// bank; only the continuous parameters are evolved, under a (1+λ) evolution
/// strategy with the classic 1/5 success-ratio step-size rule.
pub fn fit_patch(target: &[f32], candidates: &[Patch], o: &FitOpts) -> Patch {
    let n = target.len().max(1);
    let mut best: Option<(f32, Patch)> = None;
    for c in candidates {
        // Two restarts: a fine search and a coarse one, in case the fine seed
        // sits in a flat basin that only a wide step can escape.
        for &init_sigma in &[4i32, 12] {
            let mut cur = c.clone();
            let mut curloss = spectral_loss(target, &render_note(&cur, 60, n));
            let mut sigma = init_sigma;
            let mut rng = seeded(o.seed ^ (c.units.len() as u64) << 13 ^ init_sigma as u64);
            let mut improved = false;

            for _ in 0..o.generations {
                let pop = o.population.max(2);
                let mut best_child: Option<(f32, Patch)> = None;
                let mut hits = 0usize;
                for _ in 0..pop {
                    let base = params_of(&cur);
                    let v: Vec<i32> = base.iter().map(|&p| p + bell(&mut rng, sigma)).collect();
                    let p = apply_params(&cur, &v);
                    let l = spectral_loss(target, &render_note(&p, 60, n));
                    if l < curloss { hits += 1; }
                    if best_child.as_ref().map(|(bl, _)| l < *bl).unwrap_or(true) {
                        best_child = Some((l, p));
                    }
                }
                // Adopt the best child if it beats the parent.
                if let Some((l, p)) = best_child
                    && l < curloss {
                        cur = p;
                        curloss = l;
                        improved = true;
                    }
                // 1/5 rule: shrink sigma on stagnation, grow on sustained success.
                sigma = if hits * 5 > pop { (sigma * 5) / 4 } else { (sigma * 4) / 5 };
                sigma = sigma.clamp(1, 64);
                if curloss < 5e-4 { break; }
            }
            if improved && best.as_ref().map(|(bl, _)| curloss < *bl).unwrap_or(true) {
                best = Some((curloss, cur));
            }
        }
    }
    best.map(|(_, p)| p).unwrap_or_default()
}
