use crate::beat::BeatGrid;
use crate::dsp::{cqt, peak_pick, Stft};
use qrm_core::ir::Role;
use qrm_grammar::Note;

pub const MIN_MIDI: i32 = 24;
pub const N_BINS: usize = 84;

/// Salience-based multipitch estimation: harmonic-sum over the CQT, greedy
/// peak selection with harmonic subtraction. Pure DSP, no model weights.
pub fn multipitch(s: &Stft, max_poly: usize) -> Vec<Vec<(i32, f32)>> {
    let cq = cqt(s, MIN_MIDI, N_BINS);
    cq.iter().map(|fr| {
        let mut sal = vec![0f32; N_BINS];
        for b in 0..N_BINS {
            // Harmonic sum with 1/h weighting over 6 partials.
            for h in 1..=6 {
                let off = (12.0 * (h as f32).log2()).round() as usize;
                if b + off < N_BINS { sal[b] += fr[b + off] / h as f32; }
            }
        }
        let mut res = sal.clone();
        let mut out = Vec::new();
        let thr = res.iter().cloned().fold(0f32, f32::max) * 0.25;
        for _ in 0..max_poly {
            let (bi, bv) = res.iter().enumerate()
                .fold((0usize, 0f32), |a, (i, v)| if *v > a.1 { (i, *v) } else { a });
            if bv < thr || bv <= 0.0 { break; }
            out.push((MIN_MIDI + bi as i32, bv));
            // Subtract this pitch's harmonic comb.
            for h in 1..=6 {
                let off = (12.0 * (h as f32).log2()).round() as usize;
                if bi + off < N_BINS { res[bi + off] -= bv / h as f32; }
            }
            res[bi] = 0.0;
        }
        out
    }).collect()
}

/// Band-energy drum transcription. Three bands map to kick / snare / hat.
pub fn drums(s: &Stft, perc: &[Vec<f32>], grid: &BeatGrid, div: u32) -> Vec<(Role, Vec<Note>)> {
    let nf = if perc.is_empty() { 0 } else { perc[0].len() };
    let hz = |f: usize| f as f32 * s.rate as f32 / s.n as f32;
    let band = |fr: &Vec<f32>, lo: f32, hi: f32| -> f32 {
        let mut acc = 0f32;
        for i in 0..nf { let h = hz(i); if h >= lo && h < hi { acc += fr[i]; } }
        acc
    };
    let bands = [(Role::Kick, 20f32, 120f32), (Role::Snare, 180.0, 1200.0), (Role::Hat, 5000.0, 16000.0)];
    bands.iter().map(|&(role, lo, hi)| {
        let env: Vec<f32> = perc.iter().map(|fr| band(fr, lo, hi)).collect();
        let mut df = vec![0f32; env.len()];
        for t in 1..env.len() { df[t] = (env[t] - env[t - 1]).max(0.0); }
        let m = df.iter().cloned().fold(1e-9, f32::max);
        for x in df.iter_mut() { *x /= m; }
        let peaks = peak_pick(&df, 0.10, 2);
        let notes = peaks.iter().filter_map(|&p| {
            let st = grid.frame_to_step(p, div);
            if st < 0 { return None; }
            let v = (df[p] * 15.0).clamp(4.0, 15.0) as u8;
            Some(Note { step: st as u32, deg: role as i8, oct: 0, dur: 1, vel: v })
        }).collect();
        (role, notes)
    }).collect()
}

/// Turn per-frame pitch estimates into quantised notes for one register band.
pub fn pitched_notes(
    pitch: &[Vec<(i32, f32)>], grid: &BeatGrid, div: u32,
    lo: i32, hi: i32, max_voices: usize,
) -> Vec<Note> {
    // Track note on/off by pitch continuity.
    let mut active: std::collections::HashMap<i32, (usize, f32)> = Default::default();
    let mut raw: Vec<(i32, usize, usize, f32)> = Vec::new();
    for (t, fr) in pitch.iter().enumerate() {
        let mut present: Vec<i32> = fr.iter().filter(|(m, _)| *m >= lo && *m < hi)
            .take(max_voices).map(|(m, _)| *m).collect();
        present.sort_unstable();
        for (m, v) in fr.iter() {
            if *m < lo || *m >= hi { continue; }
            active.entry(*m).and_modify(|e| e.1 = e.1.max(*v)).or_insert((t, *v));
        }
        let gone: Vec<i32> = active.keys().cloned().filter(|m| !present.contains(m)).collect();
        for m in gone { if let Some((s, v)) = active.remove(&m) { raw.push((m, s, t, v)); } }
    }
    for (m, (s, v)) in active { raw.push((m, s, pitch.len(), v)); }

    let maxv = raw.iter().map(|r| r.3).fold(1e-9, f32::max);
    let mut notes: Vec<Note> = raw.iter().filter_map(|&(m, s, e, v)| {
        let st = grid.frame_to_step(s, div);
        let en = grid.frame_to_step(e, div);
        if st < 0 || en <= st { return None; }
        Some(Note {
            step: st as u32,
            deg: m as i8,                        // still absolute MIDI here
            oct: 0,
            dur: (en - st).clamp(1, 15) as u8,
            vel: ((v / maxv) * 15.0).clamp(3.0, 15.0) as u8,
        })
    }).collect();
    notes.sort_by_key(|n| (n.step, n.deg));
    notes.dedup_by_key(|n| (n.step, n.deg));
    notes
}
