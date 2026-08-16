use crate::dsp::Stft;

pub struct BeatGrid { pub bpm: f32, pub offset_frames: f32, pub period: f32, pub downbeat: usize }

/// Tempo via autocorrelation of the onset function, beats via Ellis-style
/// dynamic programming.
pub fn track(df: &[f32], s: &Stft) -> BeatGrid {
    let fps = s.rate as f32 / s.hop as f32;
    let min_p = (fps * 60.0 / 200.0) as usize;
    let max_p = (fps * 60.0 / 55.0) as usize;
    let mut best = min_p.max(1);
    let mut bestv = f32::MIN;
    for p in min_p.max(1)..max_p.min(df.len() / 2).max(min_p + 2) {
        let mut acc = 0f32;
        for i in p..df.len() { acc += df[i] * df[i - p]; }
        // Prefer tempi near 120 BPM to reduce octave errors.
        let bpm = 60.0 * fps / p as f32;
        let w = (-((bpm.ln() - 120f32.ln()) / 0.7).powi(2)).exp();
        let v = acc / (df.len() - p) as f32 * w;
        if v > bestv { bestv = v; best = p; }
    }
    let mut best = best;
    // Octave correction: autocorrelation can lock onto half the true tempo. If
    // doubling the detected tempo gets closer to a sensible range and the
    // quarter-pulse autocorrelation is comparable to the detected pulse, prefer
    // the doubled (faster) tempo -- melodic material usually sits on the faster
    // grid and a 2x slowdown makes the render unrecognisable.
    {
        let b1 = 60.0 * fps / best as f32;
        let b2 = b1 * 2.0;
        let p2 = (best as f32 * 0.5) as usize;
        if p2 >= min_p.max(2) && b2 <= 200.0 {
            let autoc = |p: usize| -> f32 {
                let mut acc = 0f32;
                for i in p..df.len() { acc += df[i] * df[i - p]; }
                acc / (df.len() - p).max(1) as f32
            };
            let v1 = autoc(best);
            let v2 = autoc(p2);
            let d1 = (b1 - 120.0).abs();
            let d2 = (b2 - 120.0).abs();
            if v2 > v1 * 0.85 && d2 < d1 { best = p2; }
        }
    }
    let period = best as f32;
    // DP beat tracking.
    let n = df.len();
    let mut score = vec![0f32; n];
    let mut back = vec![0usize; n];
    let alpha = 100.0f32;
    for i in 0..n {
        let lo = (i as f32 - period * 2.0).max(0.0) as usize;
        let hi = (i as f32 - period * 0.5).max(0.0) as usize;
        let mut bs = f32::MIN; let mut bj = i;
        for j in lo..=hi.min(i) {
            let d = (i - j) as f32;
            let pen = -alpha * ((d / period).ln()).powi(2);
            let v = score[j] + pen;
            if v > bs { bs = v; bj = j; }
        }
        score[i] = df[i] + if bs == f32::MIN { 0.0 } else { bs };
        back[i] = bj;
    }
    let mut i = (0..n).max_by(|a, b| score[*a].partial_cmp(&score[*b]).unwrap()).unwrap_or(0);
    let mut beats = Vec::new();
    while back[i] != i { beats.push(i); i = back[i]; }
    beats.push(i);
    beats.reverse();
    let offset = beats.first().copied().unwrap_or(0) as f32;

    // Downbeat: the beat phase (mod 4) with the highest average onset energy.
    let mut ph = [0f32; 4];
    for (k, &b) in beats.iter().enumerate() { ph[k % 4] += df.get(b).copied().unwrap_or(0.0); }
    let downbeat = (0..4).max_by(|a, b| ph[*a].partial_cmp(&ph[*b]).unwrap()).unwrap_or(0);

    BeatGrid { bpm: 60.0 * fps / period, offset_frames: offset, period, downbeat }
}

impl BeatGrid {
    /// Convert a frame index to a position on a 16th-note grid.
    pub fn frame_to_step(&self, frame: usize, div: u32) -> i64 {
        let b = (frame as f32 - self.offset_frames) / self.period;
        (b * div as f32).round() as i64
    }
    pub fn step_to_frame(&self, step: i64, div: u32) -> f32 {
        self.offset_frames + (step as f32 / div as f32) * self.period
    }
}
