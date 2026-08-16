use realfft::RealFftPlanner;
use std::sync::Arc;

pub struct Stft { pub frames: Vec<Vec<f32>>, pub hop: usize, pub n: usize, pub rate: u32 }

pub fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos()).collect()
}

pub fn stft(x: &[f32], n: usize, hop: usize, rate: u32) -> Stft {
    let mut planner = RealFftPlanner::<f32>::new();
    let fft: Arc<dyn realfft::RealToComplex<f32>> = planner.plan_fft_forward(n);
    let w = hann(n);
    let mut frames = Vec::new();
    let mut inbuf = fft.make_input_vec();
    let mut outbuf = fft.make_output_vec();
    let mut pos = 0usize;
    while pos + n <= x.len() {
        for i in 0..n { inbuf[i] = x[pos + i] * w[i]; }
        let _ = fft.process(&mut inbuf, &mut outbuf);
        frames.push(outbuf.iter().map(|c| (c.re * c.re + c.im * c.im).sqrt()).collect());
        pos += hop;
    }
    Stft { frames, hop, n, rate }
}

/// Log-frequency (constant-Q-like) projection of an STFT onto semitone bins.
pub fn cqt(s: &Stft, min_midi: i32, n_bins: usize) -> Vec<Vec<f32>> {
    let bin_hz = s.rate as f32 / s.n as f32;
    let mut maps: Vec<(usize, usize)> = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let m = min_midi + b as i32;
        let f = 440.0 * 2f32.powf((m - 69) as f32 / 12.0);
        let lo = (f * 2f32.powf(-0.5 / 12.0) / bin_hz).floor().max(0.0) as usize;
        let hi = ((f * 2f32.powf(0.5 / 12.0) / bin_hz).ceil() as usize).min(s.frames[0].len() - 1);
        maps.push((lo, hi.max(lo)));
    }
    s.frames.iter().map(|fr| {
        maps.iter().map(|&(lo, hi)| {
            let mut acc = 0.0; for i in lo..=hi { acc += fr[i]; }
            acc / ((hi - lo + 1) as f32)
        }).collect()
    }).collect()
}

pub fn chroma(cq: &[Vec<f32>]) -> Vec<[f32; 12]> {
    cq.iter().map(|fr| {
        let mut c = [0f32; 12];
        for (i, v) in fr.iter().enumerate() { c[i % 12] += *v; }
        let m = c.iter().cloned().fold(1e-9, f32::max);
        for x in c.iter_mut() { *x /= m; }
        c
    }).collect()
}

/// Spectral flux onset detection function, half-wave rectified and normalised.
pub fn onset_df(s: &Stft) -> Vec<f32> {
    let mut df = vec![0f32; s.frames.len()];
    for t in 1..s.frames.len() {
        let mut acc = 0f32;
        for k in 0..s.frames[t].len() {
            let d = s.frames[t][k].sqrt() - s.frames[t - 1][k].sqrt();
            if d > 0.0 { acc += d; }
        }
        df[t] = acc;
    }
    let m = df.iter().cloned().fold(1e-9, f32::max);
    for x in df.iter_mut() { *x /= m; }
    df
}

/// Harmonic / percussive separation by median filtering the spectrogram.
pub fn hpss(s: &Stft, span: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let nt = s.frames.len();
    let nf = if nt > 0 { s.frames[0].len() } else { 0 };
    let med = |v: &mut Vec<f32>| -> f32 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut h = vec![vec![0f32; nf]; nt];
    let mut p = vec![vec![0f32; nf]; nt];
    for t in 0..nt {
        for f in 0..nf {
            let mut hb: Vec<f32> = (t.saturating_sub(span)..(t + span).min(nt))
                .map(|i| s.frames[i][f]).collect();
            let mut pb: Vec<f32> = (f.saturating_sub(span)..(f + span).min(nf))
                .map(|i| s.frames[t][i]).collect();
            let hv = if hb.is_empty() { 0.0 } else { med(&mut hb) };
            let pv = if pb.is_empty() { 0.0 } else { med(&mut pb) };
            let tot = hv + pv + 1e-9;
            h[t][f] = s.frames[t][f] * hv / tot;
            p[t][f] = s.frames[t][f] * pv / tot;
        }
    }
    (h, p)
}

pub fn peak_pick(df: &[f32], thresh: f32, min_gap: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let w = 8usize;
    for i in 1..df.len().saturating_sub(1) {
        let lo = i.saturating_sub(w);
        let hi = (i + w).min(df.len());
        let mean: f32 = df[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
        if df[i] > df[i - 1] && df[i] >= df[i + 1] && df[i] > mean + thresh
            && out.last().map(|&l: &usize| i - l >= min_gap).unwrap_or(true) { out.push(i); }
    }
    out
}
