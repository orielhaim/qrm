use qrm_core::scale::{Chord, ChordQuality, KeyCtx, Mode};

const KS_MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KS_MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

pub fn estimate_key(chroma: &[[f32; 12]]) -> KeyCtx {
    let mut avg = [0f32; 12];
    for c in chroma { for i in 0..12 { avg[i] += c[i]; } }
    let n = chroma.len().max(1) as f32;
    for x in avg.iter_mut() { *x /= n; }
    let corr = |prof: &[f32; 12], shift: usize| -> f32 {
        let mut num = 0f32; let mut d1 = 0f32; let mut d2 = 0f32;
        let mp: f32 = prof.iter().sum::<f32>() / 12.0;
        let ma: f32 = avg.iter().sum::<f32>() / 12.0;
        for i in 0..12 {
            let a = avg[(i + shift) % 12] - ma;
            let b = prof[i] - mp;
            num += a * b; d1 += a * a; d2 += b * b;
        }
        num / (d1.sqrt() * d2.sqrt() + 1e-9)
    };
    let mut best = (0usize, Mode::Major, f32::MIN);
    for s in 0..12 {
        let m = corr(&KS_MAJOR, s);
        if m > best.2 { best = (s, Mode::Major, m); }
        let n2 = corr(&KS_MINOR, s);
        if n2 > best.2 { best = (s, Mode::NaturalMinor, n2); }
    }
    KeyCtx { tonic: best.0 as u8, mode: best.1, global_transpose: 0 }
}

/// Template matching + Viterbi smoothing over a beat-synchronous chromagram.
pub fn chord_track(beat_chroma: &[[f32; 12]]) -> Vec<Chord> {
    let quals = [ChordQuality::Maj, ChordQuality::Min, ChordQuality::Dom7,
                 ChordQuality::Min7, ChordQuality::Maj7, ChordQuality::Sus4,
                 ChordQuality::Dim, ChordQuality::Five];
    let mut cands: Vec<Chord> = Vec::new();
    for r in 0..12u8 { for q in quals { cands.push(Chord { root: r, quality: q }); } }
    let n = cands.len();
    let emit = |c: &Chord, ch: &[f32; 12]| -> f32 {
        let m = c.quality.mask(c.root);
        let mut s = 0f32; let mut cnt = 0f32;
        for i in 0..12 {
            if m >> i & 1 == 1 { s += ch[i]; cnt += 1.0; } else { s -= ch[i] * 0.35; }
        }
        s / cnt.max(1.0)
    };
    let t = beat_chroma.len();
    if t == 0 { return Vec::new(); }
    let mut dp = vec![vec![f32::MIN; n]; t];
    let mut bk = vec![vec![0usize; n]; t];
    for j in 0..n { dp[0][j] = emit(&cands[j], &beat_chroma[0]); }
    let self_bonus = 0.55f32;
    for i in 1..t {
        for j in 0..n {
            let e = emit(&cands[j], &beat_chroma[i]);
            let mut bs = f32::MIN; let mut bj = 0;
            for k in 0..n {
                let tr = if k == j { self_bonus } else {
                    // Circle-of-fifths proximity bonus.
                    let d = (cands[j].root as i32 - cands[k].root as i32).rem_euclid(12);
                    if d == 5 || d == 7 { 0.12 } else { 0.0 }
                };
                let v = dp[i - 1][k] + tr;
                if v > bs { bs = v; bj = k; }
            }
            dp[i][j] = e + bs; bk[i][j] = bj;
        }
    }
    let mut j = (0..n).max_by(|a, b| dp[t - 1][*a].partial_cmp(&dp[t - 1][*b]).unwrap()).unwrap();
    let mut out = vec![Chord::default(); t];
    for i in (0..t).rev() { out[i] = cands[j]; j = bk[i][j]; }
    out
}
