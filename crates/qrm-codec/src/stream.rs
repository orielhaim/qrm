use crate::fields::*;
use crate::{Radix, FORMAT_VERSION};
use alloc::vec;
use alloc::vec::Vec;
use qrm_cm::model::{Coder, CostCoder, Cw, DecCoder, EncCoder};
use qrm_cm::priors::{PriorSet, PF_CHORDQ, PF_DEGREE, PF_DUR, PF_OCT, PF_ROOTMOVE, PF_STEP, PF_VEL};
use qrm_cm::transport::Transport;
use qrm_core::r#gen::{GenOp, GenProg};
use qrm_core::ir::*;
use qrm_core::scale::{Chord, ChordQuality, ChordTrack, KeyCtx, Mode};
use qrm_core::{QrmError, Result};

/// The complete `.qrm` payload: digits plus the minimum framing needed to
/// interpret them.
#[derive(Debug, Clone)]
pub struct Container {
    pub radix: Radix,
    pub digits: Vec<u32>,
    pub nbits: usize,
}

impl Container {
    /// Rendered bytes. For `Radix::An45` these are printable ASCII and can be
    /// dropped verbatim into a QR alphanumeric segment.
    pub fn bytes(&self) -> Vec<u8> { self.radix.render(&self.digits) }
    pub fn len(&self) -> usize { self.digits.len() }
    pub fn is_empty(&self) -> bool { self.digits.is_empty() }
}

// ------------------------------------------------------ shared coding ------

/// Coding state threaded through the whole song so that contexts can depend on
/// what has already been coded. Both directions maintain it identically.
#[derive(Default)]
struct St {
    role: u32,
    /// SLP-derived prediction for the current field.
    pred: u32,
}

fn code_key<C: Coder>(c: &mut C, k: &mut KeyCtx) {
    k.tonic = c.u(&Cw::new(F_TONIC), 4, k.tonic as u32) as u8;
    let m = c.u(&Cw::new(F_MODE).a(k.tonic as u32), 4, k.mode as u32) as u8;
    k.mode = Mode::from_u8(m);
    k.global_transpose = c.i(&Cw::new(F_GTRANS), 6, k.global_transpose as i32) as i8;
}

fn code_master<C: Coder>(c: &mut C, m: &mut MasterBus) {
    m.reverb_size = c.u(&Cw::new(F_MASTER_RS), 4, m.reverb_size as u32) as u8;
    m.reverb_mix  = c.u(&Cw::new(F_MASTER_RM), 4, m.reverb_mix as u32) as u8;
    m.delay_time  = c.u(&Cw::new(F_MASTER_DT), 5, m.delay_time as u32) as u8;
    m.delay_fb    = c.u(&Cw::new(F_MASTER_DF), 4, m.delay_fb as u32) as u8;
    m.drive       = c.u(&Cw::new(F_MASTER_DR), 4, m.drive as u32) as u8;
    m.gain        = c.u(&Cw::new(F_MASTER_GN), 4, m.gain as u32) as u8;
}

/// Chord tracks are run-length coded with a circle-of-fifths root-motion prior.
fn code_chords<C: Coder>(c: &mut C, ct: &mut ChordTrack) {
    let n = c.len(&Cw::new(F_CH_N), ct.slots.len());
    let n = n.min(4096);
    if !c.is_encoding() { ct.slots = vec![Chord::default(); n]; }
    ct.beats_per_slot = c.u(&Cw::new(F_CH_BPS), 3, ct.beats_per_slot.max(1) as u32).max(1) as u8;

    let mut i = 0usize;
    let mut prev_root = 0u32;
    let mut prev_q = 0u32;
    while i < n {
        // Run length: how many slots repeat this chord.
        let run_val = if c.is_encoding() {
            let mut r = 1usize;
            while i + r < n && ct.slots[i + r] == ct.slots[i] { r += 1; }
            r
        } else { 0 };
        let run = c.ue(&Cw::new(F_CH_RUN).a(prev_q), run_val as u32).max(1) as usize;

        let cur = if c.is_encoding() { ct.slots[i] } else { Chord::default() };
        let mv_in = (cur.root as i32 - prev_root as i32).rem_euclid(12) as u32;
        let mv = c.u(&Cw::new(F_CH_ROOTMOVE).a(prev_root).b(prev_q)
                        .prior(PF_ROOTMOVE, prev_root), 4, mv_in);
        let root = ((prev_root + mv) % 12) as u8;
        let q = c.u(&Cw::new(F_CH_QUAL).a(root as u32).b(prev_q)
                        .prior(PF_CHORDQ, prev_q), 4,
                    cur.quality as u32) as u8;
        let ch = Chord { root, quality: ChordQuality::from_u8(q) };
        if !c.is_encoding() {
            for k in 0..run { if i + k < n { ct.slots[i + k] = ch; } }
        }
        prev_root = root as u32;
        prev_q = q as u32;
        i += run;
    }
}

/// Rhythms use three alternative coding modes and let the model pick whichever
/// is cheapest for each entry: raw per-step bits, an Euclidean generator, or a
/// sparse XOR delta against an earlier rhythm in the pool. The pool length was
/// already coded by `code_pool_counts`, which runs *before* the cells so that
/// role hints derived from the cells are identical on both sides.
fn code_rhythms<C: Coder>(c: &mut C, v: &mut Vec<Rhythm>, roles: &[u8]) {
  let n = v.len().min(qrm_core::MAX_POOL);

    for idx in 0..n {
        let role = *roles.get(idx).unwrap_or(&5) as u32;
        let steps_in = if c.is_encoding() { v[idx].steps } else { 0 };
        // Steps are almost always 8, 16 or 32.
        let steps = c.u(&Cw::new(F_RH_STEPS).a(role), 6, steps_in.saturating_sub(1) as u32) as u8 + 1;
        let lim = Rhythm::limit(steps);

        // Decide the mode. When encoding we pick greedily; the RDO layer above
        // may already have normalised the pool so that mode 1/2 hits are exact.
        let mode_in = if c.is_encoding() { pick_rhythm_mode(&v[idx], v, idx, steps) } else { 0 };
        let mode = c.u(&Cw::new(F_RH_MODE).a(role).b(steps as u32), 2, mode_in);

        let mask = match mode {
            1 => {
                // Euclidean E(k, steps) with rotation.
                let k_in = if c.is_encoding() { v[idx].onsets() } else { 0 };
                let k = c.u(&Cw::new(F_RH_EUC_K).a(role).b(steps as u32), 6, k_in);
                let rot_in = if c.is_encoding() {
                    best_euclid_rot(v[idx].mask & lim, k, steps as u32)
                } else { 0 };
                let rot = c.u(&Cw::new(F_RH_EUC_ROT).a(role), 6, rot_in);
                euclid_mask(k, steps as u32, rot)
            }
            2 if idx > 0 => {
                // Delta against a previous pool entry.
                let r_in = if c.is_encoding() { best_rhythm_ref(&v[idx], v, idx, lim) } else { 0 };
                let r = c.u(&Cw::new(F_RH_REF).a(idx as u32), 9, r_in).min(idx as u32 - 1) as usize;
                let base = v[r].mask & lim;
                let x_in = if c.is_encoding() { (v[idx].mask & lim) ^ base } else { 0 };
                let x = code_sparse_mask(c, F_RH_XOR, role, steps, x_in);
                base ^ x
            }
            _ => {
                let mut m = 0u64;
                let spb = 4u32; // metric levels are computed on a 16th grid
                for s in 0..steps as u32 {
                    let metric = metric_of_step(s, spb);
                    let b_in = if c.is_encoding() { ((v[idx].mask >> s) & 1) as u32 } else { 0 };
                    let ctx = Cw::new(F_RH_BIT)
                        .a(role * 8 + metric)
                        .b((m & 0xFF) as u32)
                        .c(steps as u32 * 16 + (s % 16))
                        .prior(PF_STEP, role * 5 + metric);
                    let b = c.u(&ctx, 1, b_in);
                    m |= (b as u64) << s;
                }
                m
            }
        };
        if !c.is_encoding() { v[idx] = Rhythm { steps, mask: mask & lim }; }
    }
}

#[inline]
fn metric_of_step(s: u32, spb: u32) -> u32 {
    let bar = spb * 4;
    if s.is_multiple_of(bar) { 4 } else if s.is_multiple_of(spb) { 3 }
    else if s.is_multiple_of((spb / 2).max(1)) { 2 }
    else if s.is_multiple_of((spb / 4).max(1)) { 1 } else { 0 }
}

pub fn euclid_mask(k: u32, n: u32, rot: u32) -> u64 {
    if n == 0 { return 0; }
    let mut m = 0u64;
    for i in 0..n {
      // Bresenham/Bjorklund closed form.
      if (i * k) % n < k { m |= 1u64 << ((i + rot) % n); }
  }
  m
}

fn best_euclid_rot(mask: u64, k: u32, n: u32) -> u32 {
  let mut best = 0u32; let mut bestd = u32::MAX;
  for r in 0..n {
      let d = (euclid_mask(k, n, r) ^ mask).count_ones();
      if d < bestd { bestd = d; best = r; }
  }
  best
}

fn best_rhythm_ref(r: &Rhythm, v: &[Rhythm], idx: usize, lim: u64) -> u32 {
  let mut best = 0u32; let mut bestd = u32::MAX;
  for j in 0..idx {
      let d = ((v[j].mask & lim) ^ (r.mask & lim)).count_ones();
      if d < bestd { bestd = d; best = j as u32; }
  }
  best
}

/// Choose the cheapest rhythm coding mode: 0 = raw, 1 = Euclidean, 2 = XOR delta.
fn pick_rhythm_mode(r: &Rhythm, v: &[Rhythm], idx: usize, steps: u8) -> u32 {
  let lim = Rhythm::limit(steps);
  let m = r.mask & lim;
  let k = m.count_ones();
  if k > 0 && euclid_mask(k, steps as u32, best_euclid_rot(m, k, steps as u32)) == m { return 1; }
  if idx > 0 {
      let rj = best_rhythm_ref(r, v, idx, lim) as usize;
      let d = ((v[rj].mask & lim) ^ m).count_ones();
      // A delta pays ~6 bits per differing step; raw pays ~0.6 bits per step.
      if (d * 6) < (steps as u32 * 6 / 10 + 8) { return 2; }
  }
  0
}

/// Sparse bitmask: count then positions as deltas. Cheap when few bits are set.
fn code_sparse_mask<C: Coder>(c: &mut C, f: u16, role: u32, steps: u8, x: u64) -> u64 {
  let cnt_in = (x & Rhythm::limit(steps)).count_ones();
  let cnt = c.ue(&Cw::new(f).a(role), cnt_in).min(steps as u32);
  let mut out = 0u64; let mut pos = 0i32;
  for i in 0..cnt {
      let d_in = if c.is_encoding() {
          let mut p = pos; let mut found = 0u32;
          while p < steps as i32 { if (x >> p) & 1 == 1 { found = (p - pos) as u32; break; } p += 1; }
          found
      } else { 0 };
      let d = c.ue(&Cw::new(f + 1000).a(role).b(i), d_in);
      pos += d as i32;
      if pos < steps as i32 { out |= 1u64 << pos; }
      pos += 1;
  }
  out
}

/// Pitch sequences. Degrees are coded as deltas from the previous degree with
/// the corpus prior applied, which is where the biggest single saving lives.
fn code_pitches<C: Coder>(c: &mut C, v: &mut Vec<PitchSeq>, roles: &[u8], st: &mut St) {
  let n = v.len().min(qrm_core::MAX_POOL);

  for idx in 0..n {
      let role = *roles.get(idx).unwrap_or(&5) as u32;
      st.role = role;
      let len = c.len(&Cw::new(F_PS_LEN).a(role), if c.is_encoding() { v[idx].len() } else { 0 })
                 .min(qrm_core::MAX_RHYTHM_STEPS);

      // Mode 1: this sequence is a transposition of an earlier one.
      let mode_in = if c.is_encoding() { pick_pitch_mode(&v[idx], v, idx) } else { 0 };
      let mode = c.u(&Cw::new(F_PS_MODE).a(role).b(idx as u32), 1, mode_in);

      if mode == 1 && idx > 0 {
          let r_in = if c.is_encoding() { pitch_ref(&v[idx], v, idx).0 } else { 0 };
          let r = c.u(&Cw::new(F_PS_REF).a(idx as u32), 9, r_in).min(idx as u32 - 1) as usize;
          let s_in = if c.is_encoding() { pitch_ref(&v[idx], v, idx).1 } else { 0 };
          let s = c.i(&Cw::new(F_PS_SHIFT).a(role), 6, s_in);
          if !c.is_encoding() {
              let base = v[r].clone();
              v[idx] = PitchSeq {
                  deg: base.deg.iter().map(|d| (*d as i32 + s).clamp(-64, 63) as i8).collect(),
                  oct: base.oct.clone(), alt: base.alt.clone(),
              };
          }
          continue;
      }

      let mut deg = Vec::with_capacity(len);
      let mut oct = Vec::with_capacity(len);
      let any_alt_in = if c.is_encoding() { v[idx].alt.iter().any(|a| *a != 0) } else { false };
      let any_alt = c.flag(&Cw::new(F_PS_ALT_ANY).a(role), any_alt_in);
      let mut alt = Vec::with_capacity(len);

      let mut prev = 0i32;
      let mut prev_iv = 0i32;
      let mut prev_o = 0i32;
      for i in 0..len {
          let d_in = if c.is_encoding() { *v[idx].deg.get(i).unwrap_or(&0) as i32 } else { 0 };
          let metric = metric_of_step(i as u32, 4);
          let pctx = role * 30 + metric;
          let cw = Cw::new(F_PS_DEG)
              .a((prev.rem_euclid(16) as u32) << 4 | (prev_iv.rem_euclid(16) as u32))
              .b(role * 8 + metric)
              .c(i as u32 % 16)
              .pred(st.pred)
              .prior(PF_DEGREE, pctx);
          let d = prev + c.i(&cw, 5, d_in - prev);
          prev_iv = d - prev; prev = d;
          deg.push(d.clamp(-64, 63) as i8);

          let o_in = if c.is_encoding() { *v[idx].oct.get(i).unwrap_or(&0) as i32 } else { 0 };
          let o = prev_o + c.i(&Cw::new(F_PS_OCT).a(role).b(prev_o.rem_euclid(8) as u32)
                                  .prior(PF_OCT, role), 4, o_in - prev_o);
          prev_o = o;
          oct.push(o.clamp(-4, 4) as i8);

          let a_in = if c.is_encoding() { *v[idx].alt.get(i).unwrap_or(&0) as i32 } else { 0 };
          alt.push(if any_alt { c.i(&Cw::new(F_PS_ALT).a(role), 3, a_in) as i8 } else { 0 });
      }
      if !c.is_encoding() { v[idx] = PitchSeq { deg, oct, alt }; }
  }
}

fn pitch_ref(p: &PitchSeq, v: &[PitchSeq], idx: usize) -> (u32, i32) {
  for j in 0..idx {
      if v[j].len() != p.len() || p.is_empty() { continue; }
      let s = p.deg[0] as i32 - v[j].deg[0] as i32;
      if v[j].deg.iter().zip(&p.deg).all(|(a, b)| *b as i32 - *a as i32 == s)
          && v[j].oct == p.oct { return (j as u32, s); }
  }
  (0, 0)
}
fn pick_pitch_mode(p: &PitchSeq, v: &[PitchSeq], idx: usize) -> u32 {
  if idx == 0 || p.is_empty() { return 0; }
  let (j, s) = pitch_ref(p, v, idx);
  if v.get(j as usize).map(|q| q.len() == p.len()).unwrap_or(false)
      && v[j as usize].deg.iter().zip(&p.deg).all(|(a, b)| *b as i32 - *a as i32 == s) { 1 } else { 0 }
}

fn code_artics<C: Coder>(c: &mut C, v: &mut Vec<Artic>, roles: &[u8]) {
  let n = v.len().min(qrm_core::MAX_POOL);
  for idx in 0..n {
      let role = *roles.get(idx).unwrap_or(&5) as u32;
      // The overwhelmingly common case: one duration and one velocity for all.
      let uni_in = if c.is_encoding() {
          v[idx].dur.iter().all(|d| Some(d) == v[idx].dur.first())
              && v[idx].vel.iter().all(|x| Some(x) == v[idx].vel.first())
      } else { false };
      let uni = c.flag(&Cw::new(F_AR_UNIFORM).a(role), uni_in);
      let len = if uni { 1 } else {
          c.len(&Cw::new(F_AR_LEN).a(role), if c.is_encoding() { v[idx].len() } else { 0 })
           .min(qrm_core::MAX_RHYTHM_STEPS)
      };
      let mut dur = Vec::with_capacity(len);
      let mut vel = Vec::with_capacity(len);
      let mut pd = 0u32; let mut pv = 10u32;
      for i in 0..len {
          let d_in = if c.is_encoding() { *v[idx].dur.get(i).unwrap_or(&0) as u32 } else { 0 };
          let d = c.u(&Cw::new(F_AR_DUR).a(role).b(pd).c(i as u32 % 8)
                        .prior(PF_DUR, role), 4, d_in);
          pd = d; dur.push(d as u8);
          let metric = metric_of_step(i as u32, 4);
          let v_in = if c.is_encoding() { *v[idx].vel.get(i).unwrap_or(&10) as u32 } else { 0 };
          let vv = c.u(&Cw::new(F_AR_VEL).a(role * 8 + metric).b(pv)
                         .prior(PF_VEL, metric), 4, v_in);
          pv = vv; vel.push(vv as u8);
      }
      if !c.is_encoding() { v[idx] = Artic { dur, vel }; }
  }
}

fn code_cells<C: Coder>(c: &mut C, s: &mut Song) {
  let n = c.len(&Cw::new(F_CE_N), s.cells.len()).min(qrm_core::MAX_CELLS);
  if !c.is_encoding() { s.cells = vec![Cell::default(); n]; }
  let (nr, np, na) = (s.rhythms.len().max(1) as u32, s.pitches.len().max(1) as u32,
                      s.artics.len().max(1) as u32);
  let bits = |x: u32| 32 - x.saturating_sub(1).leading_zeros().min(31);
  let mut prev_role = 5u32;
  for i in 0..n {
      let cell = if c.is_encoding() { s.cells[i].clone() } else { Cell::default() };
      let role = c.u(&Cw::new(F_CE_ROLE).a(prev_role).b(i as u32 % 8), 4, cell.role as u32) as u8;
      prev_role = role as u32;
      let rh = c.u(&Cw::new(F_CE_RH).a(role as u32).b(i as u32), bits(nr).max(1), cell.rhythm as u32)
                .min(nr - 1) as u16;
      let ps = c.u(&Cw::new(F_CE_PS).a(role as u32).b(rh as u32), bits(np).max(1), cell.pitch as u32)
                .min(np - 1) as u16;
      let ar = c.u(&Cw::new(F_CE_AR).a(role as u32), bits(na).max(1), cell.artic as u32)
                .min(na - 1) as u16;
      let retro = c.flag(&Cw::new(F_CE_RETRO).a(role as u32), cell.pitch_retro);
      let rot = c.u(&Cw::new(F_CE_ROT).a(role as u32), 6, cell.rot as u32) as u8;
      if !c.is_encoding() {
          s.cells[i] = Cell { role, rhythm: rh, pitch: ps, artic: ar, pitch_retro: retro, rot };
      }
  }
}

fn code_edits<C: Coder>(c: &mut C, edits: &mut Vec<Edit>, role: u32) {
  let n = c.len(&Cw::new(F_ED_N).a(role), edits.len()).min(64);
  if !c.is_encoding() { *edits = Vec::with_capacity(n); }
  let mut prev_tag = 0u32;
  for i in 0..n {
      let e = if c.is_encoding() { edits[i].clone() } else { Edit::Delete { at: 0 } };
      let tag = c.u(&Cw::new(F_ED_TAG).a(role).b(prev_tag), 3, e.tag() as u32);
      prev_tag = tag;
      let at = c.ue(&Cw::new(F_ED_AT).a(role).b(tag), if c.is_encoding() { e.at() as u32 } else { 0 })
                .min(4095) as u16;
      let amt_in = if c.is_encoding() {
          match e { Edit::PitchDelta { amount, .. } | Edit::OctDelta { amount, .. }
                    | Edit::TimeDelta { amount, .. } | Edit::DurDelta { amount, .. }
                    | Edit::VelDelta { amount, .. } => amount as i32, _ => 0 }
      } else { 0 };
      let ne = match tag {
          0 => Edit::PitchDelta { at, amount: c.i(&Cw::new(F_ED_AMT).a(role).b(0), 5, amt_in) as i8 },
          1 => Edit::OctDelta { at, amount: c.i(&Cw::new(F_ED_AMT).a(role).b(1), 3, amt_in) as i8 },
          2 => Edit::TimeDelta { at, amount: c.i(&Cw::new(F_ED_AMT).a(role).b(2), 5, amt_in) as i8 },
          3 => Edit::DurDelta { at, amount: c.i(&Cw::new(F_ED_AMT).a(role).b(3), 5, amt_in) as i8 },
          4 => Edit::VelDelta { at, amount: c.i(&Cw::new(F_ED_AMT).a(role).b(4), 4, amt_in) as i8 },
          5 => Edit::Delete { at },
          _ => {
              let (d, o, v, r) = if let Edit::Insert { deg, oct, vel, dur, .. } = e {
                  (deg as i32, oct as i32, vel as u32, dur as u32) } else { (0, 0, 10, 0) };
              Edit::Insert {
                  at,
                  deg: c.i(&Cw::new(F_ED_INS_D).a(role), 5, d) as i8,
                  oct: c.i(&Cw::new(F_ED_INS_O).a(role), 3, o) as i8,
                  vel: c.u(&Cw::new(F_ED_INS_V).a(role), 4, v) as u8,
                  dur: c.u(&Cw::new(F_ED_INS_R).a(role), 4, r) as u8,
              }
          }
      };
      if !c.is_encoding() { edits.push(ne); }
  }
}

fn code_gen<C: Coder>(c: &mut C, g: &mut GenProg) {
  g.role = c.u(&Cw::new(F_GN_ROLE), 4, g.role as u32) as u8;
  g.steps = c.u(&Cw::new(F_GN_STEPS).a(g.role as u32), 6,
                g.steps.saturating_sub(1) as u32) as u8 + 1;
  g.seed = c.u(&Cw::new(F_GN_SEED), 16, g.seed as u32) as u16;
  let rn = c.len(&Cw::new(F_GN_RN).a(g.role as u32), g.rhythm_ops.len()).min(8);
  if !c.is_encoding() { g.rhythm_ops = Vec::with_capacity(rn); }
  for i in 0..rn {
      let o = c.u(&Cw::new(F_GN_ROP).a(g.role as u32).b(i as u32), 4,
                  if c.is_encoding() { g.rhythm_ops[i] as u32 } else { 0 });
      if !c.is_encoding() { g.rhythm_ops.push(GenOp::from_u8(o as u8)); }
  }
  let pn = c.len(&Cw::new(F_GN_PN).a(g.role as u32), g.pitch_ops.len()).min(8);
  if !c.is_encoding() { g.pitch_ops = Vec::with_capacity(pn); }
  for i in 0..pn {
      let o = c.u(&Cw::new(F_GN_POP).a(g.role as u32).b(i as u32), 4,
                  if c.is_encoding() { g.pitch_ops[i] as u32 } else { 0 });
      if !c.is_encoding() { g.pitch_ops.push(GenOp::from_u8(o as u8)); }
  }
  let qn = c.len(&Cw::new(F_GN_PARN), g.params.len()).min(16);
  if !c.is_encoding() { g.params = Vec::with_capacity(qn); }
  for i in 0..qn {
      let p = c.u(&Cw::new(F_GN_PAR).a(i as u32), 8,
                  if c.is_encoding() { g.params[i] as u32 } else { 0 });
      if !c.is_encoding() { g.params.push(p as u8); }
  }
}

fn code_nodes<C: Coder>(c: &mut C, s: &mut Song) {
  let n = c.len(&Cw::new(F_ND_N), s.nodes.len()).min(qrm_core::MAX_NODES);
  if !c.is_encoding() { s.nodes = Vec::with_capacity(n); }
  let ncells = s.cells.len().max(1) as u32;
  let cb = (32 - (ncells - 1).leading_zeros()).max(1);
  let mut prev_tag = 0u32;

  for i in 0..n {
      let node = if c.is_encoding() { s.nodes[i].clone() } else { Node::Rest { steps: 0 } };
      let tag_in = match &node {
          Node::Cell(_) => 0, Node::Seq(_) => 1, Node::Repeat { .. } => 2,
          Node::Transpose { .. } => 3, Node::Diatonic { .. } => 4, Node::Invert { .. } => 5,
          Node::Retro(_) => 6, Node::TimeScale { .. } => 7, Node::Mask { .. } => 8,
          Node::Overlay(..) => 9, Node::Humanize { .. } => 10, Node::Gen(_) => 11,
          Node::Variant { .. } => 12, Node::Rest { .. } => 13,
      };
      let tag = c.u(&Cw::new(F_ND_TAG).a(prev_tag).b(i as u32 % 16), 4, tag_in);
      prev_tag = tag;
      let _rb = if i > 0 { (32 - (i as u32).leading_zeros()).max(1) } else { 1 };
      let rref = |c: &mut C, v: u32, salt: u32| -> u16 {
          if i == 0 { return 0; }
          // References are coded as a backward delta: locality is strong.
          let d = (i as u32).saturating_sub(v).saturating_sub(1);
          let g = c.ue(&Cw::new(F_ND_REF).a(salt).b(tag), d);
          ((i as u32).saturating_sub(g + 1)).min(i as u32 - 1) as u16
      };

      let nn = match tag {
          0 => Node::Cell(c.u(&Cw::new(F_ND_CELL).a(i as u32), cb,
                  if let Node::Cell(x) = node { x as u32 } else { 0 }).min(ncells - 1) as u16),
          1 => {
              let list = if let Node::Seq(v) = &node { v.clone() } else { Vec::new() };
              let k = c.len(&Cw::new(F_ND_SEQ_N).a(i as u32), list.len()).min(256);
              let mut out = Vec::with_capacity(k);
              for j in 0..k {
                  let v = *list.get(j).unwrap_or(&0) as u32;
                  out.push(rref(c, v, 1 + j as u32 % 4));
              }
              Node::Seq(out)
          }
          2 => {
              let (nd, t) = if let Node::Repeat { n, times } = node { (n as u32, times as u32) } else { (0, 2) };
              let r = rref(c, nd, 2);
              Node::Repeat { n: r, times: c.u(&Cw::new(F_ND_TIMES).a(r as u32), 6, t.saturating_sub(1)) as u8 + 1 }
          }
          3 => { let (nd, v) = if let Node::Transpose { n, semi } = node { (n as u32, semi as i32) } else { (0, 0) };
                 let r = rref(c, nd, 3);
                 Node::Transpose { n: r, semi: c.i(&Cw::new(F_ND_SEMI), 5, v) as i8 } }
          4 => { let (nd, v) = if let Node::Diatonic { n, deg } = node { (n as u32, deg as i32) } else { (0, 0) };
                 let r = rref(c, nd, 4);
                 Node::Diatonic { n: r, deg: c.i(&Cw::new(F_ND_DEG), 4, v) as i8 } }
          5 => { let (nd, v) = if let Node::Invert { n, axis } = node { (n as u32, axis as i32) } else { (0, 0) };
                 let r = rref(c, nd, 5);
                 Node::Invert { n: r, axis: c.i(&Cw::new(F_ND_AXIS), 5, v) as i8 } }
          6 => Node::Retro(rref(c, if let Node::Retro(x) = node { x as u32 } else { 0 }, 6)),
          7 => { let (nd, a, b) = if let Node::TimeScale { n, num, den } = node
                      { (n as u32, num as u32, den as u32) } else { (0, 1, 1) };
                 let r = rref(c, nd, 7);
                 Node::TimeScale { n: r,
                     num: c.u(&Cw::new(F_ND_TSN), 3, a.saturating_sub(1)) as u8 + 1,
                     den: c.u(&Cw::new(F_ND_TSD), 3, b.saturating_sub(1)) as u8 + 1 } }
          8 => { let (nd, k) = if let Node::Mask { n, keep } = node { (n as u32, keep) } else { (0, !0) };
                 let r = rref(c, nd, 8);
                 Node::Mask { n: r, keep: c.u(&Cw::new(F_ND_MASK).a(r as u32), 32, k) } }
          9 => { let (a, b) = if let Node::Overlay(a, b) = node { (a as u32, b as u32) } else { (0, 0) };
                 let ra = rref(c, a, 9); let rb = rref(c, b, 10);
                 Node::Overlay(ra, rb) }
          10 => { let (nd, sd, am) = if let Node::Humanize { n, seed, amt } = node
                      { (n as u32, seed as u32, amt as u32) } else { (0, 0, 0) };
                  let r = rref(c, nd, 11);
                  Node::Humanize { n: r,
                      seed: c.u(&Cw::new(F_ND_SEED), 12, sd) as u16,
                      amt: c.u(&Cw::new(F_ND_AMT), 4, am) as u8 } }
          11 => { let mut g = if let Node::Gen(g) = node { g } else { GenProg::default() };
                  code_gen(c, &mut g); Node::Gen(g) }
          12 => { let (nd, mut ed) = if let Node::Variant { n, edits } = node
                      { (n as u32, edits) } else { (0, Vec::new()) };
                  let r = rref(c, nd, 12);
                  code_edits(c, &mut ed, 5);
                  Node::Variant { n: r, edits: ed } }
          _ => Node::Rest { steps: c.ue(&Cw::new(F_ND_REST),
                  if let Node::Rest { steps } = node { steps as u32 } else { 0 }).min(4095) as u16 },
      };
      if !c.is_encoding() { s.nodes.push(nn); }
  }
}

// -------- patches -----------------------------------------------------------

/// Built-in patch presets. A track that uses one costs 5 bits instead of ~200.
pub fn preset(i: u8) -> Patch {
  use Unit::*; use Wave::*;
  let u = |v: Vec<Unit>, poly: u8| Patch { units: v, poly, glide: 0, drumkit: false };
  match i % 16 {
      0 => u(vec![Osc { wave: Saw, semi: 0, cents: 0, unison: 2, p1: 0, fm: 0 },
                  Env { a: 0, d: 6, s: 8, r: 5 }, Mul,
                  Svf { cut: 40, q: 6, mode: 0, env_amt: 40, key_track: 8 },
                  Out { gain: 11 }], 6),                                     // poly saw
      1 => u(vec![Osc { wave: Square, semi: 0, cents: 0, unison: 1, p1: 96, fm: 0 },
                  Env { a: 0, d: 9, s: 2, r: 3 }, Mul,
                  Svf { cut: 24, q: 9, mode: 0, env_amt: 60, key_track: 4 },
                  Dist { kind: 0, drive: 6 }, Out { gain: 13 }], 1),         // bass
      2 => u(vec![Osc { wave: Sine, semi: 0, cents: 0, unison: 1, p1: 0, fm: 0 },
                  Env { a: 0, d: 3, s: 0, r: 2 }, Mul, Out { gain: 15 }], 1), // sine blip
      3 => u(vec![Osc { wave: Saw, semi: 0, cents: 6, unison: 3, p1: 0, fm: 0 },
                  Env { a: 9, d: 8, s: 12, r: 11 }, Mul,
                  Svf { cut: 30, q: 3, mode: 0, env_amt: 20, key_track: 6 },
                  Out { gain: 8 }], 8),                                       // pad
      4 => u(vec![Osc { wave: Pulse, semi: 0, cents: 0, unison: 1, p1: 64, fm: 0 },
                  Env { a: 0, d: 4, s: 6, r: 3 }, Mul, Out { gain: 12 }], 3), // chip pulse
      5 => u(vec![Osc { wave: Tri, semi: 0, cents: 0, unison: 1, p1: 0, fm: 0 },
                  Env { a: 0, d: 7, s: 9, r: 4 }, Mul, Out { gain: 12 }], 3),
      6 => u(vec![Osc { wave: Metal, semi: 0, cents: 0, unison: 1, p1: 40, fm: 90 },
                  Env { a: 0, d: 5, s: 3, r: 4 }, Mul,
                  Svf { cut: 50, q: 4, mode: 0, env_amt: 30, key_track: 8 },
                  Out { gain: 10 }], 4),                                      // FM-ish lead
      7 => u(vec![Osc { wave: Sync, semi: 0, cents: 0, unison: 1, p1: 70, fm: 0 },
                  Env { a: 0, d: 6, s: 5, r: 3 }, Mul,
                  Dist { kind: 1, drive: 8 }, Out { gain: 11 }], 2),
      8 => Patch { units: vec![Out { gain: 12 }], poly: 8, glide: 0, drumkit: true },
      9 => u(vec![Osc { wave: Noise, semi: 0, cents: 0, unison: 1, p1: 0, fm: 0 },
                  Env { a: 0, d: 2, s: 0, r: 1 }, Mul,
                  Svf { cut: 56, q: 5, mode: 1, env_amt: 0, key_track: 0 },
                  Out { gain: 10 }], 2),
      10 => u(vec![Osc { wave: Saw, semi: -12, cents: 0, unison: 2, p1: 0, fm: 0 },
                   Env { a: 0, d: 10, s: 10, r: 6 }, Mul,
                   Svf { cut: 18, q: 11, mode: 0, env_amt: 70, key_track: 3 },
                   Dist { kind: 2, drive: 10 }, Out { gain: 14 }], 1),        // reese
      11 => u(vec![Osc { wave: Square, semi: 0, cents: 0, unison: 1, p1: 32, fm: 0 },
                   Crush { bits: 5, rate: 6 },
                   Env { a: 0, d: 4, s: 4, r: 2 }, Mul, Out { gain: 12 }], 4),
      12 => u(vec![Osc { wave: Sine, semi: 12, cents: 0, unison: 1, p1: 0, fm: 60 },
                   Env { a: 1, d: 8, s: 7, r: 6 }, Mul, Out { gain: 11 }], 6),
      13 => u(vec![Osc { wave: Tri, semi: 0, cents: 3, unison: 2, p1: 0, fm: 0 },
                   Lfo { rate: 5, shape: 0, delay: 3 }, Send { port: 0, amount: 20 },
                   Env { a: 6, d: 9, s: 11, r: 9 }, Mul,
                   Svf { cut: 34, q: 4, mode: 0, env_amt: 18, key_track: 7 },
                   Out { gain: 9 }], 8),
      14 => u(vec![Osc { wave: Saw, semi: 0, cents: 0, unison: 4, p1: 0, fm: 0 },
                   Env { a: 2, d: 12, s: 13, r: 12 }, Mul,
                   Svf { cut: 26, q: 2, mode: 0, env_amt: 12, key_track: 6 },
                   Out { gain: 7 }], 8),
      _ => u(vec![Osc { wave: Noise, semi: 0, cents: 0, unison: 1, p1: 0, fm: 0 },
                  Env { a: 3, d: 14, s: 6, r: 12 }, Mul,
                  Svf { cut: 20, q: 8, mode: 2, env_amt: 40, key_track: 0 },
                  Out { gain: 8 }], 2),
  }
}

fn unit_tag(u: &Unit) -> u32 {
  use Unit::*;
  match u { Osc { .. } => 0, Env { .. } => 1, Lfo { .. } => 2, Const(_) => 3,
      Mul => 4, Add => 5, Sub => 6, Neg => 7, Svf { .. } => 8, Dist { .. } => 9,
      Crush { .. } => 10, Ring => 11, Dup => 12, Swap => 13,
      Send { .. } => 14, Recv { .. } => 15, Out { .. } => 16 }
}

fn code_patches<C: Coder>(c: &mut C, v: &mut Vec<Patch>) {
  let n = c.len(&Cw::new(F_PA_N), v.len()).min(qrm_core::MAX_PATCHES);
  if !c.is_encoding() { *v = Vec::with_capacity(n); }
  for i in 0..n {
      let p = if c.is_encoding() { v[i].clone() } else { Patch::default() };
      // Preset shortcut.
      let pi_in = if c.is_encoding() { (0..16u8).find(|k| preset(*k) == p) } else { None };
      let is_pre = c.flag(&Cw::new(F_PA_ISPRESET).a(i as u32), pi_in.is_some());
      if is_pre {
          let k = c.u(&Cw::new(F_PA_PRESET).a(i as u32), 4, pi_in.unwrap_or(0) as u32) as u8;
          if !c.is_encoding() { v.push(preset(k)); }
          continue;
      }
      let un = c.len(&Cw::new(F_PA_UN).a(i as u32), p.units.len()).min(48);
      let mut units = Vec::with_capacity(un);
      let mut prev = 0u32;
      for j in 0..un {
          let u = p.units.get(j).copied().unwrap_or(Unit::Mul);
          let tag = c.u(&Cw::new(F_PA_TAG).a(prev).b(j as u32 % 8), 5, unit_tag(&u));
          prev = tag;
          let arg = |c: &mut C, bits: u32, val: u32, salt: u32| -> u32 {
              c.u(&Cw::new(F_PA_ARG).a(tag).b(salt), bits, val)
          };
          use Unit::*;
          let nu = match tag {
              0 => { let (w, s, ce, un_, p1, fm) = if let Osc { wave, semi, cents, unison, p1, fm } = u
                          { (wave as u32, semi as i32, cents as i32, unison as u32, p1 as u32, fm as u32) }
                          else { (0, 0, 0, 1, 0, 0) };
                     Osc { wave: Wave::from_u8(arg(c, 3, w, 0) as u8),
                           semi: c.i(&Cw::new(F_PA_ARG).a(tag).b(1), 6, s) as i8,
                           cents: c.i(&Cw::new(F_PA_ARG).a(tag).b(2), 6, ce) as i8,
                           unison: arg(c, 2, un_.saturating_sub(1), 3) as u8 + 1,
                           p1: arg(c, 7, p1, 4) as u8, fm: arg(c, 7, fm, 5) as u8 } }
              1 => { let (a, d, s, r) = if let Env { a, d, s, r } = u
                          { (a as u32, d as u32, s as u32, r as u32) } else { (0, 6, 8, 4) };
                     Env { a: arg(c, 4, a, 0) as u8, d: arg(c, 4, d, 1) as u8,
                           s: arg(c, 4, s, 2) as u8, r: arg(c, 4, r, 3) as u8 } }
              2 => { let (r, s, d) = if let Lfo { rate, shape, delay } = u
                          { (rate as u32, shape as u32, delay as u32) } else { (4, 0, 0) };
                     Lfo { rate: arg(c, 5, r, 0) as u8, shape: arg(c, 2, s, 1) as u8,
                           delay: arg(c, 4, d, 2) as u8 } }
              3 => Const(arg(c, 8, if let Const(x) = u { x as u32 } else { 0 }, 0) as u8),
              4 => Mul, 5 => Add, 6 => Sub, 7 => Neg,
              8 => { let (cu, q, m, e, k) = if let Svf { cut, q, mode, env_amt, key_track } = u
                          { (cut as u32, q as u32, mode as u32, env_amt as i32, key_track as u32) }
                          else { (40, 4, 0, 0, 0) };
                     Svf { cut: arg(c, 6, cu, 0) as u8, q: arg(c, 4, q, 1) as u8,
                           mode: arg(c, 2, m, 2) as u8,
                           env_amt: c.i(&Cw::new(F_PA_ARG).a(tag).b(3), 8, e) as i8,
                           key_track: arg(c, 4, k, 4) as u8 } }
              9 => { let (k, d) = if let Dist { kind, drive } = u { (kind as u32, drive as u32) } else { (0, 4) };
                     Dist { kind: arg(c, 2, k, 0) as u8, drive: arg(c, 4, d, 1) as u8 } }
              10 => { let (b, r) = if let Crush { bits, rate } = u { (bits as u32, rate as u32) } else { (8, 0) };
                      Crush { bits: arg(c, 4, b, 0) as u8, rate: arg(c, 4, r, 1) as u8 } }
              11 => Ring, 12 => Dup, 13 => Swap,
              14 => { let (p_, a) = if let Send { port, amount } = u { (port as u32, amount as i32) } else { (0, 0) };
                      Send { port: arg(c, 3, p_, 0) as u8,
                             amount: c.i(&Cw::new(F_PA_ARG).a(tag).b(1), 8, a) as i8 } }
              15 => Recv { port: arg(c, 3, if let Recv { port } = u { port as u32 } else { 0 }, 0) as u8 },
              _ => Out { gain: arg(c, 4, if let Out { gain } = u { gain as u32 } else { 12 }, 0) as u8 },
          };
          units.push(nu);
      }
      let poly = c.u(&Cw::new(F_PA_POLY).a(i as u32), 4, p.poly.saturating_sub(1) as u32) as u8 + 1;
      let glide = c.u(&Cw::new(F_PA_GLIDE).a(i as u32), 5, p.glide as u32) as u8;
      let drum = c.flag(&Cw::new(F_PA_DRUM).a(i as u32), p.drumkit);
      if !c.is_encoding() { v.push(Patch { units, poly, glide, drumkit: drum }); }
  }
}

fn code_tracks<C: Coder>(c: &mut C, s: &mut Song) {
  let n = c.len(&Cw::new(F_TR_N), s.tracks.len()).min(qrm_core::MAX_TRACKS);
  if !c.is_encoding() { s.tracks = Vec::with_capacity(n); }
  let nn = s.nodes.len().max(1) as u32;
  let nb = (32 - (nn - 1).leading_zeros()).max(1);
  let np = s.patches.len().max(1) as u32;
  let pb = (32 - (np - 1).leading_zeros()).max(1);
  for i in 0..n {
      let t = if c.is_encoding() { s.tracks[i].clone() } else {
          Track { role: 5, patch: 0, root: 0, gain: 10, pan: 0, send: 0, start_bar: 0, mute_mask: 0 } };
      let role = c.u(&Cw::new(F_TR_ROLE).a(i as u32), 4, t.role as u32) as u8;
      let patch = c.u(&Cw::new(F_TR_PATCH).a(role as u32), pb, t.patch as u32).min(np - 1) as u8;
      let root = c.u(&Cw::new(F_TR_ROOT).a(role as u32).b(i as u32), nb, t.root as u32).min(nn - 1) as u16;
      let gain = c.u(&Cw::new(F_TR_GAIN).a(role as u32), 4, t.gain as u32) as u8;
      let pan = c.i(&Cw::new(F_TR_PAN).a(role as u32), 4, t.pan as i32) as i8;
      let send = c.u(&Cw::new(F_TR_SEND).a(role as u32), 3, t.send as u32) as u8;
      let start = c.ue(&Cw::new(F_TR_START).a(role as u32), t.start_bar as u32).min(4095) as u16;
      let mute = c.u(&Cw::new(F_TR_MUTE).a(role as u32), 32, t.mute_mask);
      if !c.is_encoding() {
          s.tracks.push(Track { role, patch, root, gain, pan, send, start_bar: start, mute_mask: mute });
      }
  }
}

/// The single normative traversal of the whole song, split into independently
/// stop-pable stages so `qrm inspect` can attribute bytes to sections.
///
/// Stage order is a correctness requirement, not a convenience: pool *counts*
/// are coded before the cells (so cell references are decodable), and the
/// cells are coded before the pool *contents* (so the role hints used by the
/// pool coders are derivable identically on both sides). Codes pools after
/// cells would make the encoder and decoder disagree.
fn code_song<C: Coder>(c: &mut C, s: &mut Song) -> Result<()> {
  code_song_prefix(c, s, 8)
}

/// Run the first `n` stages (0..=n). Stage 8 = everything.
fn code_song_prefix<C: Coder>(c: &mut C, s: &mut Song, n: usize) -> Result<()> {
  code_header(c, s)?;                 // stage 0
  if n == 0 { return Ok(()); }
  code_chords(c, &mut s.header.chords);   // stage 1
  if n == 1 { return Ok(()); }
  code_pool_counts(c, s);             // stage 2
  code_cells(c, s);
  if n == 2 { return Ok(()); }
  let roles = pool_roles(s, |cl| cl.rhythm);
  code_rhythms(c, &mut s.rhythms, &roles);                             // stage 3
  if n == 3 { return Ok(()); }
  let proles = pool_roles(s, |cl| cl.pitch);
  let mut st = St::default();
  code_pitches(c, &mut s.pitches, &proles, &mut st);                   // stage 4
  if n == 4 { return Ok(()); }
  let aroles = pool_roles(s, |cl| cl.artic);
  code_artics(c, &mut s.artics, &aroles);                              // stage 5
  if n == 5 { return Ok(()); }
  code_nodes(c, s);                   // stage 6
  if n == 6 { return Ok(()); }
  code_patches(c, &mut s.patches);    // stage 7
  if n == 7 { return Ok(()); }
  code_tracks(c, s);                  // stage 8
  Ok(())
}

/// Stage 0: header, master bus.
fn code_header<C: Coder>(c: &mut C, s: &mut Song) -> Result<()> {
  let v = c.u(&Cw::new(F_VERSION), 4, FORMAT_VERSION as u32) as u8;
  if v != FORMAT_VERSION { return Err(QrmError::UnsupportedVersion(v)); }

  let h = &mut s.header;
  h.profile = c.u(&Cw::new(F_PROFILE), 3, h.profile as u32) as u8;
  h.bpm = c.u(&Cw::new(F_BPM), 8, (h.bpm.clamp(40, 295) - 40) as u32) as u16 + 40;
  h.meter_num = c.u(&Cw::new(F_METER_N), 4, h.meter_num.saturating_sub(1) as u32) as u8 + 1;
  h.meter_den = 1 << c.u(&Cw::new(F_METER_D), 2, h.meter_den.trailing_zeros()) ;
  h.grid_div = c.u(&Cw::new(F_GRID), 3, h.grid_div as u32) as u8;
  code_key(c, &mut h.key);
  h.swing = c.u(&Cw::new(F_SWING), 4, h.swing as u32) as u8;
  let any_groove = c.flag(&Cw::new(F_GROOVE).a(99), h.groove.iter().any(|g| *g != 0));
  if any_groove {
      for i in 0..16 {
          h.groove[i] = c.i(&Cw::new(F_GROOVE).a(i as u32), 5, h.groove[i] as i32) as i8;
      }
  } else { h.groove = [0; 16]; }
  h.bars = c.ue(&Cw::new(F_BARS), h.bars as u32).min(4095) as u16;

  let tn = c.len(&Cw::new(F_TEMPO_N), h.tempo_curve.len()).min(64);
  if !c.is_encoding() { h.tempo_curve = Vec::with_capacity(tn); }
  let mut pb_ = 0u32;
  for i in 0..tn {
      let (b, d) = h.tempo_curve.get(i).copied().unwrap_or((0, 0));
      let bd = c.ue(&Cw::new(F_TEMPO_BAR), (b as u32).saturating_sub(pb_));
      pb_ += bd;
      let dd = c.i(&Cw::new(F_TEMPO_D), 6, d as i32) as i8;
      if !c.is_encoding() { h.tempo_curve.push((pb_.min(4095) as u16, dd)); }
  }
  code_master(c, &mut h.master);
  Ok(())
}

/// Stage 2a: pool counts only. This runs *before* the cells so that the cells'
/// references are decodable; the pool contents follow in stages 3-5.
fn code_pool_counts<C: Coder>(c: &mut C, s: &mut Song) {
  let n = c.len(&Cw::new(F_RH_N), s.rhythms.len()).min(qrm_core::MAX_POOL);
  if !c.is_encoding() { s.rhythms = vec![Rhythm::default(); n]; }
  let n = c.len(&Cw::new(F_PS_N), s.pitches.len()).min(qrm_core::MAX_POOL);
  if !c.is_encoding() { s.pitches = vec![PitchSeq::default(); n]; }
  let n = c.len(&Cw::new(F_AR_N), s.artics.len()).min(qrm_core::MAX_POOL);
  if !c.is_encoding() { s.artics = vec![Artic::default(); n]; }
}

/// Role hint per pool entry, derived from the first cell that references it.
/// Both sides can compute this because the cells are decoded before the pools.
fn pool_roles(s: &Song, field: fn(&Cell) -> u16) -> Vec<u8> {
  let mut r = vec![5u8; 512];
  for cl in &s.cells {
      let idx = field(cl) as usize;
      if idx < r.len() { r[idx] = cl.role; }
  }
  r
}

// ------------------------------------------------------------- API ---------

pub fn encode_song(song: &Song, priors: PriorSet, radix: Radix) -> Result<Container> {
  song.validate()?;
  let mut s = song.clone();
  let mut e = EncCoder::new(priors);
  code_song(&mut e, &mut s)?;
  let bits = e.finish();
  let nbits = bits.len();
  let digits = Transport::pack(&bits, radix.value());
  Ok(Container { radix, digits, nbits })
}

pub fn decode_bits(cont: &Container, priors: PriorSet) -> Result<Song> {
  let bits = Transport::unpack(&cont.digits, cont.radix.value(), Some(cont.nbits));
  let mut s = Song::default();
  let mut d = DecCoder::new(priors, &bits);
  code_song(&mut d, &mut s)?;
  if d.overrun() { return Err(QrmError::Truncated); }
  s.validate()?;
  Ok(s)
}

/// Estimated encoded bit count of the payload (model cost + coder flush).
/// The cost model sums exact `-log2 p` per bit, so this matches the real
/// arithmetic coder's output to within a few bits.
fn measure_bits(song: &Song, priors: PriorSet) -> f64 {
  let mut s = song.clone();
  let mut c = CostCoder::new(priors);
  let _ = code_song(&mut c, &mut s);
  c.mbits as f64 / 1000.0 + 48.0   // flush: termination bit + 32-bit register
}

/// Convert a payload bit count into the `.qrm` file size: 11 bytes of framing
/// plus the transport digits.
pub fn file_size_for_bits(bits: f64, radix: Radix) -> f64 {
  let digits = match radix {
    Radix::Byte => (bits / 8.0).ceil(),
    Radix::An45 => {
      let l2 = qrm_cm::transport::log2_q16(45) as f64 / 65536.0;
      (bits / l2).ceil() + 1.0
    }
    Radix::B62 => {
      let l2 = qrm_cm::transport::log2_q16(62) as f64 / 65536.0;
      (bits / l2).ceil() + 1.0
    }
  };
  11.0 + digits
}

/// Exact rate in bytes of the serialised `.qrm` file (framing + digits) without
/// producing output. This is the function the RDO loop calls to decide whether
/// a candidate fits the budget, so the budget is measured in the same units as
/// the final file.
pub fn measure_song(song: &Song, priors: PriorSet, radix: Radix) -> f64 {
  file_size_for_bits(measure_bits(song, priors), radix)
}

/// Per-section rate breakdown, for `qrm inspect`.
pub fn measure_sections(song: &Song, priors: PriorSet) -> Vec<(&'static str, f64)> {
  let mk = |n: usize| -> f64 {
      let mut s = song.clone();
      let mut c = CostCoder::new(priors.clone());
      let _ = code_song_prefix(&mut c, &mut s, n);
      c.mbits as f64 / 8000.0
  };
  let names = ["header", "chords", "pool-counts+cells", "rhythms", "pitches",
               "artics", "nodes", "patches", "tracks"];
  let mut out = Vec::new();
  let mut acc = 0.0;
  for (i, name) in names.iter().enumerate() {
      let t = mk(i);
      out.push((*name, (t - acc).max(0.0)));
      acc = t;
  }
  out
}
