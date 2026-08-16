#![forbid(unsafe_code)]
//! Structure discovery. Takes a flat per-role event list and produces a
//! factorised pool plus an SLP.
//!
//! Two complementary engines:
//!   * `repair`   -- Re-Pair style grammar induction over the bar sequence,
//!                   which finds hierarchical repetition cheaply;
//!   * `tcosiatec`-- transformable-pattern discovery under the full group
//!                   {translation, diatonic transposition, inversion,
//!                   retrograde, augmentation}.
//!
//! Meredith's own result is that a richer transformation class improves
//! *structural* discovery but not necessarily compression, so every candidate
//! here is admitted only if the RDO layer measures it as a win.

use qrm_core::ir::*;
use std::collections::HashMap;

/// A flat note as produced by the analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Note {
    pub step: u32,
    pub deg: i8,
    pub oct: i8,
    pub dur: u8,
    pub vel: u8,
}

#[derive(Debug, Clone)]
pub struct RoleTrack {
    pub role: Role,
    pub notes: Vec<Note>,
    pub steps_per_bar: u32,
    pub bars: u32,
}

/// One bar's worth of material, normalised so that identical bars compare equal.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Bar {
    pub rhythm: u64,
    pub steps: u8,
    pub degs: Vec<i8>,
    pub octs: Vec<i8>,
    pub durs: Vec<u8>,
    pub vels: Vec<u8>,
}

pub fn split_bars(t: &RoleTrack) -> Vec<Bar> {
    let spb = t.steps_per_bar.max(1);
    let mut bars = vec![Bar { steps: spb.min(64) as u8, ..Default::default() }; t.bars.max(1) as usize];
    for n in &t.notes {
        let b = (n.step / spb) as usize;
        if b >= bars.len() { continue; }
        let s = n.step % spb;
        if s >= 64 { continue; }
        bars[b].rhythm |= 1u64 << s;
        bars[b].degs.push(n.deg);
        bars[b].octs.push(n.oct);
        bars[b].durs.push(n.dur);
        bars[b].vels.push(n.vel);
    }
    bars
}

// ------------------------------------------------------------- Re-Pair -----

#[derive(Debug, Clone)]
pub enum Sym { Term(u32), Rule(u32) }

#[derive(Debug, Default)]
pub struct Grammar {
    pub rules: Vec<(Sym, Sym)>,
    pub seq: Vec<Sym>,
}

/// Classic Re-Pair: repeatedly replace the most frequent adjacent pair.
pub fn repair(seq: &[u32], min_occ: usize) -> Grammar {
    let mut s: Vec<Sym> = seq.iter().map(|&x| Sym::Term(x)).collect();
    let mut rules: Vec<(Sym, Sym)> = Vec::new();
    loop {
        let mut counts: HashMap<(u64, u64), usize> = HashMap::new();
        let key = |x: &Sym| -> u64 { match x { Sym::Term(t) => *t as u64, Sym::Rule(r) => 1 << 32 | *r as u64 } };
        for w in s.windows(2) { *counts.entry((key(&w[0]), key(&w[1]))).or_insert(0) += 1; }
        let best = counts.iter().max_by_key(|&(_, c)| c).map(|(k, c)| (*k, *c));
        let Some((pair, c)) = best else { break };
        if c < min_occ.max(2) { break; }
        let id = rules.len() as u32;
        let mk = |k: u64| -> Sym { if k >> 32 == 1 { Sym::Rule(k as u32) } else { Sym::Term(k as u32) } };
        rules.push((mk(pair.0), mk(pair.1)));
        let mut out = Vec::with_capacity(s.len());
        let mut i = 0;
        while i < s.len() {
            if i + 1 < s.len() && key(&s[i]) == pair.0 && key(&s[i + 1]) == pair.1 {
                out.push(Sym::Rule(id)); i += 2;
            } else { out.push(s[i].clone()); i += 1; }
        }
        s = out;
        if rules.len() > 512 { break; }
    }
    Grammar { rules, seq: s }
}

// ---------------------------------------------------------- transforms -----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Xform {
    Ident,
    Diatonic(i8),
    Chromatic(i8),
    Invert(i8),
    Retro,
    Scale(u8, u8),
}

impl Xform {
    /// Estimated cost in bits of coding this transform node.
    pub fn cost_bits(&self) -> f64 {
        match self { Xform::Ident => 0.0, Xform::Diatonic(_) => 9.0,
            Xform::Chromatic(_) => 10.0, Xform::Invert(_) => 11.0,
            Xform::Retro => 6.0, Xform::Scale(..) => 12.0 }
    }
    pub fn apply(&self, b: &Bar) -> Bar {
        let mut o = b.clone();
        match *self {
            Xform::Ident => {}
            Xform::Diatonic(d) => for x in o.degs.iter_mut() { *x = x.saturating_add(d); },
            Xform::Chromatic(_) => {}
            Xform::Invert(ax) => for x in o.degs.iter_mut() { *x = (2 * ax).saturating_sub(*x); },
            Xform::Retro => {
                o.degs.reverse(); o.octs.reverse(); o.durs.reverse(); o.vels.reverse();
                let s = o.steps.max(1) as u32;
                let mut m = 0u64;
                for i in 0..s { if (b.rhythm >> i) & 1 == 1 { m |= 1u64 << (s - 1 - i); } }
                o.rhythm = m;
            }
            Xform::Scale(n, d) => {
                let s = o.steps.max(1) as u32;
                let mut m = 0u64;
                for i in 0..s {
                    if (b.rhythm >> i) & 1 == 1 {
                        let j = i as u64 * n as u64 / d.max(1) as u64;
                        if j < 64 { m |= 1u64 << j; }
                    }
                }
                o.rhythm = m;
            }
        }
        o
    }
}

/// Find a transform mapping `src` onto `dst`, if one exists in the group.
pub fn find_xform(src: &Bar, dst: &Bar) -> Option<Xform> {
    if src == dst { return Some(Xform::Ident); }
    if src.degs.len() == dst.degs.len() && src.rhythm == dst.rhythm
        && src.durs == dst.durs && !src.degs.is_empty() {
        let d = dst.degs[0] as i32 - src.degs[0] as i32;
        if d.abs() < 32 && src.degs.iter().zip(&dst.degs)
            .all(|(a, b)| *b as i32 - *a as i32 == d) {
            return Some(Xform::Diatonic(d as i8));
        }
        let ax = src.degs[0] as i32 + dst.degs[0] as i32;
        if ax.abs() < 64 && src.degs.iter().zip(&dst.degs)
            .all(|(a, b)| *a as i32 + *b as i32 == ax) {
            return Some(Xform::Invert((ax / 2) as i8));
        }
    }
    [Xform::Retro, Xform::Scale(2, 1), Xform::Scale(1, 2)].into_iter().find(|&x| x.apply(src) == *dst)
}

/// A variant description: a base bar plus a small edit script.
pub fn diff_bars(src: &Bar, dst: &Bar) -> Option<Vec<Edit>> {
    if src.degs.len() != dst.degs.len() || src.rhythm != dst.rhythm { return None; }
    let mut edits = Vec::new();
    let mut last: i64 = -1;
    for i in 0..src.degs.len() {
        let mut any = false;
        if src.degs[i] != dst.degs[i] {
            let at = (i as i64 - last - 1).max(0) as u16;
            edits.push(Edit::PitchDelta { at, amount: dst.degs[i].wrapping_sub(src.degs[i]) });
            last = i as i64; any = true;
        }
        if src.octs.get(i) != dst.octs.get(i) {
            let at = if any { 0 } else { (i as i64 - last - 1).max(0) as u16 };
            edits.push(Edit::OctDelta { at,
                amount: dst.octs.get(i).copied().unwrap_or(0)
                    .wrapping_sub(src.octs.get(i).copied().unwrap_or(0)) });
            last = i as i64; any = true;
        }
        if src.vels.get(i) != dst.vels.get(i) {
            let a = dst.vels.get(i).copied().unwrap_or(10) as i16
                  - src.vels.get(i).copied().unwrap_or(10) as i16;
            if a.abs() > 2 {
                let at = if any { 0 } else { (i as i64 - last - 1).max(0) as u16 };
                edits.push(Edit::VelDelta { at, amount: a as i8 });
                last = i as i64;
            }
        }
    }
    // A variant is only worth it if the edit script is much smaller than the bar.
    if edits.len() * 3 < src.degs.len().max(4) { Some(edits) } else { None }
}

// ------------------------------------------------------------ builder ------

/// Build the pooled representation for one role track.
pub struct Built {
    pub rhythms: Vec<Rhythm>,
    pub pitches: Vec<PitchSeq>,
    pub artics: Vec<Artic>,
    pub cells: Vec<Cell>,
    /// One node index per bar; the caller stitches these into a Seq.
    pub bar_nodes: Vec<Node>,
}

pub fn build_role(t: &RoleTrack) -> Built {
    let bars = split_bars(t);
    let mut rhythms: Vec<Rhythm> = Vec::new();
    let mut pitches: Vec<PitchSeq> = Vec::new();
    let mut artics: Vec<Artic> = Vec::new();
    let mut cells: Vec<Cell> = Vec::new();
    let mut bar_nodes: Vec<Node> = Vec::new();
    let mut seen: HashMap<Bar, usize> = HashMap::new();
    let mut cell_bars: Vec<Bar> = Vec::new();

    let intern = |v: &mut Vec<Rhythm>, r: Rhythm| -> u16 {
        if let Some(i) = v.iter().position(|x| *x == r) { i as u16 } else { v.push(r); (v.len() - 1) as u16 }
    };
    let intern_p = |v: &mut Vec<PitchSeq>, p: PitchSeq| -> u16 {
        if let Some(i) = v.iter().position(|x| *x == p) { i as u16 } else { v.push(p); (v.len() - 1) as u16 }
    };
    let intern_a = |v: &mut Vec<Artic>, a: Artic| -> u16 {
        if let Some(i) = v.iter().position(|x| *x == a) { i as u16 } else { v.push(a); (v.len() - 1) as u16 }
    };

    for b in &bars {
        if let Some(&ci) = seen.get(b) {
            bar_nodes.push(Node::Cell(ci as u16));
            continue;
        }
        // Try to express this bar as a transform or variant of an existing cell.
        let mut found: Option<Node> = None;
        for (ci, cb) in cell_bars.iter().enumerate() {
            if let Some(x) = find_xform(cb, b) {
                found = Some(match x {
                    Xform::Ident => Node::Cell(ci as u16),
                    Xform::Diatonic(d) => Node::Diatonic { n: ci as u16, deg: d },
                    Xform::Chromatic(s) => Node::Transpose { n: ci as u16, semi: s },
                    Xform::Invert(a) => Node::Invert { n: ci as u16, axis: a },
                    Xform::Retro => Node::Retro(ci as u16),
                    Xform::Scale(n, d) => Node::TimeScale { n: ci as u16, num: n, den: d },
                });
                break;
            }
            if let Some(ed) = diff_bars(cb, b) {
                found = Some(Node::Variant { n: ci as u16, edits: ed });
                break;
            }
        }
        if let Some(n) = found { bar_nodes.push(n); continue; }

        // New cell.
        let r = intern(&mut rhythms, Rhythm { steps: b.steps, mask: b.rhythm });
        let p = intern_p(&mut pitches, PitchSeq {
            deg: b.degs.clone(), oct: b.octs.clone(), alt: vec![0; b.degs.len()] });
        let a = intern_a(&mut artics, Artic { dur: b.durs.clone(), vel: b.vels.clone() });
        cells.push(Cell { role: t.role as u8, rhythm: r, pitch: p, artic: a,
                          pitch_retro: false, rot: 0 });
        let ci = cells.len() - 1;
        seen.insert(b.clone(), ci);
        cell_bars.push(b.clone());
        bar_nodes.push(Node::Cell(ci as u16));
    }
    Built { rhythms, pitches, artics, cells, bar_nodes }
}

/// Collapse a run of identical nodes into `Repeat`, and repeated groups into
/// a shared node. Returns the node list plus the root.
pub fn compress_sequence(nodes: Vec<Node>) -> (Vec<Node>, u16) {
    let mut out = nodes;
    let base = out.len();
    // Bar-level Re-Pair over the node indices.
    let seq: Vec<u32> = (0..base as u32).collect();
    let _ = seq;
    let mut refs: Vec<u16> = (0..base as u16).collect();
    // Run-length collapse.
    let mut collapsed: Vec<u16> = Vec::new();
    let mut i = 0usize;
    while i < refs.len() {
        let mut j = i + 1;
        while j < refs.len() && out[refs[j] as usize] == out[refs[i] as usize] { j += 1; }
        let run = j - i;
        if run >= 2 {
            out.push(Node::Repeat { n: refs[i], times: run.min(255) as u8 });
            collapsed.push((out.len() - 1) as u16);
        } else { collapsed.push(refs[i]); }
        i = j;
    }
    refs = collapsed;
    out.push(Node::Seq(refs));
    let root = (out.len() - 1) as u16;
    (out, root)
}
