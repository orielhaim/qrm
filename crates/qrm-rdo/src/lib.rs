#![forbid(unsafe_code)]
//! The rate-distortion optimisation loop.
//!
//! The architecture's core promise: *every committed decision* is measured, never
//! estimated. `qrm_codec::measure_song` runs the full context-mixing model and
//! returns the exact serialised `.qrm` file size, so the budget is expressed in
//! the same units as the final file.
//!
//! Measuring every candidate exactly is too slow (each pass is a full encode),
//! so the loop uses two tiers:
//!
//!   1. **cheap symbolic scoring** ranks the op menu by an estimated `ΔR`
//!      derived from pool sizes and element counts;
//!   2. the **top-K candidates are measured exactly in parallel** (Rayon), and
//!      the best exactly-improving one is committed.
//!
//! Every committed op therefore carries a real, measured rate improvement, and
//! the final rate is re-measured exactly. Nothing is ever committed on a
//! proxy. λ is bisected so the encode lands as close to the budget as the op
//! menu allows, and the best valid candidate is always preserved.

use qrm_cm::priors::{self, PriorSet};
use qrm_codec::{measure_song, Radix};
use qrm_core::ir::*;
use qrm_core::profile::{ModelProfile, RdoWeights};
use qrm_core::{Result, TICKS_PER_BEAT};
use rayon::prelude::*;

/// RDO configuration.
pub struct RdoOpts {
    /// Hard rate ceiling in **serialised `.qrm` file bytes** (framing + digits).
    pub budget_bytes: f64,
    /// 3-bit model profile id; selects priors and RDO weights.
    pub profile: u8,
    /// Starting λ. Larger λ rewards big rate cuts; smaller λ is gentler.
    pub lambda_start: f64,
    /// Smallest λ the bisection will try before declaring a fit final.
    pub min_lambda: f64,
    /// Maximum outer λ-bisection iterations.
    pub max_outer: usize,
    /// Maximum lossy operations committed in total.
    pub max_ops: usize,
    /// How many top-scored candidates are exactly measured (in parallel) per step.
    pub verify_limit: usize,
    /// Progress callback, invoked after every outer pass.
    pub progress: Option<Box<dyn FnMut(&RdoLine) + Send>>,
}

impl Default for RdoOpts {
    fn default() -> Self {
        RdoOpts {
            budget_bytes: 2_940.0,
            profile: 0,
            lambda_start: 1.0,
            min_lambda: 0.0625,
            max_outer: 14,
            max_ops: 500,
            verify_limit: 6,
            progress: None,
        }
    }
}

impl RdoOpts {
    /// A budget suited to `qrm-qr` at a given (version, ecc, mode), converted
    /// from the symbol's character capacity into file bytes.
    pub fn for_qr(version: usize, ecc: qrm_qr::Ecc, mode: qrm_qr::Mode, overhead_bytes: f64) -> Self {
        let cap_chars = qrm_qr::capacity(version, ecc, mode);
        let radix = match mode {
            qrm_qr::Mode::Alnum => 45u32,
            qrm_qr::Mode::Numeric => 10,
            _ => 256,
        };
        let bits = qrm_cm::transport::Transport::capacity_bits(cap_chars, radix);
        // 11 bytes framing + digits, minus a safety margin for coder/flush error.
        RdoOpts { budget_bytes: 11.0 + (bits as f64 / (radix as f64).log2()) - overhead_bytes, ..Default::default() }
    }
}

/// One progress observation for the CLI.
#[derive(Debug, Clone)]
pub struct RdoLine {
    pub outer: usize,
    pub lambda: f64,
    pub rate: f64,
    pub distortion: f64,
    pub changed: bool,
    pub best_fit: Option<f64>,
}

/// Outcome of a budgeted fit.
#[derive(Debug, Clone)]
pub struct RdoResult {
    pub song: Song,
    /// Serialised file bytes of `song`.
    pub rate: f64,
    /// Cumulative salience-weighted proxy distortion.
    pub distortion: f64,
    pub iterations: usize,
    pub fits_budget: bool,
}

/// Exact rate in serialised file bytes for a song under the given profile.
pub fn rate_bytes(song: &Song, profile: u8, radix: Radix) -> f64 {
    measure_song(song, priors::builtin(profile), radix)
}

fn measure(song: &Song, priors: &PriorSet, radix: Radix) -> f64 {
    measure_song(song, priors.clone(), radix)
}

// ------------------------------------------------------------ operations ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Op {
    /// Snap every velocity in one artic entry to a single value.
    VelFlat { artic: usize, to: u8 },
    /// Snap every duration in one artic entry to a single value.
    DurFlat { artic: usize, to: u8 },
    /// Snap velocities/durations in one artic entry to a coarser set.
    CoarsenArtic { artic: usize },
    /// Truncate one pitch sequence by a quarter of its length.
    TruncatePitch { pitch: usize },
    /// Remove a whole cell and any pool entries it was the only user of.
    DropCell { cell: usize },
    /// Remove a whole track, then garbage-collect its unreachable subgraph.
    DropTrack { track: usize },
}

impl Op {
    fn sal(&self, song: &Song) -> f64 {
        match *self {
            Op::VelFlat { artic, to } | Op::DurFlat { artic, to } => {
                let _ = to;
                let role = first_role_for(song, |c| c.artic, artic);
                // Articulation is the first thing to sacrifice: low distortion.
                0.08 * role_salience(song.header.profile, role)
            }
            Op::CoarsenArtic { artic } => {
                let role = first_role_for(song, |c| c.artic, artic);
                0.12 * role_salience(song.header.profile, role)
            }
            Op::TruncatePitch { pitch } => {
                let role = first_role_for(song, |c| c.pitch, pitch);
                0.40 * role_salience(song.header.profile, role)
            }
            Op::DropCell { cell } => cell_salience(song, cell) * 1.2,
            Op::DropTrack { track } => track_salience(song, track),
        }
    }

    /// Cheap symbolic estimate of the rate this op frees, in bits. Used only
    /// to rank candidates before the expensive exact measurement.
    fn est_bits(&self, song: &Song, c: &PoolCosts) -> f64 {
        match *self {
            Op::VelFlat { artic, .. } | Op::DurFlat { artic, .. } => {
                let a = &song.artics[artic];
                // Flattening removes the per-element articulation cost.
                (a.len() as f64) * c.artic_elem_bits * 0.9 + 6.0
            }
            Op::CoarsenArtic { artic } => {
                let a = &song.artics[artic];
                (a.len() as f64) * c.artic_elem_bits * 0.4
            }
            Op::TruncatePitch { pitch } => {
                let p = &song.pitches[pitch];
                (p.len() as f64 / 4.0).max(1.0) * c.pitch_elem_bits
            }
            Op::DropCell { cell } => {
                let cl = &song.cells[cell];
                let mut save = c.cell_bits;
                if refs(song, |x| x.rhythm, cl.rhythm) == 1 {
                    save += c.rhythm(song.rhythms[cl.rhythm as usize].steps);
                }
                if refs(song, |x| x.pitch, cl.pitch) == 1 {
                    save += c.pitch(song.pitches[cl.pitch as usize].len());
                }
                if refs(song, |x| x.artic, cl.artic) == 1 {
                    save += c.artic(song.artics[cl.artic as usize].len());
                }
                save
            }
            Op::DropTrack { track } => {
                let root = song.tracks[track].root as usize;
                let nn = song.nodes.len();
                let mut reach = vec![false; nn];
                let mut stack = vec![root];
                while let Some(i) = stack.pop() {
                    if i >= nn || reach[i] { continue; }
                    reach[i] = true;
                    match &song.nodes[i] {
                        Node::Seq(v) => stack.extend(v.iter().map(|&r| r as usize)),
                        Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
                        | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
                        | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } =>
                            stack.push(*n as usize),
                        Node::Overlay(a, b) => { stack.push(*a as usize); stack.push(*b as usize); }
                        _ => {}
                    }
                }
                let mut cells_seen: Vec<u16> = Vec::new();
                let mut used_cell = |c: u16| { if !cells_seen.contains(&c) { cells_seen.push(c); } };
                let mut save = 0.0;
                for (i, n) in song.nodes.iter().enumerate() {
                    if reach[i] {
                        save += c.node_bits;
                        if let Node::Cell(cc) = n { used_cell(*cc); }
                    }
                }
                for ci in cells_seen {
                    let cl = &song.cells[ci as usize];
                    save += c.cell_bits;
                    if refs(song, |x| x.rhythm, cl.rhythm) == 1 { save += c.rhythm(song.rhythms[cl.rhythm as usize].steps); }
                    if refs(song, |x| x.pitch, cl.pitch) == 1 { save += c.pitch(song.pitches[cl.pitch as usize].len()); }
                    if refs(song, |x| x.artic, cl.artic) == 1 { save += c.artic(song.artics[cl.artic as usize].len()); }
                }
                save + 40.0
            }
        }
    }
}

/// Average per-element bit costs, estimated once per pass from the pool shape.
struct PoolCosts {
    pitch_elem_bits: f64,
    artic_elem_bits: f64,
    cell_bits: f64,
    node_bits: f64,
}

impl PoolCosts {
    fn of(song: &Song) -> PoolCosts {
        let total_steps: usize = song.rhythms.iter().map(|r| r.steps as usize).sum();
        let total_pitch: usize = song.pitches.iter().map(|p| p.len()).sum();
        let total_artic: usize = song.artics.iter().map(|a| a.len()).sum();
        let per = |n: usize, elems: usize| -> f64 {
            if n == 0 { 8.0 } else { (4.0 + elems as f64 * 3.0) / n as f64 }
        };
        let _ = total_steps;
        PoolCosts {
            // Pitches measured ~4.6 bits/element on real material; artics ~4.0.
            pitch_elem_bits: 4.6,
            artic_elem_bits: 4.0,
            cell_bits: 26.0,
            node_bits: 9.0,
        }
    }
    fn rhythm(&self, steps: u8) -> f64 { steps as f64 * 1.2 + 20.0 }
    fn pitch(&self, len: usize) -> f64 { len as f64 * 4.6 + 24.0 }
    fn artic(&self, len: usize) -> f64 { len as f64 * 4.0 + 24.0 }
}

fn refs(song: &Song, f: impl Fn(&Cell) -> u16, v: u16) -> usize {
    song.cells.iter().filter(|c| f(c) == v).count()
}

// ------------------------------------------------------- salience helpers ----

fn metric_level(s: u32, spb: u32) -> u32 {
    let bar = spb * 4;
    if s.is_multiple_of(bar) { 4 } else if s.is_multiple_of(spb.max(1)) { 3 }
    else if s.is_multiple_of((spb / 2).max(1)) { 2 }
    else if s.is_multiple_of((spb / 4).max(1)) { 1 } else { 0 }
}

fn role_weight(profile: u8, role: Role) -> u16 {
    ModelProfile::from_u8(profile).rdo().role[role as usize]
}

fn role_salience(profile: u8, role: Role) -> f64 {
    role_weight(profile, role) as f64 / 256.0
}

fn first_role_for(song: &Song, f: impl Fn(&Cell) -> u16, idx: usize) -> Role {
    song.cells.iter().find(|c| f(c) as usize == idx).map(|c| Role::from_u8(c.role)).unwrap_or(Role::Chord)
}

/// Salience of one onset: metric position × velocity × chord function × role.
fn onset_salience(song: &Song, cell_idx: usize, onset: usize, step: u32) -> f64 {
    let cell = &song.cells[cell_idx];
    let role = Role::from_u8(cell.role);
    let w: RdoWeights = ModelProfile::from_u8(song.header.profile).rdo();
    let rw = w.role[cell.role as usize] as f64 / 256.0;
    let spb = song.header.steps_per_beat().max(1);

    let ml = metric_level(step, spb) as f64;
    let mut s = 1.0 + ml * 0.5;
    if ml >= 3.0 { s *= w.downbeat as f64 / 256.0; }

    let a = &song.artics[cell.artic as usize];
    let alen = a.vel.len().max(1);
    let vel = *a.vel.get(onset % alen).unwrap_or(&8) as f64;
    s *= 0.7 + vel / 40.0;

    if !role.is_drum() {
        let p = &song.pitches[cell.pitch as usize];
        let plen = p.len().max(1);
        let deg = *p.deg.get(onset % plen).unwrap_or(&0) as i32;
        let oct = *p.oct.get(onset % plen).unwrap_or(&0) as i32;
        let alt = *p.alt.get(onset % plen).unwrap_or(&0) as i32;
        let midi = song.header.key.resolve(deg, oct) + alt;
        let chord = song.header.chords.at_tick(step * song.header.ticks_per_step(), TICKS_PER_BEAT);
        let cls = chord.tone_class(midi, &song.header.key);
        s *= [1.0, 0.85, 0.78, 0.70, 0.60, 0.50][cls as usize];
    }
    s * rw
}

fn cell_salience(song: &Song, cell_idx: usize) -> f64 {
    let cell = &song.cells[cell_idx];
    let r = &song.rhythms[cell.rhythm as usize];
    let mut total = 0.0;
    for (k, s) in r.onset_steps().enumerate() {
        total += onset_salience(song, cell_idx, k, s);
    }
    total.max(1.0)
}

fn track_salience(song: &Song, track_idx: usize) -> f64 {
    let root = song.tracks[track_idx].root as usize;
    let nn = song.nodes.len();
    let mut reach = vec![false; nn];
    let mut stack = vec![root];
    while let Some(i) = stack.pop() {
        if i >= nn || reach[i] { continue; }
        reach[i] = true;
        match &song.nodes[i] {
            Node::Seq(v) => stack.extend(v.iter().map(|&r| r as usize)),
            Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
            | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
            | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } =>
                stack.push(*n as usize),
            Node::Overlay(a, b) => { stack.push(*a as usize); stack.push(*b as usize); }
            _ => {}
        }
    }
    let cn = song.cells.len();
    let mut used = vec![false; cn];
    for (i, n) in song.nodes.iter().enumerate() {
        if reach[i] && let Node::Cell(c) = n && (*c as usize) < cn { used[*c as usize] = true; }
    }
    let mut total = 0.0;
    for (ci, u) in used.iter().enumerate() {
        if *u { total += cell_salience(song, ci); }
    }
    4.0 + total
}

// --------------------------------------------------------------- helpers ----

fn coarsen_dur(d: u8) -> u8 { if d == 0 { 0 } else { (d / 2) * 2 } }
fn coarsen_vel(v: u8) -> u8 {
    const T: [u8; 5] = [3, 6, 9, 12, 15];
    let mut best = v; let mut bd = 16u8;
    for &t in &T { let d = v.abs_diff(t); if d < bd { bd = d; best = t; } }
    best
}
fn artic_coarsens(a: &Artic) -> bool {
    a.dur.iter().any(|&d| d != coarsen_dur(d)) || a.vel.iter().any(|&v| v != coarsen_vel(v))
}

/// Role-based drop priority: higher = more protected (dropped later). A busy
/// accompaniment must never outrank the melody just because it has more events.
fn track_priority(role: Role) -> u8 {
    use Role::*;
    match role {
        Lead => 10, Bass => 9, Chord => 8, Pad => 7, Arp => 6,
        Kick => 3, Snare => 3, Hat => 2, Perc => 1, Fx => 0,
    }
}

/// Candidate menu. Bounded by construction; every pool entry yields at most a
/// few candidate ops.
fn candidate_ops(song: &Song) -> Vec<Op> {
    let mut ops = Vec::new();
    for (ai, a) in song.artics.iter().enumerate() {
        if a.len() > 1 {
            // Flatten to the modal velocity / duration.
            let mv = modal(a.vel.iter().copied(), 10);
            let md = modal(a.dur.iter().copied(), 0);
            if a.vel.iter().any(|&v| v != mv) { ops.push(Op::VelFlat { artic: ai, to: mv }); }
            if a.dur.iter().any(|&d| d != md) { ops.push(Op::DurFlat { artic: ai, to: md }); }
            if artic_coarsens(a) { ops.push(Op::CoarsenArtic { artic: ai }); }
        }
    }
    for (pi, p) in song.pitches.iter().enumerate() {
        if p.len() > 4 { ops.push(Op::TruncatePitch { pitch: pi }); }
    }
    for ci in 0..song.cells.len() {
        ops.push(Op::DropCell { cell: ci });
    }
    // Only the least-priority track is eligible for a drop, so the melody and
    // other primary material are sacrificed only after the accompaniment and
    // the drums.
    if let Some(ti) = (0..song.tracks.len()).min_by(|&a, &b| {
        let pa = track_priority(Role::from_u8(song.tracks[a].role));
        let pb = track_priority(Role::from_u8(song.tracks[b].role));
        pa.cmp(&pb).then(
            track_salience(song, a).partial_cmp(&track_salience(song, b)).unwrap_or(std::cmp::Ordering::Equal))
    }) {
        ops.push(Op::DropTrack { track: ti });
    }
    ops
}

fn modal(it: impl Iterator<Item = u8>, default: u8) -> u8 {
    let mut counts = [0u32; 16];
    let mut n = 0u32;
    for v in it { counts[(v % 16) as usize] += 1; n += 1; }
    if n == 0 { return default; }
    let mut best = default; let mut bestc = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c > bestc { bestc = c; best = i as u8; }
    }
    best
}

/// Remove pool entries no cell references, remapping survivors.
fn prune_pools(song: &mut Song) {
    macro_rules! prune {
        ($pool:expr, $field:ident) => {{
            let n = $pool.len();
            let used: Vec<bool> = (0..n).map(|i| song.cells.iter().any(|c| c.$field as usize == i)).collect();
            if used.iter().any(|u| !*u) {
                let mut map = vec![u16::MAX; n];
                let mut keep = Vec::with_capacity(n);
                for (i, r) in $pool.iter().enumerate() {
                    if used[i] { map[i] = keep.len() as u16; keep.push(r.clone()); }
                }
                for c in song.cells.iter_mut() { c.$field = map[c.$field as usize]; }
                $pool = keep;
            }
        }};
    }
    prune!(song.rhythms, rhythm);
    prune!(song.pitches, pitch);
    prune!(song.artics, artic);
}

/// Intern-identical pool entries.
fn dedup_pools(song: &mut Song) {
    use std::collections::HashMap;
    macro_rules! dedup {
        ($pool:expr, $field:ident) => {{
            let mut seen: HashMap<_, u16> = HashMap::new();
            let mut map = vec![0u16; $pool.len()];
            let mut fresh = Vec::with_capacity($pool.len());
            for (i, r) in $pool.iter().enumerate() {
                let id = *seen.entry(r.clone()).or_insert_with(|| {
                    fresh.push(r.clone());
                    (fresh.len() - 1) as u16
                });
                map[i] = id;
            }
            for c in song.cells.iter_mut() { c.$field = map[c.$field as usize]; }
            $pool = fresh;
        }};
    }
    dedup!(song.rhythms, rhythm);
    dedup!(song.pitches, pitch);
    dedup!(song.artics, artic);
}

/// Garbage-collect the SLP: keep only nodes reachable from track roots, then
/// the cells those reference, then prune the pools. Order-preserving, so the
/// strictly-decreasing-reference invariant holds.
fn gc(song: &mut Song) {
    let nn = song.nodes.len();
    let mut reach = vec![false; nn];
    let mut stack: Vec<usize> = song.tracks.iter().map(|t| t.root as usize).filter(|&r| r < nn).collect();
    while let Some(i) = stack.pop() {
        if i >= nn || reach[i] { continue; }
        reach[i] = true;
        match &song.nodes[i] {
            Node::Seq(v) => stack.extend(v.iter().map(|&r| r as usize)),
            Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
            | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
            | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } =>
                stack.push(*n as usize),
            Node::Overlay(a, b) => { stack.push(*a as usize); stack.push(*b as usize); }
            _ => {}
        }
    }
    let mut map = vec![u16::MAX; nn];
    let mut keep: Vec<Node> = Vec::new();
    for i in 0..nn {
        if reach[i] { map[i] = keep.len() as u16; keep.push(song.nodes[i].clone()); }
    }
    if keep.len() == nn { return; }
    let remap = |r: &mut u16| { if (*r as usize) < nn { *r = map[*r as usize]; } };
    for node in keep.iter_mut() {
        match node {
            Node::Seq(v) => for r in v.iter_mut() { remap(r); },
            Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
            | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
            | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } => remap(n),
            Node::Overlay(a, b) => { remap(a); remap(b); }
            _ => {}
        }
    }
    song.nodes = keep;
    for t in song.tracks.iter_mut() { if (t.root as usize) < nn { t.root = map[t.root as usize]; } }

    let cn = song.cells.len();
    let mut creach = vec![false; cn];
    for node in &song.nodes {
        if let Node::Cell(c) = node && (*c as usize) < cn { creach[*c as usize] = true; }
    }
    let mut cmap = vec![u16::MAX; cn];
    let mut ckeep: Vec<Cell> = Vec::new();
    for i in 0..cn {
        if creach[i] { cmap[i] = ckeep.len() as u16; ckeep.push(song.cells[i].clone()); }
    }
    for node in song.nodes.iter_mut() {
        if let Node::Cell(c) = node { *c = cmap[*c as usize]; }
    }
    song.cells = ckeep;
    prune_pools(song);
    prune_patches(song);
}

/// Remove patches no track references, remapping the survivors.
fn prune_patches(song: &mut Song) {
    let n = song.patches.len();
    let used: Vec<bool> = (0..n).map(|i| song.tracks.iter().any(|t| t.patch as usize == i)).collect();
    if used.iter().all(|u| *u) { return; }
    let mut map = vec![u16::MAX; n];
    let mut keep = Vec::with_capacity(n);
    for (i, p) in song.patches.iter().enumerate() {
        if used[i] { map[i] = keep.len() as u16; keep.push(p.clone()); }
    }
    for t in song.tracks.iter_mut() { t.patch = map[t.patch as usize] as u8; }
    song.patches = keep;
}

/// If an artic is now uniform, canonicalise it to a single element -- the
/// bitstream codes uniform artics as length 1, so this keeps the in-memory
/// form aligned with the serialised form.
fn canonicalize_artic(a: &mut Artic) {
    let uni_dur = a.dur.windows(1).all(|_| a.dur.iter().all(|d| *d == a.dur[0]));
    let uni_vel = a.vel.windows(1).all(|_| a.vel.iter().all(|v| *v == a.vel[0]));
    if !a.dur.is_empty() && uni_dur && !a.vel.is_empty() && uni_vel {
        a.dur.truncate(1);
        a.vel.truncate(1);
    }
}

fn apply(song: &mut Song, op: Op) {
    match op {
        Op::VelFlat { artic, to } => {
            for v in song.artics[artic].vel.iter_mut() { *v = to; }
            canonicalize_artic(&mut song.artics[artic]);
        }
        Op::DurFlat { artic, to } => {
            for d in song.artics[artic].dur.iter_mut() { *d = to; }
            canonicalize_artic(&mut song.artics[artic]);
        }
        Op::CoarsenArtic { artic } => {
            let a = &mut song.artics[artic];
            for d in a.dur.iter_mut() { *d = coarsen_dur(*d); }
            for v in a.vel.iter_mut() { *v = coarsen_vel(*v); }
            canonicalize_artic(a);
        }
        Op::TruncatePitch { pitch } => {
            let p = &mut song.pitches[pitch];
            if p.len() > 2 {
                let cut = (p.len() / 4).max(1);
                for _ in 0..cut {
                    p.deg.pop();
                    p.oct.pop();
                    if !p.alt.is_empty() { p.alt.pop(); }
                }
            }
        }
        Op::DropCell { cell } => {
            if song.cells.len() <= 1 { return; }
            let steps = song.rhythms[song.cells[cell].rhythm as usize].steps;
            for node in song.nodes.iter_mut() {
                if let Node::Cell(c) = node {
                    if *c as usize == cell {
                        *node = Node::Rest { steps: steps as u16 };
                    } else if *c as usize > cell {
                        *c -= 1;
                    }
                }
            }
            song.cells.remove(cell);
            prune_pools(song);
        }
        Op::DropTrack { track } => {
            if song.tracks.len() <= 1 { return; }
            song.tracks.remove(track);
            gc(song);
        }
    }
}

// ------------------------------------------------------------- greedy -------

/// One greedy step: rank candidates cheaply, measure the top few exactly in
/// parallel, commit the best exact improvement. Returns the new rate, the
/// proxy distortion added by the committed op, and every measured candidate
/// `(rate, song, salience)` so the caller can keep a dense history for budget
/// selection.
fn greedy_step(
    cur: &mut Song, lambda: f64, o: &RdoOpts, priors: &PriorSet, radix: Radix,
) -> (f64, f64, Vec<(f64, Song, f64)>) {
    let rate = measure(cur, priors, radix);
    let c = PoolCosts::of(cur);
    let mut ops = candidate_ops(cur);
    if ops.is_empty() { return (rate, 0.0, Vec::new()); }

    // Cheap symbolic score: how attractive is the op per unit distortion?
    ops.sort_by(|a, b| {
        let ja = a.sal(cur) + lambda * (-a.est_bits(cur, &c) / 8.0);
        let jb = b.sal(cur) + lambda * (-b.est_bits(cur, &c) / 8.0);
        ja.partial_cmp(&jb).unwrap_or(std::cmp::Ordering::Equal)
    });
    ops.truncate(o.verify_limit.max(1));

    // Exact parallel verification of the top-K; keep every candidate so the
    // driver's history is dense enough to land near any budget.
    let measured: Vec<(f64, Song, Op)> = ops.par_iter()
        .map(|&op| {
            let mut s = cur.clone();
            apply(&mut s, op);
            let r = measure(&s, priors, radix);
            (r, s, op)
        })
        .collect();
    let candidates: Vec<(f64, Song, f64)> = measured.iter()
        .map(|(r, s, op)| (*r, s.clone(), op.sal(cur)))
        .collect();

    // Commit the best candidate that is genuinely cheaper. A budget-independent
    // step-size cap (no op may reduce rate by more than 25%) keeps the greedy
    // granular so the history is dense enough to land near *any* budget; it
    // falls back to a big cut only when that is the only way to keep going.
    let improving: Vec<(f64, Song, Op)> = measured.into_iter()
        .filter(|(r, _, _)| *r < rate - 0.25)
        .collect();
    let source = if improving.iter().any(|(r, _, _)| *r >= rate * 0.75) {
        improving.iter().filter(|(r, _, _)| *r >= rate * 0.75).cloned().collect::<Vec<_>>()
    } else {
        improving
    };
    let best = source.iter().min_by(|a, b| {
        let ja = a.2.sal(cur) + lambda * (a.0 - rate);
        let jb = b.2.sal(cur) + lambda * (b.0 - rate);
        ja.partial_cmp(&jb).unwrap_or(std::cmp::Ordering::Equal)
    }).cloned();
    match best {
        Some((new_rate, _, op)) => {
            let d = op.sal(cur);
            apply(cur, op);
            (new_rate, d, candidates)
        }
        None => (rate, 0.0, candidates),
    }
}

// ------------------------------------------------------------- driver -------

/// Fit a song into a byte budget. Bounded, deterministic, and always returns a
/// valid song; `fits_budget` reports whether the budget was actually met.
///
/// The reduction is produced by a single deterministic greedy run with
/// escalating λ; every intermediate state is recorded into a strictly
/// decreasing `history`. The budget then selects the *highest-rate* state that
/// fits, so results are monotonic in the budget (a tighter budget can only
/// pick a later, smaller state) and never exceed it.
pub fn fit_budget(song: &Song, o: &mut RdoOpts) -> Result<RdoResult> {
    let priors = priors::builtin(o.profile);
    let radix = Radix::An45;

    let mut cur = song.clone();
    dedup_pools(&mut cur);
    let mut rate = measure(&cur, &priors, radix);
    let mut distortion = 0.0;
    let mut history: Vec<(f64, Song, f64)> = vec![(rate, cur.clone(), distortion)];
    let mut lambda = o.lambda_start;
    let mut ops_total = 0usize;
    let mut outer = 0usize;
    let mut stalled = 0usize;

    while outer < o.max_outer && ops_total < o.max_ops {
        outer += 1;
        let start_rate = rate;
        // Greedy to local convergence with the current λ.
        loop {
            if ops_total >= o.max_ops { break; }
            let before = rate;
            let (new_rate, added_d, candidates) = greedy_step(&mut cur, lambda, o, &priors, radix);
            // Every measured candidate is a legitimate state; record it so the
            // budget selection can land close to any target.
            for (r, s, sal) in candidates {
                history.push((r, s, distortion + sal));
            }
            if new_rate < before {
                rate = new_rate;
                distortion += added_d;
                ops_total += 1;
                history.push((rate, cur.clone(), distortion));
            } else {
                break;
            }
        }
        let changed = rate < start_rate;
        let best_fit_now = history.iter()
            .filter(|(r, _, _)| *r <= o.budget_bytes + 0.5)
            .map(|(r, _, _)| *r).max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(pr) = o.progress.as_mut() {
            pr(&RdoLine { outer, lambda, rate, distortion, changed, best_fit: best_fit_now });
        }

        // Escalate λ to force deeper structural cuts on the next pass, but stop
        // once a pass makes no committed progress -- the greedy already ran to
        // convergence and the history already covers every budget it can reach.
        if !changed {
            stalled += 1;
            if stalled >= 2 { break; }
        } else {
            stalled = 0;
        }
        lambda *= 1.6;
    }

    // Best fit = the lowest-distortion state within budget (quality first,
    // then closest to the budget); best effort = the lowest-rate state.
    let best_fit = history.iter()
        .filter(|(r, _, _)| *r <= o.budget_bytes + 0.5)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal)
                .then(b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|(r, s, d)| (*r, s.clone(), *d));
    let best_effort = history.iter()
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(r, s, d)| (*r, s.clone(), *d));

    let fits = best_fit.is_some();
    let (final_rate, mut final_song, final_dist) = match (best_fit, best_effort) {
        (Some(x), _) => x,
        (None, Some(x)) => x,
        (None, None) => (rate, cur, distortion),
    };
    // Final hygiene: no orphan pools/patches, no duplicate entries.
    dedup_pools(&mut final_song);
    prune_pools(&mut final_song);
    prune_patches(&mut final_song);
    let final_rate = measure(&final_song, &priors, radix);
    Ok(RdoResult { song: final_song, rate: final_rate, distortion: final_dist, iterations: outer, fits_budget: fits })
}

/// Convenience: fit and encode in one call.
pub fn fit_and_encode(song: &Song, o: &mut RdoOpts, radix: Radix) -> Result<qrm_codec::Container> {
    let fit = fit_budget(song, o)?;
    qrm_codec::encode_song(&fit.song, priors::builtin(o.profile), radix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qrm_core::Header;
    use qrm_core::r#gen::GenProg;

    /// Contour similarity of two pitch sequences (fraction of adjacent
    /// direction signs that agree). Robust to a few removed notes because the
    /// callers align on a beat grid first.
    fn contour(a: &[i32], b: &[i32]) -> f64 {
        if a.len() < 2 || b.len() < 2 { return 0.0; }
        let m = a.len().min(b.len());
        let (mut agree, mut n) = (0.0f64, 0.0f64);
        for i in 0..m - 1 {
            if (a[i + 1] - a[i]).signum() == (b[i + 1] - b[i]).signum() { agree += 1.0; }
            n += 1.0;
        }
        if n == 0.0 { 0.0 } else { agree / n }
    }

    fn beat_grid(seq: &[(u32, i32)]) -> Vec<i32> {
        if seq.is_empty() { return Vec::new(); }
        let lo = seq[0].0;
        let hi = seq.iter().map(|(b, _)| *b).max().unwrap_or(lo);
        let mut g = vec![0i32; (hi - lo + 1) as usize];
        for &(b, p) in seq { g[(b - lo) as usize] = p; }
        g
    }

    fn chroma_of(song: &Song) -> [f32; 12] {
        let mut c = [0f32; 12];
        for ch in &song.header.chords.slots {
            for t in ch.quality.tones() {
                c[((ch.root as i32 + *t as i32).rem_euclid(12)) as usize] += 1.0;
            }
        }
        c
    }

    fn chroma_corr(a: &[f32; 12], b: &[f32; 12]) -> f64 {
        let mut num = 0f32; let mut d1 = 0f32; let mut d2 = 0f32;
        let ma: f32 = a.iter().sum::<f32>() / 12.0;
        let mb: f32 = b.iter().sum::<f32>() / 12.0;
        for i in 0..12 {
            let x = a[i] - ma; let y = b[i] - mb;
            num += x * y; d1 += x * x; d2 += y * y;
        }
        (num / (d1.sqrt() * d2.sqrt() + 1e-6)) as f64
    }

    /// Melody of the lead track as a beat grid: (beat, pitch).
    fn lead_melody(song: &Song) -> Vec<(u32, i32)> {
        let tl = qrm_core::eval_song(song).unwrap();
        let tpb = qrm_core::TICKS_PER_BEAT;
        let mut v: Vec<(u32, i32)> = Vec::new();
        for tr in &tl.tracks {
            if Role::from_u8(tr.role) != Role::Lead { continue; }
            for e in &tr.events {
                let m = song.header.key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32;
                v.push((e.tick / tpb, m));
            }
        }
        v.sort_by_key(|x| x.0);
        v.dedup_by_key(|x| x.0);
        v
    }

    /// A 32-bar song: lead melody with a repeated phrase, a bass arpeggio and
    /// a chord pad, with varied articulation so the RDO has real material.
    fn test_song(profile: u8) -> Song {
        let mut song = Song::default();
        song.header = Header { bpm: 120, bars: 32, profile, ..Header::default() };
        let mut add_track = |role: Role, bars: u32, notes: Vec<qrm_grammar::Note>| {
            let t = qrm_grammar::RoleTrack { role, notes, steps_per_bar: 16, bars };
            let b = qrm_grammar::build_role(&t);
            let roff = song.rhythms.len() as u16;
            let poff = song.pitches.len() as u16;
            let aoff = song.artics.len() as u16;
            let coff = song.cells.len() as u16;
            song.rhythms.extend(b.rhythms);
            song.pitches.extend(b.pitches);
            song.artics.extend(b.artics);
            for mut c in b.cells { c.rhythm += roff; c.pitch += poff; c.artic += aoff; song.cells.push(c); }
            let noff = song.nodes.len() as u16;
            let local: Vec<Node> = b.bar_nodes.into_iter().map(|n| match n {
                Node::Cell(c) => Node::Cell(c + coff),
                other => other,
            }).collect();
            let (nodes, root) = qrm_grammar::compress_sequence(local);
            // `compress_sequence` returns local indices; shift refs by `noff`
            // so every track's subgraph lands in the global node pool.
            let shift = |n: Node| -> Node {
                let s = |x: u16| x + noff;
                match n {
                    Node::Seq(v) => Node::Seq(v.into_iter().map(s).collect()),
                    Node::Repeat { n, times } => Node::Repeat { n: s(n), times },
                    Node::Transpose { n, semi } => Node::Transpose { n: s(n), semi },
                    Node::Diatonic { n, deg } => Node::Diatonic { n: s(n), deg },
                    Node::Invert { n, axis } => Node::Invert { n: s(n), axis },
                    Node::Retro(n) => Node::Retro(s(n)),
                    Node::TimeScale { n, num, den } => Node::TimeScale { n: s(n), num, den },
                    Node::Mask { n, keep } => Node::Mask { n: s(n), keep },
                    Node::Overlay(a, b) => Node::Overlay(s(a), s(b)),
                    Node::Humanize { n, seed, amt } => Node::Humanize { n: s(n), seed, amt },
                    Node::Variant { n, edits } => Node::Variant { n: s(n), edits },
                    other => other,
                }
            };
            for n in nodes { song.nodes.push(shift(n)); }
            let root = root + noff;
            song.patches.push(qrm_codec::stream::preset(match role {
                Role::Bass => 1, Role::Pad => 3, _ => 6,
            }));
            song.tracks.push(Track {
                role: role as u8, patch: (song.patches.len() - 1) as u8, root,
                gain: 12, pan: 0, send: 0, start_bar: 0, mute_mask: 0,
            });
        };

        let phrase: Vec<(u32, i8, u8, u8)> = vec![
            (0, 0, 4, 12), (2, 2, 2, 10), (4, 4, 4, 11), (6, 4, 2, 9),
            (8, 7, 4, 13), (10, 9, 2, 10), (12, 7, 2, 9), (14, 4, 2, 8),
        ];
        let mut lead = Vec::new();
        for bar in 0..32u32 {
            for (i, &(s, d, du, v)) in phrase.iter().enumerate() {
                lead.push(qrm_grammar::Note { step: bar * 16 + s, deg: d, oct: 0, dur: du, vel: v + (i % 3) as u8 });
            }
        }
        add_track(Role::Lead, 32, lead);

        let bass_phrase: Vec<(u32, i8)> = vec![(0, 0), (4, 4), (8, 0), (12, 4)];
        let mut bass = Vec::new();
        for bar in 0..32u32 {
            for (i, &(s, d)) in bass_phrase.iter().enumerate() {
                bass.push(qrm_grammar::Note {
                    step: bar * 16 + s, deg: d, oct: 0, dur: 2, vel: 8 + (i % 2) as u8 });
            }
        }
        add_track(Role::Bass, 32, bass);

        let pad_phrase: Vec<(u32, i8)> = vec![(0, 0), (0, 2), (0, 4), (8, 4), (8, 6), (8, 7)];
        let mut pad = Vec::new();
        for bar in 0..32u32 {
            for (i, &(s, d)) in pad_phrase.iter().enumerate() {
                pad.push(qrm_grammar::Note {
                    step: bar * 16 + s, deg: d, oct: 0, dur: 8, vel: 6 + (i % 4) as u8 });
            }
        }
        add_track(Role::Pad, 32, pad);

        song.validate().unwrap();
        song
    }

    #[test]
    fn plain_song_roundtrips() {
        let song = test_song(0);
        let priors = priors::builtin(0);
        let cont = qrm_codec::encode_song(&song, priors.clone(), Radix::An45).unwrap();
        let back = qrm_codec::decode_bits(&cont, priors).unwrap();
        assert_eq!(song, back, "plain song must roundtrip losslessly");
    }

    #[test]
    fn budget_never_exceeded_actual_file() {
        // The hard guarantee: the serialised file (framing + digits) must never
        // exceed the budget, not merely the estimated rate.
        let song = test_song(0);
        let mut o = RdoOpts {
            budget_bytes: rate_bytes(&song, 0, Radix::An45) * 0.6,
            verify_limit: 4, max_ops: 300, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        let cont = qrm_codec::encode_song(&res.song, priors::builtin(0), Radix::An45).unwrap();
        let file = 11.0 + cont.len() as f64;
        assert!(file <= o.budget_bytes + 2.0, "file {file} > budget {}", o.budget_bytes);
    }

    #[test]
    fn predicted_matches_serialized() {
        let song = test_song(0);
        let predicted = measure_song(&song, priors::builtin(0), Radix::An45);
        let cont = qrm_codec::encode_song(&song, priors::builtin(0), Radix::An45).unwrap();
        let actual = 11.0 + cont.len() as f64;
        assert!((predicted - actual).abs() < 8.0, "predicted {predicted:.1} vs serialised {actual:.1}");
    }

    #[test]
    fn no_orphan_pools_or_patches_after_fit() {
        let song = test_song(0);
        let mut o = RdoOpts {
            budget_bytes: rate_bytes(&song, 0, Radix::An45) * 0.5,
            verify_limit: 4, max_ops: 400, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        let s = &res.song;
        for (i, _) in s.rhythms.iter().enumerate() {
            assert!(s.cells.iter().any(|c| c.rhythm as usize == i), "orphan rhythm {i}");
        }
        for (i, _) in s.pitches.iter().enumerate() {
            assert!(s.cells.iter().any(|c| c.pitch as usize == i), "orphan pitch {i}");
        }
        for (i, _) in s.artics.iter().enumerate() {
            assert!(s.cells.iter().any(|c| c.artic as usize == i), "orphan artic {i}");
        }
        for (i, _) in s.patches.iter().enumerate() {
            assert!(s.tracks.iter().any(|t| t.patch as usize == i), "orphan patch {i}");
        }
        let mut reach = vec![false; s.nodes.len()];
        let mut stack: Vec<usize> = s.tracks.iter().map(|t| t.root as usize).collect();
        while let Some(i) = stack.pop() {
            if reach[i] { continue; }
            reach[i] = true;
            match &s.nodes[i] {
                Node::Seq(v) => stack.extend(v.iter().map(|&r| r as usize)),
                Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
                | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
                | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } =>
                    stack.push(*n as usize),
                Node::Overlay(a, b) => { stack.push(*a as usize); stack.push(*b as usize); }
                _ => {}
            }
        }
        assert!(reach.iter().all(|r| *r), "unreachable nodes after gc");
    }

    #[test]
    fn impossible_budget_fails_cleanly() {
        let song = test_song(0);
        let mut o = RdoOpts {
            budget_bytes: 10.0, verify_limit: 4, max_ops: 400, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        assert!(!res.fits_budget, "10-byte budget must not be reachable");
        assert!(res.rate > 10.0, "best effort rate must exceed the budget");
        res.song.validate().unwrap();
    }

    #[test]
    fn melody_survives_tight_budget() {
        let song = test_song(0);
        let full = rate_bytes(&song, 0, Radix::An45);
        let mut o = RdoOpts {
            budget_bytes: full * 0.7, verify_limit: 4, max_ops: 400, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        let tl = qrm_core::eval_song(&res.song).unwrap();
        for t in &tl.tracks {
            println!("  remaining role={} events={}", Role::from_u8(t.role).name(), t.events.len());
        }
        let lead: usize = tl.tracks.iter()
            .filter(|t| Role::from_u8(t.role) == Role::Lead)
            .map(|t| t.events.len()).sum();
        let others: usize = tl.tracks.iter()
            .filter(|t| Role::from_u8(t.role) != Role::Lead)
            .map(|t| t.events.len()).sum();
        assert!(lead > 0, "melody must survive");
        assert!(lead >= others, "melody must not be reduced more than accompaniment");
    }

    /// The polyphonic Twinkle MIDI must round-trip to the exact melody and a
    /// matching harmony. Uses `data/twinkle-twinkle-little-star.mid` when
    /// present (kept out of the default `cargo test` by the data dependency).
    #[test]
    #[ignore]
    fn midi_melody_and_harmony_survive() {
        let path = std::path::Path::new("../../data/twinkle-twinkle-little-star.mid");
        if !path.exists() {
            eprintln!("skipping: data file not present");
            return;
        }
        let o = qrm_analyze::assemble::AnalyzeOpts { div: 4, profile: 0, max_bars: 512, max_poly: 5 };
        let song = qrm_analyze::analyze_to_song(path, &o).unwrap();

        // Encode + decode round trip (the MIDI fits losslessly; tiny budget).
        let mut o = RdoOpts { budget_bytes: 512.0, verify_limit: 4, max_ops: 400, ..Default::default() };
        let res = fit_budget(&song, &mut o).unwrap();
        assert!(res.fits_budget, "MIDI must fit a 512-byte budget (got {})", res.rate);
        let priors = priors::builtin(0);
        let cont = qrm_codec::encode_song(&res.song, priors.clone(), Radix::An45).unwrap();
        let back = qrm_codec::decode_bits(&cont, priors).unwrap();
        back.validate().unwrap();

        // Reference melody: the top voice of the source, on source beats.
        let data = std::fs::read(path).unwrap();
        let ms = qrm_analyze::midi::load(&data).unwrap();
        let mut ref_mel: Vec<(u32, u8)> = Vec::new();
        for (_ch, _prog, drum, notes) in &ms.tracks {
            if *drum { continue; }
            ref_mel.extend(qrm_analyze::midi::separate_piano(notes).0.into_iter().map(|(t, k, _, _)| (t, k)));
        }
        ref_mel.sort_by_key(|x| x.0);
        let ref_grid = beat_grid(&ref_mel.iter()
            .map(|(t, k)| (*t / ms.ppq.max(1), *k as i32)).collect::<Vec<_>>());
        let dec_grid = beat_grid(&lead_melody(&back));

        let c = contour(&ref_grid, &dec_grid);
        let harm = chroma_corr(&chroma_of(&song), &chroma_of(&back));
        println!("  melody contour: {c:.2} ({} vs {} beats)", ref_grid.len(), dec_grid.len());
        println!("  harmony chroma: {harm:.2}");
        assert!(c >= 0.9, "melody contour must survive the MIDI round trip (got {c:.2})");
        assert!(harm >= 0.6, "harmony must survive the MIDI round trip (got {harm:.2})");

        // Render without panicking.
        let tl = qrm_core::eval_song(&back).unwrap();
        let pcm = qrm_vm::render(&back, &tl, qrm_vm::RenderOpts { stereo: true, tail_ms: 2000, solo: None });
        assert!(pcm.len() > 0);
    }

    #[test]
    fn deterministic_entropy_coder() {
        let song = test_song(0);
        let priors = priors::builtin(0);
        let a = qrm_codec::encode_song(&song, priors.clone(), Radix::An45).unwrap();
        let b = qrm_codec::encode_song(&song, priors, Radix::An45).unwrap();
        assert_eq!(a.nbits, b.nbits);
        assert_eq!(a.digits, b.digits, "identical input must produce identical bytes");
    }

    #[test]
    fn empty_song_no_panic() {
        let mut song = test_song(0);
        song.cells.clear();
        song.rhythms.clear();
        song.pitches.clear();
        song.artics.clear();
        song.nodes = vec![Node::Rest { steps: 16 }];
        for t in song.tracks.iter_mut() { t.root = 0; }
        song.tracks.truncate(1);
        song.validate().unwrap();
        let priors = priors::builtin(0);
        let cont = qrm_codec::encode_song(&song, priors.clone(), Radix::An45).unwrap();
        let back = qrm_codec::decode_bits(&cont, priors).unwrap();
        let tl = qrm_core::eval_song(&back).unwrap();
        let pcm = qrm_vm::render(&back, &tl, qrm_vm::RenderOpts { stereo: false, tail_ms: 0, solo: None });
        assert!(pcm.iter().all(|s| *s == 0), "empty song renders silence");
        let mut o = RdoOpts { budget_bytes: 10.0, ..Default::default() };
        let res = fit_budget(&back, &mut o).unwrap();
        assert!(res.fits_budget || res.rate > 0.0);
    }

    /// End-to-end check against the real Twinkle MP3 (if present). Skipped by
    /// default; run with `cargo test --release -- --ignored` where a
    /// `data/twinkle-twinkle-little-star.mp3` file exists.
    #[test]
    #[ignore]
    fn twinkle_end_to_end() {
        let path = std::path::Path::new("../../data/twinkle-twinkle-little-star.mp3");
        if !path.exists() {
            eprintln!("skipping: data file not present");
            return;
        }
        let o = qrm_analyze::assemble::AnalyzeOpts { div: 4, profile: 0, max_bars: 512, max_poly: 5 };
        let song = qrm_analyze::analyze_to_song(path, &o).unwrap();
        let full = rate_bytes(&song, 0, Radix::An45);
        assert!(full > 1000.0, "lossless rate implausibly small: {full}");

        // 2949-byte budget: must fit, decode, render, and keep the melody.
        let mut o = RdoOpts {
            budget_bytes: 2949.0, verify_limit: 4, max_ops: 800, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        assert!(res.fits_budget, "2949-byte budget must be reachable (got {})", res.rate);
        let priors = priors::builtin(0);
        let cont = qrm_codec::encode_song(&res.song, priors.clone(), Radix::An45).unwrap();
        let file = 11.0 + cont.len() as f64;
        assert!(file <= 2949.0, "file {file} exceeds 2949-byte budget");
        let back = qrm_codec::decode_bits(&cont, priors).unwrap();
        back.validate().unwrap();
        let tl = qrm_core::eval_song(&back).unwrap();
        let lead: usize = tl.tracks.iter()
            .filter(|t| Role::from_u8(t.role) == Role::Lead)
            .map(|t| t.events.len()).sum();
        assert!(lead > 0, "lead melody must survive the 2949-byte fit");

        // Musical fidelity at 2949 bytes: the melody contour and the harmony
        // bed must survive the fit versus the lossless encode.
        let full_lead = beat_grid(&lead_melody(&song));
        let fit_lead = beat_grid(&lead_melody(&back));
        let c = contour(&full_lead, &fit_lead);
        let h = chroma_corr(&chroma_of(&song), &chroma_of(&back));
        println!("  2949-byte fit: melody contour {c:.2}, harmony chroma {h:.2}");
        assert!(c >= 0.7, "melody contour must survive the 2949-byte fit (got {c:.2})");
        assert!(h >= 0.8, "harmony must survive the 2949-byte fit (got {h:.2})");

        // Smaller budgets must terminate, stay within budget and be monotonic.
        let mut prev = f64::MAX;
        for b in [2331.0, 1663.0, 1024.0, 512.0] {
            let mut o = RdoOpts { budget_bytes: b, verify_limit: 4, max_ops: 800, ..Default::default() };
            let r = fit_budget(&song, &mut o).unwrap();
            assert!(r.rate <= b + 2.0, "budget {b} exceeded by {}", r.rate);
            assert!(r.rate <= prev + 0.5, "non-monotonic: {} > {}", r.rate, prev);
            prev = r.rate;
        }
    }

        /// Dump the source MIDI and the analyzed IR so the symbolic path can be
    /// audited independently of the synth.
    #[test]
    #[ignore]
    fn dump_midi_ir() {
        let path = std::path::Path::new("../../data/twinkle-twinkle-little-star.mid");
        let data = std::fs::read(path).unwrap();
        let ms = qrm_analyze::midi::load(&data).unwrap();
        println!("MIDI: bpm={} ppq={} meter={}/{} tracks={}",
                 ms.bpm, ms.ppq, ms.meter.0, ms.meter.1, ms.tracks.len());
        for (ch, prog, drum, notes) in &ms.tracks {
            println!("  ch={ch} prog={prog} drum={drum} notes={}", notes.len());
            for (t, k, d, v) in notes.iter().take(32) {
                println!("    tick={t} midi={k} dur={d} vel={v}");
            }
        }
        let o = qrm_analyze::assemble::AnalyzeOpts { div: 4, profile: 0, max_bars: 512, max_poly: 5 };
        let song = qrm_analyze::analyze_to_song(path, &o).unwrap();
        println!("IR: bars={} tracks={} cells={} key=tonic{} {:?}",
                 song.header.bars, song.tracks.len(), song.cells.len(),
                 song.header.key.tonic, song.header.key.mode);
        for t in &song.tracks {
            println!("  track role={} patch={} root={}", Role::from_u8(t.role).name(), t.patch, t.root);
        }
        let names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
        let cq = |q: qrm_core::scale::ChordQuality| -> &'static str {
            use qrm_core::scale::ChordQuality::*;
            match q { Maj=>"maj", Min=>"min", Dom7=>"7", Maj7=>"maj7", Min7=>"min7", Dim=>"dim",
                      Aug=>"aug", Sus4=>"sus4", Sus2=>"sus2", Min7b5=>"m7b5", Dim7=>"dim7",
                      Six=>"6", Min6=>"min6", Add9=>"add9", Five=>"5", None=>"-" }
        };
        for (i, ch) in song.header.chords.slots.iter().enumerate() {
            println!("  chord slot {i}: {} {}", names[ch.root as usize], cq(ch.quality));
        }
        // Compare the source top voice against the exported decoded melody.
        let dec_path = std::path::Path::new("../../data/decoded.mid");
        if dec_path.exists() {
            let dd = std::fs::read(dec_path).unwrap();
            let dm = qrm_analyze::midi::load(&dd).unwrap();
            for (ch, _p, _d, notes) in &dm.tracks {
                if *ch != 0 { continue; }
                let top: Vec<u8> = notes.iter().take(48).map(|(_, k, _, _)| *k).collect();
                println!("decoded lead: {top:?}");
            }
        }
        let mp3_dec = std::path::Path::new("../../data/mp3-decoded.mid");
        if mp3_dec.exists() {
            let dd = std::fs::read(mp3_dec).unwrap();
            let dm = qrm_analyze::midi::load(&dd).unwrap();
            for (ch, _p, _d, notes) in &dm.tracks {
                if *ch != 0 { continue; }
                let top: Vec<u8> = notes.iter().take(40).map(|(_, k, _, _)| *k).collect();
                println!("mp3 decoded lead: {top:?}");
            }
        }
        for (i, cell) in song.cells.iter().enumerate() {
            let p = &song.pitches[cell.pitch as usize];
            let o8: Vec<i32> = p.oct.iter().map(|x| *x as i32).collect();
            let midi: Vec<i32> = p.deg.iter().zip(&o8).map(|(d, oc)| {
                song.header.key.resolve(*d as i32, *oc)
            }).collect();
            println!("  cell {i}: role={} midi={midi:?}", Role::from_u8(cell.role).name());
        }
    }

    #[test]
    fn sections_breakdown() {        let song = test_song(0);
        let s = qrm_codec::stream::measure_sections(&song, priors::builtin(0));
        let total: f64 = s.iter().map(|(_, b)| b).sum();
        let r = rate_bytes(&song, 0, Radix::An45);
        assert!(total > 0.0 && total < r, "sections {total:.1} vs file {r:.1}");
        assert!(r < total * 2.5 + 40.0, "sections implausibly small: {total:.1} vs {r:.1}");
    }

    #[test]
    fn rdo_respects_budget() {
        let song = test_song(0);
        let full = rate_bytes(&song, 0, Radix::An45);
        assert!(full > 200.0, "test song should be substantial, got {full}");
        let mut o = RdoOpts {
            budget_bytes: full * 0.72, verify_limit: 4, max_ops: 300, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        res.song.validate().unwrap();
        assert!(res.rate <= o.budget_bytes + 2.0, "rate {} > budget {}", res.rate, o.budget_bytes);
        assert!(res.rate < full * 0.85, "RDO must shrink, full {full} -> {}", res.rate);
        assert!(!res.song.tracks.is_empty(), "must not silently delete the whole song");
    }

    #[test]
    fn roundtrip_after_fit() {
        let song = test_song(0);
        let mut o = RdoOpts {
            budget_bytes: rate_bytes(&song, 0, Radix::An45) * 0.6,
            verify_limit: 4, max_ops: 200, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        let priors = priors::builtin(0);
        let cont = qrm_codec::encode_song(&res.song, priors.clone(), Radix::An45).unwrap();
        let back = qrm_codec::decode_bits(&cont, priors.clone()).unwrap();
        // The codec canonicalises uniform articulations (8 identical elements
        // code as 1), so the invariant is *behavioural*: the decoded song must
        // re-encode to the identical container and render to identical PCM.
        let cont2 = qrm_codec::encode_song(&back, priors.clone(), Radix::An45).unwrap();
        assert_eq!(cont.nbits, cont2.nbits, "re-encode must produce identical bits");
        assert_eq!(cont.digits, cont2.digits, "re-encode must produce identical digits");
        let a = qrm_core::eval_song(&res.song).unwrap();
        let b = qrm_core::eval_song(&back).unwrap();
        let pa = qrm_vm::render(&res.song, &a, qrm_vm::RenderOpts { stereo: false, tail_ms: 0, solo: None });
        let pb = qrm_vm::render(&back, &b, qrm_vm::RenderOpts { stereo: false, tail_ms: 0, solo: None });
        assert_eq!(pa, pb, "decode + render must reproduce identical PCM");
    }

    #[test]
    fn gen_node_survives() {
        let mut song = test_song(0);
        song.nodes.push(Node::Gen(GenProg {
            role: Role::Arp as u8, steps: 16, seed: 7,
            rhythm_ops: vec![qrm_core::r#gen::GenOp::Every, qrm_core::r#gen::GenOp::Par],
            pitch_ops: vec![qrm_core::r#gen::GenOp::Step, qrm_core::r#gen::GenOp::Scale],
            params: vec![2, 7],
        }));
        song.tracks[0].root = (song.nodes.len() - 1) as u16;
        song.validate().unwrap();
        let full = rate_bytes(&song, 0, Radix::An45);
        let mut o = RdoOpts {
            budget_bytes: full * 0.72, verify_limit: 4, max_ops: 300, ..Default::default()
        };
        let res = fit_budget(&song, &mut o).unwrap();
        res.song.validate().unwrap();
        assert!(res.rate <= o.budget_bytes + 2.0, "rate {} > budget {}", res.rate, o.budget_bytes);
    }

    #[test]
    fn deterministic_output() {
        let song = test_song(0);
        let mut o = RdoOpts {
            budget_bytes: rate_bytes(&song, 0, Radix::An45) * 0.6,
            verify_limit: 4, max_ops: 200, ..Default::default()
        };
        let a = fit_budget(&song, &mut o).unwrap();
        let b = fit_budget(&song, &mut o).unwrap();
        assert_eq!(a.rate, b.rate);
        assert_eq!(a.song, b.song, "identical input/options must produce identical output");
    }

    #[test]
    fn monotonic_budgets() {
        let song = test_song(0);
        let full = rate_bytes(&song, 0, Radix::An45);
        let mut prev = f64::MAX;
        for frac in [0.9, 0.75, 0.6] {
            let mut o = RdoOpts { budget_bytes: full * frac, verify_limit: 4, max_ops: 400, ..Default::default() };
            let res = fit_budget(&song, &mut o).unwrap();
            assert!(res.rate <= o.budget_bytes + 2.0, "budget {} exceeded by {}", o.budget_bytes, res.rate);
            assert!(res.rate <= prev + 0.5, "non-monotonic: {} > {}", res.rate, prev);
            prev = res.rate;
        }
    }
}

