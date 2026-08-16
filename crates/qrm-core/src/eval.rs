//! SLP evaluation. Single forward pass, no recursion (the DAG is topologically
//! ordered by construction), bounded output.

use crate::r#gen::GenProg;
use crate::ir::*;
use crate::scale::KeyCtx;
use crate::{QrmError, Result, MAX_EVENTS, MAX_TICKS, TICKS_PER_BEAT};
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderedEvent {
    pub tick: u32,
    pub dur: u32,
    pub degree: i16,
    pub octave: i8,
    pub alt: i8,
    pub vel: u8,
    /// For drum roles this selects the kit voice instead of a pitch.
    pub drum: u8,
}

#[derive(Debug, Clone, Default)]
pub struct RenderedTrack {
    pub role: u8,
    pub patch: u8,
    pub gain: u8,
    pub pan: i8,
    pub send: u8,
    pub events: Vec<RenderedEvent>,
}

#[derive(Debug, Clone, Default)]
pub struct Timeline {
    pub tracks: Vec<RenderedTrack>,
    pub total_ticks: u32,
    pub key: KeyCtx,
}

#[derive(Clone, Default)]
struct Seg { ev: Vec<RenderedEvent>, len: u32 }

#[inline]
fn hum(seed: u32, i: u32) -> i32 {
    let mut x = seed ^ i.wrapping_mul(0x9E37_79B1);
    x ^= x >> 15; x = x.wrapping_mul(0x85EB_CA6B); x ^= x >> 13;
    (x & 0xFF) as i32 - 128
}

/// Expand a cell into a segment. This is where the orthogonal-stream cycling
/// happens: rhythm, pitch and articulation have independent lengths and are
/// read modulo their own length, producing long patterns from short data.
fn expand_cell(song: &Song, c: &Cell, tps: u32) -> Seg {
    let r = &song.rhythms[c.rhythm as usize];
    let p = &song.pitches[c.pitch as usize];
    let a = &song.artics[c.artic as usize];
    let steps = r.steps.max(1) as u32;
    let lim = Rhythm::limit(r.steps);
    let rot = (c.rot as u32) % steps;
    let mut ev = Vec::new();
    let mut k = 0usize;
    let plen = p.len().max(1);
    let alen = a.len().max(1);

    for s in 0..steps {
        let src = (s + rot) % steps;
        if (r.mask & lim) >> src & 1 == 0 { continue; }
        let pidx = if c.pitch_retro { (plen - 1).saturating_sub(k % plen) } else { k % plen };
        let deg = *p.deg.get(pidx).unwrap_or(&0) as i16;
        let oct = *p.oct.get(pidx).unwrap_or(&0);
        let alt = *p.alt.get(pidx).unwrap_or(&0);
        let aidx = k % alen;
        let durs = *a.dur.get(aidx).unwrap_or(&0) as u32;
        let vel = *a.vel.get(aidx).unwrap_or(&10);
        // dur == 0 means "hold until the next onset", resolved below.
        let dur = if durs == 0 { 0 } else { durs * tps };
        ev.push(RenderedEvent {
            tick: s * tps, dur, degree: deg, octave: oct, alt,
            vel, drum: (deg.rem_euclid(16)) as u8,
        });
        k += 1;
    }
    // Resolve free durations.
    for i in 0..ev.len() {
        if ev[i].dur == 0 {
            let end = if i + 1 < ev.len() { ev[i + 1].tick } else { steps * tps };
            ev[i].dur = end.saturating_sub(ev[i].tick).max(tps / 4).max(1);
        }
    }
    Seg { ev, len: steps * tps }
}

fn expand_gen(g: &GenProg, key: &KeyCtx, tps: u32) -> Seg {
    let sl = key.mode.len() as u32;
    let raw = g.expand(sl);
    let mut ev = Vec::with_capacity(raw.len());
    for (i, (s, d, v)) in raw.iter().enumerate() {
        let next = raw.get(i + 1).map(|x| x.0).unwrap_or(g.steps as u32);
        ev.push(RenderedEvent {
            tick: *s * tps,
            dur: ((next - *s) * tps).max(1),
            degree: *d as i16, octave: 0, alt: 0, vel: *v,
            drum: (*d).rem_euclid(16) as u8,
        });
    }
    Seg { ev, len: g.steps as u32 * tps }
}

fn apply_edits(seg: &mut Seg, edits: &[Edit], tps: u32) {
    // `at` fields are stored as deltas; accumulate.
    let mut cursor: i64 = -1;
    let mut inserts: Vec<(usize, RenderedEvent)> = Vec::new();
    let mut deletes: Vec<usize> = Vec::new();
    for e in edits {
        cursor += e.at() as i64 + 1;
        let i = cursor as usize;
        if i >= seg.ev.len() && !matches!(e, Edit::Insert { .. }) { continue; }
        match *e {
            Edit::PitchDelta { amount, .. } => seg.ev[i].degree += amount as i16,
            Edit::OctDelta { amount, .. } => seg.ev[i].octave = seg.ev[i].octave.saturating_add(amount),
            Edit::TimeDelta { amount, .. } => {
                let t = seg.ev[i].tick as i64 + (amount as i64 * tps as i64) / 4;
                seg.ev[i].tick = t.clamp(0, seg.len as i64) as u32;
            }
            Edit::DurDelta { amount, .. } => {
                let d = seg.ev[i].dur as i64 + (amount as i64 * tps as i64) / 2;
                seg.ev[i].dur = d.clamp(1, (seg.len * 2) as i64) as u32;
            }
            Edit::VelDelta { amount, .. } => {
                seg.ev[i].vel = (seg.ev[i].vel as i16 + amount as i16).clamp(0, 15) as u8;
            }
            Edit::Delete { .. } => deletes.push(i),
            Edit::Insert { deg, oct, vel, dur, .. } => {
                let base = seg.ev.get(i.min(seg.ev.len().saturating_sub(1)))
                    .map(|e| e.tick).unwrap_or(0);
                inserts.push((i, RenderedEvent {
                    tick: base, dur: (dur as u32 * tps).max(1),
                    degree: deg as i16, octave: oct, alt: 0, vel,
                    drum: deg.rem_euclid(16) as u8,
                }));
            }
        }
    }
    deletes.sort_unstable(); deletes.dedup();
    for &i in deletes.iter().rev() { if i < seg.ev.len() { seg.ev.remove(i); } }
    for (i, e) in inserts { let i = i.min(seg.ev.len()); seg.ev.insert(i, e); }
    seg.ev.sort_by_key(|e| (e.tick, e.degree));
}

fn eval_nodes(song: &Song, tps: u32) -> Result<Vec<Seg>> {
    let mut segs: Vec<Seg> = Vec::with_capacity(song.nodes.len());
    let key = song.header.key;
    let slen = key.mode.len() as i16;

    for node in &song.nodes {
        let seg = match node {
            Node::Cell(c) => expand_cell(song, &song.cells[*c as usize], tps),
            Node::Rest { steps } => Seg { ev: Vec::new(), len: *steps as u32 * tps },
            Node::Gen(g) => expand_gen(g, &key, tps),
            Node::Seq(list) => {
                let mut out = Seg::default();
                for &r in list {
                    let s = &segs[r as usize];
                    for e in &s.ev {
                        let mut e2 = *e; e2.tick += out.len; out.ev.push(e2);
                    }
                    out.len += s.len;
                    if out.ev.len() > MAX_EVENTS { return Err(QrmError::LimitExceeded("events")); }
                }
                out
            }
            Node::Repeat { n, times } => {
                let s = segs[*n as usize].clone();
                let mut out = Seg::default();
                for _ in 0..(*times).max(1) {
                    for e in &s.ev { let mut e2 = *e; e2.tick += out.len; out.ev.push(e2); }
                    out.len += s.len;
                    if out.ev.len() > MAX_EVENTS { return Err(QrmError::LimitExceeded("events")); }
                }
                out
            }
            Node::Transpose { n, semi } => {
                let mut s = segs[*n as usize].clone();
                for e in &mut s.ev { e.alt = e.alt.saturating_add(*semi); }
                s
            }
            Node::Diatonic { n, deg } => {
                let mut s = segs[*n as usize].clone();
                for e in &mut s.ev { e.degree += *deg as i16; }
                s
            }
            Node::Invert { n, axis } => {
                let mut s = segs[*n as usize].clone();
                for e in &mut s.ev {
                    let abs = e.degree + e.octave as i16 * slen;
                    let inv = 2 * (*axis as i16) - abs;
                    e.degree = inv.rem_euclid(slen);
                    e.octave = (inv.div_euclid(slen)).clamp(-8, 7) as i8;
                }
                s
            }
            Node::Retro(n) => {
                let s = &segs[*n as usize];
                let mut out = Seg { ev: Vec::with_capacity(s.ev.len()), len: s.len };
                for e in s.ev.iter().rev() {
                    let mut e2 = *e;
                    e2.tick = s.len.saturating_sub(e.tick + e.dur);
                    out.ev.push(e2);
                }
                out.ev.sort_by_key(|e| e.tick);
                out
            }
            Node::TimeScale { n, num, den } => {
                let s = &segs[*n as usize];
                let (nu, de) = ((*num).max(1) as u64, (*den).max(1) as u64);
                let mut out = Seg { ev: Vec::with_capacity(s.ev.len()),
                                    len: ((s.len as u64 * nu) / de) as u32 };
                for e in &s.ev {
                    let mut e2 = *e;
                    e2.tick = ((e.tick as u64 * nu) / de) as u32;
                    e2.dur = (((e.dur as u64 * nu) / de) as u32).max(1);
                    out.ev.push(e2);
                }
                out
            }
            Node::Mask { n, keep } => {
                let s = &segs[*n as usize];
                let mut out = Seg { ev: Vec::new(), len: s.len };
                for (i, e) in s.ev.iter().enumerate() {
                    if (keep >> (i % 32)) & 1 == 1 { out.ev.push(*e); }
                }
                out
            }
            Node::Overlay(a, b) => {
                let sa = &segs[*a as usize];
                let sb = &segs[*b as usize];
                let mut out = Seg { ev: sa.ev.clone(), len: sa.len.max(sb.len) };
                out.ev.extend_from_slice(&sb.ev);
                out.ev.sort_by_key(|e| (e.tick, e.degree));
                if out.ev.len() > MAX_EVENTS { return Err(QrmError::LimitExceeded("events")); }
                out
            }
            Node::Humanize { n, seed, amt } => {
                let mut s = segs[*n as usize].clone();
                let a = *amt as i32;
                for (i, e) in s.ev.iter_mut().enumerate() {
                    let jt = hum(*seed as u32, i as u32) * a * tps as i32 / (128 * 16);
                    let jv = hum(*seed as u32 ^ 0x5A5A, i as u32) * a / 256;
                    e.tick = (e.tick as i32 + jt).max(0) as u32;
                    e.vel = (e.vel as i32 + jv).clamp(1, 15) as u8;
                }
                s.ev.sort_by_key(|e| e.tick);
                s
            }
            Node::Variant { n, edits } => {
                let mut s = segs[*n as usize].clone();
                apply_edits(&mut s, edits, tps);
                s
            }
        };
        if seg.len > MAX_TICKS { return Err(QrmError::LimitExceeded("ticks")); }
        segs.push(seg);
    }
    Ok(segs)
}

/// Apply the groove template and swing. Purely a timing transform; never
/// changes the event set, so it costs nothing structurally.
fn groove(h: &Header, tick: u32) -> u32 {
    let tps = h.ticks_per_step();
    let spb = h.steps_per_bar().max(1);
    let step = tick / tps.max(1);
    let idx = (step % spb.min(16)) as usize;
    let mut t = tick as i64;
    t += (h.groove[idx & 15] as i64 * tps as i64) / 64;
    if h.swing > 0 && (step % 2 == 1) {
        t += (h.swing as i64 * tps as i64) / 32;
    }
    t.max(0) as u32
}

pub fn eval_song(song: &Song) -> Result<Timeline> {
    song.validate()?;
    let h = &song.header;
    let tps = h.ticks_per_step();
    let segs = eval_nodes(song, tps)?;
    let bar_ticks = TICKS_PER_BEAT * h.meter_num.max(1) as u32;

    let mut tl = Timeline { tracks: Vec::new(), total_ticks: 0, key: h.key };
    for t in &song.tracks {
        let s = &segs[t.root as usize];
        let off = t.start_bar as u32 * bar_ticks;
        let mut ev = Vec::with_capacity(s.ev.len());
        for e in &s.ev {
            let bar = (e.tick / bar_ticks) as usize;
            if bar < 32 && (t.mute_mask >> (bar % 32)) & 1 == 1 { continue; }
            let mut e2 = *e;
            e2.tick = groove(h, e.tick) + off;
            ev.push(e2);
        }
        ev.sort_by_key(|e| (e.tick, e.degree));
        let end = ev.iter().map(|e| e.tick + e.dur).max().unwrap_or(0).max(s.len + off);
        tl.total_ticks = tl.total_ticks.max(end);
        tl.tracks.push(RenderedTrack {
            role: t.role, patch: t.patch, gain: t.gain, pan: t.pan, send: t.send, events: ev,
        });
    }
    Ok(tl)
}
