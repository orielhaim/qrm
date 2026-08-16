use crate::{audio, beat, dsp, harmony, midi, transcribe};
use anyhow::Result;
use qrm_core::ir::*;
use qrm_core::scale::{ChordTrack, KeyCtx};
use qrm_core::Song;
use qrm_grammar::{build_role, compress_sequence, Note, RoleTrack};
use std::path::Path;

pub struct AnalyzeOpts {
    pub div: u32,
    pub profile: u8,
    pub max_bars: u32,
    pub max_poly: usize,
}
impl Default for AnalyzeOpts {
    fn default() -> Self { AnalyzeOpts { div: 4, profile: 0, max_bars: 512, max_poly: 5 } }
}

/// Full front-end: any input file to a QRM `Song`.
pub fn analyze_to_song(path: &Path, o: &AnalyzeOpts) -> Result<Song> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "mid" || ext == "midi" {
        let data = std::fs::read(path)?;
        let ms = midi::load(&data)?;
        let (tracks, bars, chords) = midi::to_role_tracks(&ms, o.div);
        let keyinfo = Some((KeyCtx::default(), chords));
        return assemble(tracks, ms.bpm, ms.meter, bars.min(o.max_bars), keyinfo, o);
    }
    // Audio path.
    let a = audio::load(path)?;
    let a = audio::resample(&a, 44_100);
    let s = dsp::stft(&a.samples, 2048, 512, a.rate);
    if s.frames.is_empty() { anyhow::bail!("audio too short"); }
    let df = dsp::onset_df(&s);
    let grid = beat::track(&df, &s);
    let (harm, perc) = dsp::hpss(&s, 9);
    let hs = dsp::Stft { frames: harm, hop: s.hop, n: s.n, rate: s.rate };
    let cq = dsp::cqt(&hs, transcribe::MIN_MIDI, transcribe::N_BINS);
    let ch = dsp::chroma(&cq);
    let key = harmony::estimate_key(&ch);

    // Beat-synchronous chroma for chord tracking.
    let nbeats = ((s.frames.len() as f32 - grid.offset_frames) / grid.period).max(1.0) as usize;
    let mut bch: Vec<[f32; 12]> = Vec::with_capacity(nbeats);
    for b in 0..nbeats {
        let f0 = grid.step_to_frame(b as i64, 1).max(0.0) as usize;
        let f1 = (grid.step_to_frame(b as i64 + 1, 1) as usize).min(ch.len());
        let mut acc = [0f32; 12];
        for f in f0..f1.max(f0 + 1) { if f < ch.len() { for i in 0..12 { acc[i] += ch[f][i]; } } }
        let m = acc.iter().cloned().fold(1e-9, f32::max);
        for x in acc.iter_mut() { *x /= m; }
        bch.push(acc);
    }
    let chords = harmony::chord_track(&bch);

    let pitch = transcribe::multipitch(&hs, o.max_poly);
    let mut tracks: Vec<RoleTrack> = Vec::new();
    let spb = o.div * 4;
    // Register split: bass / mid / lead.
    for (role, lo, hi, mv) in [(Role::Bass, 24, 52, 1), (Role::Chord, 48, 72, 4), (Role::Lead, 64, 96, 2)] {
        let notes = transcribe::pitched_notes(&pitch, &grid, o.div, lo, hi, mv);
        if notes.is_empty() { continue; }
        tracks.push(RoleTrack { role, notes, steps_per_bar: spb, bars: 0 });
    }
    for (role, notes) in transcribe::drums(&s, &perc, &grid, o.div) {
        if notes.is_empty() { continue; }
        tracks.push(RoleTrack { role, notes, steps_per_bar: spb, bars: 0 });
    }
    let maxstep = tracks.iter().flat_map(|t| t.notes.iter().map(|n| n.step)).max().unwrap_or(0);
    let bars = (maxstep / spb + 1).min(o.max_bars);
    for t in tracks.iter_mut() { t.bars = bars; }

    let ct = ChordTrack { slots: chords, beats_per_slot: 1 };
    assemble(tracks, grid.bpm, (4, 4), bars, Some((key, ct)), o)
}

/// Normalise raw transcribed notes before grammar building:
///  * merge duplicate / overlapping notes at the same step and pitch,
///  * merge short same-pitch fragments separated by a tiny gap,
///  * drop ghost notes (near-silent or sub-grid),
///  * snap velocities and durations onto a coarse grid so identical musical
///    content actually dedups (raw transcription jitter defeats the pools).
fn normalize_track(t: &mut RoleTrack) {
    let mut notes = std::mem::take(&mut t.notes);
    notes.sort_by_key(|n| (n.step, n.deg, n.oct));

    // Pass 1: merge duplicates at the same (step, pitch) and drop ghosts.
    let mut merged: Vec<Note> = Vec::with_capacity(notes.len());
    for n in notes {
        let vel = snap_vel(n.vel);
        let dur = snap_dur(n.dur);
        if vel < 2 { continue; }               // ghost
        if let Some(last) = merged.last_mut() {
            if last.step == n.step && last.deg == n.deg && last.oct == n.oct {
                last.vel = last.vel.max(vel);
                last.dur = last.dur.max(dur);
                continue;
            }
        }
        merged.push(Note { vel, dur, ..n });
    }
    notes = merged;

    // Pass 2: merge short same-pitch fragments (multipitch tracking artefacts)
    // into the following note. A short leading note that runs straight into the
    // same pitch is almost certainly a fragmentation, whereas a full-length
    // repeated note is real musical content and must not be collapsed.
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    for n in notes {
        if let Some(last) = out.last_mut() {
            let gap = n.step.saturating_sub(last.step + last.dur as u32);
            if last.deg == n.deg && last.oct == n.oct && gap <= 1 && last.dur <= 2 {
                last.dur = (n.step + n.dur as u32 - last.step) as u8;
                last.vel = last.vel.max(n.vel);
                continue;
            }
        }
        out.push(n);
    }
    t.notes = out;
}

fn snap_vel(v: u8) -> u8 {
    match v {
        0..=5 => 3, 6..=10 => 8, 11..=15 => 13, _ => 3,
    }
}
fn snap_dur(d: u8) -> u8 {
    match d {
        0 | 1 => 1, 2 | 3 => 2, 4..=6 => 4, 7..=12 => 8, _ => 15,
    }
}

/// Drop redundant tracks: an exact duplicate of another track contributes no
/// musical information and only doubles the pool. The higher-salience role is
/// kept. Also drop near-empty tracks (transcription ghosts).
fn dedup_tracks(tracks: &mut Vec<RoleTrack>) {
    // Salience order for tie-breaking between identical tracks.
    let rank = |r: Role| -> u8 {
        use Role::*;
        match r { Lead => 7, Bass => 6, Chord => 5, Pad => 4, Arp => 3, Kick => 3, Snare => 3, Hat => 2, Perc => 1, Fx => 0 }
    };
    let mut keep: Vec<RoleTrack> = Vec::with_capacity(tracks.len());
    'outer: for t in tracks.drain(..) {
        // Near-empty: fewer than 2 notes per 16 bars on average.
        let bars = t.bars.max(1);
        if t.notes.len() < (bars as usize).div_ceil(8).max(2).min(t.notes.len()) && t.notes.len() < 8 {
            continue;
        }
        for (i, k) in keep.iter().enumerate() {
            if k.notes.len() == t.notes.len()
                && k.notes.iter().zip(&t.notes).all(|(a, b)| a.step == b.step && a.deg == b.deg && a.oct == b.oct) {
                // Identical: keep the higher-salience role.
                if rank(t.role) > rank(k.role) {
                    keep[i] = t;
                }
                continue 'outer;
            }
        }
        keep.push(t);
    }
    *tracks = keep;
}

/// Convert absolute MIDI pitches to (degree, octave) in the estimated key and
/// build the pooled + SLP representation.
fn assemble(
    mut tracks: Vec<RoleTrack>, bpm: f32, meter: (u8, u8), bars: u32,
    keyinfo: Option<(KeyCtx, ChordTrack)>, o: &AnalyzeOpts,
) -> Result<Song> {
    for t in tracks.iter_mut() {
        normalize_track(t);
    }
    dedup_tracks(&mut tracks);
    if tracks.is_empty() {
        anyhow::bail!("no musical content survived analysis");
    }
    // Derive the key from the note content if the caller did not supply one.
    let (key, chords) = keyinfo.unwrap_or_else(|| {
        let mut hist = [0u32; 12];
        for t in &tracks {
            if t.role.is_drum() { continue; }
            for n in &t.notes { hist[(n.deg as i32).rem_euclid(12) as usize] += 1; }
        }
        let ch: Vec<[f32; 12]> = vec![{
            let m = hist.iter().cloned().max().unwrap_or(1) as f32;
            let mut a = [0f32; 12];
            for i in 0..12 { a[i] = hist[i] as f32 / m; }
            a
        }];
        (harmony::estimate_key(&ch), ChordTrack::default())
    });

    // Re-express pitches relative to the key. The octave stored is the
    // *absolute* octave (relative to C4); `KeyCtx::resolve` adds it directly.
    // `Role::default_octave` is only a coding prior bias, never a transpose.
    for t in tracks.iter_mut() {
        if t.role.is_drum() { continue; }
        for n in t.notes.iter_mut() {
            let (d, oc, _res) = key.quantize(n.deg as i32);
            n.deg = d as i8;
            n.oct = oc.clamp(-4, 4) as i8;
        }
    }

    let mut song = Song::default();
    song.header = Header {
        bpm: bpm.round().clamp(40.0, 295.0) as u16,
        meter_num: meter.0.max(1), meter_den: meter.1.max(1),
        grid_div: GRID_DIVS.iter().position(|&d| d as u32 == o.div).unwrap_or(3) as u8,
        key, groove: [0; 16], swing: 0, chords,
        master: MasterBus::default(), bars: bars as u16,
        profile: o.profile, tempo_curve: Vec::new(),
    };

    // Extract a global groove template from the sub-grid timing residuals.
    // (The analyzer quantises hard, so v1 derives swing from onset histograms.)
    song.header.swing = estimate_swing(&tracks);

    let mut all_nodes: Vec<Node> = Vec::new();
    for t in &tracks {
        let b = build_role(t);
        let roff = song.rhythms.len() as u16;
        let poff = song.pitches.len() as u16;
        let aoff = song.artics.len() as u16;
        let coff = song.cells.len() as u16;
        song.rhythms.extend(b.rhythms);
        song.pitches.extend(b.pitches);
        song.artics.extend(b.artics);
        for mut c in b.cells {
            c.rhythm += roff; c.pitch += poff; c.artic += aoff;
            song.cells.push(c);
        }
        let noff = all_nodes.len() as u16;
        let mut local: Vec<Node> = b.bar_nodes.into_iter().map(|n| shift_node(n, coff, noff)).collect();
        let (nodes, root) = compress_sequence(std::mem::take(&mut local));
        // `compress_sequence` returns nodes with *local* indices; they land in
        // the global pool at `noff`, so references and the root must be shifted
        // by `noff` (not zero, which would point every later track at the first
        // track's subgraph).
        for n in nodes { all_nodes.push(shift_node_refs(n, noff)); }
        let patch = pick_patch(&mut song, t.role);
        song.tracks.push(Track {
            role: t.role as u8, patch, root: root + noff,
            gain: default_gain(t.role), pan: default_pan(t.role),
            send: default_send(t.role), start_bar: 0, mute_mask: 0,
        });
    }
    song.nodes = all_nodes;
    // Clamp any reference that ended up out of range after stitching.
    repair_refs(&mut song);
    song.validate()?;
    Ok(song)
}

fn shift_node(n: Node, coff: u16, _noff: u16) -> Node {
    match n {
        Node::Cell(c) => Node::Cell(c + coff),
        other => other,
    }
}
fn shift_node_refs(n: Node, off: u16) -> Node {
    let s = |x: u16| x + off;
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
}

/// Guarantee the strictly-decreasing-reference invariant the decoder relies on.
fn repair_refs(song: &mut Song) {
    let ncells = song.cells.len().max(1) as u16;
    for i in 0..song.nodes.len() {
        let lim = i as u16;
        let fix = |x: &mut u16| { if *x >= lim { *x = lim.saturating_sub(1); } };
        match &mut song.nodes[i] {
            Node::Cell(c) => { if *c >= ncells { *c = ncells - 1; } }
            Node::Seq(v) => for x in v.iter_mut() { fix(x); },
            Node::Repeat { n, .. } | Node::Transpose { n, .. } | Node::Diatonic { n, .. }
            | Node::Invert { n, .. } | Node::Retro(n) | Node::TimeScale { n, .. }
            | Node::Mask { n, .. } | Node::Humanize { n, .. } | Node::Variant { n, .. } => fix(n),
            Node::Overlay(a, b) => { fix(a); fix(b); }
            _ => {}
        }
    }
    let nn = song.nodes.len().max(1) as u16;
    for t in song.tracks.iter_mut() { if t.root >= nn { t.root = nn - 1; } }
}

fn pick_patch(song: &mut Song, role: Role) -> u8 {
    let want = qrm_vm_default(role);
    if let Some(i) = song.patches.iter().position(|p| *p == qrm_codec::stream::preset(want)) {
        return i as u8;
    }
    if song.patches.len() >= qrm_core::MAX_PATCHES { return 0; }
    song.patches.push(qrm_codec::stream::preset(want));
    (song.patches.len() - 1) as u8
}
fn qrm_vm_default(role: Role) -> u8 {
    use Role::*;
    match role { Kick | Snare | Hat | Perc => 8, Bass => 1, Lead => 0,
                 Pad => 3, Arp => 4, Chord => 0, Fx => 15 }
}
fn default_gain(r: Role) -> u8 {
    use Role::*; match r { Kick => 14, Snare => 12, Hat => 8, Bass => 13, Lead => 12, Pad => 7, _ => 10 }
}
fn default_pan(r: Role) -> i8 {
    use Role::*; match r { Hat => 3, Arp => -3, Pad => 2, Fx => -4, _ => 0 }
}
fn default_send(r: Role) -> u8 {
    use Role::*; match r { Pad => 6, Lead => 3, Snare => 3, Fx => 5, Kick => 0, Bass => 0, _ => 2 }
}

fn estimate_swing(tracks: &[RoleTrack]) -> u8 {
    // Ratio of off-beat to on-beat onsets on the 8th grid; a strong late bias
    // on odd 8ths implies swing.
    let mut odd = 0u32; let mut even = 0u32;
    for t in tracks {
        for n in &t.notes { if n.step % 2 == 1 { odd += 1; } else { even += 1; } }
    }
    if even == 0 { return 0; }
    let r = odd as f32 / even as f32;
    if r > 0.55 { 5 } else { 0 }
}
