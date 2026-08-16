use anyhow::Result;
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use qrm_core::ir::Role;
use qrm_grammar::{Note, RoleTrack};
use std::collections::HashMap;

pub struct MidiSong {
    pub bpm: f32,
    pub ppq: u32,
    pub meter: (u8, u8),
    /// (channel, program, is_drum, notes as (tick, midi, dur_ticks, vel))
    pub tracks: Vec<(u8, u8, bool, Vec<(u32, u8, u32, u8)>)>,
}

pub fn load(data: &[u8]) -> Result<MidiSong> {
    let smf = Smf::parse(data)?;
    let ppq = match smf.header.timing {
        Timing::Metrical(t) => t.as_int() as u32,
        Timing::Timecode(f, s) => (f.as_f32() * s as f32) as u32,
    }.max(1);
    let mut bpm = 120f32;
    let mut meter = (4u8, 4u8);
    let mut chan: HashMap<u8, (u8, Vec<(u32, u8, u32, u8)>)> = HashMap::new();
    let mut on: HashMap<(u8, u8), (u32, u8)> = HashMap::new();

    for track in smf.tracks.iter() {
        let mut t = 0u32;
        for ev in track {
            t += ev.delta.as_int();
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(us)) => {
                    bpm = 60_000_000.0 / us.as_int() as f32;
                }
                TrackEventKind::Meta(MetaMessage::TimeSignature(n, d, _, _)) => {
                    meter = (n, 1u8 << d.min(6));
                }
                TrackEventKind::Midi { channel, message } => {
                    let c = channel.as_int();
                    let e = chan.entry(c).or_insert((0, Vec::new()));
                    match message {
                        MidiMessage::ProgramChange { program } => e.0 = program.as_int(),
                        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                            on.insert((c, key.as_int()), (t, vel.as_int()));
                        }
                        MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                            if let Some((st, v)) = on.remove(&(c, key.as_int())) {
                                e.1.push((st, key.as_int(), t.saturating_sub(st).max(1), v));
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    let mut tracks: Vec<_> = chan.into_iter()
        .map(|(c, (p, mut n))| { n.sort_by_key(|x| (x.0, x.1)); (c, p, c == 9, n) })
        .filter(|t| !t.3.is_empty())
        .collect();
    tracks.sort_by_key(|t| t.0);
    Ok(MidiSong { bpm, ppq, meter, tracks })
}

/// Map a General MIDI program plus register statistics to a QRM role.
pub fn role_of(program: u8, is_drum: bool, avg_pitch: f32, density: f32) -> Role {
    if is_drum { return Role::Kick; }
    match program {
        32..=39 => Role::Bass,
        _ if avg_pitch < 48.0 => Role::Bass,
        88..=103 => Role::Pad,
        _ if avg_pitch > 72.0 && density > 2.0 => Role::Lead,
        _ if density > 4.0 => Role::Arp,
        _ if avg_pitch > 66.0 => Role::Lead,
        96..=111 => Role::Fx,
        _ => Role::Chord,
    }
}

/// Split a GM drum channel into QRM drum roles by note number.
pub fn drum_role(key: u8) -> Role {
    match key {
        35 | 36 => Role::Kick,
        37..=40 => Role::Snare,
        42 | 44 | 46 | 51 | 53 | 59 => Role::Hat,
        _ => Role::Perc,
    }
}

/// Separate a polyphonic piano part into a monophonic melody (the top voice,
/// tracked by continuity) and the remaining harmony notes. The IR's cell model
/// can only play one pitch per onset, so simultaneous notes *must* be split or
/// the chords are mangled into jumbled arpeggios.
pub fn separate_piano(notes: &[(u32, u8, u32, u8)]) -> (Vec<(u32, u8, u32, u8)>, Vec<(u32, u8, u32, u8)>) {
    let mut ns: Vec<(u32, u8, u32, u8)> = notes.to_vec();
    ns.sort_by_key(|n| (n.0, n.1));
    let mut melody: Vec<(u32, u8, u32, u8)> = Vec::new();
    let mut harmony: Vec<(u32, u8, u32, u8)> = Vec::new();

    // The top voice is the melody. At each onset, the highest new note is a
    // melody candidate; anything above a sounding melody note is treated as
    // melody only if it is louder/prominent -- for a simple rendition the
    // highest note at each onset *is* the melody, the rest is harmony.
    let mut i = 0usize;
    while i < ns.len() {
        let t = ns[i].0;
        // All notes starting at this onset.
        let mut j = i;
        while j < ns.len() && ns[j].0 == t { j += 1; }
        let group = &ns[i..j];
        // Melody = the highest-pitch note in the group; rest = harmony.
        let top = group.iter().max_by_key(|n| n.1).unwrap();
        melody.push(*top);
        for n in group {
            if n.1 != top.1 { harmony.push(*n); }
        }
        i = j;
    }
    (melody, harmony)
}

/// Fit the best (root, quality) for a set of simultaneous pitches.
pub fn fit_chord(pitches: &[u8]) -> qrm_core::scale::Chord {
    use qrm_core::scale::{Chord, ChordQuality};
    if pitches.is_empty() { return Chord::default(); }
    // Pitch-class histogram of the chord tones.
    let mut pc = [0f32; 12];
    for p in pitches { pc[(p % 12) as usize] += 1.0; }
    // Low octave content: prefer a root near the bass note (lowest pitch).
    let bass_pc = (pitches.iter().min().unwrap() % 12) as u8;

    const QUALS: [ChordQuality; 12] = [
        ChordQuality::Maj, ChordQuality::Min, ChordQuality::Dom7, ChordQuality::Min7,
        ChordQuality::Maj7, ChordQuality::Dim, ChordQuality::Aug, ChordQuality::Sus4,
        ChordQuality::Sus2, ChordQuality::Dim7, ChordQuality::Six, ChordQuality::Min7b5,
    ];
    let mut best: Option<(f32, Chord)> = None;
    for root in 0..12u8 {
        for q in QUALS {
            let mask = q.mask(root);
            // Score: present chord tones add, missing important tones subtract,
            // out-of-chord notes subtract, bass-on-root bonus.
            let mut s = 0f32;
            let mut have = [0f32; 12];
            for i in 0..12 { have[i] = pc[i]; }
            for i in 0..12 {
                let in_chord = (mask >> i) & 1 == 1;
                if in_chord {
                    s += have[i];
                    if have[i] <= 0.0 { s -= 0.35; } // missing chord tone
                } else {
                    s -= have[i] * 0.8;              // foreign note
                }
            }
            if bass_pc == root { s += 0.6; }
            if best.as_ref().map(|(bs, _)| s > *bs).unwrap_or(true) {
                best = Some((s, Chord { root, quality: q }));
            }
        }
    }
    best.map(|(_, c)| c).unwrap_or_default()
}

/// Build a beat-synchronous chord track from a collection of harmony notes.
/// One chord per `chords_per_bar` grid slots, detected from the notes active
/// in that window.
pub fn detect_chords(
    harmony: &[(u32, u8, u32, u8)], ppq: u32, bars: u32, beats_per_bar: u32, chords_per_bar: u32,
) -> qrm_core::scale::ChordTrack {
    use qrm_core::scale::ChordTrack;
    let total_beats = bars * beats_per_bar;
    let nslots = (total_beats / chords_per_bar.max(1)).max(1) as usize;
    let slot_len = ppq * beats_per_bar / chords_per_bar.max(1);
    let mut slots = vec![qrm_core::scale::Chord::default(); nslots];
    // Collect notes per slot.
    let mut per_slot: Vec<Vec<u8>> = vec![Vec::new(); nslots];
    for &(t, k, d, _) in harmony {
        let s0 = t / slot_len;
        let s1 = (t + d) / slot_len;
        for s in s0..s1.min(nslots as u32).max(s0 + 1) {
            if (s as usize) < nslots {
                per_slot[s as usize].push(k);
            }
        }
    }
    for (i, ps) in per_slot.iter_mut().enumerate() {
        ps.sort_unstable();
        ps.dedup();
        slots[i] = fit_chord(ps);
    }
    // Smooth: extend a chord into an empty slot if the next slot has no notes.
    let mut prev = slots[0];
    for s in slots.iter_mut() {
        if s.quality == qrm_core::scale::ChordQuality::None { *s = prev; }
        else { prev = *s; }
    }
    ChordTrack { slots, beats_per_slot: chords_per_bar as u8 }
}

/// Convert a parsed MIDI file into quantised role tracks plus a harmonic layer.
/// Polyphonic non-drum tracks are separated into a monophonic lead (top voice)
/// and a chord progression, because the IR cell model cannot hold chords.
pub fn to_role_tracks(
    m: &MidiSong, div: u32,
) -> (Vec<RoleTrack>, u32, qrm_core::scale::ChordTrack) {
    let spb = div * m.meter.0 as u32;
    let q = |t: u32| -> u32 { ((t as u64 * div as u64 + m.ppq as u64 / 2) / m.ppq as u64) as u32 };
    let mut out: Vec<RoleTrack> = Vec::new();
    let mut maxstep = 0u32;
    let mut harmony_pool: Vec<(u32, u8, u32, u8)> = Vec::new();
    let mut has_melody = false;

    for (_, prog, is_drum, notes) in &m.tracks {
        if *is_drum {
            let mut by: HashMap<u8, Vec<Note>> = HashMap::new();
            for &(t, k, _d, v) in notes {
                let r = drum_role(k);
                let s = q(t); maxstep = maxstep.max(s);
                by.entry(r as u8).or_default().push(Note {
                    step: s, deg: r as i8, oct: 0, dur: 1, vel: (v / 8).clamp(1, 15) });
            }
            for (r, mut n) in by {
                n.sort_by_key(|x| x.step); n.dedup_by_key(|x| x.step);
                out.push(RoleTrack { role: Role::from_u8(r), notes: n, steps_per_bar: spb, bars: 0 });
            }
            continue;
        }
        // Non-drum: separate melody (top voice) from harmony.
        let (mel, harm) = separate_piano(notes);
        if !mel.is_empty() {
            has_melody = true;
            let n: Vec<Note> = mel.iter().map(|&(t, k, d, v)| {
                let s = q(t); maxstep = maxstep.max(s);
                Note { step: s, deg: k as i8, oct: 0,
                       dur: q(d).clamp(1, 15) as u8, vel: (v / 8).clamp(1, 15) }
            }).collect();
            out.push(RoleTrack { role: Role::Lead, notes: n, steps_per_bar: spb, bars: 0 });
        }
        harmony_pool.extend(harm);
        let _ = prog;
    }

    let bars = (maxstep / spb.max(1) + 1).max(1);
    for t in out.iter_mut() { t.bars = bars; }

    // Harmonic layer: one chord per bar from the non-melody notes.
    let chords = if has_melody && !harmony_pool.is_empty() {
        detect_chords(&harmony_pool, m.ppq, bars, m.meter.0 as u32, 1)
    } else {
        qrm_core::scale::ChordTrack::default()
    };
    (out, bars, chords)
}
