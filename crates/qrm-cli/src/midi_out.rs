//! Minimal SMF (MIDI file) writer, used by `qrm export-midi`.
//!
//! The decoder path is deterministic, so the exported MIDI is a faithful,
//! debuggable view of exactly what the symbolic program expands to.

pub struct MidiTrack {
    pub name: String,
    pub channel: u8,
    /// (tick, note, velocity, duration_ticks)
    pub notes: Vec<(u32, u8, u8, u32)>,
}

pub struct MidiFile {
    pub ppq: u16,
    pub tempo_us: u32, // microseconds per quarter note
    pub tracks: Vec<MidiTrack>,
}

fn varlen(out: &mut Vec<u8>, mut v: u32) {
    // Build the 7-bit groups, low first.
    let mut groups = [0u8; 4];
    let mut n = 0usize;
    loop {
        groups[n] = (v & 0x7F) as u8;
        n += 1;
        v >>= 7;
        if v == 0 { break; }
    }
    for (i, g) in groups[..n].iter().enumerate().rev() {
        out.push(if i > 0 { *g | 0x80 } else { *g });
    }
}

fn u16be(out: &mut Vec<u8>, v: u16) {
    out.push((v >> 8) as u8);
    out.push(v as u8);
}

fn u32be(out: &mut Vec<u8>, v: u32) {
    out.push((v >> 24) as u8);
    out.push((v >> 16) as u8);
    out.push((v >> 8) as u8);
    out.push(v as u8);
}

pub fn write_smf(m: &MidiFile) -> Vec<u8> {
    // Format 1: one conductor track (tempo) plus one track per role.
    let ntrks = m.tracks.len() + 1;
    let mut out = Vec::new();
    out.extend_from_slice(b"MThd");
    u32be(&mut out, 6);
    u16be(&mut out, 1); // format 1
    u16be(&mut out, ntrks as u16);
    u16be(&mut out, m.ppq);

    // Conductor track: tempo.
    let mut conductor = Vec::new();
    varlen(&mut conductor, 0);
    conductor.extend_from_slice(&[0xFF, 0x51, 0x03]);
    conductor.push((m.tempo_us >> 16) as u8);
    conductor.push((m.tempo_us >> 8) as u8);
    conductor.push(m.tempo_us as u8);
    varlen(&mut conductor, 0);
    conductor.extend_from_slice(&[0xFF, 0x2F, 0x00]);
    out.extend_from_slice(b"MTrk");
    u32be(&mut out, conductor.len() as u32);
    out.extend_from_slice(&conductor);

    for t in &m.tracks {
        let mut ev = Vec::new();
        // Track name.
        varlen(&mut ev, 0);
        ev.push(0xFF);
        ev.push(0x03);
        ev.push(t.name.len() as u8);
        ev.extend_from_slice(t.name.as_bytes());

        // Program change (a generic piano-ish program per channel).
        varlen(&mut ev, 0);
        ev.push(0xC0 | (t.channel & 0x0F));
        ev.push(0x00);

        // Merge note-on / note-off into a single timeline.
        let mut events: Vec<(u32, u8, u8, u8)> = Vec::new(); // (tick, type, note, vel)
        for &(tick, note, vel, dur) in &t.notes {
            if vel == 0 { continue; }
            events.push((tick, 0x90, note, vel));
            events.push((tick + dur, 0x80, note, vel));
        }
        events.sort_by_key(|e| e.0);

        let mut last = 0u32;
        for (tick, kind, note, vel) in events {
            let dt = tick.saturating_sub(last);
            last = tick;
            varlen(&mut ev, dt);
            ev.push(kind | (t.channel & 0x0F));
            ev.push(note);
            ev.push(vel);
        }
        // End of track.
        varlen(&mut ev, 0);
        ev.extend_from_slice(&[0xFF, 0x2F, 0x00]);

        out.extend_from_slice(b"MTrk");
        u32be(&mut out, ev.len() as u32);
        out.extend_from_slice(&ev);
    }
    out
}
