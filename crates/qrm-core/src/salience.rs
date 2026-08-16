//! Time-span-reduction-flavoured note salience. Drives which events the RDO
//! loop is allowed to discard first, so that a size-constrained encode sounds
//! like a *reduction* of the piece rather than a broken version of it.

use crate::eval::RenderedEvent;
use crate::ir::Role;
use crate::profile::RdoWeights;
use crate::scale::{Chord, KeyCtx};
use crate::TICKS_PER_BEAT;
use alloc::vec::Vec;

/// Metric strength of a tick, 0..=4 (4 = downbeat).
pub fn metric_level(tick: u32, meter_num: u8) -> u8 {
    let bar = TICKS_PER_BEAT * meter_num.max(1) as u32;
    if tick.is_multiple_of(bar) { 4 }
    else if tick.is_multiple_of(TICKS_PER_BEAT) { 3 }
    else if tick.is_multiple_of(TICKS_PER_BEAT / 2) { 2 }
    else if tick.is_multiple_of(TICKS_PER_BEAT / 4) { 1 }
    else { 0 }
}

/// Compute a salience score per event. Higher = more expensive to lose.
pub fn score(
    events: &[RenderedEvent],
    role: Role,
    key: &KeyCtx,
    chord_at: impl Fn(u32) -> Chord,
    meter_num: u8,
    w: &RdoWeights,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(events.len());
    let rw = w.role[role as usize] as u32;
    for (i, e) in events.iter().enumerate() {
        let mut s = 256u32;
        // Metric position.
        let ml = metric_level(e.tick, meter_num) as u32;
        s = s * (128 + ml * 64) / 128;
        if ml == 4 { s = s * w.downbeat as u32 / 256; }
        // Harmonic function.
        if !role.is_drum() {
            let midi = key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32;
            let cls = chord_at(e.tick).tone_class(midi, key);
            s = s * match cls { 0 => 200, 1 => 165, 2 => 150, 3 => 130, 4 => 110, _ => 95 } / 128;
            // Melodic contour: local extrema carry the tune.
            let prev = if i > 0 { events[i - 1].degree } else { e.degree };
            let next = if i + 1 < events.len() { events[i + 1].degree } else { e.degree };
            if (e.degree - prev).signum() != (next - e.degree).signum() { s = s * 150 / 128; }
            // Long notes matter more.
            s += (e.dur.min(TICKS_PER_BEAT * 4) * 64) / TICKS_PER_BEAT;
        }
        // Velocity: ghost notes are cheap.
        s = s * (64 + e.vel as u32 * 12) / 128;
        // Phrase boundaries.
        if i == 0 || i + 1 == events.len() { s = s * 144 / 128; }
        out.push(s * rw / 256);
    }
    out
}
