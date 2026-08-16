# QRM - Bitstream Specification, Version 1

**Normative.** Everything in this document is binding on every QRM
implementation. Where this document and the reference implementation in
`crates/` disagree, this document wins; report the discrepancy.

QRM encodes a piece of music as a *straight-line program* over a factorised
pool, then compresses that program with an adaptive context-mixing arithmetic
coder, then transports the resulting bit string in an arbitrary radix so it can
live in a QR symbol, a file, or a URL.

The single most important correctness device is that **the encoder and the
decoder are one code path**: the bitstream code in `qrm-codec` is written once,
generic over a `Coder` trait, and the encoder feeds real values while the
decoder feeds zeros and keeps the returns. It is structurally impossible for
the two sides to disagree.

---

## 1. Layering

Three independent layers, in strict order:

| Layer | Crate | Responsibility |
|---|---|---|
| Probability | `qrm-cm` | Produces `P(bit == 1)` for a given context. No knowledge of transport. |
| Bitstream | `qrm-codec` | The exact traversal of the IR, generic over the coder. Produces a *bit string*. |
| Transport | `qrm-cm::transport` | Converts the finalised bit string into digits of an arbitrary radix (256, 45, 62, …). |

The probability model and the transport never touch. This is why the same
model targets a QR alphanumeric symbol, a binary file, a Data Matrix or a
URL-safe string without changing a single probability.

### 1.1 The arithmetic coder

Binary arithmetic coder, Witten–Neal–Cleary style with pending-bit carry
handling, 32-bit window, 12-bit probabilities (`PSCALE = 4096`). Its output is
a pure bit string with no byte alignment assumptions - exactly what the
transport needs. `finish()` appends enough zero bits for the decoder's 32-bit
lookahead register.

### 1.2 The transport

The entire bit string is treated as one big integer (with a leading sentinel
`1` bit so leading zeros survive the round trip) and converted to the target
radix. Total loss is bounded by a single digit regardless of radix. Compare
Base45's 5.33 bits/char against `log2(45) = 5.4919` bits/char: at QR v40 scale
this is an ~89-byte saving.

| Radix | Purpose |
|---|---|
| 256 | binary file / QR byte segment |
| 45 | QR alphanumeric segment - **the recommended default** |
| 62 | URL-safe string |

The alphanumeric alphabet is the normative ISO/IEC 18004 order:

```
0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:
```

For radix 256 the bit length is not recoverable from the digits alone; the
framing (below) records `nbits`. For radix 45/62 the sentinel makes the length
recoverable.

### 1.3 Capacity

The maximum usable payload at the top QR version, ECC L:

| Transport | Payload bits | Notes |
|---|---|---|
| 40-L byte | 23,624 bits = 2,953 B | 4,296 char × 8 bits − overhead |
| 40-L radix-45 | ≈ 23,580 bits ≈ 2,947 B | 4,296 alnum chars; recommended default |

---

## 2. Framing (the `.qrm` file)

The `.qrm` file wraps the container digits with minimal framing:

```
offset  size  field
0       4     magic        "QRM1"
4       1     version      1
5       1     radix id     0 = byte, 1 = alnum45, 2 = base62
6       1     profile      0..7 (selects the prior set)
7       4     nbits        LE u32, the bit length of the payload
11      ..    digits       rendered digits for the radix
```

**A QR payload omits the framing.** The QR symbol carries exactly the digit
bytes, so the QR bytes and the file body are identical for a given radix. The
consequence is that the profile is not in the QR payload; a scanner recovers it
by trying each of the eight prior sets and accepting the one whose decoded
`profile` field (which is coded prior-free, so it always decodes to the true
value) matches the set used. See §7.3.

---

## 3. The intermediate representation

The in-memory representation is defined by `qrm_core::ir` and is identical on
both sides of the codec. All limits are normative:

| Pool | Limit |
|---|---|
| patches | 16 |
| cells | 512 |
| nodes | 1024 |
| tracks | 16 |
| pool entries (rhythm / pitch / artic) | 512 each |
| rendered events | 200,000 |
| rendered ticks | 96 × 4 × 2048 |

Normative constants: `SAMPLE_RATE = 44100`, `TICKS_PER_BEAT = 96`. Grid
divisions per beat are drawn from `GRID_DIVS = [1, 2, 3, 4, 6, 8, 12, 16]`; a
`grid_div` value is an index into this table.

### 3.1 Pitches are never stored as MIDI numbers

A pitch is a `(degree, octave, alt)` triple relative to a `KeyCtx` (tonic,
mode, global transposition). `KeyCtx::resolve` maps it to a MIDI pitch; the
mode supplies both the intervals and a per-degree stability weight used as an
entropy-coding prior and an RDO salience term.

This is the single largest entropy saving in the format: the same pitch as a
raw MIDI number is ~5.5 bits of entropy; as a scale degree in context it is
~2.4 bits.

### 3.2 The pools

Three orthogonal pools, each entry consumed *cyclically* by the cells that
reference it:

- **Rhythm** - a `(steps, mask)` bitmask over grid steps.
- **PitchSeq** - parallel `deg` / `oct` / `alt` vectors.
- **Artic** - parallel `dur` / `vel` vectors.

A cell binds one entry from each pool plus `role`, `pitch_retro` and `rot`.
Because the three streams have independent lengths and are read modulo their
own length, short data produce long patterns for free: `rhythm = 16 steps ×
pitch = [0,4,7]` yields a 48-step pattern at the price of 19 values. Length
mismatches are a feature, not a bug.

### 3.3 The SLP

The straight-line program is a DAG with a structural invariant:

> Node `i` may only reference nodes `< i`.

This makes cycles structurally impossible and lets the decoder evaluate the
program in a single forward pass. `Song::validate` enforces it; a decoder MUST
call `validate` before rendering.

Node kinds: `Cell`, `Seq`, `Repeat`, `Transpose`, `Diatonic`, `Invert`,
`Retro`, `TimeScale`, `Mask`, `Overlay`, `Humanize`, `Variant`, `Gen`, `Rest`.

`Diatonic` transposition is musically far more often correct than chromatic
`Transpose`, and it codes cheaper - pitch content is written in scale degrees,
so a diatonic shift is one small integer.

### 3.4 The synth

`qrm-vm` is a fixed-point synthesiser. **No floating point appears anywhere in
it** (`clippy::float_arithmetic` is denied). Formats: audio Q1.31, control
Q16.16, phase a wrapping `u32`. All transcendental functions come from
`const fn`-built integer tables, so the output is bit-identical on
x86_64, aarch64 and wasm32. A patch is a small stack program of DSP units
(`Osc`, `Env`, `Lfo`, `Svf`, `Dist`, `Crush`, `Send`/`Recv`, …).

---

## 4. The bitstream - normative traversal

The whole song is coded in a fixed stage order. **This order is a correctness
requirement, not a convenience:**

```
stage 0  header          version, profile, bpm, meter, grid, key, swing,
                         groove, bars, tempo curve, master bus
stage 1  chords          run-length coded, circle-of-fifths root prior
stage 2  pool counts     rhythm / pitch / artic entry counts
         cells           role + references (indices valid once counts known)
stage 3  rhythms         contents, role hints now derivable from cells
stage 4  pitches         contents
stage 5  artics          contents
stage 6  nodes           the SLP
stage 7  patches         synth programs (preset shortcut or full program)
stage 8  tracks
```

The pool *counts* are coded before the cells so the cells' references are
decodable; the cells are coded before the pool *contents* so the role hints the
pool coders use are derivable identically on both sides. Coding the pools
after the cells with cell-derived hints, but without the count-then-cells-then-
contents ordering, would make the encoder and decoder disagree. `qrm inspect`
uses the same stage boundaries to attribute bytes to sections.

### 4.1 Coding primitives

All fields code through the `Coder` trait:

- `u(cw, nbits, v)` - fixed-width MSB-first tree-coded unsigned. Each bit is
  coded under its own context (field + path + depth).
- `flag(cw, v)` - `u(1)`.
- `ue(cw, v)` - Exp-Golomb (unary prefix + suffix), cheap for small values.
- `se` / `i` - zigzag + Exp-Golomb / zigzag + fixed-width signed.
- `len(cw, v)` - length via `ue`.

A `Cw` carries the semantic context: a field id `f` (normative - changing a
value changes the bitstream), the tight/mid/broad contexts `a`/`b`/`c`, an
optional SLP prediction `pred` fused into the long-range context, and an
optional static-prior selector `pf`.

### 4.2 Rhythm coding

Three modes, chosen greedily by the encoder, costed exactly by the model:

1. **raw** - one bit per grid step with a metric-position prior;
2. **euclidean** - `E(k, steps, rot)`, six bits each;
3. **XOR delta** - sparse bit differences against an earlier pool entry.

### 4.3 Pitch coding

Degrees are coded as deltas from the previous degree with the corpus prior
applied - this is where the biggest single saving lives. A pitch sequence may
also be coded as a transposition of an earlier one.

---

## 5. The probability model

`qrm-cm::model` implements lpaq-class adaptive context mixing: six hashed
counter tables (the *experts*), a gated logistic mixer updated by gradient
descent per bit, two SSE/APM calibration stages, and a song-adaptive rolling
history context. The SLP prediction is injected into the long-range context
word - this is the fusion point where the grammar layer informs the entropy
layer.

### 5.1 Static priors

Eight `PriorSet` bundles (generic, pop, edm, rock, classical, jazz, chiptune,
ambient) are frozen into the decoder. Each is a set of cumulative
distributions over the coding alphabets of the *degree / interval / dur / vel /
step / oct / chord-quality / root-move* fields, indexed by (role, metric,
tone-class) contexts.

**The frozen-prior rule.** A printed QR code is ROM. Once a prior set id ships,
its meaning never changes; future versions *add* sets, never modify existing
ones. `qrm train` produces a `.qrmp` prior set that can be supplied as external
framing; it is not a format version bump.

### 5.2 The cost oracle

`qrm_cm::model::CostCoder` runs the full model but emits nothing, returning the
exact accumulated rate. The RDO loop uses it to measure every candidate
operation to the fraction of a bit. There is no estimation anywhere in the rate
path.

---

## 6. Profiles and the RDO

A `profile` is a 3-bit id selecting an immutable bundle of priors, RDO
weights and synth defaults. `qrm-rdo` fits a song to a byte budget via the
standard `min(D + λR)` machinery: generate a menu of lossy simplifications
(drop notes by salience, coarsen articulation, truncate pitch material, drop
whole cells, prune pools, drop whole tracks), measure each exactly with the
cost oracle, apply the one minimising `ΔD + λΔR`, and bisect λ. The RDO is
*encoder-only*; a decoder never runs it.

Salience is a time-span-reduction-flavoured score (`qrm_core::salience`):
metric position, harmonic function relative to the active chord, melodic
contour, duration, velocity, role weight. A size-constrained encode must sound
like a *reduction* of the piece, not a broken version of it.

The degradation ladder is musical, not arbitrary. `DropCell` removes the
lowest-salience cells first: weak metric positions and non-chord tones are
sacrificed before downbeats and chord tones, and lead-role material before
accompaniment. `DropTrack` may only target the single least-priority track
(Lead > Bass > Chord > Pad > Arp > drums), so the melody is never deleted as a
whole while accompaniment survives. The decoded melody therefore degrades
phrase-by-phrase (whole cells), and even at extreme budgets the lead retains
its contour.

The RDO must never annihilate the song: at least one track and one cell always
survive.

### 6.1 Harmonic representation and musical identity

Harmony lives in two layers. The explicit `ChordTrack` (in `header.chords`)
codes the chord progression; `qrm-vm` renders it as a deterministic harmony bed
(root in octave 2, 3rd/5th/7th in octave 3) so the accompaniment is audible even
after the RDO has dropped every raw chord note. Because the chord table is
structurally tiny, the progression survives every budget (verified: chroma
correlation ~1.00 down to a 480-byte file).

Front-ends separate the two musical functions that MIDI and transcribed audio
both contain: the *melody* (top voice) becomes the `lead` track, and everything
below it becomes harmony/chords. This is what lets the RDO protect the melody:
lead cells are the most salient, so they are reduced last and least.

Musical fidelity is measured by `qrm diff` against a MIDI or `.qrm` reference
(melody contour and onset retention on a beat grid, plus chroma/harmony
correlation and per-role retention). These are the gate for the end-to-end
tests in `qrm-rdo`.

---

## 7. Determinism and testing

### 7.1 Synth determinism

`qrm-vm` is a separate crate with `#![deny(clippy::float_arithmetic)]`. The
sin/exp tables are computed at compile time by integer arithmetic only, so
they are byte-identical on every target. CI runs the same golden PCM corpus on
`x86_64-linux`, `aarch64-darwin` and `wasm32-wasi` and compares SHA-256 of the
rendered PCM; a mismatch fails the build.

### 7.2 Test vectors

`vectors/` holds golden `.qrm` containers and the SHA-256 of the PCM they must
render to. A decoder that passes the vectors is a correct decoder.

### 7.3 Profile recovery on scan

Because the QR payload carries no framing, a scanner decodes with each of the
eight built-in prior sets and accepts the result whose decoded `profile` field
equals the set used. The `profile` field is coded first in the stream with no
static prior, so its bits decode identically under any prior set - the check is
therefore exact, not heuristic.

---

## 8. Compatibility

This document and `FORMAT_VERSION = 1` freeze the bitstream. Changes that add
structure (new node kinds, new stages, new prior sets) are format *extensions*
and must be gated behind a new version; changes to field ids, the traversal
order, the arithmetic coder, the scale system, or any frozen prior set are
forbidden without a version bump and new test vectors.
