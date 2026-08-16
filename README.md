# QRM

Put music in a QR code.

This is a **research prototype**, not a product. Expect rough edges,
half-finished ideas, and API changes at any time.

## What it does

QRM compresses a piece of music down to a few thousand bytes - small enough to
fit in a single QR code - using a purpose-built intermediate representation, a probability model, and a rate–distortion optimizer
(RDO) that fits a hard byte budget while keeping the music recognizable.

## Try it

```sh
cargo run --release -- encode data/twinkle-twinkle-little-star.mid --output twinkle.qrm
cargo run --release -- render twinkle.qrm --output twinkle.wav
cargo run --release -- diff twinkle.qrm data/twinkle-twinkle-little-star.mid
```

## Status

The MIDI path round-trips cleanly (melody + harmony, ~150 bytes). The MP3 path
fits real budgets (2949 bytes) while keeping melody, harmony, and bass
recognizable. Musical-fidelity metrics live in `qrm diff`.

## License

TBD - research use only for now.
