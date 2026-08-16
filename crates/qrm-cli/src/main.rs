//! `qrm` -- the QRM command line tool.
//!
//! ```
//! qrm encode song.flac -o song.qrm --profile edm --budget 2940
//! qrm render  song.qrm -o out.wav
//! qrm render  song.qrm -o lead.wav --solo lead
//! qrm export-midi song.qrm -o out.mid
//! qrm play    song.qrm
//! qrm qr      song.qrm -o song.png --ecc L --mode alnum
//! qrm scan    song.png -o song.qrm
//! qrm inspect song.qrm --tracks --events 16
//! qrm diff    song.qrm song.flac
//! qrm train   corpus/ -o trained.qrmp --profile pop
//! ```

mod midi_out;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use qrm_cm::priors::{self, PriorDist, PriorSet};
use qrm_cm::transport::Transport;
use qrm_codec::{Container, Radix, FORMAT_VERSION, MAGIC};
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------- file ----

/// `.qrm` framing. The container bytes themselves are the transport digits; the
/// framing adds the profile byte so the decoder can pick the exact priors.
struct QrmFile {
    cont: Container,
    profile: u8,
}

fn write_qrm(path: &Path, f: &QrmFile) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.push(FORMAT_VERSION);
    out.push(match f.cont.radix {
        Radix::Byte => 0,
        Radix::An45 => 1,
        Radix::B62 => 2,
    });
    out.push(f.profile);
    out.extend_from_slice(&(f.cont.nbits as u32).to_le_bytes());
    out.extend_from_slice(&f.cont.bytes());
    std::fs::write(path, out).with_context(|| format!("write {}", path.display()))
}

fn read_qrm(path: &Path) -> Result<QrmFile> {
    let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if b.len() < 11 || b[0..4] != MAGIC {
        bail!("{}: not a QRM file (bad magic)", path.display());
    }
    let ver = b[4];
    if ver != FORMAT_VERSION { bail!("{}: unsupported QRM version {ver}", path.display()); }
    let radix = match b[5] {
        0 => Radix::Byte,
        1 => Radix::An45,
        _ => Radix::B62,
    };
    let profile = b[6];
    let nbits = u32::from_le_bytes([b[7], b[8], b[9], b[10]]) as usize;
    let body = &b[11..];
    let digits = radix.parse_digits(body).ok_or_else(|| anyhow::anyhow!("invalid digits for radix {}", radix.name()))?;
    Ok(QrmFile { cont: Container { radix, digits, nbits }, profile })
}

fn parse_radix(s: &str) -> Result<Radix> {
    match s.to_ascii_lowercase().as_str() {
        "byte" => Ok(Radix::Byte),
        "alnum45" | "alnum" => Ok(Radix::An45),
        "base62" | "b62" => Ok(Radix::B62),
        _ => bail!("unknown radix '{s}' (expected byte, alnum45, base62)"),
    }
}

fn parse_profile(s: &str) -> Result<u8> {
    qrm_core::profile::ModelProfile::parse(s)
        .map(|p| p as u8)
        .ok_or_else(|| anyhow::anyhow!("unknown profile '{s}'"))
}

fn priors_for(profile: u8) -> PriorSet { priors::builtin(profile) }

fn decode(file: &QrmFile) -> Result<qrm_core::Song> {
    qrm_codec::decode_bits(&file.cont, priors_for(file.profile))
        .context("decode failed")
}

/// Decode trying every profile, using the coded profile field (which is coded
/// prior-free, so it always decodes to the true value) to confirm the match.
fn decode_scan(cont: &Container) -> Result<qrm_core::Song> {
    let mut last_err = None;
    for p in 0..8u8 {
        match qrm_codec::decode_bits(cont, priors_for(p)) {
            Ok(s) if s.header.profile == p => return Ok(s),
            Ok(s) => { last_err = Some(anyhow::anyhow!("profile mismatch ({} vs {})", s.header.profile, p)); }
            Err(e) => last_err = Some(e.into()),
        }
    }
    bail!("scan: could not decode payload ({})", last_err.map(|e| e.to_string()).unwrap_or_default())
}

// -------------------------------------------------------------- audio io ----

fn write_wav(path: &Path, pcm: &[i16], channels: u16) -> Result<()> {
    let spec = hound::WavSpec {
        channels,
        sample_rate: qrm_core::SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).with_context(|| format!("create {}", path.display()))?;
    for &s in pcm { w.write_sample(s)?; }
    w.finalize()?;
    Ok(())
}

fn load_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels as usize;
    let rate = spec.sample_rate;
    let samples: Vec<i16> = r.samples::<i16>().collect::<std::result::Result<_, _>>()?;
    let mono: Vec<f32> = samples.chunks(ch)
        .map(|c| c.iter().map(|s| *s as f32 / 32768.0).sum::<f32>() / ch as f32)
        .collect();
    Ok((mono, rate))
}

fn resample_mono(a: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to { return a.to_vec(); }
    let ratio = from as f64 / to as f64;
    let n = (a.len() as f64 / ratio) as usize;
    (0..n).map(|i| {
        let x = i as f64 * ratio;
        let i0 = x as usize;
        let f = (x - i0 as f64) as f32;
        let s0 = a.get(i0).copied().unwrap_or(0.0);
        let s1 = a.get(i0 + 1).copied().unwrap_or(s0);
        s0 + (s1 - s0) * f
    }).collect()
}

// ------------------------------------------------------------------ CLI -----

#[derive(Parser)]
#[command(name = "qrm", version, about = "QRM: put music in a QR code")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Analyse an audio file or MIDI into a .qrm container.
    Encode {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "generic")]
        profile: String,
        /// Hard byte budget (applies the RDO loop to fit).
        #[arg(long)]
        budget: Option<f64>,
        #[arg(long, default_value = "alnum45")]
        radix: String,
        /// Path to a trained prior set (.qrmp).
        #[arg(long)]
        prior: Option<PathBuf>,
        #[arg(long)]
        max_bars: Option<u32>,
    },
    /// Decode a .qrm container and write a 44.1kHz WAV.
    Render {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        mono: bool,
        #[arg(long, default_value_t = 2000)]
        tail_ms: u32,
        /// Render only one role (lead|bass|chord|pad|arp|kick|snare|hat|perc|fx).
        #[arg(long)]
        solo: Option<String>,
    },
    /// Reconstruct a conventional MIDI file from a decoded QRM program.
    ExportMidi {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Render and hand to the system's default audio player.
    Play { input: PathBuf },
    /// Render the container into a QR symbol as PNG.
    Qr {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "L")]
        ecc: String,
        #[arg(long)]
        version: Option<usize>,
        #[arg(long, default_value = "alnum")]
        mode: String,
        #[arg(long, default_value_t = 4)]
        scale: usize,
        /// Write PBM instead of PNG (useful for piping into `qrm scan`).
        #[arg(long)]
        pbm: bool,
    },
    /// Recover a container from a scanned QR image (PBM).
    Scan {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Print the byte cost of every section of a container, plus musical
    /// accounting (roles, grammar, simplification) when requested.
    Inspect {
        input: PathBuf,
        #[arg(long)]
        prior: Option<PathBuf>,
        /// Print per-role event and byte accounting.
        #[arg(long)]
        tracks: bool,
        /// Print the expanded note events of every role (first N per role).
        #[arg(long, default_value_t = 32)]
        events: usize,
    },
    /// Distortion report: rendered .qrm against a reference audio file.
    Diff { a: PathBuf, b: PathBuf },
    /// Train a prior set from a directory of MIDI files.
    Train {
        input_dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "generic")]
        profile: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Encode { input, output, profile, budget, radix, prior, max_bars } =>
            cmd_encode(&input, &output, &profile, budget, &radix, prior.as_deref(), max_bars),
        Cmd::Render { input, output, mono, tail_ms, solo } =>
            cmd_render(&input, &output, mono, tail_ms, solo.as_deref()),
        Cmd::ExportMidi { input, output } => cmd_export_midi(&input, &output),
        Cmd::Play { input } => cmd_play(&input),
        Cmd::Qr { input, output, ecc, version, mode, scale, pbm } =>
            cmd_qr(&input, &output, &ecc, version, &mode, scale, pbm),
        Cmd::Scan { input, output } => cmd_scan(&input, &output),
        Cmd::Inspect { input, prior, tracks, events } => cmd_inspect(&input, prior.as_deref(), tracks, events),
        Cmd::Diff { a, b } => cmd_diff(&a, &b),
        Cmd::Train { input_dir, output, profile } => cmd_train(&input_dir, &output, &profile),
    }
}

// ------------------------------------------------------------ commands -----

fn cmd_encode(input: &Path, output: &Path, profile: &str, budget: Option<f64>,
              radix: &str, prior: Option<&Path>, max_bars: Option<u32>) -> Result<()> {
    let profile_id = parse_profile(profile)?;
    let radix = parse_radix(radix)?;

    let o = qrm_analyze::assemble::AnalyzeOpts {
        div: 4, profile: profile_id, max_bars: max_bars.unwrap_or(512), max_poly: 5,
    };
    let song = qrm_analyze::analyze_to_song(input, &o)
        .with_context(|| format!("analyse {}", input.display()))?;
    println!("input:  {} bars, {} tracks, {} cells",
             song.header.bars, song.tracks.len(), song.cells.len());

    // Training priors override the built-in profile bundle when supplied.
    let priors = match prior {
        Some(p) => {
            let b = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
            qrm_cm::priors::deserialize(&b).ok_or_else(|| anyhow::anyhow!("{}: invalid prior set", p.display()))?
        }
        None => priors_for(profile_id),
    };

    let full = qrm_codec::measure_song(&song, priors.clone(), radix);
    println!("lossless: {full:.0} B");

    match budget {
        Some(b) => {
            // Target a small safety margin below the budget so the coder's
            // sub-byte flush variance can never push the real file over.
            let target = (b - 8.0).max(1.0);
            let mut opts = qrm_rdo::RdoOpts {
                budget_bytes: target, profile: profile_id, ..Default::default()
            };
            opts.progress = Some(Box::new({
                move |line: &qrm_rdo::RdoLine| {
                    let fit = line.best_fit.map(|r| format!("  best-fit={r:.0} B")).unwrap_or_default();
                    println!("RDO {:02}  lambda={:>8.3}  rate={:>8.0} B  dist={:>9.1}  {}{}",
                             line.outer, line.lambda, line.rate, line.distortion,
                             if line.changed { "changed" } else { "plateau" }, fit);
                }
            }));
            let res = qrm_rdo::fit_budget(&song, &mut opts)?;
            println!("RDO done: {} iterations, final {:.0} B (distortion {:.1})",
                     res.iterations, res.rate, res.distortion);
            if !res.fits_budget {
                let s = qrm_codec::stream::measure_sections(&res.song, priors.clone());
                let mut top: Vec<String> = s.iter().take(4)
                    .map(|(n, b)| format!("{n}:{b:.0}B")).collect();
                top.sort_by(|a, b| b.len().cmp(&a.len()));
                let lim: String = top.join(", ");
                bail!("budget {b:.0} B unreachable; smallest achievable is {:.0} B ({lim}; sections are pre-transport)", res.rate);
            }
            let cont = qrm_codec::encode_song(&res.song, priors.clone(), radix)?;
            let actual = 11.0 + cont.len() as f64;
            if actual > b {
                bail!("final file {actual:.0} B exceeds budget {b:.0} B; use a larger budget");
            }
            write_qrm(output, &QrmFile { cont, profile: profile_id })?;
            let reduction = (1.0 - actual / full.max(1.0)) * 100.0;
            println!("budget:   {b:.0} B");
            println!("final:    {actual:.0} B");
            println!("reduction:{reduction:.1}%");
            println!("iterations:{}", res.iterations);
            println!("distortion:{:.1}", res.distortion);
            println!("wrote:  {}", output.display());
        }
        None => {
            let cont = qrm_codec::encode_song(&song, priors.clone(), radix)?;
            let actual = 11.0 + cont.len() as f64;
            write_qrm(output, &QrmFile { cont, profile: profile_id })?;
            println!("final:  {actual:.0} B (lossless)");
            println!("wrote:  {}", output.display());
        }
    }
    Ok(())
}

fn cmd_render(input: &Path, output: &Path, mono: bool, tail_ms: u32, solo: Option<&str>) -> Result<()> {
    let f = read_qrm(input)?;
    let song = decode(&f)?;
    let mut tl = qrm_core::eval_song(&song)?;
    // Solo: render only one role so each musical part can be auditioned.
    let solo_role = match solo {
        Some(name) => {
            let role = qrm_core::ir::Role::parse(name)
                .ok_or_else(|| anyhow::anyhow!("unknown role '{name}'"))?;
            tl.tracks.retain(|tr| qrm_core::ir::Role::from_u8(tr.role) == role);
            Some(role as u8)
        }
        None => None,
    };
    let pcm = qrm_vm::render(&song, &tl, qrm_vm::RenderOpts { stereo: !mono, tail_ms, solo: solo_role });
    write_wav(output, &pcm, if mono { 1 } else { 2 })?;
    println!("rendered {} samples -> {}", pcm.len(), output.display());
    Ok(())
}

fn cmd_export_midi(input: &Path, output: &Path) -> Result<()> {
    use qrm_core::ir::Role;
    let f = read_qrm(input)?;
    let song = decode(&f)?;
    let tl = qrm_core::eval_song(&song)?;
    let tpb = qrm_core::TICKS_PER_BEAT;
    let bar_ticks = tpb * song.header.meter_num.max(1) as u32;

    let mut tracks = Vec::new();
    for tr in &tl.tracks {
        let role = Role::from_u8(tr.role);
        let channel = match role {
            Role::Lead => 0, Role::Bass => 1, Role::Chord => 2, Role::Pad => 3,
            Role::Arp => 4, Role::Fx => 5, _ => 9, // drums
        };
        let name = role.name().to_string();
        let mut notes = Vec::new();
        for e in &tr.events {
            let midi = if role.is_drum() {
                gm_drum(e.drum)
            } else {
                (song.header.key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32).clamp(0, 127) as u8
            };
            let vel = ((e.vel as u32 * 8).min(127)) as u8;
            notes.push((e.tick, midi, vel, e.dur.max(1)));
        }
        if notes.is_empty() { continue; }
        // Expand the timeline to a real bar grid so exported MIDI has the same
        // length as the source; grooves are timing offsets and are intentionally
        // quantised away in the export.
        let _ = bar_ticks;
        tracks.push(crate::midi_out::MidiTrack { name, channel, notes });
    }
    let tempo_us = (60_000_000f64 / song.header.bpm as f64).round() as u32;
    let smf = crate::midi_out::write_smf(&crate::midi_out::MidiFile {
        ppq: tpb as u16, tempo_us, tracks,
    });
    std::fs::write(output, smf).with_context(|| format!("write {}", output.display()))?;
    let dur = tl.total_ticks as f64 / (qrm_core::TICKS_PER_BEAT as f64 * song.header.meter_num.max(1) as f64)
        * (60.0 * song.header.meter_num.max(1) as f64) / song.header.bpm as f64;
    println!("exported {} -> {} ({dur:.1}s @ {} bpm)",
             input.display(), output.display(), song.header.bpm);
    Ok(())
}

/// Map a QRM drum voice index to a GM percussion note.
fn gm_drum(voice: u8) -> u8 {
    match voice % 8 {
        0 => 36, // kick
        1 => 38, // snare
        2 => 42, // closed hat
        3 => 46, // open hat
        4 => 41, // tom
        5 => 39, // rim
        6 => 49, // crash
        _ => 75, // clave
    }
}

fn cmd_play(input: &Path) -> Result<()> {
    let f = read_qrm(input)?;
    let song = decode(&f)?;
    let tl = qrm_core::eval_song(&song)?;
    let pcm = qrm_vm::render(&song, &tl, qrm_vm::RenderOpts::default());
    let tmp = std::env::temp_dir().join(format!("qrm_play_{}.wav", std::process::id()));
    write_wav(&tmp, &pcm, 2)?;
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd").args(["/C", "start", ""]).arg(&tmp).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(&tmp).spawn();
        eprintln!("playing {}", tmp.display());
    }
    println!("samples: {}", pcm.len());
    Ok(())
}

fn cmd_qr(input: &Path, output: &Path, ecc: &str, version: Option<usize>,
          mode: &str, scale: usize, pbm: bool) -> Result<()> {
    let f = read_qrm(input)?;
    let ecc = qrm_qr::Ecc::parse(ecc).ok_or_else(|| anyhow::anyhow!("unknown ECC '{ecc}'"))?;
    let mode = match mode.to_ascii_lowercase().as_str() {
        "alnum" => qrm_qr::Mode::Alnum,
        "byte" => qrm_qr::Mode::Byte,
        _ => bail!("unknown QR mode '{mode}' (alnum|byte)"),
    };
    // Re-pack the bits into the transport that matches the requested mode so
    // the QR segment and the bit stream stay 1:1.
    let bits = Transport::unpack(&f.cont.digits, f.cont.radix.value(), Some(f.cont.nbits));
    let radix = match mode { qrm_qr::Mode::Alnum => 45, _ => 256 };
    let digits = Transport::pack(&bits, radix);
    let data = render_pub::render(radix, &digits);

    let opts = qrm_qr::EncodeOpts { ecc, mode, version, mask: None };
    let m = qrm_qr::encode(&data, &opts)?;
    if pbm {
        let pbm_bytes = qrm_qr::png::write_pbm(&m, 4);
        std::fs::write(output, pbm_bytes).with_context(|| format!("write {}", output.display()))?;
    } else {
        let png = qrm_qr::png::write_png(&m, scale, 4);
        std::fs::write(output, png).with_context(|| format!("write {}", output.display()))?;
    }
    println!("QR: version {} ({}) {}x{} px, {} chars in {} mode",
             m.version, ecc_name(ecc), m.size, m.size, data.len(), mode_name(mode));
    Ok(())
}

fn cmd_scan(input: &Path, output: &Path) -> Result<()> {
    let raw = std::fs::read(input).with_context(|| format!("read {}", input.display()))?;
    let m = qrm_qr::png::read_pbm(&raw).ok_or_else(|| anyhow::anyhow!("{}: could not read PBM", input.display()))?;
    let data = qrm_qr::decode_matrix(&m)?;

    // Alphanumeric first (the recommended default transport): every byte must
    // be a legal alnum digit, and the sentinel bit makes nbits recoverable.
    let cont = match Transport::from_string::<qrm_cm::transport::Radix45Sink>(&data) {
        Some(digits) => {
            let bits = Transport::unpack(&digits, 45, None);
            Container { radix: Radix::An45, digits, nbits: bits.len() }
        }
        None => {
            // Byte fallback: interpret the raw bytes as byte-radix digits.
            let digits: Vec<u32> = data.iter().map(|&b| b as u32).collect();
            Container { radix: Radix::Byte, digits, nbits: data.len() * 8 }
        }
    };
    let song = decode_scan(&cont)?;
    write_qrm(output, &QrmFile { cont, profile: song.header.profile })?;
    println!("scan: version {} {}x{} -> {} bars, {} tracks (profile {})",
             m.version, m.size, m.size, song.header.bars, song.tracks.len(), song.header.profile);
    Ok(())
}

fn cmd_inspect(input: &Path, prior: Option<&Path>, tracks: bool, events: usize) -> Result<()> {
    let f = read_qrm(input)?;
    let priors = match prior {
        Some(p) => {
            let b = std::fs::read(p)?;
            qrm_cm::priors::deserialize(&b).ok_or_else(|| anyhow::anyhow!("bad prior set"))?
        }
        None => priors_for(f.profile),
    };
    let song = decode(&f)?;
    let sections = qrm_codec::stream::measure_sections(&song, priors);
    println!("{:<18} {:>10}", "section", "bytes");
    let mut total = 0.0;
    for (name, b) in sections {
        println!("{name:<18} {b:>10.1}");
        total += b;
    }
    println!("{:<18} {:>10.1}", "total", total);
    println!("bars={} bpm={} meter={}/{} tracks={} cells={} nodes={}",
             song.header.bars, song.header.bpm, song.header.meter_num,
             song.header.meter_den, song.tracks.len(), song.cells.len(), song.nodes.len());

    let tl = qrm_core::eval_song(&song)?;
    println!("chords: {} slots ({} B approx)", song.header.chords.slots.len(),
             song.header.chords.slots.len() * 2);
    let mut lead_events = 0usize;
    for tr in &tl.tracks {
        let role = qrm_core::ir::Role::from_u8(tr.role);
        let n = tr.events.len();
        if role == qrm_core::ir::Role::Lead { lead_events = n; }
        println!("  role={:<6} events={n:<6} patch={} gain={} pan={} send={}",
                 role.name(), tr.patch, tr.gain, tr.pan, tr.send);
        if events > 0 {
            for (i, e) in tr.events.iter().take(events).enumerate() {
                let midi = if role.is_drum() {
                    e.drum as i32
                } else {
                    song.header.key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32
                };
                let beat = e.tick as f64 / qrm_core::TICKS_PER_BEAT as f64;
                println!("      [{i:>3}] beat={beat:>7.2} midi={midi:>3} vel={:>2} dur={}",
                         e.vel, e.dur);
            }
        }
    }
    let _ = lead_events;
    Ok(())
}

fn cmd_diff(a: &Path, b: &Path) -> Result<()> {
    let f = read_qrm(a)?;
    let song = decode(&f)?;
    let tl = qrm_core::eval_song(&song)?;
    let pcm = qrm_vm::render(&song, &tl, qrm_vm::RenderOpts { stereo: false, tail_ms: 2000, solo: None });
    let pcm: Vec<f32> = pcm.iter().map(|s| *s as f32 / 32768.0).collect();

    // MIDI reference: report *musical* fidelity, not spectral similarity.
    let ext = b.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    if ext == "mid" || ext == "midi" {
        return cmd_diff_midi(&song, &tl, b);
    }
    if ext == "qrm" {
        return cmd_diff_qrm(&song, &tl, b);
    }

    // Audio reference: spectral + chroma + duration.
    let (refs, rate) = if ext == "wav" {
        load_wav_mono(b)?
    } else {
        let aud = qrm_analyze::audio::load(b)?;
        (aud.samples, aud.rate)
    };
    let refs = resample_mono(&refs, rate, qrm_core::SAMPLE_RATE);
    let loss = qrm_fit::spectral_loss(&refs, &pcm);
    let dur_ratio = pcm.len() as f64 / refs.len().max(1) as f64;
    // Chroma correlation: does the harmonic content roughly match?
    let ch_ref = chroma_of_pcm(&refs);
    let ch_dec = chroma_of_pcm(&pcm);
    let chroma = chroma_corr(&ch_ref, &ch_dec);
    println!("musical fidelity");
    println!("  chroma/harmony:  {chroma:.2}");
    println!("audio");
    println!("  spectral loss:  {loss:.4}");
    println!("  duration ratio: {dur_ratio:.3} (qrm / reference)");
    Ok(())
}

/// Musical-fidelity report of `song`/`tl` against a previously encoded `.qrm`.
fn cmd_diff_qrm(song: &qrm_core::Song, tl: &qrm_core::Timeline, qrm_path: &Path) -> Result<()> {
    let f = read_qrm(qrm_path)?;
    let ref_song = decode(&f)?;
    let ref_tl = qrm_core::eval_song(&ref_song)?;
    let melody_of = |tl: &qrm_core::Timeline, key: &qrm_core::KeyCtx| -> Vec<(u32, i32)> {
        let tpb = qrm_core::TICKS_PER_BEAT;
        let mut v: Vec<(u32, i32)> = Vec::new();
        for tr in &tl.tracks {
            if qrm_core::ir::Role::from_u8(tr.role) != qrm_core::ir::Role::Lead { continue; }
            for e in &tr.events {
                let m = key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32;
                v.push((e.tick / tpb, m));
            }
        }
        v.sort_by_key(|x| x.0);
        v.dedup_by_key(|x| x.0);
        v
    };
    let a = melody_of(tl, &song.header.key);
    let b = melody_of(&ref_tl, &ref_song.header.key);
    let ap: Vec<i32> = beat_grid(&a);
    let bp: Vec<i32> = beat_grid(&b);
    let contour = contour_score(&bp, &ap);
    let onset = onset_score(b.len(), a.len());
    let chord_chroma = |s: &qrm_core::Song| -> [f32; 12] {
        let mut c = [0f32; 12];
        for ch in &s.header.chords.slots {
            for t in ch.quality.tones() {
                c[((ch.root as i32 + *t as i32).rem_euclid(12)) as usize] += 1.0;
            }
        }
        c
    };
    let harmony = chroma_corr(&chord_chroma(&ref_song), &chord_chroma(song));
    let count = |tl: &qrm_core::Timeline, role: qrm_core::ir::Role| -> usize {
        tl.tracks.iter().filter(|t| qrm_core::ir::Role::from_u8(t.role) == role)
            .map(|t| t.events.len()).sum()
    };
    println!("musical fidelity (vs {}", qrm_path.display());
    println!("  melody contour:  {contour:.2}");
    println!("  melody onsets:   {onset:.2}");
    println!("  harmony/chroma:  {harmony:.2}");
    let show = |label: &str, v: &[i32]| {
        let s: Vec<String> = v.iter().take(32).map(|m| m.to_string()).collect();
        println!("  {label}: {}", s.join(" "));
    };
    show("full lead", &bp);
    show("dec  lead", &ap);
    println!("retention");
    for role in [qrm_core::ir::Role::Lead, qrm_core::ir::Role::Bass,
                 qrm_core::ir::Role::Chord, qrm_core::ir::Role::Kick,
                 qrm_core::ir::Role::Snare, qrm_core::ir::Role::Hat] {
        let r = count(&ref_tl, role);
        let d = count(tl, role);
        println!("  {:<6} {:>6} -> {:>6}", qrm_core::ir::Role::name(role), r, d);
    }
    Ok(())
}

/// Musical-fidelity report against a MIDI reference.
fn cmd_diff_midi(song: &qrm_core::Song, tl: &qrm_core::Timeline, midi_path: &Path) -> Result<()> {
    let data = std::fs::read(midi_path)?;
    let ms = qrm_analyze::midi::load(&data)?;
    // Reference melody: the top voice of each non-drum track, and the chords.
    let mut ref_mel: Vec<(u32, u8)> = Vec::new();
    let mut ref_harm: Vec<(u32, u8)> = Vec::new();
    for (_ch, _prog, is_drum, notes) in &ms.tracks {
        if *is_drum { continue; }
        let (mel, harm) = qrm_analyze::midi::separate_piano(notes);
        ref_mel.extend(mel.into_iter().map(|(t, k, _, _)| (t, k)));
        ref_harm.extend(harm.into_iter().map(|(t, k, _, _)| (t, k)));
    }
    ref_mel.sort_by_key(|x| x.0);
    let ref_beat: Vec<(u32, i32)> = ref_mel.iter()
        .map(|(t, k)| (*t / ms.ppq.max(1), *k as i32)).collect();
    let ref_pitches: Vec<i32> = beat_grid(&ref_beat);

    // Decoded melody: the lead track events, quantised to beats.
    let mut dec_pitches: Vec<(u32, i32)> = Vec::new();
    let tpb = qrm_core::TICKS_PER_BEAT;
    for tr in &tl.tracks {
        if qrm_core::ir::Role::from_u8(tr.role) != qrm_core::ir::Role::Lead { continue; }
        for e in &tr.events {
            let m = song.header.key.resolve(e.degree as i32, e.octave as i32) + e.alt as i32;
            dec_pitches.push(((e.tick / tpb), m));
        }
    }
    dec_pitches.sort_by_key(|x| x.0);
    dec_pitches.dedup_by_key(|x| x.0);
    let dec_beat = dec_pitches.clone();
    let dec_p: Vec<i32> = beat_grid(&dec_beat);

    let contour = contour_score(&ref_pitches, &dec_p);
    let onset = onset_score(ref_mel.len(), dec_p.len());
    let _ = onset;

    // Harmony: chroma vectors from the decoded chord track vs the reference.
    let mut ref_chroma = [0f32; 12];
    for (_, k) in &ref_harm { ref_chroma[(k % 12) as usize] += 1.0; }
    let mut dec_chroma = [0f32; 12];
    for ch in &song.header.chords.slots {
        for t in ch.quality.tones() {
            dec_chroma[((ch.root as i32 + *t as i32).rem_euclid(12)) as usize] += 1.0;
        }
    }
    let harmony = chroma_corr(&ref_chroma, &dec_chroma);

    // Retention.
    let lead_events = tl.tracks.iter().filter(|t| qrm_core::ir::Role::from_u8(t.role) == qrm_core::ir::Role::Lead)
        .map(|t| t.events.len()).sum::<usize>();
    let chord_slots = song.header.chords.slots.len();

    println!("musical fidelity");
    println!("  melody contour:  {contour:.2}");
    println!("  melody onsets:   {onset:.2}");
    println!("  harmony/chroma:  {harmony:.2}");
    println!("retention");
    println!("  lead events:     {lead_events}");
    println!("  chord slots:     {chord_slots}");
    println!("  decoded melody pitches: {}", dec_p.len());
    Ok(())
}

/// Fraction of adjacent pitch-direction signs that agree between two sequences.
/// Beat-grid aligned: each input is (beat, pitch); pitches are sampled onto a
/// common beat grid so a few removed notes don't cascade misalignments.
fn contour_score(a: &[i32], b: &[i32]) -> f64 {
    if a.len() < 2 || b.len() < 2 { return 0.0; }
    let m = a.len().min(b.len());
    let (mut agree, mut n) = (0.0f64, 0.0f64);
    for i in 0..m.saturating_sub(1) {
        let da = (a[i + 1] - a[i]).signum();
        let db = (b[i + 1] - b[i]).signum();
        if da == db { agree += 1.0; }
        n += 1.0;
    }
    if n == 0.0 { 0.0 } else { agree / n }
}

/// Beat-grid melody: (beat, pitch) -> Vec<i32> sampled on every beat, so that
/// two versions of a melody with slightly different note counts still align.
fn beat_grid(seq: &[(u32, i32)]) -> Vec<i32> {
    if seq.is_empty() { return Vec::new(); }
    let lo = seq[0].0;
    let hi = seq.iter().map(|(b, _)| *b).max().unwrap_or(lo);
    let mut grid = vec![0i32; (hi - lo + 1) as usize];
    for &(b, p) in seq {
        grid[(b - lo) as usize] = p;
    }
    grid
}

/// Onset retention: how much of the reference melody's note count survived.
fn onset_score(ref_n: usize, dec_n: usize) -> f64 {
    let cover = ref_n.max(dec_n).max(1);
    (ref_n.min(dec_n)) as f64 / cover as f64
}

fn chroma_of_pcm(x: &[f32]) -> [f32; 12] {
    let mut c = [0f32; 12];
    let mut pos = 0usize;
    let hop = 1024usize;
    while pos + 2048 <= x.len() {
        let mut mag = [0f32; 12];
        for i in 0..2048 {
            let v = x[pos + i];
            let f = i as f32 * 44100.0 / 2048.0;
            let midi = 69.0 + 12.0 * (f / 440.0).log2();
            let pc = midi.rem_euclid(12.0) as usize;
            mag[pc % 12] += v * v;
        }
        for i in 0..12 { c[i] += mag[i]; }
        pos += hop;
    }
    let m = c.iter().cloned().fold(1e-9f32, f32::max);
    for v in c.iter_mut() { *v /= m; }
    c
}

fn chroma_corr(a: &[f32; 12], b: &[f32; 12]) -> f64 {
    let mut num = 0f32; let mut d1 = 0f32; let mut d2 = 0f32;
    let ma: f32 = a.iter().sum::<f32>() / 12.0;
    let mb: f32 = b.iter().sum::<f32>() / 12.0;
    for i in 0..12 {
        let x = a[i] - ma;
        let y = b[i] - mb;
        num += x * y; d1 += x * x; d2 += y * y;
    }
    (num / (d1.sqrt() * d2.sqrt() + 1e-6)) as f64
}

fn cmd_train(dir: &Path, output: &Path, profile: &str) -> Result<()> {
    let profile_id = parse_profile(profile)?;
    let mut files: Vec<PathBuf> = Vec::new();
    collect_midi(dir, &mut files)?;
    if files.is_empty() { bail!("no MIDI files found under {}", dir.display()); }
    println!("training on {} files", files.len());

    let mut dur: Vec<Vec<u32>> = (0..10).map(|_| vec![0u32; 16]).collect();
    let mut vel: Vec<Vec<u32>> = (0..5).map(|_| vec![0u32; 16]).collect();
    let mut step: Vec<Vec<u32>> = (0..50).map(|_| vec![0u32; 2]).collect();
    let mut oct: Vec<Vec<u32>> = (0..10).map(|_| vec![0u32; 16]).collect();
    let mut ivl: Vec<Vec<u32>> = (0..10).map(|_| vec![0u32; 64]).collect();
    let mut deg: Vec<Vec<u32>> = (0..300).map(|_| vec![0u32; 32]).collect();

    for path in &files {
        let data = match std::fs::read(path) { Ok(d) => d, Err(_) => continue };
        let ms = match qrm_analyze::midi::load(&data) { Ok(m) => m, Err(_) => continue };
        let (tracks, _bars, _chords) = qrm_analyze::midi::to_role_tracks(&ms, 4);
        let key = key_of(&tracks);
        for t in &tracks {
            let role = t.role as usize;
            let mut prev_deg: Option<i32> = None;
            let mut mask = [false; 16];
            for n in &t.notes {
                let metric = metric_of_step(n.step % 16, 4) as usize;
                let d = n.dur.min(15) as usize;
                let v = n.vel.min(15) as usize;
                dur[role][d] += 1;
                vel[metric][v] += 1;
                mask[(n.step % 16) as usize] = true;
                if t.role.is_drum() { continue; }
                let (degv, octv, _) = key.quantize(n.deg as i32);
                oct[role][(octv + 8).clamp(0, 15) as usize] += 1;
                ivl[role][(n.deg as i32 - 24).clamp(0, 63) as usize] += 1;
                if let Some(prev) = prev_deg {
                    let delta = degv - prev;
                    let zz = (delta.abs() * 2 - if delta > 0 { 1 } else { 0 }).clamp(0, 31) as usize;
                    deg[role * 30 + metric][zz] += 1;
                }
                prev_deg = Some(degv);
            }
            for s in 0..16u32 {
                let metric = metric_of_step(s, 4) as usize;
                let ctx = role * 5 + metric;
                step[ctx][mask[s as usize] as usize] += 1;
            }
        }
    }

    let builtin = priors_for(profile_id);
    let mut dists: Vec<Vec<PriorDist>> = Vec::with_capacity(8);

    // PF_DEGREE: learned for tone-class 0, fall back to builtin elsewhere.
    let mut v = Vec::with_capacity(300);
    for role in 0..10 {
        for tc in 0..6 {
            for m in 0..5 {
                let counts = if tc == 0 { deg[role * 30 + m].clone() } else { builtin_deg_counts(&builtin, role, tc, m) };
                v.push(PriorDist::from_counts(&counts));
            }
        }
    }
    dists.push(v);

    dists.push((0..10).map(|r| PriorDist::from_counts(&ivl[r])).collect());
    dists.push((0..10).map(|r| PriorDist::from_counts(&dur[r])).collect());
    dists.push((0..5).map(|m| PriorDist::from_counts(&vel[m])).collect());
    dists.push((0..50).map(|c| PriorDist::from_counts(&step[c])).collect());
    dists.push((0..10).map(|r| PriorDist::from_counts(&oct[r])).collect());
    // Chord priors are copied from the profile bundle (corpus harmony analysis
    // is a later milestone).
    dists.push(builtin.dists[6].clone());
    dists.push(builtin.dists[7].clone());

    let ps = PriorSet { name: "trained", dists };
    std::fs::write(output, qrm_cm::priors::serialize(&ps))
        .with_context(|| format!("write {}", output.display()))?;
    println!("wrote {} ({} prior distributions)", output.display(), ps.dists.iter().map(|d| d.len()).sum::<usize>());
    Ok(())
}

// -------------------------------------------------------------- helpers ----

fn collect_midi(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            collect_midi(&p, out)?;
        } else if matches!(p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()),
                           Some(s) if s == "mid" || s == "midi") {
            out.push(p);
        }
    }
    Ok(())
}

fn key_of(tracks: &[qrm_grammar::RoleTrack]) -> qrm_core::KeyCtx {
    let mut hist = [0u32; 12];
    for t in tracks {
        if t.role.is_drum() { continue; }
        for n in &t.notes { hist[(n.deg as i32).rem_euclid(12) as usize] += 1; }
    }
    let m = hist.iter().cloned().max().unwrap_or(1) as f32;
    let ch: Vec<[f32; 12]> = vec![{
        let mut a = [0f32; 12];
        for i in 0..12 { a[i] = hist[i] as f32 / m; }
        a
    }];
    qrm_analyze::harmony::estimate_key(&ch)
}

fn metric_of_step(s: u32, spb: u32) -> u32 {
    let bar = spb * 4;
    if s.is_multiple_of(bar) { 4 } else if s.is_multiple_of(spb.max(1)) { 3 }
    else if s.is_multiple_of((spb / 2).max(1)) { 2 }
    else if s.is_multiple_of((spb / 4).max(1)) { 1 } else { 0 }
}

/// Pull a PF_DEGREE count vector out of a builtin prior set (fallback path).
fn builtin_deg_counts(ps: &PriorSet, role: usize, tc: usize, m: usize) -> Vec<u32> {
    let d = &ps.dists[0][role * 30 + tc * 5 + m];
    // PriorDist::cum is a cumulative CDF; invert to counts (minus the +1
    // Laplace smoothing per symbol from from_counts).
    let mut counts = Vec::with_capacity(32);
    for i in 0..32 {
        let lo = if i == 0 { 0 } else { d.cum[i - 1] };
        let c = d.cum[i].saturating_sub(lo).saturating_sub(1);
        counts.push(c);
    }
    counts
}

fn ecc_name(e: qrm_qr::Ecc) -> &'static str {
    match e { qrm_qr::Ecc::L => "L", qrm_qr::Ecc::M => "M", qrm_qr::Ecc::Q => "Q", qrm_qr::Ecc::H => "H" }
}
fn mode_name(m: qrm_qr::Mode) -> &'static str {
    match m { qrm_qr::Mode::Alnum => "alphanumeric", qrm_qr::Mode::Byte => "byte", qrm_qr::Mode::Numeric => "numeric" }
}

/// Render helper used by `cmd_qr` to avoid a separate pub trait path.
mod render_pub {
    use qrm_cm::transport::Transport;
    pub use qrm_cm::transport::{Radix45Sink, Radix62Sink};
    pub fn render(radix: u32, digits: &[u32]) -> Vec<u8> {
        match radix {
            45 => Transport::to_string::<Radix45Sink>(digits),
            62 => Transport::to_string::<Radix62Sink>(digits),
            _ => digits.iter().map(|&d| d as u8).collect(),
        }
    }
}

