use anyhow::{anyhow, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use std::fs::File;
use std::path::Path;

pub struct Audio { pub samples: Vec<f32>, pub rate: u32 }

/// Decode any supported container to mono f32.
pub fn load(path: &Path) -> Result<Audio> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(e) = path.extension().and_then(|e| e.to_str()) { hint.with_extension(e); }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())?;
    let mut format = probed.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("no audio track"))?;
    let track_id = track.id;
    let rate = track.codec_params.sample_rate.unwrap_or(44_100);
    let mut dec = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())?;
    let mut out: Vec<f32> = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(_)) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id { continue; }
        match dec.decode(&packet) {
            Ok(d) => {
                if buf.is_none() {
                    buf = Some(SampleBuffer::new(d.capacity() as u64, *d.spec()));
                }
                let ch = d.spec().channels.count().max(1);
                let b = buf.as_mut().unwrap();
                b.copy_interleaved_ref(d);
                for f in b.samples().chunks(ch) {
                    out.push(f.iter().sum::<f32>() / ch as f32);
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Audio { samples: out, rate })
}

/// Linear resample to a target rate.
pub fn resample(a: &Audio, target: u32) -> Audio {
    if a.rate == target { return Audio { samples: a.samples.clone(), rate: target }; }
    let ratio = a.rate as f64 / target as f64;
    let n = (a.samples.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 * ratio;
        let i0 = x as usize;
        let f = (x - i0 as f64) as f32;
        let s0 = a.samples.get(i0).copied().unwrap_or(0.0);
        let s1 = a.samples.get(i0 + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * f);
    }
    Audio { samples: out, rate: target }
}
