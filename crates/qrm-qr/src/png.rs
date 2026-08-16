//! Minimal PNG writer (greyscale 1-bit, no external deps) and a PNG/PBM reader
//! sufficient for round-tripping our own output.

use crate::Matrix;

fn crc32(d: &[u8]) -> u32 {
    let mut t = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 { c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }; }
        t[i as usize] = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &b in d { c = t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8); }
    c ^ 0xFFFF_FFFF
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in d { a = (a + x as u32) % 65521; b = (b + a) % 65521; }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut c = tag.to_vec(); c.extend_from_slice(data);
    out.extend_from_slice(&crc32(&c).to_be_bytes());
}

/// Write the matrix as an 8-bit greyscale PNG with stored (uncompressed) zlib.
pub fn write_png(m: &Matrix, scale: usize, quiet: usize) -> Vec<u8> {
    let s = m.size + quiet * 2;
    let w = s * scale;
    let mut raw = Vec::with_capacity((w + 1) * w);
    for y in 0..w {
        raw.push(0u8);
        for x in 0..w {
            let mx = x / scale; let my = y / scale;
            let on = mx >= quiet && my >= quiet && mx < quiet + m.size && my < quiet + m.size
                && m.get(mx - quiet, my - quiet);
            raw.push(if on { 0 } else { 255 });
        }
    }
    // zlib with stored deflate blocks.
    let mut z = vec![0x78u8, 0x01];
    for (i, ch) in raw.chunks(65535).enumerate() {
        let last = (i + 1) * 65535 >= raw.len();
        z.push(if last { 1 } else { 0 });
        z.extend_from_slice(&(ch.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(ch.len() as u16)).to_le_bytes());
        z.extend_from_slice(ch);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// PBM output -- trivially parseable, useful for tests and piping.
pub fn write_pbm(m: &Matrix, quiet: usize) -> Vec<u8> {
    let s = m.size + quiet * 2;
    let mut o = format!("P1\n{s} {s}\n").into_bytes();
    for y in 0..s {
        for x in 0..s {
            let on = x >= quiet && y >= quiet && x < quiet + m.size && y < quiet + m.size
                && m.get(x - quiet, y - quiet);
            o.push(if on { b'1' } else { b'0' });
            o.push(b' ');
        }
        o.push(b'\n');
    }
    o
}

pub fn read_pbm(d: &[u8]) -> Option<Matrix> {
    let s = core::str::from_utf8(d).ok()?;
    let mut it = s.split_ascii_whitespace();
    if it.next()? != "P1" { return None; }
    let w: usize = it.next()?.parse().ok()?;
    let _h: usize = it.next()?.parse().ok()?;
    let vals: Vec<bool> = it.take(w * w).map(|c| c == "1").collect();
    // Trim the quiet zone.
    let mut x0 = w; let mut y0 = w; let mut x1 = 0; let mut y1 = 0;
    for y in 0..w { for x in 0..w {
        if vals.get(y * w + x).copied().unwrap_or(false) {
            x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
        }
    }}
    if x1 < x0 { return None; }
    let size = x1 - x0 + 1;
    if size < 21 || !(size - 17).is_multiple_of(4) { return None; }
    let ver = (size - 17) / 4;
    let mut m = Matrix::new(ver);
    for y in 0..size { for x in 0..size {
        m.set(x, y, vals.get((y + y0) * w + x + x0).copied().unwrap_or(false));
    }}
    Some(m)
}
