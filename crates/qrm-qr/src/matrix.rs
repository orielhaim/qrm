use crate::rs::{block_layout, deinterleave};
use crate::{Ecc, QrError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode { Numeric, Alnum, Byte }
impl Mode {
    fn indicator(self) -> u32 { match self { Mode::Numeric => 1, Mode::Alnum => 2, Mode::Byte => 4 } }
}

#[derive(Debug, Clone)]
pub struct Matrix { pub size: usize, pub cells: Vec<bool>, pub version: usize }

impl Matrix {
    pub fn new(ver: usize) -> Matrix {
        let size = 17 + 4 * ver;
        Matrix { size, cells: vec![false; size * size], version: ver }
    }
    #[inline] pub fn get(&self, x: usize, y: usize) -> bool { self.cells[y * self.size + x] }
    #[inline] pub fn set(&mut self, x: usize, y: usize, v: bool) { self.cells[y * self.size + x] = v; }
    /// ASCII art, two characters per module so it stays square in a terminal.
    pub fn to_ascii(&self, quiet: usize) -> String {
        let mut s = String::new();
        for _ in 0..quiet { s.push_str(&"  ".repeat(self.size + quiet * 2)); s.push('\n'); }
        for y in 0..self.size {
            s.push_str(&"  ".repeat(quiet));
            for x in 0..self.size { s.push_str(if self.get(x, y) { "██" } else { "  " }); }
            s.push_str(&"  ".repeat(quiet));
            s.push('\n');
        }
        for _ in 0..quiet { s.push_str(&"  ".repeat(self.size + quiet * 2)); s.push('\n'); }
        s
    }
}

pub fn total_codewords(ver: usize) -> usize {
    let size = 17 + 4 * ver;
    // Count function modules directly from the placement logic so alignment/
    // timing/format overlaps are counted exactly once.
    let mut reserved_count = 0usize;
    for y in 0..size {
        for x in 0..size {
            if reserved(ver, size, x, y) { reserved_count += 1; }
        }
    }
    (size * size - reserved_count) / 8
}

fn align_count(ver: usize) -> usize { if ver == 1 { 0 } else { ver / 7 + 2 } }

pub fn align_positions(ver: usize) -> Vec<usize> {
    if ver == 1 { return vec![]; }
    let n = align_count(ver);
    let size = 17 + 4 * ver;
    let last = size - 7;
    if n == 2 { return vec![6, last]; }
    let step = ((last - 6) + (n - 2)) / (n - 1);
    let step = step + step % 2;
    let mut v = vec![6];
    for i in (1..n).rev() { v.push(last - (i - 1) * step); }
    v.truncate(n);
    v.sort_unstable(); v.dedup();
    v
}

pub fn count_bits(ver: usize, mode: Mode) -> usize {
    let g = if ver <= 9 { 0 } else if ver <= 26 { 1 } else { 2 };
    match (mode, g) {
        (Mode::Numeric, 0) => 10, (Mode::Numeric, 1) => 12, (Mode::Numeric, _) => 14,
        (Mode::Alnum, 0) => 9, (Mode::Alnum, 1) => 11, (Mode::Alnum, _) => 13,
        (Mode::Byte, 0) => 8, (Mode::Byte, _) => 16,
    }
}

const AN: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

struct Bits { v: Vec<bool> }
impl Bits {
    fn new() -> Bits { Bits { v: Vec::new() } }
    fn put(&mut self, val: u32, n: usize) {
        for i in (0..n).rev() { self.v.push((val >> i) & 1 == 1); }
    }
}

pub fn build_bitstream(data: &[u8], ver: usize, ecc: Ecc, mode: Mode) -> Result<Vec<u8>, QrError> {
    let cap = crate::data_codewords(ver, ecc) * 8;
    let mut b = Bits::new();
    b.put(mode.indicator(), 4);
    b.put(data.len() as u32, count_bits(ver, mode));
    match mode {
        Mode::Byte => for &d in data { b.put(d as u32, 8); },
        Mode::Alnum => {
            let idx: Result<Vec<u32>, _> = data.iter()
                .map(|c| AN.iter().position(|&a| a == c.to_ascii_uppercase())
                     .map(|i| i as u32).ok_or(QrError::BadChar)).collect();
            let idx = idx?;
            for ch in idx.chunks(2) {
                if ch.len() == 2 { b.put(ch[0] * 45 + ch[1], 11); } else { b.put(ch[0], 6); }
            }
        }
        Mode::Numeric => {
            for ch in data.chunks(3) {
                let mut v = 0u32;
                for &c in ch { v = v * 10 + (c - b'0') as u32; }
                b.put(v, [0, 4, 7, 10][ch.len()]);
            }
        }
    }
    let term = (cap - b.v.len()).min(4);
    b.put(0, term);
    while !b.v.len().is_multiple_of(8) { b.v.push(false); }
    let mut cw: Vec<u8> = b.v.chunks(8)
        .map(|c| c.iter().fold(0u8, |a, &x| (a << 1) | x as u8)).collect();
    let need = crate::data_codewords(ver, ecc);
    let pad = [0xECu8, 0x11];
    let mut i = 0;
    while cw.len() < need { cw.push(pad[i % 2]); i += 1; }
    Ok(cw)
}

/// True iff (x, y) is a function module. This must agree with what
/// `draw_function` + `put_format` actually draw, so that data placement and the
/// reported capacity are consistent by construction.
fn reserved(ver: usize, size: usize, x: usize, y: usize) -> bool {
    // Finder patterns + separators: three 8x8 corner blocks.
    if (x < 8 && y < 8) || (x >= size - 8 && y < 8) || (x < 8 && y >= size - 8) { return true; }
    // Timing patterns: row 6 and column 6 between the finders.
    if (x == 6 && y >= 8 && y < size - 8) || (y == 6 && x >= 8 && x < size - 8) { return true; }
    // Version information (ver >= 7): two 3x6 blocks. Three rows, matching
    // `draw_function` (which sets y = size-11 ..= size-9).
    if ver >= 7 && ((x < 6 && y >= size - 11 && y < size - 8)
                 || (y < 6 && x >= size - 11 && x < size - 8)) { return true; }
    // Alignment patterns. The skip conditions mirror `draw_function` exactly,
    // so what is reserved is exactly what is drawn.
    for &ax in &align_positions(ver) {
        for &ay in &align_positions(ver) {
            if (ax < 9 && ay < 9) || (ax > size - 10 && ay < 9) || (ax < 9 && ay > size - 10) { continue; }
            if x + 2 >= ax && ax + 2 >= x && y + 2 >= ay && ay + 2 >= y { return true; }
        }
    }
    // Format information (both copies) + the dark module, mirroring put_format.
    if x == 8 && y == size - 8 { return true; }                  // dark module
    let mut hit = false;
    let mut fset = |cx: usize, cy: usize| { if x == cx && y == cy { hit = true; } };
    for i in 0..15 {
        if i < 6 { fset(8, i); } else if i == 6 { fset(8, 7); }
        else if i == 7 { fset(8, 8); } else if i == 8 { fset(7, 8); }
        else { fset(14 - i, 8); }
        if i < 8 { fset(size - 1 - i, 8); } else { fset(8, size - 15 + i); }
    }
    hit
}

fn draw_function(m: &mut Matrix, ver: usize) {
    let size = m.size;
    let finder = |m: &mut Matrix, x0: isize, y0: isize| {
        for dy in -1isize..=7 { for dx in -1isize..=7 {
            let (x, y) = (x0 + dx, y0 + dy);
            if x < 0 || y < 0 || x >= size as isize || y >= size as isize { continue; }
            let on = ((0..=6).contains(&dx) && (dy == 0 || dy == 6))
                  || ((0..=6).contains(&dy) && (dx == 0 || dx == 6))
                  || ((2..=4).contains(&dx) && (2..=4).contains(&dy));
            m.set(x as usize, y as usize, on);
        }}
    };
    finder(m, 0, 0); finder(m, size as isize - 7, 0); finder(m, 0, size as isize - 7);
    for i in 8..size - 8 { let on = i % 2 == 0; m.set(i, 6, on); m.set(6, i, on); }
    for &ax in &align_positions(ver) { for &ay in &align_positions(ver) {
        if (ax < 9 && ay < 9) || (ax > size - 10 && ay < 9) || (ax < 9 && ay > size - 10) { continue; }
        for dy in -2isize..=2 { for dx in -2isize..=2 {
            let on = dx.abs() == 2 || dy.abs() == 2 || (dx == 0 && dy == 0);
            m.set((ax as isize + dx) as usize, (ay as isize + dy) as usize, on);
        }}
    }}
    m.set(8, size - 8, true);                             // dark module
    if ver >= 7 {
        let mut v = (ver as u32) << 12;
        for _ in 0..12 {
            if v >> 17 & 1 == 1 || v >= 1 << 17 {
                let sh = 32 - v.leading_zeros() - 1;
                if sh >= 12 { v ^= 0x1F25 << (sh - 12); } else { break; }
            } else { break; }
        }
        let vv = ((ver as u32) << 12) | v;
        for i in 0..18 {
            let b = (vv >> i) & 1 == 1;
            m.set(i / 3, size - 11 + i % 3, b);
            m.set(size - 11 + i % 3, i / 3, b);
        }
    }
}

fn mask_fn(k: u8, x: usize, y: usize) -> bool {
    match k {
        0 => (x + y).is_multiple_of(2), 1 => y.is_multiple_of(2), 2 => x.is_multiple_of(3),
        3 => (x + y).is_multiple_of(3), 4 => (y / 2 + x / 3).is_multiple_of(2),
        5 => (x * y) % 2 + (x * y) % 3 == 0,
        6 => ((x * y) % 2 + (x * y) % 3).is_multiple_of(2),
        _ => ((x + y) % 2 + (x * y) % 3).is_multiple_of(2),
    }
}

fn put_format(m: &mut Matrix, ecc: Ecc, mask: u8) {
    let data = (ecc.fmt_bits() << 3) | mask as u32;
    let mut v = data << 10;
    for i in (0..5).rev() { if v & (1 << (i + 10)) != 0 { v ^= 0x537 << i; } }
    let f = ((data << 10) | v) ^ 0x5412;
    let size = m.size;
    for i in 0..15 {
        let b = (f >> i) & 1 == 1;
        // Top-left copy.
        let (x, y) = if i < 6 { (8, i) } else if i == 6 { (8, 7) }
                     else if i == 7 { (8, 8) } else if i == 8 { (7, 8) } else { (14 - i, 8) };
        m.set(x, y, b);
        // Split copy.
        let (x2, y2) = if i < 8 { (size - 1 - i, 8) } else { (8, size - 15 + i) };
        m.set(x2, y2, b);
    }
}

fn penalty(m: &Matrix) -> u32 {
    let s = m.size;
    let mut p = 0u32;
    // Rule 1: runs of 5+.
    for i in 0..s {
        for dir in 0..2 {
            let mut run = 1; let mut prev = if dir == 0 { m.get(0, i) } else { m.get(i, 0) };
            for j in 1..s {
                let c = if dir == 0 { m.get(j, i) } else { m.get(i, j) };
                if c == prev { run += 1; } else {
                    if run >= 5 { p += 3 + (run - 5); }
                    run = 1; prev = c;
                }
            }
            if run >= 5 { p += 3 + (run - 5); }
        }
    }
    // Rule 2: 2x2 blocks.
    for y in 0..s - 1 { for x in 0..s - 1 {
        let a = m.get(x, y);
        if a == m.get(x + 1, y) && a == m.get(x, y + 1) && a == m.get(x + 1, y + 1) { p += 3; }
    }}
    // Rule 3: finder-like patterns.
    let pat = [true, false, true, true, true, false, true, false, false, false, false];
    for y in 0..s { for x in 0..s {
        for dir in 0..2 {
            if (dir == 0 && x + 11 <= s) || (dir == 1 && y + 11 <= s) {
                let ok = (0..11).all(|k| {
                    let c = if dir == 0 { m.get(x + k, y) } else { m.get(x, y + k) };
                    c == pat[k]
                });
                if ok { p += 40; }
            }
        }
    }}
    // Rule 4: dark ratio.
    let dark = m.cells.iter().filter(|c| **c).count() * 100 / (s * s);
    p += (dark.abs_diff(50) as u32 / 5) * 10;
    p
}

pub fn place(cw: &[u8], ver: usize, ecc: Ecc, forced: Option<u8>) -> Matrix {
    let size = 17 + 4 * ver;
    let mut best: Option<(u32, Matrix)> = None;
    let masks: Vec<u8> = match forced { Some(k) => vec![k & 7], None => (0..8).collect() };
    for k in masks {
        let mut m = Matrix::new(ver);
        draw_function(&mut m, ver);
        let mut bit = 0usize;
        let mut col = size as isize - 1;
        let mut upward = true;
        while col >= 0 {
            if col == 6 { col -= 1; continue; }
            for i in 0..size {
                let y = if upward { size - 1 - i } else { i };
                for dx in 0..2 {
                    let x = (col - dx) as usize;
                    if reserved(ver, size, x, y) { continue; }
                    let v = if bit < cw.len() * 8 {
                        (cw[bit / 8] >> (7 - bit % 8)) & 1 == 1
                    } else { false };
                    bit += 1;
                    m.set(x, y, v ^ mask_fn(k, x, y));
                }
            }
            col -= 2; upward = !upward;
        }
        put_format(&mut m, ecc, k);
        let p = penalty(&m);
        if best.as_ref().map(|(bp, _)| p < *bp).unwrap_or(true) { best = Some((p, m)); }
    }
    best.unwrap().1
}

/// Read a matrix back. Assumes the matrix is already normalised and unmasked
/// by format info; used for round-trip verification.
pub fn read(m: &Matrix) -> Result<Vec<u8>, QrError> {
    let ver = m.version;
    let size = m.size;
    // Recover format info.
    let mut f = 0u32;
    for i in 0..15 {
        let (x, y) = if i < 6 { (8, i) } else if i == 6 { (8, 7) }
                     else if i == 7 { (8, 8) } else if i == 8 { (7, 8) } else { (14 - i, 8) };
        if m.get(x, y) { f |= 1 << i; }
    }
    f ^= 0x5412;
    let ecc = match (f >> 13) & 3 { 1 => Ecc::L, 0 => Ecc::M, 3 => Ecc::Q, _ => Ecc::H };
    let mask = ((f >> 10) & 7) as u8;

    let mut bits: Vec<bool> = Vec::new();
    let mut col = size as isize - 1;
    let mut upward = true;
    while col >= 0 {
        if col == 6 { col -= 1; continue; }
        for i in 0..size {
            let y = if upward { size - 1 - i } else { i };
            for dx in 0..2 {
                let x = (col - dx) as usize;
                if reserved(ver, size, x, y) { continue; }
                bits.push(m.get(x, y) ^ mask_fn(mask, x, y));
            }
        }
        col -= 2; upward = !upward;
    }
    let cw: Vec<u8> = bits.chunks(8).filter(|c| c.len() == 8)
        .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b as u8)).collect();
    let (nb, ecw) = block_layout(ver, ecc);
    let need = crate::data_codewords(ver, ecc) + nb * ecw;
    let cw = &cw[..need.min(cw.len())];
    let data = deinterleave(cw, ver, ecc);

    // Parse segments.
    let mut p = 0usize;
    let bit = |p: &mut usize, n: usize| -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let b = if *p / 8 < data.len() { (data[*p / 8] >> (7 - *p % 8)) & 1 } else { 0 };
            v = (v << 1) | b as u32; *p += 1;
        }
        v
    };
    let mut out = Vec::new();
    loop {
        if p + 4 > data.len() * 8 { break; }
        let mode = bit(&mut p, 4);
        match mode {
            0 => break,
            4 => { let n = bit(&mut p, count_bits(ver, Mode::Byte)) as usize;
                   for _ in 0..n { out.push(bit(&mut p, 8) as u8); } }
            2 => {
                let n = bit(&mut p, count_bits(ver, Mode::Alnum)) as usize;
                let mut i = 0;
                while i + 1 < n { let v = bit(&mut p, 11);
                                  out.push(AN[(v / 45) as usize]); out.push(AN[(v % 45) as usize]); i += 2; }
                if i < n { out.push(AN[bit(&mut p, 6) as usize]); }
            }
            1 => {
                let n = bit(&mut p, count_bits(ver, Mode::Numeric)) as usize;
                let mut i = 0;
                while i < n {
                    let k = (n - i).min(3);
                    let v = bit(&mut p, [0, 4, 7, 10][k]);
                    let s = format!("{:0width$}", v, width = k);
                    out.extend_from_slice(s.as_bytes());
                    i += k;
                }
            }
            _ => break,
        }
    }
    if out.is_empty() { Err(QrError::NotFound) } else { Ok(out) }
}
