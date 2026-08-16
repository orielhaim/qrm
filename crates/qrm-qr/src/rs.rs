//! GF(256) Reed-Solomon over the QR primitive polynomial 0x11D.

static mut _UNUSED: () = ();

pub struct Gf { exp: [u8; 512], log: [u8; 256] }

impl Gf {
    pub fn new() -> Gf {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x = 1u16;
        for i in 0..255 {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 { x ^= 0x11D; }
        }
        for i in 255..512 { exp[i] = exp[i - 255]; }
        Gf { exp, log }
    }
    #[inline] pub fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 { 0 } else { self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize] }
    }
    pub fn poly(&self, n: usize) -> Vec<u8> {
        let mut p = vec![1u8];
        for i in 0..n {
            let mut q = vec![0u8; p.len() + 1];
            for j in 0..p.len() {
                q[j] ^= p[j];
                q[j + 1] ^= self.mul(p[j], self.exp[i]);
            }
            p = q;
        }
        p
    }
    pub fn ecc(&self, data: &[u8], n: usize) -> Vec<u8> {
        let g = self.poly(n);
        let mut r = vec![0u8; n];
        for &d in data {
            let f = d ^ r[0];
            r.rotate_left(1);
            r[n - 1] = 0;
            if f != 0 { for i in 0..n { r[i] ^= self.mul(g[i + 1], f); } }
        }
        r
    }
}

/// (block count, ec codewords per block) -- the ISO/IEC 18004 table, expressed
/// as (total blocks, ecw). Group splitting is derived arithmetically.
pub fn block_layout(ver: usize, ecc: crate::Ecc) -> (usize, usize) {
    const ECW: [[u8; 4]; 40] = [
        [7,10,13,17],[10,16,22,28],[15,26,18,22],[20,18,26,16],[26,24,18,22],
        [18,16,24,28],[20,18,18,26],[24,22,22,26],[30,22,20,24],[18,26,24,28],
        [20,30,28,24],[24,22,26,28],[26,22,24,22],[30,24,20,24],[22,24,30,24],
        [24,28,24,30],[28,28,28,28],[30,26,28,28],[28,26,26,26],[28,26,30,28],
        [28,26,28,30],[28,28,30,24],[30,28,30,30],[30,28,30,30],[26,28,30,30],
        [28,28,28,30],[30,28,30,30],[30,28,30,30],[30,28,30,30],[30,28,30,30],
        [30,28,30,30],[30,28,30,30],[30,28,30,30],[30,28,30,30],[30,28,30,30],
        [30,28,30,30],[30,28,30,30],[30,28,30,30],[30,28,30,30],[30,28,30,30]];
    const BLK: [[u8; 4]; 40] = [
        [1,1,1,1],[1,1,1,1],[1,1,2,2],[1,2,2,4],[1,2,4,4],[2,4,4,4],[2,4,6,5],
        [2,4,6,6],[2,5,8,8],[4,5,8,8],[4,5,8,11],[4,8,10,11],[4,9,12,16],
        [4,9,16,16],[6,10,12,18],[6,10,17,16],[6,11,16,19],[6,13,18,21],
        [7,14,21,25],[8,16,20,25],[8,17,23,25],[9,17,23,34],[9,18,25,30],
        [10,20,27,32],[12,21,29,35],[12,23,34,37],[12,25,34,40],[13,26,35,42],
        [14,28,38,45],[15,29,40,48],[16,31,43,51],[17,33,45,54],[18,35,48,57],
        [19,37,51,60],[19,38,53,63],[20,40,56,66],[21,43,59,70],[22,45,62,74],
        [24,47,65,77],[25,49,68,81]];
    let i = ver - 1; let j = ecc as usize;
    (BLK[i][j] as usize, ECW[i][j] as usize)
}

pub fn interleave(data: &[u8], ver: usize, ecc: crate::Ecc) -> Vec<u8> {
    let (nb, ecw) = block_layout(ver, ecc);
    let total = data.len();
    let short = total / nb;
    let long_count = total % nb;
    let gf = Gf::new();
    let mut blocks = Vec::with_capacity(nb);
    let mut eccs = Vec::with_capacity(nb);
    let mut p = 0;
    for b in 0..nb {
        let len = short + if b >= nb - long_count { 1 } else { 0 };
        let blk = data[p..p + len].to_vec();
        p += len;
        eccs.push(gf.ecc(&blk, ecw));
        blocks.push(blk);
    }
    let mut out = Vec::with_capacity(total + nb * ecw);
    let maxlen = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    for i in 0..maxlen { for b in &blocks { if i < b.len() { out.push(b[i]); } } }
    for i in 0..ecw { for e in &eccs { out.push(e[i]); } }
    out
}

pub fn deinterleave(cw: &[u8], ver: usize, ecc: crate::Ecc) -> Vec<u8> {
    let (nb, ecw) = block_layout(ver, ecc);
    let total = cw.len() - nb * ecw;
    let short = total / nb;
    let long_count = total % nb;
    let mut blocks: Vec<Vec<u8>> = (0..nb)
        .map(|b| Vec::with_capacity(short + if b >= nb - long_count { 1 } else { 0 })).collect();
    let mut idx = 0usize;
    let maxlen = short + if long_count > 0 { 1 } else { 0 };
    for i in 0..maxlen {
        for b in 0..nb {
            let len = short + if b >= nb - long_count { 1 } else { 0 };
            if i < len { blocks[b].push(cw[idx]); idx += 1; }
        }
    }
    blocks.concat()
}
