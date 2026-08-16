//! Const-built integer tables. Because they are computed at compile time from
//! integer arithmetic only, they are byte-identical on every target.

/// sin(2*pi*i/1024) * 32767, i16.
pub const SIN_T: [i16; 1024] = build_sin();

const fn build_sin() -> [i16; 1024] {
    let mut t = [0i16; 1024];
    let mut i = 0;
    while i < 1024 {
        // Bhaskara-style rational approximation of sine over [0, pi], scaled.
        // Argument in 1/1024 turns.
        let q = i % 512;
        let x = q as i64;                       // 0..511 -> 0..pi
        let num = 4 * x * (512 - x);
        let den = 262144 - x * (512 - x);       // 5*pi^2/4 scaled
        let mut v = (num * 32767) / den;
        if v > 32767 { v = 32767; }
        t[i] = if i < 512 { v as i16 } else { -(v as i16) };
        i += 1;
    }
    t
}

/// 2^(i/256) * 32768 for i in 0..256, i32.
pub const EXP2_T: [i32; 256] = build_exp2();

const fn build_exp2() -> [i32; 256] {
    let mut t = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        // 2^(i/256) via a degree-5 integer polynomial in x = i/256.
        let x = i as i64;                        // 0..255
        let x2 = x * x / 256;
        let x3 = x2 * x / 256;
        let x4 = x3 * x / 256;
        let x5 = x4 * x / 256;
        // ln2 series coefficients, scaled by 2^16.
        let v = 65536
            + 45426 * x / 256
            + 15743 * x2 / 256
            + 3638 * x3 / 256
            + 630 * x4 / 256
            + 87 * x5 / 256;
        t[i] = (v / 2) as i32;                   // Q15
        i += 1;
    }
    t
}
