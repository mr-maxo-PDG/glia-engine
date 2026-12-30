//! Transcendentals for the per-sample path in plain f32 arithmetic: native and wasm32 get the same bits (libm differs
//! between them), at a fraction of libm's cost. Relative error is about 1e-7 for exp2/log2/sin and 2e-7 for tanh/tan.
//! `floor` here is a cast: std's is a libm call on baseline x86-64 (one instruction only in wasm).

use std::f32::consts::{LN_2, LOG2_E, PI};

/// 2^x. Saturates to 0 below -126 and to 2^127 above 127.
#[inline]
pub fn exp2(x: f32) -> f32 {
    let x = x.clamp(-126.0, 127.0);
    let xi = floor(x + 0.5);
    // r in [-0.5, 0.5]: 2^r = e^(r ln2), |r ln2| <= 0.347, so the degree-6 Taylor tail is under 1.2e-7
    let t = (x - xi) * LN_2;
    let p = 1.0 + t * (1.0 + t * (0.5 + t * (1.0 / 6.0 + t * (1.0 / 24.0 + t * (1.0 / 120.0 + t * (1.0 / 720.0))))));
    p * f32::from_bits(((xi as i32 + 127) as u32) << 23)
}

#[inline]
pub fn exp(x: f32) -> f32 {
    exp2(x * LOG2_E)
}

/// log2(x) for x > 0 (finite, normal); 0 and denormals read as -126.
#[inline]
pub fn log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    if e == -127 {
        return -126.0;
    }
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // m in [sqrt(1/2), sqrt(2)) keeps s = (m-1)/(m+1) under 0.172, where the atanh series converges fast
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let a = s * (2.0 + s2 * (2.0 / 3.0 + s2 * (2.0 / 5.0 + s2 * (2.0 / 7.0 + s2 * (2.0 / 9.0)))));
    e as f32 + a * LOG2_E
}

/// a^b for a > 0.
#[inline]
pub fn powf(a: f32, b: f32) -> f32 {
    exp2(b * log2(a))
}

/// floor(x) for |x| < 2^31.
#[inline]
pub fn floor(x: f32) -> f32 {
    let t = x as i32 as f32;
    if t > x { t - 1.0 } else { t }
}

/// x.fract() (x - trunc x), bit for bit for |x| < 2^31.
#[inline]
pub fn fract(x: f32) -> f32 {
    x - x as i32 as f32
}

/// x.rem_euclid(1.0), bit for bit on finite x, without fmod.
#[inline]
pub fn wrap1(x: f32) -> f32 {
    x - floor(x)
}

/// sin(2 pi p) for any finite p (a phase in cycles).
#[inline]
pub fn sin_cycles(p: f32) -> f32 {
    let mut r = p - floor(p + 0.5);
    if r > 0.25 {
        r = 0.5 - r;
    } else if r < -0.25 {
        r = -0.5 - r;
    }
    let x = r * (2.0 * PI);
    let x2 = x * x;
    x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362_880.0 + x2 * (-1.0 / 39_916_800.0))))))
}

/// sin(x), x in radians.
#[inline]
pub fn sin(x: f32) -> f32 {
    sin_cycles(x * (0.5 / PI))
}

#[inline]
pub fn cos_cycles(p: f32) -> f32 {
    sin_cycles(p + 0.25)
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    let a = x.abs();
    if a < 0.004 {
        // e^(2x)-1 cancels near 0; the cubic is exact to 1e-11 here
        return x * (1.0 - x * x * (1.0 / 3.0));
    }
    if a > 9.0 {
        return x.signum();
    }
    let e = exp2(2.0 * LOG2_E * a);
    let t = (e - 1.0) / (e + 1.0);
    if x < 0.0 { -t } else { t }
}

/// tan(pi * f) for f in [0, 0.45]: a bilinear prewarp of f = fc / sr.
#[inline]
pub fn tan_pi(f: f32) -> f32 {
    let h = 0.5 * f;
    sin_cycles(h) / cos_cycles(h)
}

/// 440 * 2^((m - 69) / 12): glia_core's `midi_to_hz` without the libm `powf`.
#[inline]
pub fn midi_hz(m: f32) -> f32 {
    440.0 * exp2((m - 69.0) * (1.0 / 12.0))
}

// f64 versions for the band voice, which ports the band's JS in f64: about 1e-15 relative, so its parity with the JS
// holds, and native and wasm32 agree bit for bit (their libm f64 `pow`/`sin` differ).

#[inline]
fn floor64(x: f64) -> f64 {
    let t = x as i64 as f64;
    if t > x { t - 1.0 } else { t }
}

/// 2^x, saturating below -1022 and above 1023.
#[inline]
pub fn exp2_64(x: f64) -> f64 {
    let x = x.clamp(-1022.0, 1023.0);
    let xi = floor64(x + 0.5);
    // |t| <= 0.347: the degree-13 Taylor tail is under 2e-17
    let t = (x - xi) * std::f64::consts::LN_2;
    let mut p = 1.0 / 6_227_020_800.0;
    for k in (1..=12).rev() {
        p = p * t + INV_FACT[k];
    }
    p = p * t + 1.0;
    p * f64::from_bits(((xi as i64 + 1023) as u64) << 52)
}

const INV_FACT: [f64; 13] = [
    1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0, 1.0 / 40_320.0, 1.0 / 362_880.0,
    1.0 / 3_628_800.0, 1.0 / 39_916_800.0, 1.0 / 479_001_600.0,
];

#[inline]
pub fn exp64(x: f64) -> f64 {
    exp2_64(x * std::f64::consts::LOG2_E)
}

/// log2(x) for normal x > 0; zero and denormals read as -1022.
#[inline]
pub fn log2_64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if e == -1023 {
        return -1022.0;
    }
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // |s| < 0.1716: atanh series to s^25 is under 1e-19
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut a = 1.0 / 25.0;
    for k in (0..12).rev() {
        a = a * s2 + 1.0 / (2 * k + 1) as f64;
    }
    e as f64 + 2.0 * s * a * std::f64::consts::LOG2_E
}

#[inline]
pub fn ln64(x: f64) -> f64 {
    log2_64(x) * std::f64::consts::LN_2
}

/// a^b for a > 0.
#[inline]
pub fn powf64(a: f64, b: f64) -> f64 {
    exp2_64(b * log2_64(a))
}

#[inline]
pub fn tanh64(x: f64) -> f64 {
    let a = x.abs();
    if a < 0.02 {
        let x2 = x * x;
        return x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 + x2 * (-17.0 / 315.0 + x2 * (62.0 / 2835.0)))));
    }
    if a > 19.0 {
        return x.signum();
    }
    let e = exp2_64(2.0 * std::f64::consts::LOG2_E * a);
    let t = (e - 1.0) / (e + 1.0);
    if x < 0.0 { -t } else { t }
}

/// sin(2 pi p), p in cycles.
#[inline]
pub fn sin_cycles64(p: f64) -> f64 {
    let mut r = p - floor64(p + 0.5);
    if r > 0.25 {
        r = 0.5 - r;
    } else if r < -0.25 {
        r = -0.5 - r;
    }
    let x = r * std::f64::consts::TAU;
    let x2 = x * x;
    // |x| <= pi/2: odd Taylor terms to x^25 leave under 1e-17
    let mut q = SIN_C[11];
    for k in (0..11).rev() {
        q = q * x2 + SIN_C[k];
    }
    x * (q * x2 + 1.0)
}

/// sin's odd Taylor coefficients for x^3 .. x^25.
const SIN_C: [f64; 12] = [-0.16666666666666666, 0.008333333333333333, -0.0001984126984126984, 2.7557319223985893e-06, -2.505210838544172e-08, 1.6059043836821613e-10, -7.647163731819816e-13, 2.8114572543455206e-15, -8.22063524662433e-18, 1.9572941063391263e-20, -3.868170170630684e-23, 6.446950284384474e-26];

/// sin(x), x in radians (reduced in f64: at |x| = 1e4 the phase keeps 1e-12 of a cycle).
#[inline]
pub fn sin64(x: f64) -> f64 {
    sin_cycles64(x * (0.5 / std::f64::consts::PI))
}

#[inline]
pub fn cos64(x: f64) -> f64 {
    sin_cycles64(x * (0.5 / std::f64::consts::PI) + 0.25)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f32, b: f32) -> f32 {
        ((a - b) / b.abs().max(1e-6)).abs()
    }

    #[test]
    fn matches_libm() {
        let mut worst = [0f32; 7];
        for i in 0..200_000 {
            let u = i as f32 / 200_000.0;
            let x = -20.0 + 40.0 * u;
            worst[0] = worst[0].max(rel(exp2(x), (x as f64).exp2() as f32));
            worst[1] = worst[1].max(rel(exp(x * 0.5), ((x * 0.5) as f64).exp() as f32));
            let y = 1e-4 + 2e4 * u * u;
            worst[2] = worst[2].max((log2(y) - (y as f64).log2() as f32).abs());
            worst[3] = worst[3].max((sin_cycles(x) - ((x as f64) * std::f64::consts::TAU).sin() as f32).abs());
            worst[4] = worst[4].max((tanh(x * 0.3) - ((x * 0.3) as f64).tanh() as f32).abs());
            let f = 0.45 * u;
            worst[5] = worst[5].max(rel(tan_pi(f), ((f as f64) * std::f64::consts::PI).tan() as f32));
            worst[6] = worst[6].max(rel(powf(y, 0.37), (y as f64).powf(0.37) as f32));
        }
        // sin_cycles over |p| <= 20 loses the phase's own low bits (ulp(20) * 2pi = 1.2e-5), as libm would
        let lim = [4e-7, 1e-6, 2e-6, 3e-5, 4e-7, 1e-6, 1e-6];
        for (k, (w, l)) in worst.iter().zip(lim).enumerate() {
            assert!(*w < l, "fn {k}: worst {w:e} over {l:e}");
        }
    }

    #[test]
    fn f64_matches_libm() {
        let mut worst = [0f64; 6];
        for i in 0..400_000 {
            let u = i as f64 / 400_000.0;
            let x = -30.0 + 60.0 * u;
            let rel = |a: f64, b: f64| ((a - b) / b.abs().max(1e-300)).abs();
            worst[0] = worst[0].max(rel(exp64(x), x.exp()));
            let y = 1e-6 + 1e4 * u * u;
            worst[1] = worst[1].max((ln64(y) - y.ln()).abs());
            worst[2] = worst[2].max(rel(powf64(y, -1.7), y.powf(-1.7)));
            worst[3] = worst[3].max((tanh64(x * 0.1) - (x * 0.1).tanh()).abs());
            worst[4] = worst[4].max((sin64(x * 40.0) - (x * 40.0).sin()).abs());
            worst[5] = worst[5].max((cos64(x) - x.cos()).abs());
        }
        let lim = [1e-14, 1e-14, 1e-13, 1e-15, 1e-12, 1e-14];
        for (k, (w, l)) in worst.iter().zip(lim).enumerate() {
            assert!(*w < l, "fn {k}: worst {w:e} over {l:e}");
        }
    }
}
