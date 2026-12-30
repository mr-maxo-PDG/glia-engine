//! Four f32 lanes for the voice hot loops: a voice's L/R pair, or its partials. Every function repeats `fastmath`'s
//! scalar op sequence lane by lane (no FMA, no reassociation), so each lane equals the scalar result bit for bit; a
//! branch becomes "compute both, select". wasm32 with `+simd128` (`.cargo/config.toml`) uses v128; elsewhere arrays.

use std::f32::consts::{LN_2, LOG2_E, PI};
use std::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct F4(pub v128);
    #[derive(Clone, Copy)]
    pub struct M4(pub v128);

    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self { F4(f32x4_splat(x)) }
        #[inline(always)]
        pub fn new(a: [f32; 4]) -> Self { F4(f32x4(a[0], a[1], a[2], a[3])) }
        #[inline(always)]
        // SAFETY: wasm loads/stores have no alignment requirement and the reference covers 16 bytes
        pub fn load(a: &[f32; 4]) -> Self { F4(unsafe { v128_load(a.as_ptr() as *const v128) }) }
        #[inline(always)]
        pub fn store(self, a: &mut [f32; 4]) { unsafe { v128_store(a.as_mut_ptr() as *mut v128, self.0) } }
        #[inline(always)]
        pub fn arr(self) -> [f32; 4] {
            [f32x4_extract_lane::<0>(self.0), f32x4_extract_lane::<1>(self.0), f32x4_extract_lane::<2>(self.0), f32x4_extract_lane::<3>(self.0)]
        }
        #[inline(always)]
        pub fn lane0(self) -> f32 { f32x4_extract_lane::<0>(self.0) }
        #[inline(always)]
        pub fn lane1(self) -> f32 { f32x4_extract_lane::<1>(self.0) }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self { F4(f32x4_add(self.0, o.0)) }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self { F4(f32x4_sub(self.0, o.0)) }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self { F4(f32x4_mul(self.0, o.0)) }
        #[inline(always)]
        pub fn div(self, o: Self) -> Self { F4(f32x4_div(self.0, o.0)) }
        #[inline(always)]
        pub fn neg(self) -> Self { F4(f32x4_neg(self.0)) }
        #[inline(always)]
        pub fn abs(self) -> Self { F4(f32x4_abs(self.0)) }
        #[inline(always)]
        pub fn lt(self, o: Self) -> M4 { M4(f32x4_lt(self.0, o.0)) }
        #[inline(always)]
        pub fn gt(self, o: Self) -> M4 { M4(f32x4_gt(self.0, o.0)) }
        /// `x as i32 as f32` per lane (saturating, NaN -> 0, as Rust's cast)
        #[inline(always)]
        pub fn trunc(self) -> Self { F4(f32x4_convert_i32x4(i32x4_trunc_sat_f32x4(self.0))) }
        /// `f32::from_bits(((x as i32 + 127) as u32) << 23)` per lane, x already integral
        #[inline(always)]
        pub fn pow2i(self) -> Self { F4(i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(self.0), i32x4_splat(127)), 23)) }
    }

    impl M4 {
        #[inline(always)]
        pub fn select(self, a: F4, b: F4) -> F4 { F4(v128_bitselect(a.0, b.0, self.0)) }
        #[inline(always)]
        pub fn lanes(a: [bool; 4]) -> Self {
            let m = |b: bool| if b { -1i32 } else { 0 };
            M4(i32x4(m(a[0]), m(a[1]), m(a[2]), m(a[3])))
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod imp {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct F4(pub __m128);
    #[derive(Clone, Copy)]
    pub struct M4(pub __m128);

    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self { F4(unsafe { _mm_set1_ps(x) }) }
        #[inline(always)]
        pub fn new(a: [f32; 4]) -> Self { F4(unsafe { _mm_setr_ps(a[0], a[1], a[2], a[3]) }) }
        #[inline(always)]
        pub fn load(a: &[f32; 4]) -> Self { F4(unsafe { _mm_loadu_ps(a.as_ptr()) }) }
        #[inline(always)]
        pub fn store(self, a: &mut [f32; 4]) { unsafe { _mm_storeu_ps(a.as_mut_ptr(), self.0) } }
        #[inline(always)]
        pub fn arr(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }
        #[inline(always)]
        pub fn lane0(self) -> f32 { unsafe { _mm_cvtss_f32(self.0) } }
        #[inline(always)]
        pub fn lane1(self) -> f32 { unsafe { _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(self.0, self.0)) } }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self { F4(unsafe { _mm_add_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self { F4(unsafe { _mm_sub_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self { F4(unsafe { _mm_mul_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn div(self, o: Self) -> Self { F4(unsafe { _mm_div_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn neg(self) -> Self { F4(unsafe { _mm_xor_ps(self.0, _mm_set1_ps(-0.0)) }) }
        #[inline(always)]
        pub fn abs(self) -> Self { F4(unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), self.0) }) }
        #[inline(always)]
        pub fn lt(self, o: Self) -> M4 { M4(unsafe { _mm_cmplt_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn gt(self, o: Self) -> M4 { M4(unsafe { _mm_cmpgt_ps(self.0, o.0) }) }
        #[inline(always)]
        pub fn trunc(self) -> Self { F4(unsafe { _mm_cvtepi32_ps(_mm_cvttps_epi32(self.0)) }) }
        #[inline(always)]
        pub fn pow2i(self) -> Self {
            F4(unsafe { _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_cvttps_epi32(self.0), _mm_set1_epi32(127)), 23)) })
        }
    }

    impl M4 {
        #[inline(always)]
        pub fn select(self, a: F4, b: F4) -> F4 {
            F4(unsafe { _mm_or_ps(_mm_and_ps(self.0, a.0), _mm_andnot_ps(self.0, b.0)) })
        }
        #[inline(always)]
        pub fn lanes(a: [bool; 4]) -> Self {
            let m = |b: bool| if b { -1i32 } else { 0 };
            M4(unsafe { _mm_castsi128_ps(_mm_setr_epi32(m(a[0]), m(a[1]), m(a[2]), m(a[3]))) })
        }
    }
}

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "sse2")
)))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F4(pub [f32; 4]);
    #[derive(Clone, Copy)]
    pub struct M4(pub [bool; 4]);

    macro_rules! lanes {
        ($a:expr, |$x:ident| $e:expr) => {{
            let a = $a;
            [{ let $x = a[0]; $e }, { let $x = a[1]; $e }, { let $x = a[2]; $e }, { let $x = a[3]; $e }]
        }};
        ($a:expr, $b:expr, |$x:ident, $y:ident| $e:expr) => {{
            let (a, b) = ($a, $b);
            [{ let ($x, $y) = (a[0], b[0]); $e }, { let ($x, $y) = (a[1], b[1]); $e }, { let ($x, $y) = (a[2], b[2]); $e }, { let ($x, $y) = (a[3], b[3]); $e }]
        }};
    }

    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self { F4([x; 4]) }
        #[inline(always)]
        pub fn new(a: [f32; 4]) -> Self { F4(a) }
        #[inline(always)]
        pub fn load(a: &[f32; 4]) -> Self { F4(*a) }
        #[inline(always)]
        pub fn store(self, a: &mut [f32; 4]) { *a = self.0 }
        #[inline(always)]
        pub fn arr(self) -> [f32; 4] { self.0 }
        #[inline(always)]
        pub fn lane0(self) -> f32 { self.0[0] }
        #[inline(always)]
        pub fn lane1(self) -> f32 { self.0[1] }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self { F4(lanes!(self.0, o.0, |x, y| x + y)) }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self { F4(lanes!(self.0, o.0, |x, y| x - y)) }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self { F4(lanes!(self.0, o.0, |x, y| x * y)) }
        #[inline(always)]
        pub fn div(self, o: Self) -> Self { F4(lanes!(self.0, o.0, |x, y| x / y)) }
        #[inline(always)]
        pub fn neg(self) -> Self { F4(lanes!(self.0, |x| -x)) }
        #[inline(always)]
        pub fn abs(self) -> Self { F4(lanes!(self.0, |x| x.abs())) }
        #[inline(always)]
        pub fn lt(self, o: Self) -> M4 { M4(lanes!(self.0, o.0, |x, y| x < y)) }
        #[inline(always)]
        pub fn gt(self, o: Self) -> M4 { M4(lanes!(self.0, o.0, |x, y| x > y)) }
        #[inline(always)]
        pub fn trunc(self) -> Self { F4(lanes!(self.0, |x| x as i32 as f32)) }
        #[inline(always)]
        pub fn pow2i(self) -> Self { F4(lanes!(self.0, |x| f32::from_bits(((x as i32).wrapping_add(127) as u32) << 23))) }
    }

    impl M4 {
        #[inline(always)]
        pub fn select(self, a: F4, b: F4) -> F4 { F4(std::array::from_fn(|i| if self.0[i] { a.0[i] } else { b.0[i] })) }
        #[inline(always)]
        pub fn lanes(a: [bool; 4]) -> Self { M4(a) }
    }
}

pub use imp::{F4, M4};

impl Add for F4 { type Output = F4; #[inline(always)] fn add(self, o: F4) -> F4 { F4::add(self, o) } }
impl Sub for F4 { type Output = F4; #[inline(always)] fn sub(self, o: F4) -> F4 { F4::sub(self, o) } }
impl Mul for F4 { type Output = F4; #[inline(always)] fn mul(self, o: F4) -> F4 { F4::mul(self, o) } }
impl Div for F4 { type Output = F4; #[inline(always)] fn div(self, o: F4) -> F4 { F4::div(self, o) } }
impl Neg for F4 { type Output = F4; #[inline(always)] fn neg(self) -> F4 { F4::neg(self) } }

#[inline(always)]
pub fn s(x: f32) -> F4 { F4::splat(x) }

/// lanes `[l, r, 0, 0]`
#[inline(always)]
pub fn pair(l: f32, r: f32) -> F4 { F4::new([l, r, 0.0, 0.0]) }

/// lanes `4c..4c+4` of an 8-array
#[inline(always)]
pub fn q8(a: &[f32; 8], c: usize) -> F4 { F4::load(a[c * 4..c * 4 + 4].try_into().unwrap()) }

#[inline(always)]
pub fn st8(a: &mut [f32; 8], c: usize, v: F4) { v.store((&mut a[c * 4..c * 4 + 4]).try_into().unwrap()) }

/// `fastmath::floor`
#[inline(always)]
pub fn floor(x: F4) -> F4 {
    let t = x.trunc();
    t.gt(x).select(t - s(1.0), t)
}

/// `fastmath::fract`
#[inline(always)]
pub fn fract(x: F4) -> F4 { x - x.trunc() }

/// `filter::flush_denorm`
#[inline(always)]
pub fn flush(x: F4) -> F4 { x.abs().lt(s(1e-20)).select(s(0.0), x) }

/// `f32::clamp` for non-NaN bounds
#[inline(always)]
pub fn clamp(x: F4, lo: f32, hi: f32) -> F4 {
    let x = x.lt(s(lo)).select(s(lo), x);
    x.gt(s(hi)).select(s(hi), x)
}

/// `fastmath::exp2`
#[inline(always)]
pub fn exp2(x: F4) -> F4 {
    let x = clamp(x, -126.0, 127.0);
    let xi = floor(x + s(0.5));
    let t = (x - xi) * s(LN_2);
    let p = s(1.0) + t * (s(1.0) + t * (s(0.5) + t * (s(1.0 / 6.0) + t * (s(1.0 / 24.0) + t * (s(1.0 / 120.0) + t * s(1.0 / 720.0))))));
    p * xi.pow2i()
}

/// `fastmath::tanh`
#[inline(always)]
pub fn tanh(x: F4) -> F4 {
    let a = x.abs();
    let neg = x.lt(s(0.0));
    let small = x * (s(1.0) - x * x * s(1.0 / 3.0));
    let big = neg.select(s(-1.0), s(1.0));
    let e = exp2(s(2.0 * LOG2_E) * a);
    let t = (e - s(1.0)) / (e + s(1.0));
    let mid = neg.select(-t, t);
    a.lt(s(0.004)).select(small, a.gt(s(9.0)).select(big, mid))
}

/// `fastmath::sin_cycles`
#[inline(always)]
pub fn sin_cycles(p: F4) -> F4 {
    let r = p - floor(p + s(0.5));
    let r = r.gt(s(0.25)).select(s(0.5) - r, r.lt(s(-0.25)).select(s(-0.5) - r, r));
    let x = r * s(2.0 * PI);
    let x2 = x * x;
    x * (s(1.0) + x2 * (s(-1.0 / 6.0) + x2 * (s(1.0 / 120.0) + x2 * (s(-1.0 / 5040.0) + x2 * (s(1.0 / 362_880.0) + x2 * s(-1.0 / 39_916_800.0))))))
}

/// `fastmath::sin`
#[inline(always)]
pub fn sin(x: F4) -> F4 { sin_cycles(x * s(0.5 / PI)) }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastmath as fm;

    fn same(a: f32, b: f32) -> bool { a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) }

    #[test]
    fn lanes_match_scalar_bit_for_bit() {
        let mut st = 0x1234_5678u32;
        let mut next = || {
            st = crate::filter::splitmix32(st);
            let u = st as f32 / u32::MAX as f32;
            let mag = [1e-6, 1e-3, 0.01, 0.3, 1.0, 3.0, 12.0, 200.0][(st >> 5) as usize & 7];
            (2.0 * u - 1.0) * mag
        };
        for _ in 0..200_000 {
            let v = [next(), next(), next(), next()];
            let x = F4::new(v);
            let checks: [(F4, fn(f32) -> f32); 6] = [
                (tanh(x), fm::tanh),
                (sin_cycles(x), fm::sin_cycles),
                (sin(x), fm::sin),
                (exp2(x), fm::exp2),
                (floor(x), fm::floor),
                (fract(x), fm::fract),
            ];
            for (i, (got, f)) in checks.iter().enumerate() {
                let g = got.arr();
                for l in 0..4 {
                    assert!(same(g[l], f(v[l])), "fn {i} lane {l} x={} got {} want {}", v[l], g[l], f(v[l]));
                }
            }
            let fl = flush(x).arr();
            for l in 0..4 {
                assert!(same(fl[l], crate::filter::flush_denorm(v[l])));
            }
        }
    }
}
