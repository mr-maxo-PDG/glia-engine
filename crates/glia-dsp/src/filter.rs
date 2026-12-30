//! Studio DSP filters & utilities: ZDF 12 dB SVF, 24 dB/oct nonlinear analog ladder,
//! Biquad resonators/crossovers, 2x polyphase half-band oversampler, DC blocker, and analog drift.

use crate::fastmath as fm;
use crate::simd::{self as v, pair, s as vs, F4};
use std::f32::consts::PI;

#[inline]
pub fn flush_denorm(x: f32) -> f32 {
    if x.abs() < 1e-20 { 0.0 } else { x }
}

/// Proper splitmix32 bit-mixer so voice phases & drift seeds never correlate.
#[inline]
pub fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

#[inline]
pub fn hash_f32(seed: u32) -> f32 {
    (splitmix32(seed) >> 8) as f32 * (1.0 / ((1u32 << 24) as f32))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SvFilter {
    ic1eq: f32,
    ic2eq: f32,
    // the last (cutoff, q, rate) and its coefficients: most callers hold the cutoff, so tan runs once per change
    key: (f32, f32, f32),
    a: (f32, f32, f32, f32),
}

impl SvFilter {
    pub fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline]
    pub fn process(&mut self, input: f32, cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32) {
        if self.key != (cutoff_hz, q, sample_rate) {
            let fc = cutoff_hz.clamp(20.0, sample_rate * 0.44);
            let g = fm::tan_pi(fc / sample_rate);
            let k = 1.0 / q.clamp(0.5, 9.0);
            let a1 = 1.0 / (1.0 + g * (g + k));
            self.key = (cutoff_hz, q, sample_rate);
            self.a = (a1, g * a1, g * g * a1, k);
        }
        let (a1, a2, a3, k) = self.a;

        let v3 = input - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;

        self.ic1eq = flush_denorm(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denorm(2.0 * v2 - self.ic2eq);

        let lp = v2;
        let bp = v1;
        let hp = input - k * v1 - v2;
        (lp, bp, hp)
    }
}

/// Warm 24 dB/oct (4-pole) nonlinear cascaded ZDF lowpass filter with gentle internal saturation
/// and bass-preserving resonance compensation (Moog/CS-80 analog warmth).
#[derive(Clone, Copy, Debug, Default)]
pub struct LadderFilter24 {
    s: [f32; 4],
    key: (f32, f32),
    g1: f32,
}

impl LadderFilter24 {
    pub fn reset(&mut self) {
        self.s = [0.0; 4];
    }

    /// `res` in `[0.0, 0.92]` (0.0 = flat 24 dB Butterworth-like, 0.7 = juicy analog sweep).
    #[inline]
    pub fn process(&mut self, input: f32, cutoff_hz: f32, res: f32, sample_rate: f32) -> f32 {
        if self.key != (cutoff_hz, sample_rate) {
            let fc = cutoff_hz.clamp(24.0, sample_rate * 0.42);
            let g = fm::tan_pi(fc / sample_rate);
            self.key = (cutoff_hz, sample_rate);
            self.g1 = g / (1.0 + g);
        }
        let g1 = self.g1;
        let k = res.clamp(0.0, 0.90) * 3.6;

        // Predict zero-delay feedback sum.
        let g2 = g1 * g1;
        let g3 = g2 * g1;
        let g4 = g2 * g2;
        let big_s = g3 * self.s[0] + g2 * self.s[1] + g1 * self.s[2] + self.s[3];
        // Slight bass compensation so high resonance doesn't thin out the fundamental.
        let u = (input * (1.0 + 0.35 * res) - k * big_s) / (1.0 + k * g4);
        // Subtle warm stage drive inside the filter loop (analog saturation, not clipping).
        let mut x = fm::tanh(u * 0.85) * 1.176;

        for st in &mut self.s {
            let v = (x - *st) * g1;
            let y = v + *st;
            *st = flush_denorm(y + v);
            x = y;
        }
        x
    }
}

/// Standard TDF-II Biquad for wooden body formants, vocal formants, and clean HPF/LPF crossovers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub fn lowpass(fc: f32, q: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.44) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let cosw = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cosw) * 0.5) / a0,
            b1: (1.0 - cosw) / a0,
            b2: ((1.0 - cosw) * 0.5) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn highpass(fc: f32, q: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.44) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let cosw = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cosw) * 0.5) / a0,
            b1: -(1.0 + cosw) / a0,
            b2: ((1.0 + cosw) * 0.5) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn bandpass(fc: f32, q: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc.clamp(25.0, sr * 0.44) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.4));
        let cosw = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn peak(fc: f32, q: f32, gain_db: f32, sr: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(25.0, sr * 0.44) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.4));
        let cosw = w0.cos();
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cosw) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cosw) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// RBJ high shelf, shelf slope 1.
    pub fn high_shelf(fc: f32, gain_db: f32, sr: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(25.0, sr * 0.44) / sr;
        let (cosw, alpha) = (w0.cos(), w0.sin() / 2.0 * 2.0_f32.sqrt());
        let sa = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cosw + sa;
        Self {
            b0: a * ((a + 1.0) + (a - 1.0) * cosw + sa) / a0,
            b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw) / a0,
            b2: a * ((a + 1.0) + (a - 1.0) * cosw - sa) / a0,
            a1: 2.0 * ((a - 1.0) - (a + 1.0) * cosw) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cosw - sa) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denorm(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denorm(self.b2 * x - self.a2 * y);
        y
    }
}

/// Zero-dependency 2x half-band polyphase IIR oversampler (HIIR 4-stage allpass coefficients).
/// Eliminates Nyquist aliasing foldover around nonlinear saturators and waveshapers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Oversampler2x {
    up_a: [f32; 2],
    up_b: [f32; 2],
    dn_a: [f32; 2],
    dn_b: [f32; 2],
    dn_prev: f32,
}

impl Oversampler2x {
    const CA: [f32; 2] = [0.161_758_5, 0.733_028_9];
    const CB: [f32; 2] = [0.041_359_9, 0.412_918_2];

    #[inline]
    fn ap_chain(mut x: f32, st: &mut [f32; 2], coeffs: &[f32; 2]) -> f32 {
        for i in 0..2 {
            let y = coeffs[i] * (x - st[i]) + st[i];
            let next = flush_denorm(x - coeffs[i] * (y - st[i]));
            st[i] = next;
            x = y;
        }
        x
    }

    /// Run closure `f` at 2x sample rate and decimate cleanly back to 1x.
    #[inline]
    pub fn process<F: FnMut(f32) -> f32>(&mut self, input: f32, mut f: F) -> f32 {
        let s0 = Self::ap_chain(input, &mut self.up_a, &Self::CA);
        let s1 = Self::ap_chain(input, &mut self.up_b, &Self::CB);
        let y0 = f(s0);
        let y1 = f(s1);
        let d0 = Self::ap_chain(y0, &mut self.dn_a, &Self::CA);
        let d1 = Self::ap_chain(self.dn_prev, &mut self.dn_b, &Self::CB);
        self.dn_prev = y1;
        0.5 * (d0 + d1)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DcBlocker {
    prev_in: f32,
    prev_out: f32,
}

impl DcBlocker {
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.prev_in + 0.996 * self.prev_out;
        self.prev_in = x;
        self.prev_out = flush_denorm(y);
        self.prev_out
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OnePoleLp {
    state: f32,
    key: (f32, f32),
    coeff: f32,
}

impl OnePoleLp {
    #[inline]
    pub fn process(&mut self, x: f32, cutoff_hz: f32, sample_rate: f32) -> f32 {
        if self.key != (cutoff_hz, sample_rate) {
            self.key = (cutoff_hz, sample_rate);
            self.coeff = 1.0 - fm::exp(-2.0 * PI * cutoff_hz.clamp(15.0, sample_rate * 0.45) / sample_rate);
        }
        self.state = flush_denorm(self.state + self.coeff * (x - self.state));
        self.state
    }
}

/// Slow organic analog drift (2-pole smoothed random walk in [-1, 1]) so sustained voices breathe like tape/hardware.
#[derive(Clone, Copy, Debug)]
pub struct AnalogDrift {
    rng: u32,
    s1: f32,
    s2: f32,
    step_count: u32,
    target: f32,
}

impl Default for AnalogDrift {
    fn default() -> Self {
        Self::new(0x1357_9BDF)
    }
}

impl AnalogDrift {
    pub fn new(seed: u32) -> Self {
        let r = splitmix32(seed) | 1;
        Self {
            rng: r,
            s1: 0.0,
            s2: 0.0,
            step_count: 0,
            target: (hash_f32(r) * 2.0 - 1.0) * 0.5,
        }
    }

    #[inline]
    pub fn next(&mut self) -> f32 {
        self.step_count = self.step_count.wrapping_add(1);
        if (self.step_count & 2047) == 0 {
            self.rng = splitmix32(self.rng);
            self.target = hash_f32(self.rng) * 2.0 - 1.0;
        }
        // Very slow 2-pole smooth (~0.25 Hz wander at 48 kHz)
        self.s1 += 0.00018 * (self.target - self.s1);
        self.s2 += 0.00018 * (self.s1 - self.s2);
        self.s2
    }
}

/// Two `LadderFilter24`s (L, R) run as lanes: each lane is that filter's own output bit for bit.
#[derive(Clone, Copy, Debug, Default)]
pub struct LadderPair {
    s: [[f32; 4]; 4],
    key: (f32, f32, f32, f32),
    g1: [f32; 4],
    g2: [f32; 4],
    g3: [f32; 4],
    k: f32,
    in_scale: f32,
    inv_denom: [f32; 4],
}

impl LadderPair {
    pub fn reset(&mut self) {
        self.s = [[0.0; 4]; 4];
    }

    #[inline]
    pub fn process(&mut self, xl: f32, xr: f32, cut_l: f32, cut_r: f32, res: f32, sample_rate: f32) -> (f32, f32) {
        if self.key != (cut_l, cut_r, res, sample_rate) {
            self.key = (cut_l, cut_r, res, sample_rate);
            let fcl = cut_l.clamp(24.0, sample_rate * 0.42);
            let fcr = cut_r.clamp(24.0, sample_rate * 0.42);
            let gl = fm::tan_pi(fcl / sample_rate);
            let gr = fm::tan_pi(fcr / sample_rate);
            let g1l = gl / (1.0 + gl);
            let g1r = gr / (1.0 + gr);
            let k = res.clamp(0.0, 0.90) * 3.6;
            let g2l = g1l * g1l;
            let g2r = g1r * g1r;
            let g3l = g2l * g1l;
            let g3r = g2r * g1r;
            let g4l = g2l * g2l;
            let g4r = g2r * g2r;
            self.g1 = [g1l, g1r, 0.0, 0.0];
            self.g2 = [g2l, g2r, 0.0, 0.0];
            self.g3 = [g3l, g3r, 0.0, 0.0];
            self.k = k;
            self.in_scale = 1.0 + 0.35 * res;
            self.inv_denom = [1.0 / (1.0 + k * g4l), 1.0 / (1.0 + k * g4r), 1.0, 1.0];
        }
        let g1 = F4::load(&self.g1);
        let g2 = F4::load(&self.g2);
        let g3 = F4::load(&self.g3);
        let st: [F4; 4] = std::array::from_fn(|i| F4::load(&self.s[i]));
        let big_s = g3 * st[0] + g2 * st[1] + g1 * st[2] + st[3];
        let u = (pair(xl, xr) * vs(self.in_scale) - vs(self.k) * big_s) * F4::load(&self.inv_denom);
        let mut x = v::tanh(u * vs(0.85)) * vs(1.176);
        for (i, sv) in st.into_iter().enumerate() {
            let d = (x - sv) * g1;
            let y = d + sv;
            v::flush(y + d).store(&mut self.s[i]);
            x = y;
        }
        (x.lane0(), x.lane1())
    }
}

/// Two `Oversampler2x`s (L, R) packed across all 4 SIMD lanes `[L_a, R_a, L_b, R_b]`:
/// runs both half-band branches and the 2x nonlinearity `f` in ONE 4-lane pass per sample.
#[derive(Clone, Copy, Debug, Default)]
pub struct OversamplerPair {
    up: [[f32; 4]; 2],
    dn: [[f32; 4]; 2],
    dn_prev: [f32; 2],
}

impl OversamplerPair {
    const C0: [f32; 4] = [Oversampler2x::CA[0], Oversampler2x::CA[0], Oversampler2x::CB[0], Oversampler2x::CB[0]];
    const C1: [f32; 4] = [Oversampler2x::CA[1], Oversampler2x::CA[1], Oversampler2x::CB[1], Oversampler2x::CB[1]];

    #[inline(always)]
    fn ap_chain(mut x: F4, st: &mut [[f32; 4]; 2]) -> F4 {
        let s0 = F4::load(&st[0]);
        let c0 = F4::load(&Self::C0);
        let y0 = c0 * (x - s0) + s0;
        v::flush(x - c0 * (y0 - s0)).store(&mut st[0]);
        x = y0;
        let s1 = F4::load(&st[1]);
        let c1 = F4::load(&Self::C1);
        let y1 = c1 * (x - s1) + s1;
        v::flush(x - c1 * (y1 - s1)).store(&mut st[1]);
        y1
    }

    #[inline]
    pub fn process<F: FnMut(F4) -> F4>(&mut self, xl: f32, xr: f32, mut f: F) -> (f32, f32) {
        let s = Self::ap_chain(F4::new([xl, xr, xl, xr]), &mut self.up);
        let [y0_l, y0_r, y1_l, y1_r] = f(s).arr();
        let dn_in = F4::new([y0_l, y0_r, self.dn_prev[0], self.dn_prev[1]]);
        self.dn_prev = [y1_l, y1_r];
        let [d0_l, d0_r, d1_l, d1_r] = Self::ap_chain(dn_in, &mut self.dn).arr();
        (0.5 * (d0_l + d1_l), 0.5 * (d0_r + d1_r))
    }
}

/// Two `Biquad`s (L, R) as lanes.
#[derive(Clone, Copy, Debug, Default)]
pub struct BiquadPair {
    c: [[f32; 4]; 5],
    z1: [f32; 4],
    z2: [f32; 4],
}

impl BiquadPair {
    pub fn new(l: Biquad, r: Biquad) -> Self {
        Self {
            c: [[l.b0, r.b0, 0.0, 0.0], [l.b1, r.b1, 0.0, 0.0], [l.b2, r.b2, 0.0, 0.0], [l.a1, r.a1, 0.0, 0.0], [l.a2, r.a2, 0.0, 0.0]],
            z1: [l.z1, r.z1, 0.0, 0.0],
            z2: [l.z2, r.z2, 0.0, 0.0],
        }
    }

    /// Four `Biquad`s run in one SIMD pass (lanes 0..3).
    pub fn quad(f: [Biquad; 4]) -> Self {
        Self {
            c: [
                [f[0].b0, f[1].b0, f[2].b0, f[3].b0],
                [f[0].b1, f[1].b1, f[2].b1, f[3].b1],
                [f[0].b2, f[1].b2, f[2].b2, f[3].b2],
                [f[0].a1, f[1].a1, f[2].a1, f[3].a1],
                [f[0].a2, f[1].a2, f[2].a2, f[3].a2],
            ],
            z1: [f[0].z1, f[1].z1, f[2].z1, f[3].z1],
            z2: [f[0].z2, f[1].z2, f[2].z2, f[3].z2],
        }
    }

    #[inline(always)]
    pub fn process(&mut self, x: F4) -> F4 {
        let [b0, b1, b2, a1, a2] = self.c.map(|c| F4::load(&c));
        let (z1, z2) = (F4::load(&self.z1), F4::load(&self.z2));
        let y = b0 * x + z1;
        v::flush(b1 * x - a1 * y + z2).store(&mut self.z1);
        v::flush(b2 * x - a2 * y).store(&mut self.z2);
        y
    }
}
