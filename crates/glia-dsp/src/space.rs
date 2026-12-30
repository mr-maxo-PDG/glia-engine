use crate::fastmath as fm;
use crate::filter::{flush_denorm, Biquad, BiquadPair, OnePoleLp, OversamplerPair};
use crate::simd::{self as v, pair, q8, s as vs, st8, F4};
use std::f32::consts::PI;

#[derive(Clone, Debug)]
struct AllpassDiffuser {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl AllpassDiffuser {
    fn new(len: usize, gain: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(4)],
            idx: 0,
            gain: gain.clamp(-0.8, 0.8),
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let y = -input * self.gain + buf_out;
        self.buf[self.idx] = flush_denorm(input + buf_out * self.gain);
        self.idx += 1;
        if self.idx >= self.buf.len() { self.idx = 0; }
        y
    }
}

/// 8-channel Modulated Hadamard Feedback Delay Network (FDN) reverb.
/// Dense, wide, non-metallic, with early reflections, input HPF, modulated delay lines,
/// and optional gentle harmonic shimmer for mystical/atmospheric spaces.
#[derive(Clone, Debug)]
pub struct FdnReverb {
    sample_rate: f32,
    hpf: BiquadPair,
    pre_l: Vec<f32>,
    pre_r: Vec<f32>,
    pre_idx: usize,
    diff_l: [AllpassDiffuser; 2],
    diff_r: [AllpassDiffuser; 2],
    lines: [Vec<f32>; 8],
    write_idx: [usize; 8],
    base_delays: [f32; 8],
    lfo_phase: [f32; 8],
    lfo_inc: [f32; 8],
    lp_damp: [f32; 8],
    hp_state: [f32; 8],
    damp_coeff: f32,
    feedback: f32,
    shimmer_amount: f32,
    shimmer_buf_l: Vec<f32>,
    shimmer_buf_r: Vec<f32>,
    shim_w: usize,
    shim_r1: f32,
    shim_r2: f32,
}

impl FdnReverb {
    pub fn new(sample_rate: u32, feedback: f32, damp_hz: f32, predelay_ms: f32, shimmer_amount: f32) -> Self {
        let sr = sample_rate as f32;
        let scale = sr / 48_000.0;
        let sc = |n: usize| ((n as f32 * scale).round() as usize).max(16);

        // 8 mutually prime delay lengths spanning ~29 ms to ~89 ms at 48 kHz.
        const PRIMES: [usize; 8] = [1399, 1723, 2111, 2539, 2969, 3407, 3853, 4271];
        let mut lines: [Vec<f32>; 8] = Default::default();
        let mut base_delays = [0.0f32; 8];
        let mut lfo_phase = [0.0f32; 8];
        let mut lfo_inc = [0.0f32; 8];

        let lfo_rates = [0.23, 0.31, 0.19, 0.37, 0.27, 0.41, 0.21, 0.33];
        for i in 0..8 {
            let base = sc(PRIMES[i]);
            let margin = sc(96);
            lines[i] = vec![0.0; base + margin + 8];
            base_delays[i] = base as f32;
            lfo_phase[i] = (i as f32) * 0.125;
            lfo_inc[i] = lfo_rates[i] / sr;
        }

        let pre_len = ((predelay_ms.clamp(4.0, 80.0) * 0.001) * sr).round() as usize;
        let damp_coeff = (-2.0 * PI * damp_hz.clamp(600.0, 12_000.0) / sr).exp();
        let shim_len = sc(4096);

        Self {
            sample_rate: sr,
            hpf: BiquadPair::new(Biquad::highpass(120.0, 0.707, sr), Biquad::highpass(120.0, 0.707, sr)),
            pre_l: vec![0.0; pre_len.max(32)],
            pre_r: vec![0.0; pre_len.max(32)],
            pre_idx: 0,
            diff_l: [AllpassDiffuser::new(sc(193), 0.52), AllpassDiffuser::new(sc(439), 0.48)],
            diff_r: [AllpassDiffuser::new(sc(211), 0.52), AllpassDiffuser::new(sc(467), 0.48)],
            lines,
            write_idx: [0; 8],
            base_delays,
            lfo_phase,
            lfo_inc,
            lp_damp: [0.0; 8],
            hp_state: [0.0; 8],
            damp_coeff,
            feedback: feedback.clamp(0.1, 0.93),
            shimmer_amount: shimmer_amount.clamp(0.0, 0.32),
            shimmer_buf_l: vec![0.0; shim_len],
            shimmer_buf_r: vec![0.0; shim_len],
            shim_w: 0,
            shim_r1: 0.0,
            shim_r2: (shim_len as f32) * 0.5,
        }
    }

    /// Dual-head crossfaded +1 octave pitch shifter for subtle magical shimmer tails.
    #[inline]
    fn shimmer_step(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let len = self.shimmer_buf_l.len();
        let len_f = len as f32;
        self.shimmer_buf_l[self.shim_w] = in_l;
        self.shimmer_buf_r[self.shim_w] = in_r;

        let read_at = |buf: &[f32], pos: f32| -> f32 {
            let p = pos.rem_euclid(len_f);
            let i0 = (p as usize) % len;
            let i1 = (i0 + 1) % len;
            let frac = (p - (i0 as f32)).clamp(0.0, 1.0);
            buf[i0] + (buf[i1] - buf[i0]) * frac
        };

        // Distance from write head drives raised-cosine grain windows (zero grain clicks).
        let d1 = ((self.shim_w as f32) - self.shim_r1).rem_euclid(len_f) / len_f;
        let d2 = ((self.shim_w as f32) - self.shim_r2).rem_euclid(len_f) / len_f;
        let w1 = fm::sin(d1 * PI);
        let w2 = fm::sin(d2 * PI);

        let out_l = read_at(&self.shimmer_buf_l, self.shim_r1) * w1 + read_at(&self.shimmer_buf_l, self.shim_r2) * w2;
        let out_r = read_at(&self.shimmer_buf_r, self.shim_r1) * w1 + read_at(&self.shimmer_buf_r, self.shim_r2) * w2;

        self.shim_w = (self.shim_w + 1) % len;
        // Advance read heads at 2.0x speed = +1 octave pitch shift!
        self.shim_r1 = (self.shim_r1 + 2.0) % len_f;
        self.shim_r2 = (self.shim_r2 + 2.0) % len_f;
        (out_l * 0.65, out_r * 0.65)
    }

    #[inline]
    pub fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        // 1. Clean highpass input so sub/kick never muddy the space (L/R SIMD pair).
        let fh = self.hpf.process(pair(in_l, in_r));
        let (fl, fr) = (fh.lane0(), fh.lane1());

        // 2. Pre-delay + subtle early reflections.
        let pre_len = self.pre_l.len();
        // every index below is < 2 * len, so one conditional subtract is the modulo
        let wrap = |i: usize, n: usize| if i >= n { i - n } else { i };
        let tap_er1 = wrap(self.pre_idx + pre_len - (pre_len / 3).max(1), pre_len);
        let tap_er2 = wrap(self.pre_idx + pre_len - ((pre_len * 2) / 3).max(1), pre_len);
        let er_l = self.pre_l[tap_er1] * 0.24 + self.pre_r[tap_er2] * 0.16;
        let er_r = self.pre_r[tap_er1] * 0.24 + self.pre_l[tap_er2] * 0.16;

        let dl = self.pre_l[self.pre_idx];
        let dr = self.pre_r[self.pre_idx];
        self.pre_l[self.pre_idx] = fl;
        self.pre_r[self.pre_idx] = fr;
        self.pre_idx = wrap(self.pre_idx + 1, pre_len);

        // 3. Input diffusion.
        let mut diff_l = dl;
        let mut diff_r = dr;
        for ap in &mut self.diff_l { diff_l = ap.process(diff_l); }
        for ap in &mut self.diff_r { diff_r = ap.process(diff_r); }

        // 4. Read 8 modulated delay lines with fractional linear interpolation (LFO + damping in 2x F4 SIMD).
        let mod_depth = 0.00075 * self.sample_rate; // ±0.75 ms silky pitch chorus inside the tank
        let p0 = v::fract(q8(&self.lfo_phase, 0) + q8(&self.lfo_inc, 0));
        let p1 = v::fract(q8(&self.lfo_phase, 1) + q8(&self.lfo_inc, 1));
        st8(&mut self.lfo_phase, 0, p0);
        st8(&mut self.lfo_phase, 1, p1);
        let d0 = (q8(&self.base_delays, 0) + v::sin_cycles(p0) * vs(mod_depth)).arr();
        let d1 = (q8(&self.base_delays, 1) + v::sin_cycles(p1) * vs(mod_depth)).arr();
        let delays = [d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3]];
        let mut raw = [0.0f32; 8];
        for i in 0..8 {
            let buf = &self.lines[i];
            let len = buf.len();
            let delay = delays[i].clamp(8.0, (len - 2) as f32);
            let rp = self.write_idx[i] as f32 - delay;
            let read_pos = if rp < 0.0 { rp + len as f32 } else { rp };
            let i0 = wrap(read_pos as usize, len);
            let i1 = wrap(i0 + 1, len);
            let frac = (read_pos - (i0 as f32)).clamp(0.0, 1.0);
            raw[i] = buf[i0] + (buf[i1] - buf[i0]) * frac;
        }
        // HF damping + subtle LF feedback rolloff in 2x F4 SIMD (bit-exact with scalar order).
        let dc = vs(self.damp_coeff);
        let om_dc = vs(1.0 - self.damp_coeff);
        let mut tap = [0.0f32; 8];
        for c in 0..2 {
            let lp = v::flush(q8(&raw, c) * om_dc + q8(&self.lp_damp, c) * dc);
            let hp = v::flush(q8(&self.hp_state, c) + vs(0.0025) * (lp - q8(&self.hp_state, c)));
            st8(&mut self.lp_damp, c, lp);
            st8(&mut self.hp_state, c, hp);
            st8(&mut tap, c, lp - hp);
        }

        // 5. Fast Walsh-Hadamard 8x8 orthogonal mixing matrix (scaled by 1/sqrt(8) = 0.3535534).
        let a0 = tap[0] + tap[1]; let a1 = tap[0] - tap[1];
        let a2 = tap[2] + tap[3]; let a3 = tap[2] - tap[3];
        let a4 = tap[4] + tap[5]; let a5 = tap[4] - tap[5];
        let a6 = tap[6] + tap[7]; let a7 = tap[6] - tap[7];

        let b0 = a0 + a2; let b1 = a1 + a3; let b2 = a0 - a2; let b3 = a1 - a3;
        let b4 = a4 + a6; let b5 = a5 + a7; let b6 = a4 - a6; let b7 = a5 - a7;

        const NORM: f32 = 0.353_553_4;
        let mixed = [
            (b0 + b4) * NORM, (b1 + b5) * NORM, (b2 + b6) * NORM, (b3 + b7) * NORM,
            (b0 - b4) * NORM, (b1 - b5) * NORM, (b2 - b6) * NORM, (b3 - b7) * NORM,
        ];

        // Optional subtle octave-up shimmer fed gently back into the tank.
        let (shim_l, shim_r) = if self.shimmer_amount > 0.001 {
            let sl = (tap[0] + tap[2] + tap[4] + tap[6]) * 0.25;
            let sr = (tap[1] + tap[3] + tap[5] + tap[7]) * 0.25;
            self.shimmer_step(sl, sr)
        } else {
            (0.0, 0.0)
        };

        // 6. Feed diffused inputs + mixed feedback back into the 8 delay lines.
        let in_inject = [
            diff_l * 0.45, diff_r * 0.45,
            (diff_l + diff_r) * 0.32, (diff_l - diff_r) * 0.32,
            diff_r * 0.42, diff_l * 0.42,
            (diff_l - diff_r) * 0.30, (diff_l + diff_r) * 0.30,
        ];
        for i in 0..8 {
            let sh = if (i & 1) == 0 { shim_l } else { shim_r } * self.shimmer_amount;
            let next = flush_denorm(in_inject[i] + mixed[i] * self.feedback + sh);
            let idx = self.write_idx[i];
            self.lines[i][idx] = next;
            self.write_idx[i] = wrap(idx + 1, self.lines[i].len());
        }

        // Stereo decorrelated output tap sum + early reflections.
        let out_l = (tap[0] - tap[2] + tap[4] - tap[6]) * 0.35 + er_l * 0.35;
        let out_r = (tap[1] - tap[3] + tap[5] - tap[7]) * 0.35 + er_r * 0.35;
        (out_l, out_r)
    }
}

/// Warm modulated stereo tape ping-pong delay with wow/flutter, bandpass feedback, and 2x oversampled saturation.
#[derive(Clone, Debug)]
pub struct TapeDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    w_l: usize,
    w_r: usize,
    base_l: f32,
    base_r: f32,
    feedback: f32,
    damp_hz: f32,
    hp: BiquadPair,
    lp_l: OnePoleLp,
    lp_r: OnePoleLp,
    os: OversamplerPair,
    wow_phase: f32,
    flutter_phase: f32,
    sample_rate: f32,
}

impl TapeDelay {
    pub fn new(sample_rate: u32, left_sec: f32, right_sec: f32, feedback: f32, damp_hz: f32) -> Self {
        let sr = sample_rate as f32;
        let margin = (0.015 * sr).round() as usize + 8;
        let base_l = (left_sec.clamp(0.03, 1.4) * sr).round().max(32.0);
        let base_r = (right_sec.clamp(0.03, 1.4) * sr).round().max(32.0);
        Self {
            buf_l: vec![0.0; (base_l as usize) + margin],
            buf_r: vec![0.0; (base_r as usize) + margin],
            w_l: 0,
            w_r: 0,
            base_l,
            base_r,
            feedback: feedback.clamp(0.0, 0.76),
            damp_hz,
            hp: BiquadPair::new(Biquad::highpass(220.0, 0.707, sr), Biquad::highpass(220.0, 0.707, sr)),
            lp_l: OnePoleLp::default(),
            lp_r: OnePoleLp::default(),
            os: OversamplerPair::default(),
            wow_phase: 0.0,
            flutter_phase: 0.37,
            sample_rate: sr,
        }
    }

    #[inline]
    fn read_frac(buf: &[f32], w: usize, delay: f32) -> f32 {
        let len = buf.len();
        let d = delay.clamp(2.0, (len - 2) as f32);
        let p = w as f32 - d;
        let pos = if p < 0.0 { p + len as f32 } else { p };
        let i0 = pos as usize;
        let i0 = if i0 >= len { i0 - len } else { i0 };
        let i1 = if i0 + 1 == len { 0 } else { i0 + 1 };
        let f = (pos - (i0 as f32)).clamp(0.0, 1.0);
        buf[i0] + (buf[i1] - buf[i0]) * f
    }

    #[inline]
    pub fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.wow_phase = fm::fract(self.wow_phase + 0.35 / self.sample_rate);
        self.flutter_phase = fm::fract(self.flutter_phase + 5.2 / self.sample_rate);

        let lfo = v::sin_cycles(F4::new([self.wow_phase, self.flutter_phase, self.wow_phase + 0.25, 0.0])).arr();
        let mod_l = (lfo[0] * 0.0014 + lfo[1] * 0.00018) * self.sample_rate;
        let mod_r = (lfo[2] * 0.0014 - lfo[1] * 0.00018) * self.sample_rate;

        let out_l = Self::read_frac(&self.buf_l, self.w_l, self.base_l + mod_l);
        let out_r = Self::read_frac(&self.buf_r, self.w_r, self.base_r + mod_r);

        // Bandpass + 2x oversampled warm tape saturation in the ping-pong feedback loop (L/R SIMD pair).
        let (sat_l, sat_r) = self.os.process(out_r * self.feedback, out_l * self.feedback, |x| v::tanh(x * vs(0.9)) * vs(1.08));
        let hp = self.hp.process(pair(sat_l, sat_r));
        let fb_l = self.lp_l.process(hp.lane0(), self.damp_hz, self.sample_rate);
        let fb_r = self.lp_r.process(hp.lane1(), self.damp_hz, self.sample_rate);

        self.buf_l[self.w_l] = flush_denorm(in_l + fb_l);
        self.buf_r[self.w_r] = flush_denorm(in_r + fb_r);

        self.w_l = if self.w_l + 1 == self.buf_l.len() { 0 } else { self.w_l + 1 };
        self.w_r = if self.w_r + 1 == self.buf_r.len() { 0 } else { self.w_r + 1 };

        (out_l, out_r)
    }
}

