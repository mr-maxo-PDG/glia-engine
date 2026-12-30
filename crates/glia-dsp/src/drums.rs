use crate::filter::{flush_denorm, hash_f32, splitmix32, Biquad};
use glia_core::Rng;
use crate::fastmath as fm;
use std::f32::consts::{PI, TAU};

/// Hz: the kick's ceiling and the snare's top before tone, velocity and the palette's cutoff move them.
/// `InstrumentDef::cutoff_hz` set to these is neutral; the palette's cutoff scale reaches the drum as its square root.
pub const KICK_CEILING_HZ: f32 = 800.0;
pub const SNARE_TOP_HZ: f32 = 10_500.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrumGenes {
    /// convex weights over the four engines. Kick: sweep, modal, FM, waveguide. Snare: two-tone, modal, noise-FM, waveguide.
    pub mix: [f32; 4],
    /// multiplier on the blended pitch path
    pub tune: f32,
    /// multiplier on the decay length
    pub len: f32,
    /// transient: pitch-bend depth, FM index, mallet/stick hardness
    pub snap: f32,
    /// multiplier on the sweep kick's tanh drive (snare: unused)
    pub drive: f32,
    /// multiplier on the snare's wire level (kick: unused)
    pub wires: f32,
    /// multiplier on the ceiling / top low-pass
    pub tone: f32,
    /// per-hit jitter amount; 0 makes equal hits bit-identical
    pub human: f32,
    /// the kick's 320 ms second kick (Theme II pitch 37)
    pub long: bool,
    /// the played (v0.6) kick reads tune, len, snap, drive and tone as multipliers; off, it ignores every gene
    pub played: bool,
}

impl Default for DrumGenes {
    fn default() -> Self {
        Self { mix: [1.0, 0.0, 0.0, 0.0], tune: 1.0, len: 1.0, snap: 1.0, drive: 1.0, wires: 1.0, tone: 1.0, human: 0.0, long: false, played: false }
    }
}

impl DrumGenes {
    /// Candidate `n` (0..4) exactly as auditioned.
    pub fn vertex(n: usize) -> Self {
        let mut mix = [0.0; 4];
        mix[n.min(3)] = 1.0;
        Self { mix, ..Self::default() }
    }

    /// Dirichlet(1) weights, squared and renormalised, so one engine usually leads and a neighbour colours it.
    pub fn draw(rng: &mut Rng, snare: bool) -> Self {
        let mut mix = [0.0f32; 4];
        for w in &mut mix {
            let e = -(rng.next_f32().max(1e-6)).ln();
            *w = e * e;
        }
        let sum: f32 = mix.iter().sum();
        mix.iter_mut().for_each(|w| *w /= sum);
        let semis = if snare { 1.5 } else { 1.0 };
        Self {
            mix,
            tune: 2f32.powf(rng.range_f32(-semis, semis) / 12.0),
            len: rng.range_f32(0.85, 1.2),
            snap: rng.range_f32(0.8, 1.25),
            drive: rng.range_f32(0.8, 1.25),
            wires: rng.range_f32(0.7, 1.35),
            tone: rng.range_f32(0.85, 1.18),
            human: rng.range_f32(0.6, 1.0),
            long: false,
            played: false,
        }
    }
}

fn q_db(q: f32) -> f32 {
    10f32.powf(q / 20.0)
}

/// A bandpass with Web Audio's 0 dB peak whose centre can move per sample without losing its state.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reso {
    b0: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Reso {
    pub(crate) fn tune(&mut self, hz: f32, q: f32, sr: f32) {
        let w = TAU * hz.clamp(20.0, sr * 0.45) / sr;
        let al = w.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + al;
        self.b0 = al / a0;
        self.a1 = -2.0 * w.cos() / a0;
        self.a2 = (1.0 - al) / a0;
    }

    #[inline]
    pub(crate) fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denorm(-self.a1 * y + self.z2);
        self.z2 = flush_denorm(-self.b0 * x - self.a2 * y);
        y
    }
}

#[derive(Clone, Debug, Default)]
struct Loop {
    line: Vec<f32>,
    w: usize,
    lp: f32,
    d: f32,
    k: f32,
    damp: f32,
    dc: (f32, f32, f32),
}

impl Loop {
    fn reset(&mut self, sr: f32, damp: f32) {
        let n = (sr / 20.0).ceil() as usize + 8;
        self.line.clear();
        self.line.resize(n, 0.0);
        self.w = 0;
        self.lp = 0.0;
        self.damp = damp;
        // an 8 Hz high-pass on the way out: the loop's DC (from the mallet's offset) outlives the tone by seconds
        self.dc = (0.0, 0.0, 1.0 - TAU * 8.0 / sr);
    }

    fn tune(&mut self, hz: f32, t60: f32, sr: f32) {
        let (damp, w) = (self.damp, TAU * hz / sr);
        let c = w.cos();
        let den = 1.0 - 2.0 * damp * c + damp * damp;
        let gd = damp * (c - damp) / den;
        self.d = (sr / hz - gd - 1.0).max(1.0);
        let g = 10f32.powf(-3.0 / (t60 * hz));
        let loss = (1.0 - damp) / den.sqrt();
        self.k = (g / loss).min(0.995);
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let n = self.line.len();
        let mut p = self.w as f32 - 1.0 - self.d;
        while p < 0.0 {
            p += n as f32;
        }
        let i = p as usize;
        let f = p - i as f32;
        let i = if i >= n { i - n } else { i };
        let i1 = if i + 1 == n { 0 } else { i + 1 };
        let fb = self.line[i] * (1.0 - f) + self.line[i1] * f;
        self.lp = flush_denorm((1.0 - self.damp) * fb + self.damp * self.lp);
        let y = x + self.k * self.lp;
        self.line[self.w] = y;
        self.w = if self.w + 1 == n { 0 } else { self.w + 1 };
        let (x1, y1, a) = self.dc;
        let out = flush_denorm(y - x1 + a * y1);
        self.dc = (y, out, a);
        out
    }
}

/// Linear rise to 1 over `att`, then an exponential fall with time constant `tau` (setTargetAtTime after a ramp).
#[inline]
fn ramp_decay(t: f32, att: f32, tau: f32) -> f32 {
    if t < att { t / att } else { fm::exp(-(t - att) / tau) }
}

#[inline]
fn raised_cos(i: usize, n: usize) -> f32 {
    if i >= n { 0.0 } else { 0.5 - 0.5 * (TAU * i as f32 / (n - 1).max(1) as f32).cos() }
}

#[inline]
fn noise(s: &mut u32) -> f32 {
    *s = splitmix32(*s);
    (*s as f32) * (2.0 / (u32::MAX as f32)) - 1.0
}

const KICK_ATTACK: f32 = 0.002;
const KICK_PATH: [(f32, f32, f32, f32); 4] = [(84.0, 230.0 / 84.0, 0.035, 0.05 / 0.035), (104.0, 1.3, 0.02, 1.0), (94.0, 180.0 / 94.0, 0.03, 1.4), (104.0, 1.0, 0.03, 1.0)];
const SWEEP_DRIVE: f32 = 2.6;
const MODAL_MODES: [(f32, f32); 3] = [(1.0, 0.0), (1.59, -9.0), (2.14, -15.0)];
const MODAL_GAIN: f32 = 9.0;
const MODAL_RING: f32 = 1.4;
const FM_RATIO: f32 = 1.5;
const FM_INDEX: f32 = 3.5;
const FM_INDEX_TAU: f32 = 0.015;
const LOOP_DAMP: f32 = 0.95;
const LOOP_MALLET_S: f32 = 0.004;
const LOOP_GAIN: f32 = 0.5;

const SNARE_HZ: f32 = 198.0;
const SNARE_LEN: f32 = 0.20;
const SNARE_PATH: [(f32, f32); 4] = [(1.34, 0.009), (1.12, 0.010), (1.24, 0.011), (1.10, 0.010)];
const TONES: [(f32, f32, f32); 3] = [(1.0, 1.0, 0.82), (1.52, 0.68, 0.50), (2.26, 0.34, 0.32)];
const SNARE_MODES: [f32; 7] = [1.0, 1.59, 2.14, 2.3, 2.65, 2.92, 3.16];
const SNARE_MODE_FALL_DB: f32 = 4.4;
const SNARE_MODE_GAIN: f32 = 7.0;
const NFM_INDEX: f32 = 4.4;
const NFM_FLOOR: f32 = 0.08;
const NFM_INDEX_TAU: f32 = 0.026;
const NFM_LP: f32 = 4200.0;
const LS_DAMP: f32 = 0.91;
const LS_STICK_S: f32 = 0.002;
const LS_STICK: f32 = 1.25;
const LS_BURST_S: f32 = 0.007;
const LS_BURST_LP: f32 = 820.0;
const LS_BURST: f32 = 2.8;
/// per engine: wire level, wire decay as a fraction of the snare's time constant
const WIRES: [(f32, f32); 4] = [(0.86, 0.72), (0.36, 0.72), (0.78, 0.64), (0.50, 0.72)];

/// Per-engine level trims: every candidate's full-velocity hit has kick-1's energy, as the audition matched them.
/// The waveguides' energies counted their DC, as the audition's did; the loop's 8 Hz high-pass now drops it.
const KICK_TRIM: [f32; 4] = [1.0, 3.172, 0.6239, 2.167];
const SNARE_TRIM: [f32; 4] = [0.565, 1.82, 0.558, 0.71];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrumKind {
    #[default]
    Kick,
    Snare,
}

/// One sounding kick or snare hit.
#[derive(Clone, Debug, Default)]
pub struct DrumVoice {
    kind: DrumKind,
    g: DrumGenes,
    vel: f32,
    sr: f32,
    n: u64,
    end: u64,
    follow: f32,
    rng: u32,
    imp: f32,
    // shared pitch path: settle Hz, start ratio, fall tau (and the un-lengthened one for the FM modulator)
    hz: f32,
    ratio: f32,
    fall: f32,
    fall_short: f32,
    len: f32,
    snap: f32,
    // engines
    ph: [f32; 4],
    res: [Reso; 7],
    q: [f32; 7],
    lp: Loop,
    pulse_n: usize,
    // snare: noise-FM's noise and bus low-passes, the waveguide's burst low-pass, crisp stick transient bandpass
    aux: [Biquad; 2],
    burst: Biquad,
    stick_bp: Biquad,
    ceil: [Biquad; 2],
    wire: [Biquad; 3],
    top: [Biquad; 3],
    wire_lvl: f32,
    wire_tau: f32,
}

impl DrumVoice {
    #[allow(clippy::too_many_arguments)]
    pub fn trigger(&mut self, kind: DrumKind, genes: DrumGenes, vel: f32, brightness: f32, cutoff_hz: f32, seed: u32, sr: f32) {
        let h = genes.human;
        let j = |salt: u32, amt: f32| 1.0 + amt * h * (2.0 * hash_f32(seed ^ salt) - 1.0);
        let w = genes.mix;
        self.kind = kind;
        self.g = genes;
        self.vel = vel.clamp(0.01, 1.0);
        self.sr = sr;
        self.n = 0;
        self.follow = 1.0;
        self.rng = splitmix32(seed ^ 0x5EED_D2A3) | 1;
        self.imp = 48_000.0 / sr;
        self.ph = [0.0; 4];
        self.res = [Reso::default(); 7];
        self.snap = genes.snap * self.vel.sqrt() * j(0x51, 0.10);
        let nominal = if kind == DrumKind::Kick { KICK_CEILING_HZ } else { SNARE_TOP_HZ };
        let palette = (cutoff_hz.max(1.0) / nominal).sqrt().clamp(0.6, 1.6);
        let tone = genes.tone * palette * 2f32.powf(0.7 * (self.vel - 1.0) + 0.5 * (brightness - 0.5)) * j(0x52, 0.06);
        let tune = genes.tune * j(0x53, 0.008);
        let len_k = genes.len * j(0x54, 0.06);
        match kind {
            DrumKind::Kick => {
                let base = if genes.long { 0.32 } else { 0.15 };
                self.len = base * len_k;
                let (mut hz, mut ratio, mut fall, mut long_k) = (0.0, 0.0, 0.0, 0.0);
                for (i, &(to, r, tau, lk)) in KICK_PATH.iter().enumerate() {
                    hz += w[i] * to;
                    ratio += w[i] * r;
                    fall += w[i] * tau;
                    long_k += w[i] * lk;
                }
                self.hz = hz * tune;
                self.ratio = 1.0 + (ratio - 1.0) * self.snap;
                self.fall_short = fall;
                self.fall = if genes.long { fall * long_k } else { fall };
                let tau_l = self.len / 4.6;
                for (k, &(r, _)) in MODAL_MODES.iter().enumerate() {
                    let tk = MODAL_RING * tau_l / (1.0 + 0.5 * k as f32);
                    self.q[k] = PI * self.hz * r * tk;
                }
                self.lp.reset(sr, LOOP_DAMP);
                self.lp.tune(self.hz * self.ratio, self.len * 1.5, sr);
                self.pulse_n = ((LOOP_MALLET_S / self.snap.max(0.3)) * sr).round().max(2.0) as usize;
                let c = (KICK_CEILING_HZ * tone).clamp(300.0, 2400.0);
                self.ceil = [Biquad::lowpass(c, q_db(0.6), sr), Biquad::lowpass(c, q_db(0.6), sr)];
                self.end = (self.len * 2.3 * sr) as u64 + (0.03 * sr) as u64;
            }
            DrumKind::Snare => {
                self.len = SNARE_LEN * len_k;
                let (mut ratio, mut fall, mut wl, mut wt) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..4 {
                    ratio += w[i] * SNARE_PATH[i].0;
                    fall += w[i] * SNARE_PATH[i].1;
                    wl += w[i] * WIRES[i].0 * SNARE_TRIM[i];
                    wt += w[i] * WIRES[i].1;
                }
                self.hz = SNARE_HZ * tune;
                self.ratio = 1.0 + (ratio - 1.0) * self.snap;
                self.fall = fall;
                self.fall_short = fall;
                let tau = self.len / 4.6;
                self.wire_lvl = wl * genes.wires * self.vel.sqrt() * j(0x55, 0.08);
                self.wire_tau = wt * tau;
                for (k, &r) in SNARE_MODES.iter().enumerate() {
                    let tc = tau / (1.0 + 0.35 * k as f32);
                    self.q[k] = PI * self.hz * r * tc;
                }
                self.lp.reset(sr, LS_DAMP);
                self.lp.tune(self.hz * self.ratio, self.len * 1.5, sr);
                self.pulse_n = ((LS_STICK_S / self.snap.max(0.3)) * sr).round().max(2.0) as usize;
                self.aux = [Biquad::lowpass(1450.0, q_db(0.5), sr), Biquad::lowpass(NFM_LP, q_db(0.5), sr)];
                self.burst = Biquad::lowpass(LS_BURST_LP, q_db(0.5), sr);
                self.stick_bp = Biquad::bandpass(2600.0 * tone.clamp(0.75, 1.3), 1.35, sr);
                // Dual-band studio wire shaping: clean 1.3 kHz HP, silky open top up to ~10.5 kHz,
                // and a subtle presence shelf/peak around 3.6 kHz so wires read crisp and airy rather than lo-fi.
                let wtop = (8800.0 * tone).clamp(3200.0, sr * 0.43);
                let wpres = (3500.0 * tone).clamp(2200.0, 5600.0);
                self.wire = [
                    Biquad::highpass(1300.0, q_db(0.5), sr),
                    Biquad::lowpass(wtop, q_db(0.5), sr),
                    Biquad::peak(wpres, 1.15, 2.8, sr),
                ];
                let top = (SNARE_TOP_HZ * tone).clamp(4200.0, sr * 0.44);
                self.top = [
                    Biquad::lowpass(top, q_db(0.5), sr),
                    Biquad::highpass(95.0, q_db(0.5), sr),
                    Biquad::lowpass(top, q_db(0.5), sr),
                ];
                self.end = (self.len * 2.0 * sr) as u64 + (0.03 * sr) as u64;
            }
        }
    }

    /// Unit-velocity-normalised sample (the caller scales by velocity); `None` once the hit has rung out.
    #[inline]
    pub fn render(&mut self) -> Option<f32> {
        // past its nominal length a hit stops once it is 70 dB down, so a blend that rings longer never ends on a step
        if self.n >= self.end && (self.follow < 3e-4 || self.n >= self.end * 3) {
            return None;
        }
        let y = match self.kind {
            DrumKind::Kick => self.kick(),
            DrumKind::Snare => self.snare(),
        };
        self.follow = y.abs().max(self.follow * 0.9985);
        self.n += 1;
        Some(y)
    }

    #[inline]
    fn path(&self, t: f32, fall: f32) -> f32 {
        self.hz * (1.0 + (self.ratio - 1.0) * fm::exp(-t / fall))
    }

    fn kick(&mut self) -> f32 {
        let (sr, t, w, v) = (self.sr, self.n as f32 / self.sr, self.g.mix, self.vel);
        let f = self.path(t, self.fall);
        let tau_l = self.len / 4.6;
        let mut sum = 0.0;
        if w[0] > 1e-3 {
            self.ph[0] = fm::fract(self.ph[0] + f / sr);
            let x = fm::sin_cycles(self.ph[0]) * ramp_decay(t, KICK_ATTACK, tau_l);
            // the shaper sees vel * x, as the candidate's did; dividing by vel lets the caller's velocity restore it
            let d = SWEEP_DRIVE * self.g.drive * v;
            sum += w[0] * KICK_TRIM[0] * fm::tanh(d * x) / d;
        }
        if w[1] > 1e-3 {
            if self.n % 8 == 0 {
                // the candidate bends its resonators from 1.3x to the drum's pitch; the shared path is that bend here
                for (k, &(r, _)) in MODAL_MODES.iter().enumerate() {
                    self.res[k].tune(f * r, self.q[k], sr);
                }
            }
            let x = if self.n == 0 { self.imp } else { 0.0 };
            let mut m = 0.0;
            for (k, &(_, db)) in MODAL_MODES.iter().enumerate() {
                m += self.res[k].tick(x) * MODAL_GAIN * fm::powf(10f32, db / 20.0) * self.q[k] * self.snap.powi(k as i32);
            }
            sum += w[1] * KICK_TRIM[1] * m;
        }
        if w[2] > 1e-3 {
            let fm = self.path(t, self.fall_short) * FM_RATIO;
            self.ph[2] = fm::fract(self.ph[2] + fm / sr);
            let dev = FM_INDEX * self.snap * self.hz * self.ratio * fm::exp(-t / FM_INDEX_TAU);
            self.ph[1] = fm::wrap1(self.ph[1] + (f + dev * fm::sin_cycles(self.ph[2])) / sr);
            sum += w[2] * KICK_TRIM[2] * fm::sin_cycles(self.ph[1]) * ramp_decay(t, KICK_ATTACK, tau_l);
        }
        if w[3] > 1e-3 {
            if self.ratio != 1.0 && self.n % 16 == 0 {
                self.lp.tune(f, self.len * 1.5, sr);
            }
            let x = raised_cos(self.n as usize, self.pulse_n) * LOOP_GAIN;
            sum += w[3] * KICK_TRIM[3] * self.lp.tick(x);
        }
        let y = self.ceil[0].process(sum);
        self.ceil[1].process(y)
    }

    fn snare(&mut self) -> f32 {
        let (sr, t, w) = (self.sr, self.n as f32 / self.sr, self.g.mix);
        let f = self.path(t, self.fall);
        let tau = self.len / 4.6;
        let nz = noise(&mut self.rng);
        let mut body = 0.0;
        if w[0] > 1e-3 {
            let mut s = 0.0;
            for (i, &(r, a, d)) in TONES.iter().enumerate() {
                self.ph[i] = fm::fract(self.ph[i] + f * r / sr);
                s += fm::sin_cycles(self.ph[i]) * a * ramp_decay(t, 0.001, tau * d);
            }
            body += w[0] * SNARE_TRIM[0] * s;
        }
        if w[1] > 1e-3 {
            if self.n == 0 || (self.ratio != 1.0 && self.n % 8 == 0) {
                for (k, &r) in SNARE_MODES.iter().enumerate() {
                    self.res[k].tune(f * r, self.q[k], sr);
                }
            }
            let x = if self.n == 0 { self.imp } else { 0.0 };
            let mut m = 0.0;
            for k in 0..SNARE_MODES.len() {
                let lvl = SNARE_MODE_GAIN * self.q[k] * fm::powf(10f32, -SNARE_MODE_FALL_DB * k as f32 / 20.0) * fm::powf(self.snap, k as f32 / 6.0);
                m += self.res[k].tick(x) * lvl;
            }
            body += w[1] * SNARE_TRIM[1] * m;
        }
        if w[2] > 1e-3 {
            let idx = SNARE_HZ * (NFM_FLOOR + (NFM_INDEX * self.snap - NFM_FLOOR) * fm::exp(-t / NFM_INDEX_TAU));
            // each noise in the candidate is its own source; one shared sample would lock wires, skirt and burst together
            let dev = self.aux[0].process(noise(&mut self.rng)) * idx;
            self.ph[3] = fm::wrap1(self.ph[3] + (f + dev) / sr);
            let c = fm::sin_cycles(self.ph[3]) * ramp_decay(t, 0.001, tau);
            body += w[2] * SNARE_TRIM[2] * self.aux[1].process(c);
        }
        if w[3] > 1e-3 {
            if self.ratio != 1.0 && self.n % 16 == 0 {
                self.lp.tune(f, self.len * 1.5, sr);
            }
            let stick = raised_cos(self.n as usize, self.pulse_n) * LS_STICK * self.snap;
            let burst = if t < LS_BURST_S * 4.0 {
                self.burst.process(noise(&mut self.rng)) * LS_BURST * self.snap * ramp_decay(t, 0.001, LS_BURST_S / 3.0)
            } else {
                0.0
            };
            body += w[3] * SNARE_TRIM[3] * self.lp.tick(stick + burst);
        }
        // Crisp studio stick/rim transient crack (2.5 ms bandpassed snap) + gentle analog shell glue
        let stick_crack = if t < 0.014 {
            let sn = self.stick_bp.process(noise(&mut self.rng));
            sn * 0.42 * self.snap * fm::exp(-t / 0.0024)
        } else {
            0.0
        };
        let glued_body = fm::tanh(body * 1.28) / 1.28 + stick_crack;

        let wn = self.wire[0].process(nz);
        let wn = self.wire[1].process(wn);
        let wn = self.wire[2].process(wn);
        // Ghost hits (low vel) pull back wire tail so rolls/ghosts sound like tight brush/rim taps;
        // full backbeats bloom with a snappy initial wire crack plus silky airy decay.
        let ghost_tight = 0.58 + 0.42 * self.vel;
        let wire_env = 0.52 * ramp_decay(t, 0.0006, self.wire_tau * 0.36 * ghost_tight)
            + 0.48 * ramp_decay(t, 0.0022, self.wire_tau * ghost_tight);
        let wires = wn * self.wire_lvl * wire_env;
        let y = self.top[0].process(glued_body + wires);
        self.top[1].process(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 48_000.0;

    fn hit(kind: DrumKind, g: DrumGenes, vel: f32, seed: u32) -> Vec<f32> {
        let mut v = DrumVoice::default();
        let nominal = if kind == DrumKind::Kick { KICK_CEILING_HZ } else { SNARE_TOP_HZ };
        v.trigger(kind, g, vel, 0.5, nominal, seed, SR);
        std::iter::from_fn(|| v.render()).collect()
    }

    fn db(x: &[f32]) -> f32 {
        10.0 * x.iter().map(|s| s * s).sum::<f32>().max(1e-20).log10()
    }

    /// the share of a hit's first 20 ms above hz, in dB: how hard the strike reads
    fn tilt(x: &[f32], hz: f32) -> f32 {
        let x = &x[..(0.02 * SR) as usize];
        let mut hp = Biquad::highpass(hz, 0.707, SR);
        let d: Vec<f32> = x.iter().map(|&s| hp.process(s)).collect();
        db(&d) - db(x)
    }

    #[test]
    fn every_candidate_hits_at_one_energy() {
        for kind in [DrumKind::Kick, DrumKind::Snare] {
            let e: Vec<f32> = (0..3).map(|n| db(&hit(kind, DrumGenes::vertex(n), 1.0, 7))).collect();
            let spread = e.iter().cloned().fold(f32::MIN, f32::max) - e.iter().cloned().fold(f32::MAX, f32::min);
            assert!(spread < 0.5, "{kind:?} vertex energies {e:?}");
        }
    }

    #[test]
    fn a_seed_draws_inside_the_span() {
        let mut leads = [0usize; 4];
        for seed in 0..64u64 {
            for snare in [false, true] {
                let g = DrumGenes::draw(&mut Rng::new(seed), snare);
                assert_eq!(g, DrumGenes::draw(&mut Rng::new(seed), snare));
                assert!((g.mix.iter().sum::<f32>() - 1.0).abs() < 1e-5 && g.mix.iter().all(|&w| w >= 0.0));
                assert!((0.9..1.1).contains(&g.tune) && (0.85..=1.2).contains(&g.len) && (0.8..=1.25).contains(&g.snap));
                assert!((0.85..=1.18).contains(&g.tone) && (0.6..=1.0).contains(&g.human));
                let lead = (0..4).max_by(|&a, &b| g.mix[a].total_cmp(&g.mix[b])).unwrap();
                leads[lead] += 1;
            }
        }
        assert!(leads.iter().all(|&n| n >= 12), "every candidate leads some tracks: {leads:?}");
    }

    #[test]
    fn velocity_opens_the_hit_and_no_two_hits_match() {
        for kind in [DrumKind::Kick, DrumKind::Snare] {
            let g = DrumGenes::draw(&mut Rng::new(3), kind == DrumKind::Snare);
            let (hard, soft) = (hit(kind, g, 1.0, 11), hit(kind, g, 0.35, 11));
            let hz = if kind == DrumKind::Kick { 300.0 } else { 2000.0 };
            assert!(tilt(&hard, hz) > tilt(&soft, hz) + 1.0, "{kind:?} hard {} soft {}", tilt(&hard, hz), tilt(&soft, hz));
            assert_ne!(hit(kind, g, 0.9, 11), hit(kind, g, 0.9, 12));
        }
        let exact = DrumGenes::vertex(1);
        assert_eq!(hit(DrumKind::Kick, exact, 0.9, 11), hit(DrumKind::Kick, exact, 0.9, 12));
    }

    #[test]
    fn every_blend_rings_out_clean() {
        for seed in 0..24u64 {
            for (kind, snare) in [(DrumKind::Kick, false), (DrumKind::Snare, true)] {
                let mut g = DrumGenes::draw(&mut Rng::new(seed), snare);
                g.long = seed % 2 == 1;
                let x = hit(kind, g, 1.0, seed as u32);
                let pk = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                assert!(x.len() < 2 * SR as usize && pk < 4.0, "{kind:?} seed {seed} len {} peak {pk} last {} genes {g:?}", x.len(), x[x.len() - 1]);
                let tail = &x[x.len() - 64..];
                assert!(tail.iter().all(|s| s.abs() < 1e-3), "{kind:?} seed {seed} ends at {}", tail[63]);
            }
        }
    }
}
