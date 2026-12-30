use glia_dsp::filter::SvFilter;

const RELEASE_SEC: f32 = 0.25;

#[derive(Clone, Copy)]
pub struct Patch {
    pub saw_mix: f32,
    pub attack_sec: f32,
    pub decay_sec: f32,
    pub cutoff_hz: f32,
    pub sweep_hz: f32,
    pub resonance: f32,
    pub level: f32,
}

pub const BASS: Patch = Patch { saw_mix: 0.35, attack_sec: 0.006, decay_sec: 0.45, cutoff_hz: 160.0, sweep_hz: 700.0, resonance: 0.9, level: 0.42 };
pub const LEAD: Patch = Patch { saw_mix: 0.7, attack_sec: 0.012, decay_sec: 0.38, cutoff_hz: 900.0, sweep_hz: 2600.0, resonance: 1.4, level: 0.22 };

#[derive(Clone, Copy)]
pub struct Note {
    patch: Patch,
    filter: SvFilter,
    hz: f32,
    phase: f32,
    age_sec: f32,
    held_sec: f32,
    velocity: f32,
}

impl Note {
    pub fn new(patch: Patch, hz: f32, held_sec: f32, velocity: f32) -> Self {
        Self { patch, filter: SvFilter::default(), hz, phase: 0.0, age_sec: 0.0, held_sec, velocity }
    }

    pub fn render(&mut self, sample_rate: f32) -> Option<f32> {
        let release_sec = (self.age_sec - self.held_sec).max(0.0);
        if release_sec > RELEASE_SEC {
            return None;
        }
        let p = self.patch;
        let envelope = (self.age_sec / p.attack_sec).min(1.0) * (-self.age_sec / p.decay_sec).exp() * (1.0 - release_sec / RELEASE_SEC);
        self.phase = (self.phase + self.hz / sample_rate).fract();
        let sine = (self.phase * std::f32::consts::TAU).sin();
        let saw = 2.0 * self.phase - 1.0;
        let raw = sine + (saw - sine) * p.saw_mix;
        let (low, _, _) = self.filter.process(raw, p.cutoff_hz + p.sweep_hz * envelope, p.resonance, sample_rate);
        self.age_sec += 1.0 / sample_rate;
        Some(low * envelope * self.velocity * p.level)
    }
}
