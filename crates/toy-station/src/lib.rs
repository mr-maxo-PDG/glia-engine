mod song;
mod voice;

use glia_core::{midi_to_hz, ClockTick, GrooveClock};
use glia_dsp::drums::{DrumGenes, DrumKind, DrumVoice};
use glia_dsp::filter::DcBlocker;
use glia_dsp::space::{FdnReverb, TapeDelay};
use song::{Song, STEPS_PER_BAR};
use voice::{Note, BASS, LEAD};

struct Band {
    song: Song,
    drums: Vec<DrumVoice>,
    bass: Vec<Note>,
    lead: Vec<Note>,
    sample_rate: f32,
}

impl Band {
    fn hit(&mut self, kind: DrumKind, velocity: f32, seed: u32) {
        let mut drum = DrumVoice::default();
        drum.trigger(kind, DrumGenes::default(), velocity, 0.5, 8_000.0, seed, self.sample_rate);
        self.drums.push(drum);
    }

    fn play(&mut self, tick: &ClockTick) {
        if tick.is_bar_start {
            self.song.start_bar(tick.bar);
        }
        let seed = tick.step_index as u32;
        match tick.step_in_bar {
            0 | 8 => self.hit(DrumKind::Kick, 0.9, seed),
            4 | 12 => self.hit(DrumKind::Snare, 0.7, seed),
            _ => {}
        }
        if let Some(degree) = self.song.bass_degree(tick.step_in_bar) {
            let hz = midi_to_hz(self.song.harmony.degree_to_midi(degree, -2) as f32);
            self.bass.push(Note::new(BASS, hz, tick.step_sec * 3.0, 0.9));
        }
        if let Some(note) = self.song.lead_note(tick.bar, tick.step_in_bar) {
            let hz = midi_to_hz(self.song.harmony.degree_to_midi(note.degree, 0) as f32);
            self.lead.push(Note::new(LEAD, hz, tick.step_sec * note.dur_steps as f32, note.velocity));
        }
    }

    fn sample(&mut self) -> (f32, f32, f32) {
        let sample_rate = self.sample_rate;
        let mut drums = 0.0;
        self.drums.retain_mut(|d| d.render().map(|x| drums += x * 0.5).is_some());
        let mut bass = 0.0;
        self.bass.retain_mut(|n| n.render(sample_rate).map(|x| bass += x).is_some());
        let mut lead = 0.0;
        self.lead.retain_mut(|n| n.render(sample_rate).map(|x| lead += x).is_some());
        (drums, bass, lead)
    }
}

pub fn render(seed: u64, seconds: f32, sample_rate: u32) -> Vec<f32> {
    let song = Song::draw(seed);
    let mut clock = GrooveClock::new(sample_rate, song.bpm, STEPS_PER_BAR, 8, song.swing);
    let beat_sec = 60.0 / song.bpm;
    let mut delay = TapeDelay::new(sample_rate, beat_sec * 0.75, beat_sec * 0.5, 0.34, 3_200.0);
    let mut reverb = FdnReverb::new(sample_rate, 0.72, 5_500.0, 18.0, 0.0);
    let mut dc = [DcBlocker::default(); 2];
    let mut band = Band { song, drums: Vec::new(), bass: Vec::new(), lead: Vec::new(), sample_rate: sample_rate as f32 };

    let frames = (seconds.max(0.0) * sample_rate as f32) as usize;
    let mut out = Vec::with_capacity(frames * 2);
    let mut ticks = Vec::new();
    let mut done = 0;
    while done < frames {
        let block = (frames - done).min(256);
        clock.advance(block, &mut ticks);
        let mut next_tick = ticks.iter().peekable();
        for offset in 0..block {
            while let Some(tick) = next_tick.next_if(|t| t.sample_offset <= offset) {
                band.play(tick);
            }
            let (drums, bass, lead) = band.sample();
            let (echo_l, echo_r) = delay.process(lead, lead);
            let send = lead + drums * 0.2;
            let (room_l, room_r) = reverb.process(send, send);
            let dry = drums + bass + lead;
            let left = dry + echo_l * 0.45 + room_l * 0.3;
            let right = dry + echo_r * 0.45 + room_r * 0.3;
            out.push(dc[0].process(left).tanh());
            out.push(dc[1].process(right).tanh());
        }
        done += block;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glia_core::MotifTransform;

    #[test]
    fn a_seed_always_gives_the_same_song() {
        assert_eq!(render(7, 6.0, 48_000), render(7, 6.0, 48_000));
        assert_ne!(render(7, 6.0, 48_000), render(8, 6.0, 48_000));
    }

    #[test]
    fn the_hook_is_heard_twice_before_it_is_bent() {
        let song = Song::draw(1);
        let bars: Vec<bool> = (0..8).map(|bar| song.lead_transform(bar) == MotifTransform::Exact).collect();
        assert_eq!(bars, [true, true, true, true, false, false, true, true]);
    }

    #[test]
    fn every_seed_is_audible_and_under_full_scale() {
        for seed in 0..16 {
            let peak = render(seed, 8.0, 48_000).iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!((0.1..1.0).contains(&peak), "seed {seed}: peak {peak}");
        }
    }
}
