//! Sample-accurate groove clock: bars, beats, subdivisions, swing, and loop cycles.

#[derive(Clone, Copy, Debug)]
pub struct ClockTick {
    pub sample_offset: usize,
    pub step_index: u64,
    pub bar: u32,
    pub step_in_bar: u32,
    pub steps_per_bar: u32,
    /// Steps per quarter note (4 = 16ths); a bar holds `steps_per_bar / steps_per_beat` quarters.
    pub steps_per_beat: u32,
    /// Bit i set = a beat group starts on step i (the meter's accent map).
    pub group_mask: u32,
    pub step_sec: f32,
    pub bar_sec: f32,
    pub time_sec: f64,
    pub bar_phase: f32,
    pub loop_cycle: u32,
    pub is_bar_start: bool,
    pub is_loop_start: bool,
}

#[derive(Clone, Debug)]
pub struct GrooveClock {
    pub sample_rate: u32,
    pub bpm: f32,
    pub steps_per_bar: u32,
    pub loop_bars: u32,
    /// Swing fraction in [0.0, 0.45]: delays odd 16th/subdivision steps.
    pub swing: f32,
    pub steps_per_beat: u32,
    pub group_mask: u32,
    /// Free-time depth in [0, 1]: step lengths breathe on slow incommensurate waves (mean length kept).
    pub rubato: f32,
    metered: bool,
    sample_cursor: u64,
    next_step_sample: f64,
    last_step_sample: f64,
    step_index: u64,
}

impl GrooveClock {
    pub fn new(sample_rate: u32, bpm: f32, steps_per_bar: u32, loop_bars: u32, swing: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8_000),
            bpm: bpm.clamp(30.0, 240.0),
            steps_per_bar: steps_per_bar.max(4),
            loop_bars: loop_bars.max(1),
            swing: swing.clamp(0.0, 0.45),
            steps_per_beat: 4,
            group_mask: 0x1111_1111,
            rubato: 0.0,
            metered: false,
            sample_cursor: 0,
            next_step_sample: 0.0,
            last_step_sample: 0.0,
            step_index: 0,
        }
    }

    pub fn set_meter(&mut self, steps_per_bar: u32, steps_per_beat: u32, group_mask: u32, swing: f32, rubato: f32) {
        self.steps_per_bar = steps_per_bar.clamp(4, 32);
        self.steps_per_beat = steps_per_beat.max(1);
        self.group_mask = group_mask | 1;
        self.swing = swing.clamp(0.0, 0.45);
        self.rubato = rubato.clamp(0.0, 1.0);
        self.metered = true;
    }

    #[inline]
    pub fn bar_sec(&self) -> f32 {
        if self.metered {
            (60.0 / self.bpm) * self.steps_per_bar as f32 / self.steps_per_beat as f32
        } else {
            (60.0 / self.bpm) * 4.0
        }
    }

    #[inline]
    pub fn step_sec(&self) -> f32 {
        self.bar_sec() / (self.steps_per_bar as f32)
    }

    #[inline]
    pub fn time_sec(&self) -> f64 {
        (self.sample_cursor as f64) / (self.sample_rate as f64)
    }

    #[inline]
    pub fn current_bar(&self) -> u32 {
        (self.step_index / (self.steps_per_bar as u64)) as u32
    }

    #[inline]
    pub fn current_step_in_bar(&self) -> u32 {
        (self.step_index % (self.steps_per_bar as u64)) as u32
    }

    #[inline]
    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Exact step length in audio samples computed in f64 (avoids f32 truncation drift over long runs).
    #[inline]
    pub fn step_samples_f64(&self) -> f64 {
        if self.metered {
            (60.0 * (self.sample_rate as f64)) / ((self.bpm as f64) * (self.steps_per_beat as f64))
        } else {
            (240.0 * (self.sample_rate as f64)) / ((self.bpm as f64) * (self.steps_per_bar as f64))
        }
    }

    /// Frames that can be rendered before the next step tick fires (it then lands at offset 0 of the next block).
    pub fn frames_to_next_step(&self) -> usize {
        (self.next_step_sample - self.sample_cursor as f64).max(0.0).floor() as usize
    }

    pub fn coming_step_samples(&self) -> f64 {
        let swing_factor = if (self.step_index & 1) == 0 {
            1.0 + (self.swing as f64)
        } else {
            1.0 - (self.swing as f64)
        };
        let breath = if self.rubato > 0.0 {
            let t = self.step_index as f64;
            let spb = self.steps_per_bar as f64;
            1.0 + self.rubato as f64 * (0.22 * tri(t / (spb * 2.0)) + 0.12 * tri(t / (spb * 7.3)))
        } else {
            1.0
        };
        (self.step_samples_f64() * swing_factor * breath).max(1.0)
    }

    pub fn step_progress(&self) -> (f64, f64) {
        (self.sample_cursor as f64 - self.last_step_sample, self.next_step_sample - self.last_step_sample)
    }

    pub fn bend_to_now(&mut self) {
        let (now, (behind, length)) = (self.sample_cursor as f64, self.step_progress());
        if self.step_index == 0 || length - behind <= behind {
            self.next_step_sample = now;
        } else {
            self.last_step_sample = now;
            self.next_step_sample = now + length;
        }
    }

    pub fn bar_starts_now(&mut self) {
        self.step_index = self.step_index.next_multiple_of(self.steps_per_bar as u64);
        self.next_step_sample = self.sample_cursor as f64;
    }

    /// Advance the clock by `frames` samples and push every step tick that lands in this block.
    pub fn advance(&mut self, frames: usize, out: &mut Vec<ClockTick>) {
        out.clear();
        let block_start = self.sample_cursor;
        let block_end = block_start + (frames as u64);
        let bar_sec = self.bar_sec();
        let step_sec = self.step_sec();

        while self.next_step_sample < (block_end as f64) {
            let offset = if self.next_step_sample <= (block_start as f64) {
                0
            } else {
                ((self.next_step_sample - (block_start as f64)) as usize).min(frames.saturating_sub(1))
            };
            let spb = self.steps_per_bar as u64;
            let bar = (self.step_index / spb) as u32;
            let step_in_bar = (self.step_index % spb) as u32;
            let loop_cycle = bar / self.loop_bars;
            let is_bar_start = step_in_bar == 0;
            let is_loop_start = is_bar_start && (bar % self.loop_bars == 0);
            let time_sec = ((block_start + (offset as u64)) as f64) / (self.sample_rate as f64);

            out.push(ClockTick {
                sample_offset: offset,
                step_index: self.step_index,
                bar,
                step_in_bar,
                steps_per_bar: self.steps_per_bar,
                steps_per_beat: self.steps_per_beat,
                group_mask: self.group_mask,
                step_sec,
                bar_sec,
                time_sec,
                bar_phase: (step_in_bar as f32) / (self.steps_per_bar as f32),
                loop_cycle,
                is_bar_start,
                is_loop_start,
            });

            // Alternate long/short pairs when swing > 0 so pairs stay locked to the beat.
            self.last_step_sample = self.next_step_sample;
            self.next_step_sample += self.coming_step_samples();
            self.step_index += 1;
        }

        self.sample_cursor = block_end;
    }
}

/// Triangle wave in [-1, 1] with period 1: no transcendental, so native and wasm32 time steps identically.
fn tri(x: f64) -> f64 {
    let f = x - x.floor();
    4.0 * (f - 0.5).abs() - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ticks_within(c: &mut GrooveClock, frames: usize) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        c.advance(frames, &mut out);
        out.iter().map(|t| (t.sample_offset, t.step_in_bar)).collect()
    }

    #[test]
    fn the_beat_bends_to_an_event_by_at_most_half_a_step() {
        for (event, next_offset) in [(5_000, 0), (1_000, 6_000)] {
            let mut c = GrooveClock::new(48_000, 120.0, 16, 4, 0.0);
            ticks_within(&mut c, event);
            c.bend_to_now();
            assert_eq!(ticks_within(&mut c, 6_001)[0], (next_offset, 1), "event at {event}");
        }
    }

    #[test]
    fn a_bar_can_start_on_any_sample() {
        let mut c = GrooveClock::new(48_000, 120.0, 16, 4, 0.0);
        ticks_within(&mut c, 20_000);
        c.bar_starts_now();
        assert_eq!(c.current_bar(), 1);
        assert_eq!(ticks_within(&mut c, 6_001), [(0, 0), (6_000, 1)]);
    }

    #[test]
    fn zero_tempo_drift_over_ten_minutes() {
        for &(sr, bpm, expected_step_samples, metered) in &[
            (48_000u32, 96.0f32, 7_500u64, false),
            (48_000u32, 120.0f32, 6_000u64, false),
            (44_100u32, 105.0f32, 6_300u64, false),
            (44_100u32, 105.0f32, 6_300u64, true),
        ] {
            let mut clock = GrooveClock::new(sr, bpm, 16, 4, 0.0);
            if metered {
                clock.set_meter(16, 4, 0x1111, 0.0, 0.0);
            }
            let total_samples = (sr as u64) * 600; // 10 minutes
            let block = 441usize; // non-divisor block size to stress offset math
            let mut ticks = Vec::new();
            let mut cursor = 0u64;
            let mut max_err = 0i64;
            let mut count = 0u64;
            while cursor < total_samples {
                let n = ((total_samples - cursor) as usize).min(block);
                clock.advance(n, &mut ticks);
                for t in &ticks {
                    let actual = cursor + t.sample_offset as u64;
                    let expected = t.step_index * expected_step_samples;
                    let err = (actual as i64 - expected as i64).abs();
                    max_err = max_err.max(err);
                    count += 1;
                }
                cursor += n as u64;
            }
            assert!(count >= 3840, "expected >= 3840 steps in 10 min, got {count}");
            assert_eq!(
                max_err, 0,
                "sr={sr} bpm={bpm} metered={metered}: drifted by {max_err} samples over 10 minutes"
            );
        }
    }
}
