//! Motif memory: repetition legitimizes ideas, introduction & recall strengthen them,
//! and returning to a familiar motif transformed over a journey creates real musical payoff.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotifTransform {
    /// Exact restatement — legitimizes an idea through repetition.
    Exact,
    /// Answer in contrary motion (melodic inversion around anchor).
    Contrary,
    /// Thin out weak notes for breathing / gorgeous space.
    Thin,
    /// Embellish with rhythmic/harmonic richness at payoff or transformed recall.
    Embellish,
    /// Lift an octave (returning home with new altitude/emotion).
    OctaveLift,
    /// Shift harmonic degree by +2 or +4 (reharmonized return).
    Reharmonize,
    /// The motif's first half only, restated twice: the idea broken down to its head.
    Fragment,
}

#[derive(Clone, Copy, Debug)]
pub struct MotifStep {
    /// Step position inside the motif span (0..length_steps).
    pub step: u32,
    /// Signed scale degree relative to the motif's anchor.
    pub degree: i32,
    /// Duration in steps.
    pub dur_steps: u32,
    /// Base velocity in [0.0, 1.0].
    pub velocity: f32,
    /// Optional pitch-bend amount in semitones (negative = down-bend).
    pub bend_semis: f32,
}

#[derive(Clone, Debug)]
pub struct MotifCell {
    pub id: u16,
    pub name: &'static str,
    pub length_steps: u32,
    pub steps: Vec<MotifStep>,
    /// Number of times this motif has been stated (repetition legitimizes!).
    pub play_count: u32,
    /// Bar when it was last heard, so the engine knows when a recall feels earned.
    pub last_heard_bar: u32,
}

impl MotifCell {
    pub fn new(id: u16, name: &'static str, length_steps: u32, steps: Vec<MotifStep>) -> Self {
        Self {
            id,
            name,
            length_steps: length_steps.max(1),
            steps,
            play_count: 0,
            last_heard_bar: 0,
        }
    }

    /// Familiarity in [0.0, 1.0]: rises quickly across the first 3 statements (repetition legitimizes).
    pub fn familiarity(&self) -> f32 {
        ((self.play_count as f32) / 3.0).min(1.0)
    }

    /// Query whether a note fires at `step_in_span` under `transform`, returning transformed `(degree, dur_steps, vel, bend)`.
    pub fn note_at(&self, step_in_span: u32, transform: MotifTransform) -> Option<MotifStep> {
        let mut local = step_in_span % self.length_steps;
        if transform == MotifTransform::Fragment {
            local %= (self.length_steps / 2).max(1);
        }
        if let Some(base) = self.steps.iter().find(|s| s.step == local).copied() {
            return match transform {
                MotifTransform::Exact => Some(base),
                MotifTransform::Fragment => Some(MotifStep {
                    dur_steps: base.dur_steps.min((self.length_steps / 2).saturating_sub(local).max(1)),
                    ..base
                }),
                MotifTransform::Contrary => {
                    let anchor = self.steps.first().map(|s| s.degree).unwrap_or(0);
                    Some(MotifStep {
                        degree: anchor - (base.degree - anchor),
                        velocity: (base.velocity * 0.92).clamp(0.15, 1.0),
                        ..base
                    })
                }
                MotifTransform::Thin => {
                    // Keep strong/first statements and drop light passing steps for spaciousness.
                    if base.velocity < 0.55 && base.step > 0 {
                        None
                    } else {
                        Some(MotifStep {
                            dur_steps: base.dur_steps + 2,
                            velocity: (base.velocity * 0.85).clamp(0.15, 1.0),
                            ..base
                        })
                    }
                }
                MotifTransform::Embellish => {
                    // Genuine melodic embellishment: lift non-downbeat climax notes to upper chord color
                    // while keeping the motif head recognizable.
                    let idx = self.steps.iter().position(|s| s.step == local).unwrap_or(0);
                    let deg_shift = if idx > 0 && idx + 1 == self.steps.len() {
                        2
                    } else if idx % 2 == 1 {
                        1
                    } else {
                        0
                    };
                    Some(MotifStep {
                        degree: base.degree + deg_shift,
                        velocity: (base.velocity * 1.06).clamp(0.2, 0.94),
                        ..base
                    })
                }
                MotifTransform::OctaveLift => Some(MotifStep {
                    degree: base.degree + 7,
                    velocity: (base.velocity * 1.02).clamp(0.2, 0.94),
                    ..base
                }),
                MotifTransform::Reharmonize => Some(MotifStep {
                    degree: base.degree + 2,
                    dur_steps: base.dur_steps + 1,
                    ..base
                }),
            };
        }
        // Embellish also adds a delicate passing/approach ornament before a later motif note
        // when the span leaves at least 2 steps of room.
        if transform == MotifTransform::Embellish {
            if let Some(next) = self.steps.iter().find(|s| s.step == local + 2 && s.step > 2) {
                let prev_deg = self
                    .steps
                    .iter()
                    .rev()
                    .find(|s| s.step < local)
                    .map(|s| s.degree)
                    .unwrap_or(next.degree);
                let approach = if next.degree >= prev_deg { next.degree - 1 } else { next.degree + 1 };
                return Some(MotifStep {
                    step: local,
                    degree: approach,
                    dur_steps: 2,
                    velocity: (next.velocity * 0.64).clamp(0.22, 0.62),
                    bend_semis: 0.0,
                });
            }
        }
        None
    }

    /// Consequent (answering) variation of this motif: keeps the opening head recognizable
    /// while altering the cadence tail (resolving home on `close = true`, or leaving an open
    /// question on `close = false`) and optionally anticipating a late note.
    pub fn answer_at(&self, step_in_span: u32, transform: MotifTransform, close: bool) -> Option<MotifStep> {
        let mut ms = self.note_at(step_in_span, transform)?;
        let local = step_in_span % self.length_steps;
        let last_step = self.steps.last().map(|s| s.step).unwrap_or(0);
        let first_deg = self.steps.first().map(|s| s.degree).unwrap_or(0);
        if local == last_step && self.steps.len() >= 2 {
            ms.degree = if close {
                first_deg
            } else if ms.degree >= first_deg {
                ms.degree + 2
            } else {
                first_deg + 4
            };
            ms.dur_steps = (ms.dur_steps + 2).min(self.length_steps);
            ms.velocity = (ms.velocity * 0.90).clamp(0.22, 0.86);
        } else if local > 0 && local * 2 >= self.length_steps {
            // Subtle melodic inflection in the second half so bar B answers bar A rather than cloning it.
            ms.degree += if close { -1 } else { 1 };
        }
        Some(ms)
    }
}

#[derive(Clone, Debug, Default)]
pub struct MotifBank {
    motifs: Vec<MotifCell>,
    active_index: usize,
}

impl MotifBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, motif: MotifCell) -> usize {
        let idx = self.motifs.len();
        self.motifs.push(motif);
        idx
    }

    pub fn active(&self) -> Option<&MotifCell> {
        self.motifs.get(self.active_index)
    }

    pub fn home(&self) -> Option<&MotifCell> {
        self.motifs.first()
    }

    pub fn get(&self, idx: usize) -> Option<&MotifCell> {
        self.motifs.get(idx)
    }

    pub fn set_active(&mut self, idx: usize) {
        if idx < self.motifs.len() {
            self.active_index = idx;
        }
    }

    pub fn record_statement(&mut self, idx: usize, bar: u32) {
        if let Some(m) = self.motifs.get_mut(idx) {
            m.play_count = m.play_count.saturating_add(1);
            m.last_heard_bar = bar;
        }
    }

    pub fn home_familiarity(&self) -> f32 {
        self.motifs.first().map(|m| m.familiarity()).unwrap_or(0.0)
    }

    pub fn bars_since_home(&self, bar: u32) -> u32 {
        self.motifs
            .first()
            .map(|m| bar.saturating_sub(m.last_heard_bar))
            .unwrap_or(0)
    }
}
