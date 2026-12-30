use glia_core::{HarmonyState, Mode, MotifCell, MotifStep, MotifTransform, Rng};

pub const STEPS_PER_BAR: u32 = 16;
pub const MOTIF_STEPS: u32 = 2 * STEPS_PER_BAR;
const STATEMENTS_PER_CYCLE: u32 = 4;
const BENT_STATEMENT: u32 = 2;

const MODES: [Mode; 4] = [Mode::Dorian, Mode::Aeolian, Mode::Mixolydian, Mode::MinorPentatonic];
const PROGRESSIONS: [[i32; 4]; 4] = [[0, 0, 3, 4], [0, 5, 3, 4], [0, 2, 3, 3], [0, 3, 0, 4]];
const BENDS: [MotifTransform; 4] = [MotifTransform::Contrary, MotifTransform::Embellish, MotifTransform::OctaveLift, MotifTransform::Reharmonize];

pub struct Song {
    pub bpm: f32,
    pub swing: f32,
    pub harmony: HarmonyState,
    progression: [i32; 4],
    motif: MotifCell,
    rng: Rng,
}

fn pick<T: Copy>(rng: &mut Rng, from: &[T]) -> T {
    from[rng.range_usize(from.len())]
}

fn draw_motif(rng: &mut Rng) -> MotifCell {
    let mut steps = Vec::new();
    let mut step = 0;
    let mut degree = pick(rng, &[0, 2, 4]);
    while step < MOTIF_STEPS {
        let dur_steps = pick(rng, &[2, 3, 4, 6]);
        let velocity = if step % 8 == 0 { 0.85 } else { rng.range_f32(0.45, 0.7) };
        steps.push(MotifStep { step, degree, dur_steps, velocity, bend_semis: 0.0 });
        degree = (degree + pick(rng, &[-2, -1, 1, 1, 2])).clamp(-3, 9);
        step += dur_steps + pick(rng, &[0, 0, 2]);
    }
    MotifCell::new(0, "hook", MOTIF_STEPS, steps)
}

impl Song {
    pub fn draw(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tonic_midi = 57 + rng.range_usize(8) as i32;
        let harmony = HarmonyState::new(tonic_midi, pick(&mut rng, &MODES), None);
        Self {
            bpm: rng.range_f32(84.0, 126.0),
            swing: rng.range_f32(0.0, 0.18),
            harmony,
            progression: pick(&mut rng, &PROGRESSIONS),
            motif: draw_motif(&mut rng),
            rng: rng.fork(1),
        }
    }

    pub fn start_bar(&mut self, bar: u32) {
        self.harmony.root_degree = self.progression[bar as usize % self.progression.len()];
    }

    pub fn lead_transform(&self, bar: u32) -> MotifTransform {
        let statement = bar * STEPS_PER_BAR / MOTIF_STEPS;
        if statement % STATEMENTS_PER_CYCLE != BENT_STATEMENT {
            return MotifTransform::Exact;
        }
        BENDS[(statement / STATEMENTS_PER_CYCLE) as usize % BENDS.len()]
    }

    pub fn lead_note(&self, bar: u32, step_in_bar: u32) -> Option<MotifStep> {
        let step = (bar * STEPS_PER_BAR + step_in_bar) % MOTIF_STEPS;
        self.motif.note_at(step, self.lead_transform(bar))
    }

    pub fn bass_degree(&mut self, step_in_bar: u32) -> Option<i32> {
        let root = self.harmony.root_degree;
        match step_in_bar {
            0 => Some(root),
            6 | 10 if self.rng.chance(0.55) => Some(root + pick(&mut self.rng, &[0, 2, 4])),
            _ => None,
        }
    }
}
