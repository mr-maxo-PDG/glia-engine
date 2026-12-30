//! Harmony, modes, held pedals, harmonic centres, and withheld colour degrees.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dorian,
    Lydian,
    MinorPentatonic,
    Phrygian,
    Hirajoshi,
    Aeolian,
    Ionian,
    Mixolydian,
    HarmonicMinor,
    MajorPentatonic,
    /// Phrygian dominant / Hijaz.
    Hijaz,
    /// Double harmonic (Bhairav).
    DoubleHarmonic,
    /// Japanese in-sen.
    Insen,
    /// Five-note pelog selisir on the 12-note grid (the `Tuning` bends it).
    Pelog,
}

impl Mode {
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Dorian => "dorian",
            Mode::Lydian => "lydian",
            Mode::MinorPentatonic => "minor-pentatonic",
            Mode::Phrygian => "phrygian",
            Mode::Hirajoshi => "hirajoshi",
            Mode::Aeolian => "aeolian",
            Mode::Ionian => "ionian",
            Mode::Mixolydian => "mixolydian",
            Mode::HarmonicMinor => "harmonic-minor",
            Mode::MajorPentatonic => "major-pentatonic",
            Mode::Hijaz => "hijaz",
            Mode::DoubleHarmonic => "double-harmonic",
            Mode::Insen => "insen",
            Mode::Pelog => "pelog",
        }
    }

    pub fn intervals(&self) -> &'static [i32] {
        match self {
            Mode::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            Mode::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            Mode::MinorPentatonic => &[0, 3, 5, 7, 10],
            Mode::Phrygian => &[0, 1, 3, 5, 7, 8, 10],
            Mode::Hirajoshi => &[0, 2, 3, 7, 8],
            Mode::Aeolian => &[0, 2, 3, 5, 7, 8, 10],
            Mode::Ionian => &[0, 2, 4, 5, 7, 9, 11],
            Mode::Mixolydian => &[0, 2, 4, 5, 7, 9, 10],
            Mode::HarmonicMinor => &[0, 2, 3, 5, 7, 8, 11],
            Mode::MajorPentatonic => &[0, 2, 4, 7, 9],
            Mode::Hijaz => &[0, 1, 4, 5, 7, 8, 10],
            Mode::DoubleHarmonic => &[0, 1, 4, 5, 7, 8, 11],
            Mode::Insen => &[0, 1, 5, 7, 10],
            Mode::Pelog => &[0, 1, 3, 7, 8],
        }
    }
}

/// Shared harmonic context read by every musician in the band room.
#[derive(Clone, Debug)]
pub struct HarmonyState {
    /// Tonic MIDI note (e.g. 49 = C#3, 50 = D3, 45 = A2).
    pub tonic_midi: i32,
    pub mode: Mode,
    /// Current harmonic centre offset in semitones from `tonic_midi` (0 for a held pedal).
    pub centre_offset: i32,
    /// Optional scale degree index withheld for special answering/emotional moments (e.g. minor 3rd = degree 2 in Dorian).
    pub withheld_degree: Option<usize>,
    /// Harmonic brightness / colour openness in [0.0, 1.0].
    pub colour: f32,
    /// Cents added per pitch class above the tonic (zeros = equal temperament).
    pub detune_cents: [f32; 12],
    /// Chord root as a scale degree, moved by the chord progression (0 = tonic).
    pub root_degree: i32,
}

impl HarmonyState {
    pub fn new(tonic_midi: i32, mode: Mode, withheld_degree: Option<usize>) -> Self {
        Self {
            tonic_midi,
            mode,
            centre_offset: 0,
            withheld_degree,
            colour: 0.35,
            detune_cents: [0.0; 12],
            root_degree: 0,
        }
    }

    /// `degree_to_midi` bent onto the tuning: fractional MIDI for voices that take it.
    pub fn degree_to_pitch(&self, degree: i32, octave_shift: i32) -> f32 {
        let m = self.degree_to_midi(degree, octave_shift);
        m as f32 + self.detune_cents[(m - self.tonic_midi).rem_euclid(12) as usize] / 100.0
    }

    /// Map a signed scale degree (0 = tonic, negative = below, >= len = higher octaves) to MIDI.
    pub fn degree_to_midi(&self, degree: i32, octave_shift: i32) -> i32 {
        let iv = self.mode.intervals();
        let len = iv.len() as i32;
        let oct = degree.div_euclid(len) + octave_shift;
        let idx = degree.rem_euclid(len) as usize;
        (self.tonic_midi + self.centre_offset + oct * 12 + iv[idx]).clamp(21, 108)
    }

    /// Map a degree while optionally avoiding the withheld degree (for voices that leave colour to an answering voice).
    pub fn degree_to_midi_respecting_withheld(&self, degree: i32, octave_shift: i32, allow_withheld: bool) -> i32 {
        if !allow_withheld {
            if let Some(w) = self.withheld_degree {
                let len = self.mode.intervals().len() as i32;
                if degree.rem_euclid(len) as usize == w {
                    return self.degree_to_midi(degree + 1, octave_shift);
                }
            }
        }
        self.degree_to_midi(degree, octave_shift)
    }

    /// Snap an arbitrary MIDI pitch to the nearest tone in the current scale.
    pub fn snap_midi(&self, midi: i32) -> i32 {
        let root = self.tonic_midi + self.centre_offset;
        let rel = midi - root;
        let oct = rel.div_euclid(12);
        let pc = rel.rem_euclid(12);
        let iv = self.mode.intervals();
        let mut best_semi = iv[0];
        let mut best_dist = 99;
        for &s in iv {
            let d = (pc - s).abs().min(12 - (pc - s).abs());
            if d < best_dist {
                best_dist = d;
                best_semi = s;
            }
        }
        (root + oct * 12 + best_semi).clamp(21, 108)
    }
}

#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}
