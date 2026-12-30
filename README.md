# glia-engine

`glia-engine` is a small procedural sound engine written in Rust with no external dependencies. It takes a seed, generates a song from it, and writes the result out as a WAV file.

`toy-station` is only an example built on the engine. Its plain, chiptune-like bass and lead are kept simple on purpose so the code stays easy to read, and they are not the limit of what the engine's parts can do.

## Running the example

```
cargo run --release -p toy-station -- 7 40 song.wav
```

The arguments are the seed (`7`), the duration in seconds (`40`), and the output file (`song.wav`). Passing the same seed always produces the same song.

## Code walkthrough

If you are reading the repository to see how a procedural sound engine fits together, it helps to read the five parts in order:

1. **Clock** (`crates/glia-core/src/clock.rs`): converts sample counts into bars and steps, with swing, and produces the ticks that drive the rest of the engine.
2. **Chooser** (`crates/glia-core/src/rng.rs`, `harmony.rs`, `motif.rs`, then `crates/toy-station/src/song.rs`): uses a seeded random source to draw the song's key, mode, tempo, chord loop, and two-bar hook from small tables.
3. **Voice** (`crates/glia-dsp/src/drums.rs`, `filter.rs`, `crates/toy-station/src/voice.rs`): generates audio from those choices. The drums are modelled, while the bass and lead each run a single oscillator through a filter.
4. **Mix** (`crates/glia-dsp/src/space.rs`, `crates/toy-station/src/lib.rs`): applies echo, reverb, DC removal, and a soft ceiling.
5. **File** (`crates/glia-dsp/src/wav.rs`): writes the audio out as a 16-bit stereo WAV file.

## How generation works

The generator defines the elements a song is made of, the rules for combining them, and how often each option occurs. Given those definitions, a seed selects one song from that space of possibilities.

The hook rule is a concrete example of this: the lead plays the hook twice as written, bends it on the third pass, and brings it home on the fourth.

## Modifying the example

If you want to experiment with `toy-station` or use it as a starting point for your own generator:

- The tables at the top of `song.rs` control which songs can be generated.
- You can adjust the `Patch` values in `voice.rs` to change how the output sounds.
- To add a new part, add a method on `Song` that decides when it plays and call it from `Band::play`.

## Licence

Apache 2.0. See `LICENSE`.
