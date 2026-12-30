# glia-engine

A small procedural sound engine built to generate songs deterministically from a musician-made ontology. Written in Rust with zero external dependencies.

## Example

`toy-station` is only an example built on the engine. Its plain, chiptune-like bass and lead are kept simple for readability and are not the limit of what the engine's parts can do.

```
cargo run --release -p toy-station -- 7 40 song.wav
```

Arguments: seed (`7`), duration in seconds (`40`), and output file (`song.wav`).

## Code walkthrough

Read the five parts in order:

1. **Clock** (`crates/glia-core/src/clock.rs`): converts sample counts into bars and steps, with swing, and produces the ticks that drive the engine.
2. **Chooser** (`crates/glia-core/src/rng.rs`, `harmony.rs`, `motif.rs`, then `crates/toy-station/src/song.rs`): uses a seeded RNG to draw key, mode, tempo, chord loop, and two-bar hook from small tables.
3. **Voice** (`crates/glia-dsp/src/drums.rs`, `filter.rs`, `crates/toy-station/src/voice.rs`): generates audio from those choices. Drums are modelled; bass and lead each run a single oscillator through a filter.
4. **Mix** (`crates/glia-dsp/src/space.rs`, `crates/toy-station/src/lib.rs`): applies echo, reverb, DC removal, and a soft ceiling.
5. **File** (`crates/glia-dsp/src/wav.rs`): writes a 16-bit stereo WAV file.

## Generation

The generator defines a song's elements, the rules for combining them, and how often each option occurs; the same seed always selects the same song from that space. Under the hook rule, for example, the lead plays the hook twice as written, bends it on the third pass, and brings it home on the fourth.

## Modifying the example

- Edit the tables at the top of `song.rs` to change which songs can be generated.
- Adjust `Patch` values in `voice.rs` to change how the output sounds.
- To add a part, add a method on `Song` that decides when it plays and call it from `Band::play`.

## License

Apache 2.0. See `LICENSE`.
