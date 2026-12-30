# glia-engine

A small procedural sound engine in Rust, with no outside dependencies. A seed goes in, a song comes out as a WAV file.

`toy-station` is only an example built on the engine. Its plain, chiptune-like bass and lead are kept that way so the code stays easy to read, and are not the limit of what the parts can do.

```
cargo run --release -p toy-station -- 7 40 song.wav
```

The arguments are seed, seconds and output file. The same seed gives the same song.

## The five parts

Read them in this order.

1. **Clock** (`crates/glia-core/src/clock.rs`): turns sample counts into bars and steps, with swing. Everything else happens on its ticks.
2. **Chooser** (`crates/glia-core/src/rng.rs`, `harmony.rs`, `motif.rs`, then `crates/toy-station/src/song.rs`): a seeded random source draws the song from small tables: key, mode, tempo, chord loop and a two-bar hook.
3. **Voice** (`crates/glia-dsp/src/drums.rs`, `filter.rs`, `crates/toy-station/src/voice.rs`): turns a choice into sound. Drums are modelled; bass and lead are one oscillator through a filter.
4. **Mix** (`crates/glia-dsp/src/space.rs`, `crates/toy-station/src/lib.rs`): echo, reverb, DC removal and a soft ceiling.
5. **File** (`crates/glia-dsp/src/wav.rs`): 16-bit stereo WAV.

## The idea to take away

Don't write songs. Write what a song is made of, the rules that combine those things and how often each happens. A seed then picks one song from that space.

The hook rule is an example: the lead plays it twice as written, bends it on the third time and brings it home on the fourth.

## Make your own

- Change the tables at the top of `song.rs` to change which songs can exist.
- Change the `Patch` values in `voice.rs` to change what they sound like.
- Add a part: give `Song` a method that decides when it plays, then call it from `Band::play`.

## Licence

Apache 2.0. See `LICENSE`.
