use glia_dsp::wav::write_wav_file;
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let seed = args.next().and_then(|a| a.parse().ok()).unwrap_or(1);
    let seconds = args.next().and_then(|a| a.parse().ok()).unwrap_or(40.0);
    let path = PathBuf::from(args.next().unwrap_or_else(|| format!("song-{seed}.wav")));
    write_wav_file(&path, 48_000, &toy_station::render(seed, seconds, 48_000))?;
    println!("seed {seed}, {seconds} s -> {}", path.display());
    Ok(())
}
