//! cargo run --release --example transition -- a.mp3 b.flac mix.wav --compare

mod audio;

use anyhow::{Context as _, Result, bail, ensure};
use flowmix::{Boundary, Context, Engine, Format, Mode, Prepared, TrackView};
use std::{
    env,
    path::{Path, PathBuf},
    time::Instant,
};

const USAGE: &str = "\
Usage: cargo run --release --example transition -- A B OUT.wav [--compare | --dsp | --continuous]
Uses FFmpeg and 16 seconds from each edge. AI weights: FLOWMIX_MODEL_DIR or ./models.
--compare     Also write OUT-dsp.wav and OUT-direct.wav for listening tests
--dsp         Use signal analysis only, without model files
--continuous  Preserve the original timeline, including deliberate album gaps";

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    ensure!((3..=4).contains(&args.len()), "{USAGE}");
    let out = Path::new(&args[2]);
    ensure!(
        out.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("wav")),
        "Use a .wav output path"
    );
    let option = args.get(3).map(|s| s.to_string_lossy());
    let mut engine = match option.as_deref() {
        Some("--dsp" | "--continuous") => Engine::dsp(),
        None | Some("--compare") => {
            let dir = env::var_os("FLOWMIX_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));
            Engine::with_models(&dir).with_context(|| {
                format!("loading AI weights from {} (or use --dsp)", dir.display())
            })?
        }
        _ => bail!("{USAGE}"),
    };
    let format = Format::new(audio::RATE, 2)?;
    let left = audio::decode(Path::new(&args[0]), Boundary::Tail)?;
    let right = audio::decode(Path::new(&args[1]), Boundary::Head)?;
    let a = TrackView::new(&left, format)?;
    let b = TrackView::new(&right, format)?;
    let continuous = Context {
        mode: Mode::Continuous,
        ..Context::default()
    };
    if option.as_deref() == Some("--continuous") {
        return export(&engine.prepare(a, b, continuous)?, a, b, out);
    }

    let mix = prepare(&mut engine, a, b)?;
    export(&mix, a, b, out)?;
    if option.as_deref() == Some("--compare") {
        let sibling = |suffix: &str| {
            let mut name = out.file_stem().unwrap().to_owned();
            name.push(suffix);
            out.with_file_name(name)
        };
        let mut dsp = Engine::dsp();
        export(&prepare(&mut dsp, a, b)?, a, b, &sibling("-dsp.wav"))?;
        export(
            &dsp.prepare(a, b, continuous)?,
            a,
            b,
            &sibling("-direct.wav"),
        )?;
    }
    Ok(())
}

fn prepare(engine: &mut Engine, a: TrackView<'_>, b: TrackView<'_>) -> Result<Prepared> {
    let start = Instant::now();
    let left = engine.analyze(a, Boundary::Tail)?;
    let right = engine.analyze(b, Boundary::Head)?;
    for edge in [&left, &right] {
        let s = edge.summary();
        let bpm = s
            .rhythm
            .as_ref()
            .map_or_else(|| "unknown".into(), |r| format!("{:.1}", r.bpm()));
        println!(
            "{:?}: {} | BPM {bpm} | quiet {:.3}s | vocal clearance {:.3}s",
            edge.boundary(),
            if s.used_ai { "AI" } else { "DSP" },
            s.quiet_frames as f64 / f64::from(audio::RATE),
            s.clear_frames as f64 / f64::from(audio::RATE)
        );
    }
    let mix = engine.prepare_analyzed(&left, &right, Context::default())?;
    println!("Preparation took {:.2?}", start.elapsed());
    Ok(mix)
}

fn export(mix: &Prepared, a: TrackView<'_>, b: TrackView<'_>, path: &Path) -> Result<()> {
    let splice = mix.splice();
    let decision = mix.decision();
    let start = splice.start_a as f64 / f64::from(audio::RATE);
    let end = start + splice.output_frames as f64 / f64::from(audio::RATE);
    audio::write(mix.playback(a, b, 0)?, path)?;
    println!(
        "{} | {:?} ({:?}) | {:.3}..{:.3}s | B resumes at frame {}",
        path.display(),
        decision.strategy,
        decision.reason,
        start,
        end,
        splice.resume_b
    );
    Ok(())
}
