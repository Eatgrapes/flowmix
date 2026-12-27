//! cargo run --release --example transition -- a.mp3 b.flac mix.wav --compare

mod audio;

use anyhow::{Context as _, Result, bail, ensure};
use flowmix::{Boundary, Context, Engine, Format, Mode, Prepared, TrackView};
use std::{
    env,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const USAGE: &str = "\
Usage: cargo run --release --example transition -- A B OUT.wav [--automix SECONDS] [--compare | --dsp | --continuous]
Uses FFmpeg and 10 seconds per edge by default. AI weights: FLOWMIX_MODEL_DIR or ./models.
--automix N   Allow early cuts inside the last and first N seconds (1-30, AI only)
--compare     Also write OUT-dsp.wav and OUT-direct.wav for listening tests
--dsp         Use signal analysis only, without model files
--continuous  Preserve the original timeline, including deliberate album gaps";

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    ensure!(args.len() >= 3, "{USAGE}");
    let out = Path::new(&args[2]);
    ensure!(
        out.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("wav")),
        "Use a .wav output path"
    );
    let mut flags = args[3..].iter().filter_map(|s| s.to_str());
    let mut option = None;
    let mut window = None;
    while let Some(flag) = flags.next() {
        match flag {
            "--automix" if window.is_none() => {
                let seconds = flags
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|s| (1..=30).contains(s))
                    .context("--automix expects a search window of 1 to 30 seconds")?;
                window = Some(seconds);
            }
            "--dsp" | "--continuous" | "--compare" if option.is_none() => option = Some(flag),
            _ => bail!("{USAGE}"),
        }
    }
    ensure!(
        window.is_none() || matches!(option, None | Some("--compare")),
        "{USAGE}"
    );
    let mut engine = match option {
        Some("--dsp" | "--continuous") => Engine::dsp(),
        None | Some("--compare") => {
            let dir = env::var_os("FLOWMIX_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));
            Engine::with_models_low_memory(&dir).with_context(|| {
                format!("loading AI weights from {} (or use --dsp)", dir.display())
            })?
        }
        _ => bail!("{USAGE}"),
    };
    let format = Format::new(audio::RATE, 2)?;
    let seconds = window.unwrap_or(10) as usize;
    let left = audio::decode(Path::new(&args[0]), Boundary::Tail, seconds)?;
    let right = audio::decode(Path::new(&args[1]), Boundary::Head, seconds)?;
    let a = TrackView::new(&left, format)?;
    let b = TrackView::new(&right, format)?;
    let continuous = Context {
        mode: Mode::Continuous,
        ..Context::default()
    };
    if option == Some("--continuous") {
        return export(&engine.prepare(a, b, continuous)?, a, b, out);
    }

    let mode = window.map_or(Mode::Auto, |n| Mode::AutoMix {
        window: Duration::from_secs(n),
    });
    let mix = prepare(&mut engine, a, b, mode)?;
    export(&mix, a, b, out)?;
    if option == Some("--compare") {
        let sibling = |suffix: &str| {
            let mut name = out.file_stem().unwrap().to_owned();
            name.push(suffix);
            out.with_file_name(name)
        };
        let mut dsp = Engine::dsp();
        export(
            &prepare(&mut dsp, a, b, Mode::Auto)?,
            a,
            b,
            &sibling("-dsp.wav"),
        )?;
        export(
            &dsp.prepare(a, b, continuous)?,
            a,
            b,
            &sibling("-direct.wav"),
        )?;
    }
    Ok(())
}

fn prepare(
    engine: &mut Engine,
    a: TrackView<'_>,
    b: TrackView<'_>,
    mode: Mode,
) -> Result<Prepared> {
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
    let mix = engine.prepare_analyzed(
        &left,
        &right,
        Context {
            mode,
            ..Context::default()
        },
    )?;
    println!("Preparation took {:.2?}", start.elapsed());
    Ok(mix)
}

fn export(mix: &Prepared, a: TrackView<'_>, b: TrackView<'_>, path: &Path) -> Result<()> {
    let splice = mix.splice();
    let decision = mix.decision();
    let start = splice.start_a as f64 / f64::from(audio::RATE);
    let end = start + splice.output_frames as f64 / f64::from(audio::RATE);
    if decision.strategy == flowmix::Strategy::AutoMix {
        let entry = mix.position(0).b.unwrap();
        println!(
            "A starts mixing {:.3}s before EOF, drops {:.3}s of tail | B starts at {:.3}s",
            (a.end() - splice.start_a) as f64 / f64::from(audio::RATE),
            (a.end() - splice.start_a - splice.output_frames as u64) as f64
                / f64::from(audio::RATE),
            entry as f64 / f64::from(audio::RATE)
        );
    }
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
