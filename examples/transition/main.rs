//! cargo run --release --example transition -- a.mp3 b.flac mix.wav --automix 50% --min-score 65

mod audio;

use anyhow::{Context as _, Result, bail, ensure};
use flowmix::{Boundary, Context, Engine, Format, Mode, Prepared, SearchWindow, TrackView};
use std::{
    env,
    path::Path,
    time::{Duration, Instant},
};

const USAGE: &str = "\
Usage: cargo run --release --example transition -- A B OUT.wav [--automix WINDOW] [--min-score 0..100] [--max-duration SECONDS] [--ai | --compare | --dsp | --continuous]
Uses FFmpeg and pure DSP. Without --automix, preview 10 seconds per edge with no cuts.
--automix     Search seconds or percentages, e.g. 45, 50% or 60,25% (tail,head)
--min-score   Keep both original edges if no mix reaches this score
--max-duration  Limit the rendered transition to 1..30 seconds (default 8)
--ai          Use --features ai and weights in FLOWMIX_MODEL_DIR or ./models
--compare     Write AI, OUT-dsp.wav and OUT-direct.wav with the same search bounds
--dsp         Use signal analysis only (default)
--continuous  Preserve the original timeline, including deliberate album gaps";

fn parse_window(text: &str) -> Result<SearchWindow> {
    if let Some(value) = text.strip_suffix('%') {
        let percent: u8 = value.parse()?;
        ensure!((1..=100).contains(&percent), "Expected 1% to 100%");
        return Ok(SearchWindow::Percent(percent));
    }
    let seconds: u32 = text.parse()?;
    ensure!(seconds > 0, "Expected a positive number of seconds");
    Ok(SearchWindow::Time(Duration::from_secs(seconds.into())))
}

fn ai_engine() -> Result<Engine> {
    #[cfg(feature = "ai")]
    {
        use std::path::PathBuf;
        let dir = env::var_os("FLOWMIX_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));
        Engine::with_models_low_memory(&dir)
            .with_context(|| format!("loading AI weights from {}", dir.display()))
    }
    #[cfg(not(feature = "ai"))]
    bail!("Build with --features ai to use --ai or --compare")
}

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
    let mut windows = None;
    let mut minimum = None;
    let mut max_duration = None;
    while let Some(flag) = flags.next() {
        match flag {
            "--automix" if windows.is_none() => {
                let bounds = flags.next().context(USAGE)?;
                let (a, b) = bounds.split_once(',').unwrap_or((bounds, bounds));
                windows = Some((parse_window(a)?, parse_window(b)?));
            }
            "--max-duration" if max_duration.is_none() => {
                let secs = flags.next().context(USAGE)?.parse()?;
                ensure!(
                    (1..=30).contains(&secs),
                    "Expected a duration from 1 to 30 seconds"
                );
                max_duration = Some(Duration::from_secs(secs));
            }
            "--min-score" if minimum.is_none() => {
                minimum = Some(flags.next().context(USAGE)?.parse()?)
            }
            "--dsp" | "--ai" | "--continuous" | "--compare" if option.is_none() => {
                option = Some(flag)
            }
            _ => bail!("{USAGE}"),
        }
    }
    ensure!(
        option != Some("--continuous")
            || (windows.is_none() && minimum.is_none() && max_duration.is_none()),
        "{USAGE}"
    );
    let mut engine = match option {
        None | Some("--dsp" | "--continuous") => Engine::dsp(),
        Some("--ai" | "--compare") => ai_engine()?,
        _ => bail!("{USAGE}"),
    };
    engine.set_min_score(minimum)?;
    let format = Format::new(audio::RATE, 2)?;
    let default = SearchWindow::Time(Duration::from_secs(10));
    let (tail, head) = windows.unwrap_or((default, default));
    let left = audio::decode(Path::new(&args[0]), Boundary::Tail, tail)?;
    let right = audio::decode(Path::new(&args[1]), Boundary::Head, head)?;
    let a = TrackView::new(&left, format)?;
    let b = TrackView::new(&right, format)?;
    let continuous = Context {
        mode: Mode::Continuous,
        ..Context::default()
    };
    if option == Some("--continuous") {
        return export(&engine.prepare(a, b, continuous)?, a, b, out);
    }

    let mode = if windows.is_some() {
        // decode already cropped each edge, including percentage windows.
        Mode::AutoMixRange {
            tail: SearchWindow::Percent(100),
            head: SearchWindow::Percent(100),
        }
    } else {
        Mode::Auto
    };
    let mut context = Context {
        mode,
        ..Context::default()
    };
    if let Some(duration) = max_duration {
        context.max_duration = duration;
    }
    let mix = prepare(&mut engine, a, b, context)?;
    export(&mix, a, b, out)?;
    if option == Some("--compare") {
        let sibling = |suffix: &str| {
            let mut name = out.file_stem().unwrap().to_owned();
            name.push(suffix);
            out.with_file_name(name)
        };
        let mut dsp = Engine::dsp();
        dsp.set_min_score(minimum)?;
        export(
            &prepare(&mut dsp, a, b, context)?,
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
    context: Context,
) -> Result<Prepared> {
    let start = Instant::now();
    let left = engine.analyze_for(a, Boundary::Tail, context.mode)?;
    let right = engine.analyze_for(b, Boundary::Head, context.mode)?;
    for edge in [&left, &right] {
        let s = edge.summary();
        let bpm = s.rhythm.as_ref().map_or_else(
            || "unknown".into(),
            |r| {
                format!(
                    "{:.2} | grid {:.2} | meter {}",
                    r.bpm(),
                    r.confidence(),
                    r.beats_per_bar()
                        .map_or_else(|| "unknown".into(), |m| m.to_string())
                )
            },
        );
        println!(
            "{:?}: {} | BPM {bpm} | quiet {:.3}s | vocal clearance {:.3}s",
            edge.boundary(),
            if s.used_ai { "AI" } else { "DSP" },
            s.quiet_frames as f64 / f64::from(audio::RATE),
            s.clear_frames as f64 / f64::from(audio::RATE)
        );
    }
    let mix = engine.prepare_analyzed(&left, &right, context)?;
    println!("Preparation took {:.2?}", start.elapsed());
    Ok(mix)
}

fn export(mix: &Prepared, a: TrackView<'_>, b: TrackView<'_>, path: &Path) -> Result<()> {
    let splice = mix.splice();
    let decision = mix.decision();
    let score = decision
        .score
        .map_or_else(|| "n/a".into(), |s| format!("{s:.2}/100"));
    println!("Score {score} | rendered {} candidates", decision.evaluated);
    let start = splice.start_a as f64 / f64::from(audio::RATE);
    let end = start + splice.output_frames as f64 / f64::from(audio::RATE);
    if decision.strategy == flowmix::Strategy::AutoMix {
        let entry = mix.position(0).b.unwrap();
        println!(
            "A starts mixing {:.3}s before EOF, drops {:.3}s of tail | B starts at {:.3}s",
            (a.end() - splice.start_a) as f64 / f64::from(audio::RATE),
            (a.end() - mix.position(splice.output_frames - 1).a.unwrap() - 1) as f64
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
