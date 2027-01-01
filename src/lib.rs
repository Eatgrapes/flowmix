#![forbid(unsafe_code)]
//! Sample-accurate transitions for interleaved, decoded music.
//!
//! Prepare on a worker thread. On the audio thread either copy the three
//! regions described by [`Prepared::splice`], or use [`Playback::read`].
//! Both tracks must already be on the same output clock, after codec trim.
//! Positions count frames, so one stereo frame occupies two `f32` samples.
//!
//! ```
//! use flowmix::{Context, Engine, Format, Mode, SearchWindow, TrackView};
//! use std::time::Duration;
//!
//! # fn main() -> Result<(), flowmix::Error> {
//! let format = Format::new(48_000, 2)?;
//! let left = vec![0.0; 96_000];
//! let right = vec![0.0; 96_000];
//! let a = TrackView::new(&left, format)?;
//! let b = TrackView::new(&right, format)?;
//! let mut engine = Engine::dsp();
//! engine.set_min_score(Some(65.0))?;
//! let mode = Mode::AutoMixRange {
//!     tail: SearchWindow::Time(Duration::from_secs(45)),
//!     head: SearchWindow::Percent(25),
//! };
//! let mix = engine.prepare(a, b, Context { mode, ..Context::default() })?;
//! let mut playback = mix.playback(a, b, 0)?;
//! let mut block = [0.0; 512];
//! let frames = playback.read(&mut block)?;
//! assert_eq!(frames, 256);
//! # Ok(()) }
//! ```
//!
//! # Choosing a transition
//!
//! [`Mode::Auto`] keeps both source timelines. Use [`TrackView::with_album`]
//! on both tracks to preserve consecutive album cuts. [`Mode::Continuous`]
//! always preserves the join. [`Mode::AutoMix`] enables an early exit and
//! intro skip within one duration on both sides. [`Mode::AutoMixRange`] accepts
//! different bounds. Percentages are relative to each supplied PCM buffer.
//! The search may exceed 30 seconds. [`Context::max_duration`] limits just
//! the rendered transition, defaulting to eight seconds and capped at 30.
//!
//! The DSP path estimates tempo, meter and phrase boundaries, compares beat
//! patterns and harmony, and attenuates competing foreground sounds using
//! stereo and spectral cues. A recurring incoming beat can take over the bass
//! before the closing vocal fades. In a sparse final bar the mixer can borrow
//! a verified repeating bass pattern from the next track. Foreground estimates
//! can include centered instruments.
//! Host beat grids, vocal/drum stems and timed lyrics can guide planning.
//!
//! [`Engine::set_min_score`] optionally requires a minimum quality score.
//! [`Decision::score`] is a heuristic from 0 to 100, not a probability. A
//! rejected mix keeps its score, chooses [`Strategy::Gapless`] with
//! [`Reason::BelowThreshold`], and plays all of A followed by all of B.
//! Without a threshold, normal selection and click repair are enabled.
//!
//! # Preparing ahead
//!
//! Use [`Engine::analyze_for`] with the intended mode for reusable analysis.
//! [`Engine::analyze`] uses the default 30-second edges. When replanning with
//! [`Engine::prepare_analyzed`], pass the current [`Context::committed_until`].
//! The planner cannot reach outside the analyzed audio. Deadlines are
//! cooperative. Check [`Reason::Deadline`] before enqueuing a result.
//!
//! Model-backed engines cache one head and tail, verifying the PCM before
//! reuse. Longer search windows require more time and memory. Inference uses
//! a shared thread pool with up to four workers by default. Set
//! `RTEN_NUM_THREADS` before first inference to override it.
//!
//! # Cargo features
//!
//! - `ai` enables Beat This! and Spleeter. With this feature, the default
//!   engine checks `FLOWMIX_MODEL_DIR`, then `./models` in the working directory.
//!   Without a configured directory or detected weights it uses signal analysis.
//!   Invalid or incomplete configured models return an error. To require models,
//!   use `Engine::with_models(dir)` for both Spleeter stems or
//!   `Engine::with_models_low_memory(dir)` to estimate accompaniment from the
//!   mix. To skip discovery use `Engine::dsp()`.
//!   Caller-supplied beats and vocals take precedence. Inference runs on the
//!   preparation worker, so pre-analyze both edges before a playback deadline.
//! - `stretch` (default) enables pitch-preserving tempo alignment. Without it,
//!   the planner can still align beats that play at the same speed.
//! - `lyrics` accepts borrowed `lyrics::Cue` values via `TrackView::with_lyrics`.
//!   `lyrics-lrc`, `lyrics-synced`, `lyrics-ttml` and `lyrics-subtitles` each
//!   enable this input and only their own format adapters.
//! - `neural-beats` and `separation` can also be enabled separately for manual
//!   inference with [`TrackView::with_beats`] and [`TrackView::with_stems`].
//!   The engine never downloads a model.
//!
//! # Listening example
//!
//! With FFmpeg on PATH, `cargo run --release --example transition -- a.mp3
//! b.flac mix.wav --automix 45,25% --min-score 65` previews the selected
//! edges with pure DSP. Use `--automix 30` for 30 seconds on both sides or
//! `--automix 50%` for half of each track. A percentage below 100 requires
//! counting decoded frames before retaining just the selected audio.
//! Add `--max-duration 16` to allow longer transitions, such as 32 beats
//! near 130 BPM, without changing the search bounds.
//!
//! Add `--features ai` before `--` and `--compare` after it to write AI,
//! DSP and original-join versions. Put `mel_spectrogram.onnx`,
//! `beat_this_small.onnx` and `vocals.onnx` in `models/` or set
//! `FLOWMIX_MODEL_DIR`. The example uses the low-memory vocal model.

mod analysis;
mod audio;
mod engine;
mod error;
#[cfg(feature = "lyrics")]
pub mod lyrics;
mod plan;
mod playback;
mod render;
#[cfg(any(feature = "neural-beats", feature = "separation"))]
mod runtime;
#[cfg(feature = "separation")]
mod separation;

#[cfg(feature = "neural-beats")]
pub use analysis::NeuralBeats;
pub use analysis::{Analyzed, Boundary, Rhythm, Summary};
pub use audio::{AlbumTrack, Beat, Context, Format, Mode, SearchWindow, TrackView};
pub use engine::Engine;
pub use error::Error;
pub use playback::{Decision, Playback, Prepared, Reason, SourcePosition, Splice, Strategy};
#[cfg(feature = "separation")]
pub use separation::VocalSeparator;
