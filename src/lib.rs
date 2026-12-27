#![forbid(unsafe_code)]
//! Sample-accurate transitions for interleaved, decoded music.
//!
//! Prepare on a worker thread. On the audio thread either copy the three
//! regions described by [`Prepared::splice`], or use [`Playback::read`].
//! Both tracks must already be on the same output clock, after codec trim.
//! Positions count frames, so one stereo frame occupies two `f32` samples.
//!
//! ```
//! use flowmix::{Context, Engine, Format, TrackView};
//!
//! # fn main() -> Result<(), flowmix::Error> {
//! let format = Format::new(48_000, 2)?;
//! let left = vec![0.0; 96_000];
//! let right = vec![0.0; 96_000];
//! let a = TrackView::new(&left, format)?;
//! let b = TrackView::new(&right, format)?;
//! let mut engine = Engine::default();
//! let mix = engine.prepare(a, b, Context::default())?;
//! let mut playback = mix.playback(a, b, 0)?;
//! let mut block = [0.0; 512];
//! let frames = playback.read(&mut block)?;
//! assert_eq!(frames, 256);
//! # Ok(()) }
//! ```
//!
//! Use [`TrackView::with_album`] on both tracks to preserve consecutive album
//! cuts in [`Mode::Auto`]. Use [`Mode::Continuous`] to force an untouched join.
//! For queue changes, cache [`Engine::analyze`] results and supply the latest
//! playback cursor in [`Context::committed_until`] to [`Engine::prepare_analyzed`].
//! Keep the prepared audio alive until the callback has finished reading it.
//!
//! With stable, compatible beats and separated vocals, the planner can introduce
//! an instrumental layer before the next lead enters. The lower-memory
//! `Engine::with_models_low_memory` estimates accompaniment from `vocals.onnx`.
//! `Engine::with_models` and `VocalSeparator::load` use both Spleeter stems for
//! higher separation accuracy. By default both tracks
//! keep their full timeline. Opt into early exits and intro skips with
//! `Mode::AutoMix { window: std::time::Duration::from_secs(30) }`.
//! The search window bounds each source independently. [`Context::max_duration`]
//! bounds the rendered mix and defaults to eight seconds. If an early cut
//! sounds worse by the planner's continuity and level checks, it can still
//! layer the intro without skipping audio. Consecutive album cuts stay untouched.
//!
//! # CPU and memory
//!
//! Each engine with loaded models caches the last head and tail, each at most
//! 30 seconds. It checks PCM content before reusing predictions, even if the
//! decoder writes new samples into an existing buffer. Changes to lyrics,
//! supplied beats or stems are applied when computing the descriptors.
//! Keep an [`Analyzed`] value to replan without scanning those samples again.
//!
//! Inference shares a thread pool across engines. Its default size is one
//! quarter of the available parallelism, rounded up and capped at four.
//! Set `RTEN_NUM_THREADS` before the first inference to override this.
//! Deadlines are cooperative. Schedule analysis off the audio thread and
//! check [`Reason::Deadline`] before enqueuing the result.
//!
//! # Cargo features
//!
//! - `ai` (default) enables Beat This! and the Spleeter vocal model. On first use, the default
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
//! With FFmpeg on PATH, `cargo run --release --example transition -- a.mp3 b.flac
//! mix.wav --compare` writes AI, DSP and untouched-timeline previews. Put
//! `mel_spectrogram.onnx`, `beat_this_small.onnx` and `vocals.onnx` in
//! `models/` or set `FLOWMIX_MODEL_DIR`. For higher-accuracy standalone
//! separation, `VocalSeparator::load` also takes `accompaniment.onnx`. Add
//! `--automix 30` to search the last and first 30 seconds for a phrase cut.
//! Use `--dsp` instead of `--compare` to run without weights.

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
pub use audio::{AlbumTrack, Beat, Context, Format, Mode, TrackView};
pub use engine::Engine;
pub use error::Error;
pub use playback::{Decision, Playback, Prepared, Reason, SourcePosition, Splice, Strategy};
#[cfg(feature = "separation")]
pub use separation::VocalSeparator;
