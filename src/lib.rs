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
//! # Cargo features
//!
//! - `stretch` (default) enables pitch-preserving tempo alignment. Without it,
//!   the planner can still align beats that play at the same speed.
//! - `lyrics` accepts borrowed `lyrics::Cue` values via `TrackView::with_lyrics`.
//!   `lyrics-lrc`, `lyrics-synced`, `lyrics-ttml` and `lyrics-subtitles` each
//!   enable this input and only their own format adapters.
//! - `neural-beats` and `separation` provide explicit worker-side inference.
//!   Load local weights, then pass the results to [`TrackView::with_beats`]
//!   or [`TrackView::with_stems`]. The engine never downloads a model.

mod analysis;
mod audio;
mod engine;
mod error;
#[cfg(feature = "lyrics")]
pub mod lyrics;
mod plan;
mod playback;
mod render;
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
