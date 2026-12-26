#![forbid(unsafe_code)]
//! Sample-accurate transitions for interleaved, decoded music.
//!
//! Prepare on a worker thread. On the audio thread either copy the three
//! regions described by [`Prepared::splice`], or use [`Playback::read`].
//! Both tracks must already be on the same output clock, after codec trim.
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
#[cfg(feature = "separation")]
pub use separation::VocalSeparator;

#[cfg(feature = "neural-beats")]
pub use analysis::NeuralBeats;
pub use analysis::{Analyzed, Boundary, Rhythm, Summary};
pub use audio::{AlbumTrack, Beat, Context, Format, Mode, TrackView};
pub use engine::Engine;
pub use error::Error;
pub use playback::{Decision, Playback, Prepared, Reason, SourcePosition, Splice, Strategy};
