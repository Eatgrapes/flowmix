mod track;

pub use track::{AlbumTrack, Beat, TrackView};

use crate::{Boundary, Error};
use std::time::{Duration, Instant};

/// Channel-interleaved f32 PCM with one clock tick per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    rate: u32,
    channels: usize,
}

impl Format {
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, Error> {
        if !(8_000..=192_000).contains(&sample_rate) {
            return Err(Error::SampleRate);
        }
        if !matches!(channels, 1 | 2) {
            return Err(Error::Channels);
        }
        Ok(Self {
            rate: sample_rate,
            channels,
        })
    }

    pub fn sample_rate(self) -> u32 {
        self.rate
    }
    pub fn channels(self) -> usize {
        self.channels
    }

    pub(crate) fn ms(self, millis: usize) -> usize {
        ((u64::from(self.rate) * millis as u64 + 500) / 1000) as usize
    }

    fn duration_frames(self, duration: Duration) -> usize {
        let n = duration.as_nanos() * u128::from(self.rate) / 1_000_000_000;
        n.min(usize::MAX as u128) as usize
    }

    pub(crate) fn frames(self, samples: usize) -> Result<usize, Error> {
        if !samples.is_multiple_of(self.channels) {
            return Err(Error::PartialFrame);
        }
        Ok(samples / self.channels)
    }
}

/// Search from one edge of the supplied PCM. Percentages use the length of
/// that input, rounded down to a frame. Both forms stop at the available audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchWindow {
    Time(Duration),
    Percent(u8),
}

impl SearchWindow {
    /// Number of frames to retain from this edge. Percentages above 100
    /// select all available frames. A zero-sized window disables mixing.
    pub fn frames(self, format: Format, available: usize) -> usize {
        match self {
            Self::Time(duration) => format.duration_frames(duration).min(available),
            Self::Percent(percent) => {
                (available as u128 * u128::from(percent.min(100)) / 100) as usize
            }
        }
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Preserve consecutive tracks from the same release, mix other pairs.
    #[default]
    Auto,
    /// Respect the recording's original timeline, including deliberate silence.
    Continuous,
    /// Analyze the pair even if the album metadata is consecutive.
    Playlist,
    /// Allow cuts within the last and first `window` of the two tracks.
    AutoMix { window: Duration },
    /// Independent search bounds for A's outro and B's intro.
    AutoMixRange {
        tail: SearchWindow,
        head: SearchWindow,
    },
    /// Leave A at the playback cursor without waiting for its outro.
    Skip,
}

impl Mode {
    pub(crate) fn search(self, side: Boundary) -> Option<SearchWindow> {
        match self {
            Self::AutoMix { window } => Some(SearchWindow::Time(window)),
            Self::AutoMixRange { tail, head } => Some(match side {
                Boundary::Tail => tail,
                Boundary::Head => head,
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub mode: Mode,
    /// First frame of A still available to edit, in absolute source frames.
    pub committed_until: u64,
    /// Maximum rendered length, capped at 30 seconds. Zero disables processing.
    pub max_duration: Duration,
    /// Cooperative deadline checked between preparation stages.
    pub deadline: Option<Instant>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            mode: Mode::Auto,
            committed_until: 0,
            max_duration: Duration::from_secs(8),
            deadline: None,
        }
    }
}

impl Context {
    pub(crate) fn expired(self) -> bool {
        self.deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
    }

    pub(crate) fn limit(self, format: Format) -> usize {
        format.duration_frames(self.max_duration.min(Duration::from_secs(30)))
    }
}
