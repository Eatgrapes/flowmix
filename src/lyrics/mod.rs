//! Optional timing-only input. No text, file access or network client is retained.
//! A cue's clock starts at the first playable sample after codec trim.
//!
//! Pass the returned slice to [`crate::TrackView::with_lyrics`]. Applications
//! that already parse lyrics only need the `lyrics` feature and `Cue` values.
//! For file input, decode the text first, then use `parse_lrc` (`lyrics-lrc`),
//! `parse_synced` (`lyrics-synced`), `parse_ttml` (`lyrics-ttml`), or
//! `parse_srt` / `parse_webvtt` (`lyrics-subtitles`).
use crate::Error;
use std::time::Duration;

#[cfg(feature = "lyrics-synced")]
mod synced;
#[cfg(feature = "lyrics-synced")]
pub use synced::{SyncedFormat, parse_synced};
#[cfg(feature = "lyrics-ttml")]
mod ttml;
#[cfg(feature = "lyrics-ttml")]
pub use ttml::parse_ttml;
#[cfg(feature = "lyrics-subtitles")]
mod subtitles;
#[cfg(feature = "lyrics-subtitles")]
pub use subtitles::{parse_srt, parse_webvtt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Line,
    Word,
    Syllable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Lead,
    Backing,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cue {
    pub start: Duration,
    /// Exclusive. Leave unset if the file only records a line onset.
    pub end: Option<Duration>,
    pub unit: Unit,
    pub role: Role,
}

impl Cue {
    pub fn line(start: Duration) -> Self {
        Self {
            start,
            end: None,
            unit: Unit::Line,
            role: Role::Unknown,
        }
    }

    pub fn interval(start: Duration, end: Duration, unit: Unit) -> Result<Self, Error> {
        if end <= start {
            return Err(Error::InvalidLyrics);
        }
        Ok(Self {
            start,
            end: Some(end),
            unit,
            role: Role::Unknown,
        })
    }

    pub(crate) fn bounds(self, rate: u32) -> Result<(u64, Option<u64>), Error> {
        if self.end.is_some_and(|end| end <= self.start) {
            return Err(Error::InvalidLyrics);
        }
        let frames = |d: Duration| d.as_nanos() * u128::from(rate);
        let frame = |n| u64::try_from(n).map_err(|_| Error::InvalidLyrics);
        let start = frame(frames(self.start) / 1_000_000_000)?;
        let end = self
            .end
            .map(|d| frame(frames(d).div_ceil(1_000_000_000)))
            .transpose()?;
        Ok((start, end))
    }
}

#[cfg(any(
    feature = "lyrics-lrc",
    feature = "lyrics-synced",
    feature = "lyrics-ttml",
    feature = "lyrics-subtitles"
))]
fn finish(mut cues: Vec<Cue>) -> Result<Vec<Cue>, Error> {
    if cues.is_empty() {
        return Err(Error::InvalidLyrics);
    }
    cues.sort_unstable_by_key(|c| (c.start, c.end, c.unit as u8, c.role as u8));
    cues.dedup();
    Ok(cues)
}

/// Parses line onsets, including repeated time tags and the file's offset.
#[cfg(feature = "lyrics-lrc")]
pub fn parse_lrc(text: &str) -> Result<Vec<Cue>, Error> {
    let timeline = lyric_captions::Timeline::parse(text, 0);
    finish(
        timeline
            .entries()
            .iter()
            .map(|(ms, _)| Cue::line(Duration::from_millis(*ms)))
            .collect(),
    )
}

#[cfg(any(feature = "lyrics-synced", feature = "lyrics-ttml"))]
fn timestamp(s: &str) -> Option<Duration> {
    let s = s.trim();
    let seconds = if let Some(ms) = s.strip_suffix("ms") {
        ms.parse::<f64>().ok()? / 1000.0
    } else if let Some(seconds) = s.strip_suffix('s') {
        seconds.parse::<f64>().ok()?
    } else {
        let mut parts = s.rsplit(':');
        let seconds = parts.next()?.parse::<f64>().ok()?;
        let minutes = parts.next()?.parse::<u32>().ok()?;
        let hours = parts.next().map(str::parse::<u32>).transpose().ok()?;
        if !(0.0..60.0).contains(&seconds)
            || (hours.is_some() && minutes >= 60)
            || parts.next().is_some()
        {
            return None;
        }
        (f64::from(hours.unwrap_or(0)) * 60.0 + f64::from(minutes)) * 60.0 + seconds
    };
    Duration::try_from_secs_f64(seconds).ok()
}
