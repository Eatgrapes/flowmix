use super::Format;
use crate::Error;
use std::ops::Range;

/// Use a stable release identifier, not the album title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlbumTrack<'a> {
    pub release: &'a str,
    pub disc: u16,
    pub number: u16,
}

impl AlbumTrack<'_> {
    pub(crate) fn followed_by(self, next: Self) -> bool {
        !self.release.is_empty()
            && self.release == next.release
            && self.disc == next.disc
            && self.number != 0
            && self.number.checked_add(1) == Some(next.number)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Beat {
    /// Frame in the trimmed track, including any window offset.
    pub frame: u64,
    pub downbeat: bool,
}

/// Borrowed, aligned PCM. All metadata uses absolute frames on the trimmed clock.
#[derive(Clone, Copy)]
pub struct TrackView<'a> {
    pub(crate) samples: &'a [f32],
    pub(crate) start: u64,
    pub(crate) format: Format,
    pub(crate) album: Option<AlbumTrack<'a>>,
    pub(crate) beats: &'a [Beat],
    pub(crate) vocals: Option<&'a [f32]>,
    pub(crate) drums: Option<&'a [f32]>,
    #[cfg(feature = "lyrics")]
    pub(crate) lyrics: &'a [crate::lyrics::Cue],
}

impl<'a> TrackView<'a> {
    /// A full track or the start of B. Input is already trimmed for codec delay.
    pub fn new(samples: &'a [f32], format: Format) -> Result<Self, Error> {
        Self::tail(samples, 0, format)
    }

    /// A window ending at A's last valid frame. `start` is its absolute offset.
    pub fn tail(samples: &'a [f32], start: u64, format: Format) -> Result<Self, Error> {
        let frames = format.frames(samples.len())?;
        start.checked_add(frames as u64).ok_or(Error::FrameRange)?;
        Ok(Self {
            samples,
            start,
            format,
            album: None,
            beats: &[],
            vocals: None,
            drums: None,
            #[cfg(feature = "lyrics")]
            lyrics: &[],
        })
    }

    /// Use only with untrimmed decoded buffers and known codec padding.
    pub fn trimmed(
        samples: &'a [f32],
        format: Format,
        priming: usize,
        padding: usize,
    ) -> Result<Self, Error> {
        let frames = format.frames(samples.len())?;
        let end = frames.checked_sub(padding).ok_or(Error::FrameRange)?;
        if priming > end {
            return Err(Error::FrameRange);
        }
        Self::new(
            &samples[priming * format.channels..end * format.channels],
            format,
        )
    }

    pub fn format(self) -> Format {
        self.format
    }
    pub fn samples(self) -> &'a [f32] {
        self.samples
    }
    pub fn frames(self) -> usize {
        self.samples.len() / self.format.channels
    }
    pub fn start(self) -> u64 {
        self.start
    }
    pub fn end(self) -> u64 {
        self.start + self.frames() as u64
    }

    #[must_use]
    pub fn with_album(mut self, album: AlbumTrack<'a>) -> Self {
        self.album = Some(album);
        self
    }

    /// Supply a full-track beat grid from the host, including irregular beats.
    pub fn with_beats(mut self, beats: &'a [Beat]) -> Result<Self, Error> {
        if beats.windows(2).any(|pair| pair[0].frame >= pair[1].frame) {
            return Err(Error::InvalidBeats);
        }
        self.beats = beats;
        Ok(self)
    }

    /// Separated stems must be sample-aligned and use the original mix's gain.
    pub fn with_stems(
        mut self,
        vocals: Option<&'a [f32]>,
        drums: Option<&'a [f32]>,
    ) -> Result<Self, Error> {
        if vocals
            .into_iter()
            .chain(drums)
            .any(|s| s.len() != self.samples.len())
        {
            return Err(Error::InvalidStem);
        }
        self.vocals = vocals;
        self.drums = drums;
        Ok(self)
    }

    #[cfg(feature = "lyrics")]
    #[must_use]
    pub fn with_lyrics(mut self, cues: &'a [crate::lyrics::Cue]) -> Self {
        self.lyrics = cues;
        self
    }

    pub(crate) fn window(self, frames: Range<usize>) -> Self {
        let range = frames.start * self.format.channels..frames.end * self.format.channels;
        let slice = |data: &'a [f32]| &data[range.clone()];
        Self {
            start: self.start + frames.start as u64,
            samples: slice(self.samples),
            vocals: self.vocals.map(slice),
            drums: self.drums.map(slice),
            ..self
        }
    }

    pub(crate) fn check_signal(self) -> Result<(), Error> {
        for pcm in [Some(self.samples), self.vocals, self.drums]
            .into_iter()
            .flatten()
        {
            // A branch-free reduction lets the compiler check several samples at once.
            if !pcm.iter().fold(true, |valid, x| valid & (x.abs() <= 16.0)) {
                return Err(Error::InvalidPcm);
            }
        }
        Ok(())
    }
}
