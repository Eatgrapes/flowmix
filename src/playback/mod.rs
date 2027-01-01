mod clock;
mod reader;

pub use clock::SourcePosition;
pub(crate) use clock::{Clock, Timeline, Warp};
pub use reader::Playback;

use crate::{Error, Format, TrackView};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Strategy {
    Gapless,
    /// Smooth a discontinuity without overlapping or removing source frames.
    Declick,
    Crossfade,
    Phrase,
    BeatMatch,
    /// Let a quiet tail ring out while the next track enters on the pulse.
    BeatHandoff,
    /// Introduce the incoming backing or instrumental intro under the outgoing lead.
    StemBlend,
    /// Exchange backing and lead parts at selected phrase boundaries.
    AutoMix,
    ReverbTail,
    PercussionFill,
    Skip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reason {
    ContinuousRecording,
    ConsecutiveAlbum,
    ProtectedVocals,
    NoRoom,
    Deadline,
    OriginalPreferred,
    /// No admissible rendered mix reached the requested minimum score.
    BelowThreshold,
    Discontinuity,
    SmoothEnvelope,
    AlignedPhrases,
    StableBeatGrid,
    SeparatedLayers,
    PhraseCut,
    DecayingTail,
    RhythmicGap,
    UserSkip,
}

#[derive(Debug, Clone, Copy)]
pub struct Decision {
    pub strategy: Strategy,
    pub reason: Reason,
    /// Heuristic quality of the best rendered transition, in 0–100 points.
    /// Retained on threshold rejection. `None` means no mix could be scored.
    pub score: Option<f32>,
    /// Number of rendered challengers, excluding the original join.
    pub evaluated: usize,
    /// Linear true peak including the two splices, absent for untouched joins.
    pub true_peak: Option<f32>,
    pub bass_swap: bool,
}

/// Play A up to `start_a` (exclusive), the prepared audio, then B from
/// `resume_b` (inclusive). Both offsets are absolute source frame numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Splice {
    pub start_a: u64,
    pub resume_b: u64,
    pub output_frames: usize,
}

/// Owned worker output. Keep it alive until the audio callback is finished.
#[derive(Debug)]
pub struct Prepared {
    pub(crate) format: Format,
    pub(crate) start_a: u64,
    pub(crate) timeline: Timeline,
    pub(crate) audio: Vec<f32>,
    pub(crate) decision: Decision,
}

impl Prepared {
    pub(crate) fn direct(format: Format, start_a: u64, reason: Reason) -> Self {
        Self {
            format,
            start_a,
            timeline: Timeline::overlap(0),
            audio: Vec::new(),
            decision: Decision {
                strategy: Strategy::Gapless,
                reason,
                score: None,
                evaluated: 0,
                true_peak: None,
                bass_swap: false,
            },
        }
    }

    pub fn format(&self) -> Format {
        self.format
    }
    pub fn decision(&self) -> Decision {
        self.decision
    }
    pub fn audio(&self) -> &[f32] {
        &self.audio
    }
    pub fn into_audio(self) -> Vec<f32> {
        self.audio
    }

    pub fn splice(&self) -> Splice {
        Splice {
            start_a: self.start_a,
            resume_b: self.timeline.resume_b() as u64,
            output_frames: self.timeline.frames(),
        }
    }

    /// Map a transition-local output frame to both source clocks.
    pub fn position(&self, frame: usize) -> SourcePosition {
        SourcePosition {
            a: self
                .timeline
                .a
                .position(frame)
                .map(|f| self.start_a + f as u64),
            b: self
                .timeline
                .b
                .position(frame)
                .map(|f| (self.timeline.trim_b + f) as u64),
        }
    }

    /// Borrow any views covering the original prefix and suffix. `cursor` is
    /// the absolute next frame of A. An already missed splice is rejected.
    pub fn playback<'a>(
        &'a self,
        a: TrackView<'a>,
        b: TrackView<'a>,
        cursor: u64,
    ) -> Result<Playback<'a>, Error> {
        Playback::new(self, a, b, cursor)
    }
}
