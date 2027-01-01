#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("sample rate must be between 8000 and 192000 Hz")]
    SampleRate,
    #[error("expected mono or stereo PCM")]
    Channels,
    #[error("buffer length must be a whole number of audio frames")]
    PartialFrame,
    #[error("both inputs must use the same sample rate and channel count")]
    FormatMismatch,
    #[error("source frame offset or trim lies outside the available audio")]
    FrameRange,
    #[error("expected finite, normalized floating-point PCM")]
    InvalidPcm,
    #[error("beat frames must be strictly increasing")]
    InvalidBeats,
    #[error("stem must have the same frame and channel layout as its mix")]
    InvalidStem,
    #[error("expected the tail of A and the head of B, in that order")]
    WrongBoundary,
    #[error("minimum mix score must be between 0 and 100")]
    InvalidScore,
    #[error("audio measurement failed: {0}")]
    Meter(#[from] ebur128::Error),
    #[cfg(feature = "lyrics")]
    #[error("no valid timed lyrics or an invalid cue interval")]
    InvalidLyrics,
    #[cfg(any(feature = "neural-beats", feature = "separation"))]
    #[error("model processing failed: {0:#}")]
    Model(#[from] anyhow::Error),
}
