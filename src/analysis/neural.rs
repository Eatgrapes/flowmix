use super::downmix;
use crate::{Beat, Error, TrackView};
use anyhow::Context;
use beat_this::{BeatThis, RtenRuntime, Runtime};
use std::path::Path;

/// Explicit, worker-side Beat This! inference. No bundled models or downloads.
/// Supply `mel_spectrogram.onnx` and `beat_this_small.onnx` from
/// [beat-this-rs](https://github.com/danigb/beat-this-rs/tree/main/models).
pub struct NeuralBeats {
    model: BeatThis<<RtenRuntime as Runtime>::Model>,
    mono: Vec<f32>,
}

impl NeuralBeats {
    pub fn load(mel: impl AsRef<Path>, beats: impl AsRef<Path>) -> Result<Self, Error> {
        let model = BeatThis::new(&RtenRuntime, mel.as_ref(), beats.as_ref())
            .context("loading Beat This! mel and beat models")?;
        Ok(Self {
            model,
            mono: Vec::new(),
        })
    }

    /// Feed the result to `TrackView::with_beats` to reuse it across song pairs.
    pub fn detect(&mut self, track: TrackView<'_>) -> Result<Vec<Beat>, Error> {
        track.check_signal()?;
        if track.frames() < track.format.ms(1000) {
            return Ok(Vec::new());
        }
        let rate = track.format.sample_rate();
        let mono = downmix(track, &mut self.mono);
        let result = self
            .model
            .analyze_audio(mono, rate)
            .context("extracting beats and downbeats")?;
        let mut grid = Vec::with_capacity(result.beats.len());
        for time in result.beats {
            let frame = (f64::from(time) * f64::from(rate)).round() as u64;
            if frame >= track.frames() as u64 {
                continue;
            }
            let downbeat = result
                .downbeats
                .binary_search_by(|x| x.total_cmp(&time))
                .is_ok();
            grid.push(Beat {
                frame: track.start + frame,
                downbeat,
            });
        }
        Ok(grid)
    }
}
