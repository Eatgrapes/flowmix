use super::downmix;
use crate::{Beat, Error, TrackView};
use anyhow::Context;
use beat_this::{BeatThis, RtenRuntime, Runtime};
use std::{borrow::Cow, path::Path};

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
        refine_grid(&mut grid, track);
        Ok(grid)
    }
}

fn refine_grid(grid: &mut Vec<Beat>, track: TrackView<'_>) {
    // Keep the model output intact until the whole grid supports the change.
    let mut beats = Cow::Borrowed(&*grid);
    let mut i = 3;
    while i + 3 < beats.len() {
        let around = &beats[i - 3..=i + 3];
        let gap = |j: usize| (around[j + 1].frame - around[j].frame) as f64;
        let neighbors = [gap(0), gap(1), gap(4), gap(5)];
        let period = neighbors.iter().sum::<f64>() / 4.0;
        if !around[3].downbeat
            && neighbors.iter().all(|d| (d - period).abs() < period * 0.10)
            && (gap(2) + gap(3) - period).abs() < period * 0.12
            && gap(2).max(gap(3)) < period * 0.65
        {
            beats.to_mut().remove(i);
        }
        i += 1;
    }

    // Beat This! reports 20 ms ticks. Fit phase and tempo together, but keep
    // the original timing when deviations exceed the model's timing jitter.
    if beats.len() < 12 {
        return;
    }
    let n = beats.len() as f64;
    let center = (n - 1.0) * 0.5;
    let mut sum = 0.0;
    let mut covariance = 0.0;
    for (i, beat) in beats.iter().enumerate() {
        let frame = (beat.frame - track.start) as f64;
        sum += frame;
        covariance += (i as f64 - center) * frame;
    }
    let period = covariance * 12.0 / (n * (n * n - 1.0));
    let fit = |i: usize| sum / n + (i as f64 - center) * period;
    let tick = (track.format.ms(20) as f64).min(period * 0.05);
    let mut error = 0.0;
    for (i, beat) in beats.iter().enumerate() {
        let delta = (beat.frame - track.start) as f64 - fit(i);
        if delta.abs() > 2.0 * tick {
            return;
        }
        error += delta * delta;
    }
    if error > n * tick * tick {
        return;
    }
    if let Cow::Owned(filtered) = beats {
        *grid = filtered;
    }
    for (i, beat) in grid.iter_mut().enumerate() {
        let frame = fit(i).round().clamp(0.0, (track.frames() - 1) as f64);
        beat.frame = track.start + frame as u64;
    }
}
