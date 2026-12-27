mod network;
mod resample;
mod transform;

use crate::{Error, TrackView};
use anyhow::Context;
use network::Network;
use std::path::Path;
use transform::{BINS, HOP, STEPS, Transform};

const RATE: u32 = 44_100;

/// Spleeter vocal inference. Load once on a worker.
/// Models are supplied by the application, never fetched.
pub struct VocalSeparator {
    voice: Network,
    backing: Option<Network>,
    transform: Transform,
}

impl VocalSeparator {
    /// Pass `vocals.onnx` and `accompaniment.onnx` in that order, from
    /// `sherpa-onnx-spleeter-2stems` in the [sherpa-onnx model release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/source-separation-models).
    pub fn load(voice: impl AsRef<Path>, backing: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            voice: Network::load(voice.as_ref())?,
            backing: Some(Network::load(backing.as_ref())?),
            transform: Transform::new(),
        })
    }

    /// Load only `vocals.onnx` and estimate accompaniment from the mixture.
    /// This lowers the model-weight footprint at the cost of separation accuracy.
    pub(crate) fn load_vocals_only(voice: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            voice: Network::load(voice.as_ref())?,
            backing: None,
            transform: Transform::new(),
        })
    }

    /// Return a sample-aligned vocal estimate for `TrackView::with_stems`.
    /// The backing track can be obtained by subtracting this from the input.
    pub fn vocals(&mut self, track: TrackView<'_>) -> Result<Vec<f32>, Error> {
        track.check_signal()?;
        Ok(self
            .separate(track, crate::Context::default())?
            .expect("no deadline supplied"))
    }

    pub(crate) fn separate(
        &mut self,
        track: TrackView<'_>,
        context: crate::Context,
    ) -> Result<Option<Vec<f32>>, Error> {
        if track.samples.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let source_rate = track.format.sample_rate();
        let channels = track.format.channels();
        let mut output = if source_rate == RATE {
            track.samples.to_vec()
        } else {
            resample::convert(track.samples, channels, source_rate, RATE)?
        };
        let steps = (output.len() / channels).div_ceil(HOP);
        let mut magnitudes = vec![0.0; 2 * STEPS * BINS];
        const MARGIN: usize = 24;
        const STRIDE: usize = STEPS - 2 * MARGIN;
        for first in (0..steps + 3).step_by(STRIDE) {
            if context.expired() {
                return Ok(None);
            }
            let count = (steps + 3 - first).min(STRIDE);
            let origin = first as isize - MARGIN as isize - 3;
            let used = MARGIN..MARGIN + count;
            // The next tile reuses the overlapping spectra. It needs no more
            // source samples from the region we're about to overwrite.
            let reuse = if first == 0 { 0 } else { 2 * MARGIN };
            self.transform
                .analyze(&output, channels, origin, reuse, &mut magnitudes);
            let Some(mut voice) = self
                .voice
                .predict(&magnitudes, used.clone(), context)
                .context("estimating vocal magnitudes")?
            else {
                return Ok(None);
            };
            if context.expired() {
                return Ok(None);
            }
            if let Some(backing) = &self.backing {
                let Some(backing) = backing
                    .predict(&magnitudes, used.clone(), context)
                    .context("estimating accompaniment")?
                else {
                    return Ok(None);
                };
                for c in 0..2 {
                    let bins = (c * STEPS + used.start) * BINS..(c * STEPS + used.end) * BINS;
                    for (v, &b) in voice[bins.clone()].iter_mut().zip(&backing[bins]) {
                        let vv = *v * *v;
                        *v = (vv + 5e-11) / (vv + b * b + 1e-10);
                    }
                }
            } else {
                for c in 0..2 {
                    for step in used.clone() {
                        let offset = (c * STEPS + step) * BINS;
                        for (v, &mix) in voice[offset..offset + BINS]
                            .iter_mut()
                            .zip(&magnitudes[offset..offset + BINS])
                        {
                            let backing = 1.6 * (mix - *v).max(0.0);
                            let vv = *v * *v;
                            *v = (vv + 5e-11) / (vv + backing * backing + 1e-10);
                        }
                    }
                }
            }
            // Earlier windows have already contributed to the three hops
            // before `first`. Clear only the still-unwritten source region.
            let begin = (first * HOP * channels).min(output.len());
            let end = ((first + count) * HOP * channels).min(output.len());
            output[begin..end].fill(0.0);
            self.transform
                .synthesize(&voice, channels, origin, used, &mut output);
        }
        if source_rate != RATE {
            output = resample::convert(&output, channels, RATE, source_rate)?;
            output.resize(track.samples.len(), 0.0);
        }
        if !output.iter().all(|x| x.is_finite()) {
            return Err(Error::Model(anyhow::anyhow!("non-finite vocal estimate")));
        }
        Ok(Some(output))
    }
}
