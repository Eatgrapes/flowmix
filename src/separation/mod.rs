mod network;
mod resample;
mod transform;

use crate::{Error, TrackView};
use anyhow::Context;
use network::Network;
use std::{borrow::Cow, path::Path};
use transform::{BINS, HOP, STEPS, Transform};

const RATE: u32 = 44_100;

/// Spleeter 2-stem inference using the two float32 sherpa-onnx exports.
/// Load once on a worker. Models are supplied by the application, never fetched.
pub struct VocalSeparator {
    voice: Network,
    backing: Network,
    transform: Transform,
}

impl VocalSeparator {
    /// Pass `vocals.onnx` and `accompaniment.onnx` in that order, from
    /// `sherpa-onnx-spleeter-2stems` in the [sherpa-onnx model release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/source-separation-models).
    pub fn load(voice: impl AsRef<Path>, backing: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            voice: Network::load(voice.as_ref())?,
            backing: Network::load(backing.as_ref())?,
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
        let input = if source_rate == RATE {
            Cow::Borrowed(track.samples)
        } else {
            Cow::Owned(resample::convert(
                track.samples,
                channels,
                source_rate,
                RATE,
            )?)
        };
        let mut output = vec![0.0; input.len()];
        let steps = (input.len() / channels).div_ceil(HOP);
        let mut magnitudes = vec![0.0; 2 * STEPS * BINS];
        // Adjacent tiles share context. Only the center frames are synthesized.
        const MARGIN: usize = 24;
        const STRIDE: usize = STEPS - 2 * MARGIN;
        for first in (0..steps + 3).step_by(STRIDE) {
            if context.expired() {
                return Ok(None);
            }
            let count = (steps + 3 - first).min(STRIDE);
            let origin = first as isize - MARGIN as isize - 3;
            let used = MARGIN..MARGIN + count;
            self.transform
                .analyze(&input, channels, origin, &mut magnitudes);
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
            let Some(backing) = self
                .backing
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
