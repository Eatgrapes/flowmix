mod attention;

use super::stereo_polarity;
use crate::{Beat, Error, TrackView};
use anyhow::{Context, ensure};
use beat_this::{BeatThis, Model, Tensor};
use rten::ValueView;
use rten_tensor::Layout;
use std::{borrow::Cow, collections::HashMap, path::Path};

const CHUNK: usize = 1500;
const BORDER: usize = 6;
const BINS: usize = 128;
const TAIL: usize = 384;

struct WindowModel {
    graph: rten::Model,
    attention: Option<attention::Attention>,
    short_suffix: bool,
    context: crate::Context,
}

impl Model for WindowModel {
    fn run(&mut self, inputs: &[(&str, &Tensor)]) -> anyhow::Result<HashMap<String, Tensor>> {
        let [(name, input)] = inputs else {
            anyhow::bail!("expected one Beat This! input");
        };
        ensure!(!self.context.expired(), "beat analysis deadline reached");
        // Beat This! 1.1 runs the right-aligned pass first. Its first mel
        // frames can be genuine silence, indistinguishable from left padding.
        let suffix = std::mem::take(&mut self.short_suffix)
            && self.attention.is_some()
            && input.shape == [1, CHUNK, BINS]
            && input.data[(CHUNK - BORDER) * BINS..]
                .iter()
                .all(|&x| x == 0.0);
        let view = if suffix {
            ValueView::from_shape([1, TAIL, BINS], &input.data[(CHUNK - TAIL) * BINS..])?
        } else {
            ValueView::from_shape(input.shape.as_slice(), &input.data)?
        };
        let id = self.graph.node_id(name)?;
        let values = if let Some(plan) = &self.attention
            && input.shape[1] > 512
            && !suffix
        {
            plan.run(&self.graph, id, view, self.context)?
        } else {
            self.graph.run(
                vec![(id, view.into())],
                self.graph.output_ids(),
                crate::runtime::options(),
            )?
        };
        let mut outputs = HashMap::with_capacity(values.len());
        for (&id, value) in self.graph.output_ids().iter().zip(values) {
            let key = self
                .graph
                .node_info(id)
                .and_then(|n| n.name())
                .context("unnamed model output")?;
            let value = value
                .into_tensor::<f32>()
                .context("expected float32 model output")?;
            let mut shape = value.shape().to_vec();
            let mut data = value.into_data();
            if *name == "spectrogram" {
                let frames = if suffix { TAIL } else { input.shape[1] };
                ensure!(
                    data.len() == frames && data.iter().all(|x| x.is_finite()),
                    "expected one finite {key} logit per frame"
                );
            }
            if suffix {
                data.resize(CHUNK, -1000.0);
                data.rotate_right(CHUNK - TAIL);
                shape = vec![1, CHUNK];
            }
            outputs.insert(key.to_owned(), Tensor { shape, data });
        }
        Ok(outputs)
    }
}

/// Explicit, worker-side Beat This! inference. No bundled models or downloads.
/// Supply `mel_spectrogram.onnx` and `beat_this_small.onnx` from
/// [beat-this-rs](https://github.com/danigb/beat-this-rs/tree/main/models).
pub struct NeuralBeats {
    model: BeatThis<WindowModel>,
    mono: Vec<f32>,
}

impl NeuralBeats {
    pub fn load(mel: impl AsRef<Path>, beats: impl AsRef<Path>) -> Result<Self, Error> {
        let graph = rten::Model::load_file(beats).context("loading Beat This! beat model")?;
        let model = BeatThis::from_models(
            WindowModel {
                graph: rten::Model::load_file(mel).context("loading Beat This! mel model")?,
                attention: None,
                short_suffix: false,
                context: crate::Context::default(),
            },
            WindowModel {
                attention: attention::Attention::find(&graph),
                graph,
                short_suffix: false,
                context: crate::Context::default(),
            },
        );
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
        self.infer(track, stereo_polarity(track), crate::Context::default())
    }

    pub(super) fn infer(
        &mut self,
        track: TrackView<'_>,
        sign: f32,
        context: crate::Context,
    ) -> Result<Vec<Beat>, Error> {
        let rate = track.format.sample_rate();
        // Only a 30 s edge needs a second pass for at most 13 ticks. Leave
        // two input samples for the resampler at the single-pass threshold.
        let single = track.format.ms((CHUNK - 2 * BORDER) * 20);
        let predictor = self.model.beat_model_mut();
        predictor.short_suffix =
            track.frames() > single + 2 && track.frames() <= track.format.ms(30_000);
        predictor.context = context;
        let mut stream = self.model.stream(rate)?;
        if track.format.channels() == 1 {
            stream.push(track.samples)?;
        } else {
            let mut samples = track
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[l, r]| (l + sign * r) * 0.5);
            while samples.len() > 0 {
                self.mono.clear();
                self.mono.extend(samples.by_ref().take(8192));
                stream.push(&self.mono)?;
            }
        }
        let result = stream.finish().context("extracting beats and downbeats")?;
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
    let mut i = 1;
    while i + 1 < beats.len() {
        let left = beats[i].frame - beats[i - 1].frame;
        let right = beats[i + 1].frame - beats[i].frame;
        let merged = (left + right) as f64;
        if !beats[i].downbeat && (left.max(right) as f64) < merged * 0.68 {
            // Near the start or end the supporting intervals can all be on
            // one side. Never remove a downbeat or infer a missing attack.
            let support = beats[i.saturating_sub(4)..i]
                .windows(2)
                .chain(beats[i + 1..(i + 5).min(beats.len())].windows(2))
                .filter(|p| ((p[1].frame - p[0].frame) as f64 - merged).abs() < merged * 0.12)
                .count();
            if support >= 3 {
                beats.to_mut().remove(i);
                continue;
            }
        }
        i += 1;
    }

    if let Cow::Owned(mut filtered) = beats {
        if fit_grid(&mut filtered, track) {
            *grid = filtered;
        }
        return;
    }
    if fit_grid(grid, track) || grid.len() < 16 || grid.iter().filter(|b| b.downbeat).count() < 4 {
        return;
    }

    // An irregular pickup or release can spoil a stable multi-bar fit. Keep
    // those notes at their original times and fit only from a real downbeat.
    let gap = track.format.ms(40) as u64;
    if let Some(first @ 1..=3) = grid.iter().position(|b| b.downbeat)
        && grid[first].frame - grid[first - 1].frame > gap
        && fit_grid(&mut grid[first..], track)
    {
        return;
    }
    if let Some(last) = grid.iter().rposition(|b| b.downbeat)
        && (1..=3).contains(&(grid.len() - 1 - last))
        && grid[last + 1].frame - grid[last].frame > gap
    {
        fit_grid(&mut grid[..=last], track);
    }
}

// Beat This! reports 20 ms ticks. Fit phase and tempo together, but keep
// the original timing when deviations exceed the model's timing jitter.
fn fit_grid(beats: &mut [Beat], track: TrackView<'_>) -> bool {
    if beats.len() < 8 || (beats.len() < 12 && beats.iter().filter(|b| b.downbeat).count() < 3) {
        return false;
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
            return false;
        }
        error += delta * delta;
    }
    if error > n * tick * tick {
        return false;
    }
    for (i, beat) in beats.iter_mut().enumerate() {
        let frame = fit(i).round().clamp(0.0, (track.frames() - 1) as f64);
        beat.frame = track.start + frame as u64;
    }
    true
}
