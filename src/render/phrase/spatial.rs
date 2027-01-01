use crate::{Context, Format, plan::phrase::Blend};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};

pub(super) struct Mask {
    pub format: Format,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
    band: Vec<f32>,
    samples: Vec<f32>,
    bins: Vec<Complex32>,
    scratch: Vec<Complex32>,
    mid: Vec<Complex32>,
}

fn median(mut x: [f32; 5]) -> f32 {
    for (i, j) in [(0, 1), (3, 4), (0, 3), (1, 4), (1, 2), (2, 3), (1, 2)] {
        let (a, b) = (x[i], x[j]);
        x[i] = a.min(b);
        x[j] = a.max(b);
    }
    x[2]
}

impl Mask {
    pub fn new(format: Format) -> Self {
        let rate = format.sample_rate();
        let size = (rate as usize * 36 / 1000).next_power_of_two();
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let scratch =
            vec![Complex32::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
        let band = (0..=size / 2)
            .map(|k| k as f32 * rate as f32 / size as f32)
            .take_while(|&hz| hz <= 7800.0)
            .map(|hz| {
                ((hz - 115.0) / 130.0).clamp(0.0, 1.0) * ((7800.0 - hz) / 4400.0).clamp(0.0, 1.0)
            })
            .collect();
        Self {
            format,
            forward,
            inverse,
            window: (0..size)
                .map(|i| 0.5 - 0.5 * (TAU * i as f32 / size as f32).cos())
                .collect(),
            band,
            samples: vec![0.0; size],
            bins: vec![Complex32::default(); size / 2 + 1],
            scratch,
            mid: Vec::new(),
        }
    }

    // Only the short overlap is transformed. Reuse the spectra of one side
    // for the next, and retain only bins where foreground attenuation can act.
    pub fn extract(
        &mut self,
        pcm: &[f32],
        plan: &Blend,
        out: &mut Vec<f32>,
        workspace: &mut Vec<f32>,
        focus: f32,
        context: Context,
    ) -> bool {
        let channels = self.format.channels();
        let frames = pcm.len() / channels;
        let size = self.samples.len();
        let hop = size / 4;
        let steps = frames.div_ceil(hop) + 3;
        let bins = self.band.len();
        self.mid.resize(steps * bins, Complex32::default());
        workspace.resize((steps * bins * channels).max(pcm.len()), 0.0);
        let (power, side) = workspace.split_at_mut(steps * bins);
        for step in 0..steps {
            if step % 32 == 0 && context.expired() {
                return false;
            }
            let offset = step * hop;
            let start = offset.saturating_sub(3 * hop);
            let pad = (3 * hop).saturating_sub(offset);
            let n = (size - pad).min(frames - start);
            let base = step * bins;
            for part in 0..channels {
                self.samples.fill(0.0);
                let slice = &pcm[start * channels..(start + n) * channels];
                let dst = &mut self.samples[pad..pad + n];
                if channels == 1 {
                    for ((s, &x), w) in dst.iter_mut().zip(slice).zip(&self.window[pad..]) {
                        *s = x * w;
                    }
                } else {
                    let sign = if part == 0 { 1.0 } else { -1.0 };
                    for ((s, lr), w) in dst
                        .iter_mut()
                        .zip(slice.as_chunks::<2>().0)
                        .zip(&self.window[pad..])
                    {
                        *s = (lr[0] + sign * lr[1]) * 0.5 * w;
                    }
                }
                self.forward
                    .process_with_scratch(&mut self.samples, &mut self.bins, &mut self.scratch)
                    .expect("matched forward FFT buffers");
                if part == 0 {
                    self.mid[base..base + bins].copy_from_slice(&self.bins[..bins]);
                }
                let dest = if part == 0 { &mut *power } else { &mut *side };
                for (x, bin) in dest[base..base + bins].iter_mut().zip(&self.bins) {
                    *x = bin.norm_sqr();
                }
            }
        }
        out.clear();
        out.resize(frames, 0.0);
        for t in 0..steps {
            if t % 32 == 0 && context.expired() {
                return false;
            }
            self.bins.fill(Complex32::default());
            let row = |time: usize| &power[time * bins..(time + 1) * bins];
            let p = row(t);
            let neighbors = [
                row(t.saturating_sub(2)),
                row(t.saturating_sub(1)),
                p,
                row((t + 1).min(steps - 1)),
                row((t + 2).min(steps - 1)),
            ];
            let other_bar = |direction| {
                let sample = plan.adjacent_bar(t.saturating_sub(1) * hop, direction)?;
                Some(row((sample + hop / 2) / hop + 1))
            };
            let prev_bar = other_bar(-1);
            let next_bar = other_bar(1);
            let spread = (channels == 2).then(|| &side[t * bins..(t + 1) * bins]);
            for k in 2..bins - 2 {
                let local = p[k - 1] + 2.0 * p[k] + p[k + 1];
                let center = if let Some(side) = spread {
                    let width = side[k - 1] + 2.0 * side[k] + side[k + 1];
                    let coherence = local / (local + (2.6 - 1.3 * focus) * width + 1e-10);
                    coherence * (focus + (1.0 - focus) * coherence)
                } else {
                    0.70
                };
                let horizontal = median(neighbors.map(|x| x[k]));
                let vertical = median([p[k - 2], p[k - 1], p[k], p[k + 1], p[k + 2]]);
                let harmonic = horizontal
                    / (horizontal + (0.30 - 0.12 * focus) * vertical + 0.025 * p[k] + 1e-10);
                // Energy repeated at the same bar position is evidence for
                // an accompaniment part, even if it is panned dead center.
                let repeated = match (prev_bar, next_bar) {
                    (Some(a), Some(b)) => a[k].min(b[k]),
                    (Some(x), None) | (None, Some(x)) => 0.55 * x[k],
                    _ => 0.0,
                };
                let bed = (repeated / (p[k] + 1e-10)).min(1.0);
                let mask = center * (0.18 + 0.82 * harmonic) * (1.0 - 0.32 * bed);
                let gain = self.band[k] * (mask + focus * mask * (1.0 - mask));
                self.bins[k] = self.mid[t * bins + k] * gain;
            }
            self.inverse
                .process_with_scratch(&mut self.bins, &mut self.samples, &mut self.scratch)
                .expect("matched inverse FFT buffers");
            let start = (t * hop).saturating_sub(3 * hop);
            let pad = (3 * hop).saturating_sub(t * hop);
            let scale = 1.0 / (1.5 * size as f32);
            for ((y, x), w) in out[start..]
                .iter_mut()
                .zip(&self.samples[pad..])
                .zip(&self.window[pad..])
            {
                *y += x * w * scale;
            }
        }
        true
    }
}
