use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{f32::consts::TAU, ops::Range, sync::Arc};

const FFT: usize = 4096;
pub(super) const HOP: usize = 1024;
pub(super) const BINS: usize = 1024;
pub(super) const STEPS: usize = 512;

pub(super) struct Transform {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
    samples: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    phases: Vec<Complex32>,
}

impl Transform {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(FFT);
        let inverse = planner.plan_fft_inverse(FFT);
        let window = (0..FFT)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / FFT as f32).cos())
            .collect();
        let scratch =
            vec![Complex32::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
        Self {
            forward,
            inverse,
            window,
            samples: vec![0.0; FFT],
            spectrum: vec![Complex32::default(); FFT / 2 + 1],
            scratch,
            phases: Vec::new(),
        }
    }

    pub fn analyze(
        &mut self,
        pcm: &[f32],
        channels: usize,
        origin: isize,
        reuse: usize,
        magnitudes: &mut [f32],
    ) {
        let frames = pcm.len() / channels;
        self.phases
            .resize(channels * STEPS * BINS, Complex32::default());
        for c in 0..channels {
            let start = c * STEPS * BINS;
            let end = start + STEPS * BINS;
            let overlap = end - reuse * BINS..end;
            magnitudes.copy_within(overlap.clone(), start);
            self.phases.copy_within(overlap, start);
            for t in reuse..STEPS {
                let pos = (origin + t as isize) * HOP as isize;
                let offset = (c * STEPS + t) * BINS;
                let mags = &mut magnitudes[offset..offset + BINS];
                if pos + FFT as isize <= 0 || pos >= frames as isize {
                    mags.fill(0.0);
                    self.phases[offset..offset + BINS].fill(Complex32::default());
                    continue;
                }
                for (i, sample) in self.samples.iter_mut().enumerate() {
                    let frame = (pos + i as isize) as usize;
                    *sample = if frame < frames {
                        pcm[frame * channels + c] * self.window[i]
                    } else {
                        0.0
                    };
                }
                self.forward
                    .process_with_scratch(&mut self.samples, &mut self.spectrum, &mut self.scratch)
                    .expect("forward FFT buffers match the plan");
                self.phases[offset..offset + BINS].copy_from_slice(&self.spectrum[..BINS]);
                for (dst, bin) in mags.iter_mut().zip(&self.spectrum) {
                    *dst = bin.norm();
                }
            }
        }
        if channels == 1 {
            magnitudes.copy_within(..STEPS * BINS, STEPS * BINS);
        }
    }

    pub fn synthesize(
        &mut self,
        mask: &[f32],
        channels: usize,
        origin: isize,
        steps: Range<usize>,
        output: &mut [f32],
    ) {
        let frames = output.len() / channels;
        for c in 0..channels {
            for t in steps.clone() {
                let offset = (c * STEPS + t) * BINS;
                self.spectrum[BINS..].fill(Complex32::default());
                for (i, bin) in self.spectrum[..BINS].iter_mut().enumerate() {
                    let mut gain = mask[offset + i];
                    if channels == 1 {
                        gain = 0.5 * (gain + mask[STEPS * BINS + offset + i]);
                    }
                    *bin = self.phases[offset + i] * gain;
                }
                self.inverse
                    .process_with_scratch(&mut self.spectrum, &mut self.samples, &mut self.scratch)
                    .expect("inverse FFT buffers match the plan");
                let pos = (origin + t as isize) * HOP as isize;
                for (i, &sample) in self.samples.iter().enumerate() {
                    let frame = (pos + i as isize) as usize;
                    // Four periodic Hann windows have a squared sum of 1.5.
                    if frame < frames {
                        output[frame * channels + c] +=
                            sample * self.window[i] / (1.5 * FFT as f32);
                    }
                }
            }
        }
    }
}
