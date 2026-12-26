use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};

use super::Block;
use crate::Format;

#[derive(Clone, Copy)]
struct Band {
    hz: f32,
    pitch: usize,
    fraction: f32,
}

/// The plan, window, frequency projection and FFT workspaces are reused for
/// every analysis hop and across songs with the same sample rate.
pub(super) struct Spectrum {
    pub rate: u32,
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    time: Vec<f32>,
    bins: Vec<Complex32>,
    scratch: Vec<Complex32>,
    bands: Vec<Band>,
    previous: Vec<f32>,
}

impl Spectrum {
    pub fn new(format: Format) -> Self {
        let rate = format.sample_rate();
        let n = ((rate as usize * 36) / 1000).next_power_of_two();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n);
        let window = (0..n)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / n as f32).cos())
            .collect();
        let bands: Vec<_> = (0..=n / 2)
            .map(|bin| {
                let hz = bin as f32 * rate as f32 / n as f32;
                let note = 69.0 + 12.0 * (hz.max(20.0) / 440.0).log2();
                Band {
                    hz,
                    pitch: (note.floor() as i32).rem_euclid(12) as usize,
                    fraction: note - note.floor(),
                }
            })
            .take_while(|band| band.hz <= 8000.0)
            .collect();
        Self {
            rate,
            window,
            time: fft.make_input_vec(),
            bins: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            previous: vec![0.0; bands.len()],
            fft,
            bands,
        }
    }

    pub fn reset(&mut self) {
        self.previous.fill(0.0);
    }

    pub fn measure(&mut self, mono: &[f32], center: usize, block: &mut Block) {
        let half = self.time.len() / 2;
        let begin = center.saturating_sub(half);
        let padding = half.saturating_sub(center);
        let count = (self.time.len() - padding).min(mono.len() - begin);
        self.time[..padding].fill(0.0);
        self.time[padding + count..].fill(0.0);
        for ((out, input), weight) in self.time[padding..padding + count]
            .iter_mut()
            .zip(&mono[begin..begin + count])
            .zip(&self.window[padding..])
        {
            *out = input * weight;
        }
        self.fft
            .process_with_scratch(&mut self.time, &mut self.bins, &mut self.scratch)
            .expect("FFT buffers are sized by the same plan");

        let mut flux = 0.0;
        let mut magnitude = 0.0;
        let mut total = 0.0;
        let mut low = 0.0;
        let mut mid = 0.0;
        let mut presence = 0.0;
        let mut tonal = 0.0;
        let mut partials = [0.0; 3];
        for i in 1..self.bands.len() {
            let band = self.bands[i];
            let power = self.bins[i].norm_sqr();
            let amp = power.sqrt();
            flux += (amp - self.previous[i]).max(0.0);
            self.previous[i] = amp;
            magnitude += amp;
            total += power;
            if band.hz <= 155.0 {
                low += power;
            } else if band.hz < 3800.0 {
                mid += power;
                if band.hz > 850.0 {
                    presence += power;
                }
            }
            if (80.0..=3000.0).contains(&band.hz)
                && i + 1 < self.bins.len()
                && power > self.bins[i - 1].norm_sqr()
                && power >= self.bins[i + 1].norm_sqr()
            {
                if band.hz > 155.0 && power > partials[2] {
                    let mut value = power;
                    for peak in &mut partials {
                        if value > *peak {
                            std::mem::swap(peak, &mut value);
                        }
                    }
                }
                // Interpolate the peak rather than quantizing a low note to one FFT bin.
                let left = self.bins[i - 1].norm();
                let right = self.bins[i + 1].norm();
                let offset = (right - left) / (2.0 * (2.0 * amp - left - right).max(1e-12));
                let pitch = band.pitch as f32
                    + band.fraction
                    + (12.0 / std::f32::consts::LN_2) * offset / i as f32;
                let index = (pitch.floor() as i32).rem_euclid(12) as usize;
                let f = pitch - pitch.floor();
                block.chroma[index] += amp * (1.0 - f);
                block.chroma[(index + 1) % 12] += amp * f;
                tonal += amp;
            }
        }
        let inv = 1.0 / (total + 1e-12);
        block.bass = low * inv;
        block.flux = flux / (magnitude + 1e-9);
        if tonal > 1e-7 {
            let norm = 1.0 / tonal;
            for note in &mut block.chroma {
                *note *= norm;
            }
            let concentration = block.chroma.iter().map(|v| v * v).sum::<f32>();
            block.tonality = ((concentration - 0.105) * 4.0).clamp(0.0, 1.0);
        }
        // A conservative foreground proxy: sustained midrange + several
        // partials, without the full-band burst of a drum attack.
        let density = (partials[2] / (mid + 1e-12) * 80.0).min(1.0);
        let formant = (presence * inv * 18.0).clamp(0.0, 1.0);
        let harmonic = (tonal / (magnitude + 1e-9) * 2.4).clamp(0.0, 1.0);
        block.voice = (mid * inv * 1.35).min(1.0)
            * density
            * formant
            * harmonic
            * (1.0 - block.flux).max(0.0);
    }
}
