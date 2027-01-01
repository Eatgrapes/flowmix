mod spatial;

use super::{gain::smooth, stems::limit_transients};
use crate::{Context, Format, analysis::mean_square, plan::phrase::Blend};
use std::f32::consts::TAU;

#[derive(Default)]
pub(super) struct Mixer {
    mask: Option<spatial::Mask>,
    foreground: [Vec<f32>; 2],
}

#[derive(Default)]
struct Bands {
    low: f32,
    body: f32,
}

impl Bands {
    fn sample(&mut self, x: f32, poles: [f32; 2], gains: [f32; 3]) -> f32 {
        self.low += poles[0] * (x - self.low);
        self.body += poles[1] * (x - self.body);
        gains[0] * self.low + gains[1] * (self.body - self.low) + gains[2] * (x - self.body)
    }
}

impl Mixer {
    pub fn mix(
        &mut self,
        inputs: [&[f32]; 2],
        stems: [Option<&[f32]>; 2],
        format: Format,
        plan: &Blend,
        out: &mut [f32],
        context: Context,
    ) -> bool {
        let rate = format.sample_rate();
        let c = format.channels();
        let start = plan.beats[0];
        let handover = *plan.beats.last().unwrap();
        let span = handover - start;
        let period = span as f32 / (plan.beats.len() - 1) as f32;
        if self.mask.as_ref().is_none_or(|mask| mask.rate != rate) {
            self.mask = Some(spatial::Mask::new(rate));
        }
        let mask = self.mask.as_mut().unwrap();
        let quiet_pickup = smooth((plan.gain - 1.65) / 0.90);
        for (index, (pcm, voice)) in inputs.iter().zip(&mut self.foreground).enumerate() {
            if stems[index].is_some() {
                continue;
            }
            let focus = if index == 0 { 0.60 } else { 1.0 - quiet_pickup };
            if !mask.extract(pcm, format, plan, voice, focus, context) {
                return false;
            }
        }
        let [a, b] = inputs;
        let [va, vb] = [0, 1].map(|k| stems[k].unwrap_or(&self.foreground[k]));
        let [ca, cb] = stems.map(|stem| if stem.is_some() { c } else { 1 });
        let poles = [152.0, 3700.0].map(|hz| 1.0 - (-TAU * hz / rate as f32).exp());
        let mut left = [Bands::default(), Bands::default()];
        let mut right = [Bands::default(), Bands::default()];
        let mut conflicts = plan.conflicts.iter().copied().peekable();
        let radius = format.ms(42);
        let fade = (period * 1.6).min(span as f32 * 0.38);
        let foreground_ratio = (mean_square(&vb[start * cb..handover * cb])
            / (mean_square(&b[start * c..handover * c]) + 1e-8))
            .sqrt();
        let dense = smooth((foreground_ratio - 0.22) / 0.40) * (1.0 - quiet_pickup);
        let mut presence = 0.0;
        let follow = 1.0 - (-1.0 / format.ms(40) as f32).exp();
        for (i, frame) in out.chunks_exact_mut(c).enumerate() {
            let elapsed = i.saturating_sub(start) as f32;
            let distance = handover as f32 - i as f32;
            let p = (elapsed / span as f32).min(1.0);
            let pickup = smooth(elapsed / (fade * (1.0 - 0.32 * quiet_pickup)));
            let release = smooth(distance / (0.85 * fade));
            let downbeat = 1.0 - smooth((distance - format.ms(12) as f32) / (0.43 * period));
            let lift = 1.0 + (plan.gain - 1.0) * smooth(distance / (1.65 * fade));
            let early = quiet_pickup * (1.0 - smooth((p - 0.28) / 0.42));
            let x = smooth(p);
            let bed = (0.53 * pickup + 0.47 * x).min(1.0);
            let air = (0.76 * pickup + 0.24 * x).min(1.0);
            let old_lead =
                smooth((distance - 0.93 * period) / (3.6 * period).min(0.54 * span as f32));
            let new_lead = 1.0 - smooth((distance - 0.15 * period) / (1.50 * period));
            // Suppress only recurrent, unmatched pre-beat attacks. The same
            // syncopation on both decks keeps its original envelope.
            while conflicts.peek().is_some_and(|&t| t + radius < i) {
                conflicts.next();
            }
            let duck = conflicts.peek().map_or(1.0, |&t| {
                0.58 + 0.42 * smooth(i.abs_diff(t) as f32 / radius as f32)
            });
            let level = if ca == 1 {
                va[i].abs()
            } else {
                0.5 * (va[i * ca].abs() + va[i * ca + 1].abs())
            };
            presence += follow * (level - presence);
            let space = 1.0 - (0.12 + 0.56 * dense) * (presence * 12.0).min(1.0) * old_lead;
            let old = [
                1.0 - downbeat,
                (1.0 - 0.62 * x) * release,
                (1.0 - 0.70 * air) * release,
            ];
            let new = [
                downbeat,
                bed * lift * space * duck * (1.0 + 0.75 * early),
                air * lift * duck * (1.0 + 0.95 * early),
            ];
            for ch in 0..c {
                let k = i * c + ch;
                let vocal_a = va[if ca == 1 { i } else { k }];
                let vocal_b = vb[if cb == 1 { i } else { k }];
                let old_bed = left[ch].sample(a[k] - vocal_a, poles, old);
                let new_bed = right[ch].sample(b[k] - vocal_b, poles, new);
                frame[ch] = old_bed + new_bed + old_lead * vocal_a + new_lead * vocal_b;
            }
        }
        if let Some(hit) = &plan.pickup {
            for (frame, sample) in out[hit.start * c..].chunks_exact_mut(c).zip(&hit.samples) {
                for x in frame {
                    *x += sample;
                }
            }
        }
        balance(a, b, out, c, plan);
        limit_transients(out, c, format.ms(3));
        out[..c].copy_from_slice(&a[..c]);
        let last = out.len() - c;
        out[last..].copy_from_slice(&b[last..]);
        !context.expired()
    }
}

// Follow the local masters with one shared stereo gain. Interpolate between
// beat centers so the correction neither flattens attacks nor jumps at a seam.
fn balance(a: &[f32], b: &[f32], mix: &mut [f32], c: usize, plan: &Blend) {
    let mut gains = Vec::with_capacity(plan.beats.len() + 1);
    gains.push((plan.beats[0], 1.0));
    for (i, beat) in plan.beats.windows(2).enumerate() {
        let (lo, hi) = (beat[0], beat[1]);
        let range = lo * c..hi * c;
        let p = smooth((i as f32 + 0.5) / (plan.beats.len() - 1) as f32);
        let current = mean_square(&b[range.clone()]);
        let landing = plan.arrival_rms.powi(2);
        let floor = landing * (0.48 + 0.38 * p);
        let target = mean_square(&a[range.clone()]) * (1.0 - p) + current.max(floor) * p;
        let actual = mean_square(&mix[range]);
        let headroom = 1.72 + 0.65 * smooth((p - 0.65) / 0.30);
        let gain = ((target + 1e-6) / (actual + 1e-6))
            .sqrt()
            .clamp(0.72, headroom);
        gains.push(((lo + hi) / 2, gain));
    }
    gains.push((*plan.beats.last().unwrap(), 1.0));
    for pair in gains.windows(2) {
        let [(lo, start), (hi, end)] = [pair[0], pair[1]];
        for (i, frame) in mix[lo * c..hi * c].chunks_exact_mut(c).enumerate() {
            let gain = start + (end - start) * smooth(i as f32 / (hi - lo) as f32);
            for s in frame {
                *s *= gain;
            }
        }
    }
}
