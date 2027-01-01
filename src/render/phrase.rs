mod envelope;
mod spatial;

use super::{gain::smooth, stems::limit_transients};
use crate::{Context, Error, Format, analysis::mean_square, plan::phrase::Blend};
use envelope::Ramp;
use std::f32::consts::{PI, SQRT_2, TAU};

#[derive(Default)]
pub(super) struct Mixer {
    mask: Option<spatial::Mask>,
    foreground: [Vec<f32>; 2],
    workspace: Vec<f32>,
}

// A two-pole Butterworth in both directions keeps kick timing intact. The
// complementary high band is the original signal minus the filtered signal.
fn bass(pcm: &[f32], voice: &[f32], format: Format, out: &mut [f32]) {
    let c = format.channels();
    let vc = if pcm.len() == voice.len() { c } else { 1 };
    let g = (PI * 155.0 / format.sample_rate() as f32).tan();
    let a = (1.0 + g * (g + SQRT_2)).recip();
    let b = g * a;
    let filter = |[band, low]: &mut [f32; 2], x: f32| {
        let v = a * *band + b * (x - *low);
        let y = *low + g * v;
        *band = 2.0 * v - *band;
        *low = 2.0 * y - *low;
        y
    };
    let mut states = [[0.0; 2]; 2];
    for (i, frame) in out.chunks_exact_mut(c).enumerate() {
        for ch in 0..c {
            let k = i * c + ch;
            let v = voice[if vc == 1 { i } else { k }];
            frame[ch] = filter(&mut states[ch], pcm[k] - v);
        }
    }
    let mut states = [[0.0; 2]; 2];
    for frame in out.rchunks_exact_mut(c) {
        for ch in 0..c {
            frame[ch] = filter(&mut states[ch], frame[ch]);
        }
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
    ) -> Result<bool, Error> {
        let rate = format.sample_rate();
        let c = format.channels();
        let start = plan.beats[0];
        let handover = *plan.beats.last().unwrap();
        let span = handover - start;
        let period = span as f32 / (plan.beats.len() - 1) as f32;
        if self.mask.as_ref().is_none_or(|mask| mask.format != format) {
            self.mask = Some(spatial::Mask::new(format));
        }
        let mask = self.mask.as_mut().unwrap();
        let quiet_pickup = smooth((plan.gain - 1.65) / 0.90);
        for (index, (pcm, voice)) in inputs.iter().zip(&mut self.foreground).enumerate() {
            if stems[index].is_some() {
                continue;
            }
            let focus = if index == 0 { 0.60 } else { 1.0 - quiet_pickup };
            if !mask.extract(pcm, plan, voice, &mut self.workspace, focus, context) {
                return Ok(false);
            }
        }
        let [a, b] = inputs;
        let [va, vb] = [0, 1].map(|k| stems[k].unwrap_or(&self.foreground[k]));
        let [ca, cb] = stems.map(|stem| if stem.is_some() { c } else { 1 });
        // The spectra are no longer needed. Reuse their storage for the low band.
        self.workspace.resize(out.len(), 0.0);
        let bass_b = &mut self.workspace;
        bass(a, va, format, out);
        bass(b, vb, format, bass_b);
        let [close, open] = envelope::voices(va, ca, format, plan);
        let pole = 1.0 - (-TAU * 3700.0 / rate as f32).exp();
        let mut body = [[0.0; 2]; 2];
        let mut conflicts = plan.conflicts.iter().copied().peekable();
        let radius = format.ms(42);
        let fade = (period * 1.6).min(span as f32 * 0.38);
        let foreground_ratio = (mean_square(&vb[start * cb..handover * cb])
            / (mean_square(&b[start * c..handover * c]) + 1e-8))
            .sqrt();
        let dense = smooth((foreground_ratio - 0.28) / 0.34) * (1.0 - 0.90 * quiet_pickup);
        let preview = if stems[1].is_some() { 0.0 } else { 1.0 - dense };
        let early_bass = plan.bass_at < handover;
        let swap = Ramp::new(
            plan.bass_at.saturating_sub((0.36 * period) as usize),
            plan.bass_at.saturating_sub(format.ms(8)).max(format.ms(35)),
        );
        let release = Ramp::new(handover.saturating_sub((0.42 * period) as usize), handover);
        let mut presence = 0.0;
        let reference = mean_square(&va[start * ca..handover * ca]).sqrt().max(1e-5);
        let follow = 1.0 - (-1.0 / format.ms(40) as f32).exp();
        for (i, frame) in out.chunks_exact_mut(c).enumerate() {
            let elapsed = i.saturating_sub(start) as f32;
            let distance = handover as f32 - i as f32;
            let x = smooth(elapsed / span as f32);
            let pickup = smooth(elapsed / (fade * (1.0 - 0.32 * quiet_pickup)));
            let low = swap.at(i);
            let drive = if early_bass { low } else { 0.0 };
            let lift = 1.0 + (plan.gain - 1.0) * smooth(distance / (1.35 * fade));
            let bed = (0.78 * pickup + 0.22 * x).max(0.80 * drive);
            let air = (0.86 * pickup + 0.14 * x).max(drive);
            let old_lead = 1.0 - close.at(i);
            let entry = open.at(i);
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
            let space =
                1.0 - 0.46 * dense * (presence / reference).min(1.0) * old_lead * (1.0 - entry);
            let tail = 1.0 - release.at(i);
            let old_mid = (1.0 - 0.19 * x - 0.43 * drive) * tail;
            let old_high = (1.0 - 0.26 * x - 0.40 * drive) * tail;
            let new_mid = bed * lift * space * duck;
            let new_high = air * lift * duck;
            let new_lead = entry + (1.0 - entry) * preview * new_mid;
            let new_low = low * lift.clamp(0.8, 1.12);
            for ch in 0..c {
                let k = i * c + ch;
                let vocal_a = va[if ca == 1 { i } else { k }];
                let vocal_b = vb[if cb == 1 { i } else { k }];
                let left = a[k] - vocal_a;
                let right = b[k] - vocal_b;
                body[0][ch] += pole * (left - body[0][ch]);
                body[1][ch] += pole * (right - body[1][ch]);
                let old_bed = old_mid * left
                    + (1.0 - low - old_mid) * frame[ch]
                    + (old_high - old_mid) * (left - body[0][ch]);
                let new_bed = new_mid * right
                    + (new_low - new_mid) * bass_b[k]
                    + (new_high - new_mid) * (right - body[1][ch]);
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
        envelope::balance(a, b, out, format, plan)?;
        limit_transients(out, c, format.ms(3));
        out[..c].copy_from_slice(&a[..c]);
        let last = out.len() - c;
        out[last..].copy_from_slice(&b[last..]);
        Ok(!context.expired())
    }
}
