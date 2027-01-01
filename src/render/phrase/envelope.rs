use crate::{Error, Format, analysis::mean_square, plan::phrase::Blend, render::gain::smooth};
use ebur128::{EbuR128, Mode};

#[derive(Clone, Copy)]
pub(super) struct Ramp {
    start: f32,
    width: f32,
}

impl Ramp {
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start: start as f32,
            width: end.saturating_sub(start).max(1) as f32,
        }
    }

    pub fn at(self, frame: usize) -> f32 {
        smooth((frame as f32 - self.start) / self.width)
    }
}

// Follow a sustained fall in foreground energy near the downbeat. A short
// consonant or breath inside the closing line must not end the whole phrase.
pub(super) fn voices(voice: &[f32], c: usize, f: Format, plan: &Blend) -> [Ramp; 2] {
    let n = plan.beats.len() - 1;
    let handover = plan.beats[n];
    let end = voice.len() / c;
    let last = plan.beats[n - 1];
    let reference = mean_square(&voice[plan.beats[n - 2] * c..handover * c]);
    let hop = f.ms(10);
    let start = last.max(handover.saturating_sub(f.ms(180)));
    let stop = end.min(handover + f.ms(220));
    let mut quiet = 0;
    let mut offset = None;
    for i in (start..stop).step_by(hop) {
        let power = mean_square(&voice[i * c..(i + hop).min(stop) * c]);
        if power < 0.10 * reference {
            quiet += 1;
            if quiet == 6 {
                offset = Some(i - 5 * hop);
            }
        } else if power > 0.22 * reference {
            quiet = 0;
            offset = None;
        }
    }
    let (release, tail) = match offset {
        Some(t) => (t.saturating_sub(f.ms(35)), t + f.ms(120)),
        None => (handover.saturating_sub(f.ms(190)), handover + f.ms(160)),
    };
    let tail = tail.min(end);
    let entry = offset.unwrap_or(handover).min(handover + f.ms(55));
    let open = (entry + f.ms(60)).min(end);
    [
        Ramp::new(release.min(tail.saturating_sub(f.ms(85))), tail),
        Ramp::new(open.saturating_sub(f.ms(125)), open),
    ]
}

// Measure the rendered sum, including cross terms. A quiet intro must not
// pull down the closing line. Correct sustained level errors, not individual hits.
pub(super) fn balance(
    a: &[f32],
    b: &[f32],
    mix: &mut [f32],
    f: Format,
    plan: &Blend,
) -> Result<(), Error> {
    let c = f.channels();
    let mut gains = Vec::with_capacity(plan.beats.len() + 4);
    gains.push((plan.beats[0], 1.0));
    let end = plan.beats.len() - 1;
    for (i, beat) in plan.beats.windows(2).enumerate() {
        let (lo, hi) = (beat[0], beat[1]);
        let range = lo * c..hi * c;
        let source = mean_square(&a[range.clone()]).max(mean_square(&b[range.clone()]));
        let approach = smooth(1.0 - (end - i - 1) as f32 / plan.bar as f32);
        let landing = plan.arrival_rms.powi(2) * approach;
        let target = source.max(landing.min(source * 1.9));
        let actual = mean_square(&mix[range]);
        let ratio = ((target + 1e-6) / (actual + 1e-6)).sqrt();
        let gain = if ratio > 1.12 {
            (ratio / 1.12).min(1.20)
        } else {
            (ratio * 1.07).clamp(0.73, 1.0)
        };
        gains.push(((lo + hi) / 2, gain));
    }
    let handover = plan.beats[end];
    gains.push((handover, 1.0));
    let mut previous = 1.0;
    for i in 1..gains.len() - 1 {
        let current = gains[i].1;
        gains[i].1 = 0.25 * previous + 0.5 * current + 0.25 * gains[i + 1].1;
        previous = current;
    }
    // Let a quieter master settle over the available handle. Measure what
    // was actually mixed, and leave the first attack and the splice at unity.
    let frames = mix.len() / c;
    let window = f.ms(400);
    if frames - handover >= f.ms(500) && handover >= window {
        let mut meter = EbuR128::new(c as u32, f.sample_rate(), Mode::M)?;
        meter.add_frames_f32(&mix[(handover - window) * c..handover * c])?;
        let before = meter.loudness_momentary()?;
        meter.add_frames_f32(&b[handover * c..(handover + window) * c])?;
        let delta = before - meter.loudness_momentary()?;
        if delta.is_finite() && delta > 0.7 {
            let gain = 10.0_f32.powf((delta as f32 - 0.7).min(2.1) / 20.0);
            gains.push((handover + f.ms(80), gain));
            gains.push((handover + (frames - handover) / 3, gain));
            gains.push((frames - 1, 1.0));
        }
    }
    for pair in gains.windows(2) {
        let [(lo, start), (hi, end)] = [pair[0], pair[1]];
        if start == 1.0 && end == 1.0 {
            continue;
        }
        let ramp = Ramp::new(lo, hi);
        for (i, frame) in mix[lo * c..hi * c].chunks_exact_mut(c).enumerate() {
            let gain = start + (end - start) * ramp.at(lo + i);
            for s in frame {
                *s *= gain;
            }
        }
    }
    Ok(())
}
