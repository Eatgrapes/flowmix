use crate::{
    Error, Format, Strategy,
    analysis::mean_square,
    plan::{Candidate, Layer, Pair},
};
use ebur128::{EbuR128, Mode};

pub(super) fn points(score: f32) -> f32 {
    (100.0 * score / 1.15).clamp(0.0, 100.0)
}

fn peak(format: Format, before: &[f32], audio: &[f32], after: &[f32]) -> Result<f32, Error> {
    let channels = format.channels() as u32;
    let mut meter = EbuR128::new(channels, format.sample_rate(), Mode::TRUE_PEAK)?;
    // Seed the FIR with A, then use B to drain the last interpolated samples.
    let delay = match format.sample_rate() {
        ..96_000 => 6,
        96_000..192_000 => 12,
        _ => 0,
    } * format.channels();
    meter.seed_frames_f32(&before[before.len().saturating_sub(2 * delay)..])?;
    meter.add_frames_f32(audio)?;
    let n = after.len().min(delay);
    meter.add_frames_f32(&after[..n])?;
    if n < delay {
        meter.add_frames_f32(&[0.0; 24][..delay - n])?;
    }
    let mut peak = 0.0f32;
    for ch in 0..channels {
        peak = peak.max(meter.true_peak(ch)? as f32);
    }
    Ok(peak)
}

pub(super) fn control_peak(
    format: Format,
    before: &[f32],
    audio: &mut [f32],
    after: &[f32],
) -> Result<Option<f32>, Error> {
    if !audio.iter().all(|x| x.is_finite()) {
        return Ok(None);
    }
    let initial = peak(format, before, audio, after)?;
    if initial <= 0.999 {
        return Ok(Some(initial));
    }
    if initial > 1.45 {
        return Ok(None);
    }
    let channels = format.channels();
    let n = audio.len() / channels;
    let ramp = format.ms(20).min(n / 3).max(1);
    let correction = 0.985 / initial - 1.0;
    for (i, frame) in audio.chunks_exact_mut(channels).enumerate() {
        let t = (i.min(n - i - 1) as f32 / ramp as f32).min(1.0);
        let gain = 1.0 + correction * t;
        for x in frame {
            *x *= gain;
        }
    }
    let final_peak = peak(format, before, audio, after)?;
    Ok((final_peak <= 1.0).then_some(final_peak))
}

fn difference_db(x: f32, y: f32) -> f32 {
    (10.0 * ((x + 1e-8) / (y + 1e-8)).log10()).abs()
}

pub(super) struct Reference {
    jump: f32,
    click: f32,
    seamless: bool,
}

impl Reference {
    pub fn new(pair: &Pair<'_>) -> Self {
        let format = pair.a.track.format;
        let channels = format.channels();
        let a = pair.a.track.samples;
        let b = pair.b.track.samples;
        let width = format.ms(30) * channels;
        let rms_a = mean_square(&a[a.len().saturating_sub(width)..]);
        let rms_b = mean_square(&b[..width.min(b.len())]);
        let jump = difference_db(rms_a, rms_b).min(24.0);
        let edge = a[a.len() - channels..]
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        Self {
            jump,
            click: (edge / ((rms_a + rms_b).sqrt() + 1e-4)).min(3.0),
            seamless: edge < 0.002
                && jump < 1.5
                && pair.a.info.quiet_frames + pair.b.info.quiet_frames == 0,
        }
    }

    pub fn can_beat(&self, plan: &Candidate, best: f32) -> bool {
        // Both measured costs are nonnegative, so even a perfect render has a ceiling.
        self.score(plan, 0.0, 0.0) > best
    }

    fn score(&self, plan: &Candidate, worst: f32, penalty: f32) -> f32 {
        let continuity = if self.seamless
            && !matches!(
                plan.strategy,
                Strategy::BeatMatch | Strategy::StemBlend | Strategy::AutoMix
            ) {
            0.43
        } else {
            0.0
        };
        plan.benefit + 0.035 * self.click + (self.jump - worst).clamp(-12.0, 12.0) * 0.008
            - penalty
            - continuity
    }

    pub fn evaluate(&self, pair: &Pair<'_>, plan: &Candidate, audio: &[f32]) -> f32 {
        let format = pair.a.track.format;
        let channels = format.channels();
        let width = format.ms(30) * channels;
        let mut penalty = 0.0f32;
        let mut prior: Option<(f32, f32, f32)> = None;
        let mut worst = 0.0f32;
        let mut gaps = 0usize;
        let mut active = 0usize;
        for (i, chunk) in audio.chunks(width).enumerate() {
            let energy = mean_square(chunk);
            let frame = (i * width + chunk.len() / 2) / channels;
            let frame = frame.min(plan.time.frames() - 1);
            if let (Some(x), Some(y)) = (plan.time.a.position(frame), plan.time.b.position(frame)) {
                let energy_at = |pcm: &[f32], source: usize| {
                    let start =
                        (source * channels).saturating_sub(chunk.len() / 2 / channels * channels);
                    mean_square(&pcm[start..(start + chunk.len()).min(pcm.len())])
                };
                let pa = energy_at(
                    pair.a.track.samples,
                    pair.a.track.frames() - plan.time.extent_a() + x,
                );
                let pb = energy_at(pair.b.track.samples, plan.time.trim_b + y);
                let quiet = pa.min(pb);
                let target_b = match &plan.layer {
                    Layer::Stems(layer) => pb * layer.gain.max(1.0).powi(2),
                    Layer::Phrase(layer) => pb * layer.gain.max(1.0).powi(2),
                    _ => pb,
                };
                let loud = pa.max(target_b);
                if let Some((last, prev_a, prev_b)) = prior
                    && energy.max(last) > 1e-6
                {
                    let original = difference_db(pa, prev_a).max(difference_db(pb, prev_b));
                    let excess = difference_db(last, energy) - original;
                    worst = worst.max(excess.min(24.0));
                }
                prior = Some((energy, pa, pb));
                if quiet > 1e-6 {
                    active += 1;
                    if energy < quiet * 0.12 {
                        gaps += 1;
                    }
                    if energy > loud * 3.5 {
                        penalty += 0.015;
                    }
                }
            }
        }
        if active > 0 {
            penalty += 1.5 * gaps as f32 / active as f32;
        }
        if let Layer::Phrase(blend) = &plan.layer {
            let beats = &blend.beats;
            let end = beats.len() - 1;
            let at = beats[end] * channels;
            let last = &audio[beats[end - 1] * channels..at];
            let arrival = audio[at..]
                .get(..last.len())
                .map_or(blend.arrival_rms.powi(2), mean_square);
            let step = difference_db(mean_square(last), arrival);
            penalty += (step - 2.0).clamp(0.0, 12.0) * 0.018;
        }
        self.score(plan, worst, penalty)
    }
}
