use crate::{Format, Strategy, plan::Candidate};
use std::{
    f32::consts::{FRAC_PI_2, TAU},
    ops::Range,
};

pub(super) fn smooth(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[derive(Default)]
struct Stats {
    range: Range<usize>,
    a: f64,
    b: f64,
    ab: f64,
}

impl Stats {
    fn slide(&mut self, left: &[f32], right: &[f32], next: Range<usize>) {
        let leaving = self.range.start..next.start.min(self.range.end);
        let entering = next.start.max(self.range.end)..next.end;
        for (range, sign) in [(leaving, -1.0), (entering, 1.0)] {
            let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
            for (&a, &b) in left[range.clone()].iter().zip(&right[range]) {
                let (a, b) = (f64::from(a), f64::from(b));
                aa += a * a;
                bb += b * b;
                ab += a * b;
            }
            self.a += sign * aa;
            self.b += sign * bb;
            self.ab += sign * ab;
        }
        self.range = next;
    }

    fn correction(&self, a: f32, b: f32) -> f32 {
        let (a, b) = (f64::from(a), f64::from(b));
        let power = a * a * self.a + b * b * self.b;
        if power <= 1e-8 * self.range.len() as f64 {
            return 1.0;
        }
        // Never boost a phase null. It is safer to reject a cancelled mix.
        (power / (power + 2.0 * a * b * self.ab.max(0.0))).sqrt() as f32
    }
}

#[cfg(feature = "stretch")]
pub(super) fn join(dry: &[f32], wet: &mut [f32], channels: usize, enter: bool) {
    let mut stats = Stats::default();
    stats.slide(dry, wet, 0..dry.len());
    let last = dry.len() / channels - 1;
    for (i, frame) in wet.chunks_exact_mut(channels).enumerate() {
        let t = if enter { i } else { last - i };
        let (a, b) = (FRAC_PI_2 * smooth(t as f32 / last as f32)).sin_cos();
        let gain = stats.correction(a, b);
        for (ch, sample) in frame.iter_mut().enumerate() {
            *sample = gain * (a * dry[i * channels + ch] + b * *sample);
        }
    }
}

#[derive(Clone, Copy)]
struct Envelope {
    from: usize,
    width: usize,
    switch: f32,
    low_width: f32,
    balance: f32,
    swap: bool,
}

impl Envelope {
    fn new(plan: &Candidate, format: Format, level_difference: f32) -> Self {
        let width = plan.fade.len().saturating_sub(1).max(1);
        let mut point = plan.fade.start + width / 2;
        let a = &plan.time.a;
        if let Some(warp) = &a.warp {
            point = a.output_at(warp.lead + warp.beats[warp.beats.len() / 2]);
        }
        let low_width = format.ms(360).min(width / 2).max(1) as f32;
        let switch = (point as f32).clamp(
            plan.fade.start as f32 + low_width / 2.0,
            (plan.fade.start + width) as f32 - low_width / 2.0,
        );
        let balance = if level_difference.is_finite() {
            (level_difference / 36.0).clamp(-0.20, 0.20)
        } else {
            0.0
        };
        Self {
            from: plan.fade.start,
            width,
            switch,
            low_width,
            balance,
            swap: plan.bass_swap,
        }
    }

    fn gains(&self, frame: usize, stats: &Stats) -> [f32; 4] {
        let t = frame.saturating_sub(self.from) as f32 / self.width as f32;
        if t <= 0.0 {
            return [1.0, 0.0, 0.0, 0.0];
        }
        if t >= 1.0 {
            return [0.0, 1.0, 0.0, 0.0];
        }
        let x = smooth(t + self.balance * t * (1.0 - t));
        let (b, a) = (FRAC_PI_2 * x).sin_cos();
        let correction = stats.correction(a, b);
        let (a, b) = (a * correction, b * correction);
        if !self.swap {
            return [a, b, 0.0, 0.0];
        }
        let low = smooth(0.5 + (frame as f32 - self.switch) / self.low_width);
        let (lb, la) = (FRAC_PI_2 * low).sin_cos();
        let corr = stats.correction(la, lb);
        [a, b, la * corr - a, lb * corr - b]
    }
}

pub(super) fn mix(
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    format: Format,
    plan: &Candidate,
    level_difference: f32,
) {
    let channels = format.channels();
    let frames = output.len() / channels;
    if plan.strategy == Strategy::BeatHandoff {
        // Both edge ramps are inside measured silence. Keep the pickup and
        // the entire audible decay at their original gain.
        for ((out, x), y) in output.iter_mut().zip(a).zip(b) {
            *out = x + y;
        }
        let ramp = format.ms(5);
        for i in 0..ramp {
            let gain = smooth(i as f32 / ramp as f32);
            for ch in 0..channels {
                let head = i * channels + ch;
                let tail = (frames - 1 - i) * channels + ch;
                output[head] = a[head] + gain * b[head];
                output[tail] = b[tail] + gain * a[tail];
            }
        }
        return;
    }
    let envelope = Envelope::new(plan, format, level_difference);
    let mut low_a = [0.0; 2];
    let mut low_b = [0.0; 2];
    let pole = 1.0 - (-TAU * 145.0 / format.sample_rate() as f32).exp();
    let radius = format.ms(45);
    let step = format.ms(10).min(envelope.width / 4).max(1);
    let mut gains = [1.0, 0.0, 0.0, 0.0];
    let mut stats = Stats::default();
    let mut begin = 0;
    while begin + 1 < frames {
        let mut end = (begin + step).min(frames - 1);
        for boundary in [plan.fade.start, plan.fade.end - 1] {
            if boundary > begin {
                end = end.min(boundary);
            }
        }
        if end > plan.fade.start && end < plan.fade.end - 1 {
            let range =
                end.saturating_sub(radius) * channels..(end + radius).min(frames) * channels;
            stats.slide(a, b, range);
        }
        let next = envelope.gains(end, &stats);
        let step_gain: [f32; 4] =
            std::array::from_fn(|j| (next[j] - gains[j]) / (end - begin) as f32);
        for i in begin..end {
            for ch in 0..channels {
                let j = i * channels + ch;
                let mut sample = a[j] * gains[0] + b[j] * gains[1];
                if plan.bass_swap {
                    low_a[ch] += pole * (a[j] - low_a[ch]);
                    low_b[ch] += pole * (b[j] - low_b[ch]);
                    sample += gains[2] * low_a[ch] + gains[3] * low_b[ch];
                }
                output[j] = sample;
            }
            for j in 0..4 {
                gains[j] += step_gain[j];
            }
        }
        gains = next;
        begin = end;
    }
    output[(frames - 1) * channels..].copy_from_slice(&b[(frames - 1) * channels..]);
}
