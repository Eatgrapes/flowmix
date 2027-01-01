use super::{Match, Pair, Pulse};
use crate::{TrackView, playback::Timeline};
use std::f32::consts::TAU;

pub(crate) struct Pickup {
    pub start: usize,
    pub samples: Vec<f32>,
}

// Borrow only a verified repeating low-frequency part. A single attack is
// enough for a pickup, but extending it needs a match over the whole gap.
pub(super) fn find(
    pair: &Pair<'_>,
    choice: &Match,
    meter: usize,
    time: &Timeline,
    left: &[Pulse],
    right: &[Pulse],
) -> Option<Pickup> {
    let (i, j) = (choice.left, choice.right);
    let arrival = &right[j];
    if !pair.allow_cut || choice.n < 2 * meter || arrival.attack < 0.4 || arrival.low < 0.12 {
        return None;
    }
    let power = |x: &Pulse| x.rms * x.rms * x.low;
    let existing = power(&left[i - meter]) + power(&right[j - meter]);
    if existing > power(arrival) * 0.22 {
        return None;
    }
    let track = pair.b.track;
    let beats = pair.b.info.rhythm.as_ref()?.beats();
    let lead = track.format.ms(22);
    let hit = track.format.ms(235);
    let at = (beats[j - meter].frame as usize).checked_sub(time.trim_b)?;
    let start = time.b.output_at(at).checked_sub(lead)?;
    if start + hit > time.frames() {
        return None;
    }
    let mut len = hit;
    if time.b.warp.is_none() {
        let end = beats[j].frame as usize - time.trim_b;
        let threshold = power(arrival) * 0.12;
        let filled = |&frame: &usize| {
            let a = pair.a.edge(time.extent_a() - frame - 1);
            let b = pair.b.edge(time.trim_b + frame);
            a.rms * a.rms * a.bass + b.rms * b.rms * b.bass > threshold
        };
        let stop = (start + hit..end)
            .step_by(pair.a.hop)
            .find(filled)
            .unwrap_or(end);
        len = (stop - start).max(hit);
    }
    let attack = |index: usize| {
        let frame = beats.get(index)?.frame as usize;
        let from = frame.checked_sub(lead)?;
        let available = pair.available_b.checked_sub(from)?.min(len);
        (available >= hit).then(|| isolate(track.window(from..from + available)))
    };
    let mut samples = attack(j)?;
    let mut verified = 0;
    for other in [1, 2, 4].into_iter().filter_map(|n| attack(j + n * meter)) {
        if repeats(&samples[..hit], &other[..hit]) {
            verified = hit;
            if samples.len() > hit
                && other.len() == samples.len()
                && repeats(&samples[hit..], &other[hit..])
            {
                verified = samples.len();
                break;
            }
        }
    }
    if verified == 0 {
        return None;
    }
    samples.truncate(verified);
    let release = 0.64 * hit as f32;
    for (i, x) in samples.iter_mut().enumerate() {
        let rise = (i as f32 / lead as f32).min(1.0);
        let fade = ((verified - 1 - i) as f32 / release).min(1.0);
        *x *= 0.75 * rise * fade * fade * (3.0 - 2.0 * fade);
    }
    Some(Pickup { start, samples })
}

fn repeats(samples: &[f32], other: &[f32]) -> bool {
    let (mut dot, mut a, mut b) = (0.0, 0.0, 0.0);
    for (&x, &y) in samples.iter().zip(other) {
        dot += x * y;
        a += x * x;
        b += y * y;
    }
    dot > 0.72 * (a * b).sqrt() && a.min(b) > a.max(b) * 0.25
}

fn isolate(track: TrackView<'_>) -> Vec<f32> {
    let [lo, hi] =
        [37.0, 155.0].map(|hz| 1.0 - (-TAU * hz / track.format.sample_rate() as f32).exp());
    let mut poles = [0.0; 3];
    let mut sub = 0.0;
    let channels = track.format.channels();
    let source = track.drums.unwrap_or(track.samples);
    source
        .chunks_exact(channels)
        .map(|frame| {
            let mut mid = (frame[0] + frame[channels - 1]) * 0.5;
            for state in &mut poles {
                *state += hi * (mid - *state);
                mid = *state;
            }
            sub += lo * (mid - sub);
            mid - sub
        })
        .collect()
}
