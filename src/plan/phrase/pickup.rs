use super::{Match, Pair, Pulse};
use crate::{TrackView, playback::Timeline};
use std::f32::consts::TAU;

pub(crate) struct Pickup {
    pub start: usize,
    pub samples: Vec<f32>,
}

// Borrow only a repeating low-frequency attack. A vocal or isolated bass
// note without a matching waveform on a later bar cannot seed a pickup.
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
    let len = track.format.ms(235);
    let at = (beats[j - meter].frame as usize).checked_sub(time.trim_b)?;
    let start = time.b.output_at(at).checked_sub(lead)?;
    if start + len > time.frames() {
        return None;
    }
    let attack = |index: usize| {
        let frame = beats.get(index)?.frame as usize;
        let from = frame.checked_sub(lead)?;
        (from + len <= pair.available_b).then(|| isolate(track.window(from..from + len)))
    };
    let mut samples = attack(j)?;
    let repeated = [1, 2, 4]
        .into_iter()
        .filter_map(|n| attack(j + n * meter))
        .any(|other| {
            let mut dot = 0.0;
            let mut a = 0.0;
            let mut b = 0.0;
            for (&x, y) in samples.iter().zip(other) {
                dot += x * y;
                a += x * x;
                b += y * y;
            }
            dot > 0.72 * (a * b).sqrt() && a.min(b) > a.max(b) * 0.25
        });
    if !repeated {
        return None;
    }
    for (i, x) in samples.iter_mut().enumerate() {
        let rise = (i as f32 / lead as f32).min(1.0);
        let fade = ((len - 1 - i) as f32 / (0.64 * len as f32)).min(1.0);
        *x *= 0.64 * rise * fade * fade * (3.0 - 2.0 * fade);
    }
    Some(Pickup { start, samples })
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
