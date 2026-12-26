use super::Block;
use crate::{Beat, TrackView};

#[derive(Debug, Clone)]
pub struct Rhythm {
    pub(crate) beats: Vec<Beat>,
    pub(crate) bpm: f32,
    pub(crate) confidence: f32,
    pub(crate) meter: Option<usize>,
}

impl Rhythm {
    /// Absolute source frames. Detected local tempo is never rounded to integer BPM.
    pub fn beats(&self) -> &[Beat] {
        &self.beats
    }
    pub fn bpm(&self) -> f32 {
        self.bpm
    }
    /// Grid regularity in 0..=1, not a probability of perceptual correctness.
    pub fn confidence(&self) -> f32 {
        self.confidence
    }
    pub fn beats_per_bar(&self) -> Option<usize> {
        self.meter
    }

    pub(super) fn supplied(track: TrackView<'_>, grid: &[Beat]) -> Option<Self> {
        let first = grid.partition_point(|b| b.frame < track.start);
        let last = grid.partition_point(|b| b.frame <= track.end());
        let beats = &grid[first..last];
        if beats.len() < 3 {
            return None;
        }
        let mut intervals: Vec<_> = beats
            .windows(2)
            .map(|p| (p[1].frame - p[0].frame) as f64)
            .collect();
        let middle = intervals.len() / 2;
        let period = *intervals.select_nth_unstable_by(middle, f64::total_cmp).1;
        let bpm = 60.0 * track.format.sample_rate() as f64 / period;
        if !(35.0..=260.0).contains(&bpm) {
            return None;
        }
        let deviation = intervals
            .iter()
            .map(|x| ((x / period - 1.0).abs()).min(0.25))
            .sum::<f64>()
            / intervals.len() as f64;
        let mut down = beats
            .iter()
            .enumerate()
            .filter(|(_, b)| b.downbeat)
            .map(|(i, _)| i);
        let meter = down.next().zip(down.next()).and_then(|(a, b)| {
            let step = b - a;
            ((2..=12).contains(&step) && down.all(|i| (i - a).is_multiple_of(step))).then_some(step)
        });
        Some(Self {
            beats: beats.to_vec(),
            bpm: bpm as f32,
            confidence: (1.0 - 8.0 * deviation).clamp(0.0, 1.0) as f32,
            meter,
        })
    }
}

pub(super) fn detect(track: TrackView<'_>, blocks: &[Block], hop: usize) -> Option<Rhythm> {
    if blocks.len() < 150 {
        return None;
    }
    let fps = track.format.sample_rate() as f32 / hop as f32;
    let max = blocks.iter().map(|b| b.rms).fold(0.0, f32::max);
    let mut envelope = vec![0.0; blocks.len()];
    let mut events = Vec::new();
    for (i, triple) in blocks.windows(3).enumerate() {
        let b = triple[1];
        let onset = b.onset;
        if onset < 0.22
            || onset < triple[0].onset
            || onset <= triple[2].onset
            || b.rms < (max * 0.028).max(1e-5)
        {
            continue;
        }
        let weight = onset * (b.rms / max).sqrt() * (1.0 + b.bass * 0.5);
        envelope[i] += weight * 0.5;
        envelope[i + 1] += weight;
        envelope[i + 2] += weight * 0.5;
        events.push((i + 1, weight));
    }
    if events.len() < 4 {
        return None;
    }
    let energy = envelope.iter().map(|v| v * v).sum::<f32>();
    if energy < 1e-6 {
        return None;
    }
    let min_lag = (60.0 * fps / 195.0).floor() as usize;
    let max_lag = ((60.0 * fps / 63.0).ceil() as usize).min(blocks.len() / 3);
    let correlation = |lag: usize| -> f32 {
        if lag >= envelope.len() {
            return 0.0;
        }
        let dot = envelope
            .iter()
            .zip(&envelope[lag..])
            .map(|(a, b)| a * b)
            .sum::<f32>();
        dot / energy
    };
    let mut best_score = 0.0;
    let mut lag = 0;
    for n in min_lag..=max_lag {
        let pace = 60.0 * fps / n as f32;
        let preference = 1.0 - 0.2 * (pace / 118.0).log2().abs();
        let score = (correlation(n) + 0.3 * correlation(n * 2)) * preference;
        if score > best_score {
            best_score = score;
            lag = n;
        }
    }
    if best_score < 0.24 {
        return None;
    }
    let mut phase_strength = vec![0.0; lag];
    for (i, &v) in envelope.iter().enumerate() {
        phase_strength[i % lag] += v;
    }
    let mut phase = phase_strength
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?
        .0 as f64;
    let mut period = lag as f64;
    // A fractional period avoids accumulating one hop of drift per bar.
    let mut matched = Vec::new();
    for radius in [0.18, 0.085, 0.06] {
        matched.clear();
        for &(i, weight) in &events {
            let beat = ((i as f64 - phase) / period).round();
            if (i as f64 - phase - beat * period).abs() <= period * radius {
                matched.push((beat, i as f64, f64::from(weight)));
            }
        }
        if matched.len() < 4 {
            return None;
        }
        let sum = matched.iter().map(|x| x.2).sum::<f64>();
        let avg_x = matched.iter().map(|x| x.0 * x.2).sum::<f64>() / sum;
        let avg_y = matched.iter().map(|x| x.1 * x.2).sum::<f64>() / sum;
        let mut cov = 0.0;
        let mut var = 0.0;
        for &(x, y, w) in &matched {
            cov += w * (x - avg_x) * (y - avg_y);
            var += w * (x - avg_x).powi(2);
        }
        if var <= 1e-6 {
            return None;
        }
        period = cov / var;
        phase = avg_y - period * avg_x;
    }
    if !(min_lag as f64 - 1.0..=max_lag as f64 + 1.0).contains(&period) {
        return None;
    }
    let covered = (matched.len() as f64 * period / blocks.len() as f64).min(1.0);
    let residual = matched
        .iter()
        .map(|(x, y, _)| (y - phase - period * x).abs())
        .sum::<f64>()
        / matched.len() as f64;
    let confidence = (covered * (1.0 - residual / (0.1 * period)).clamp(0.0, 1.0)).sqrt() as f32
        * (best_score / 0.65).min(1.0);
    if confidence < 0.4 {
        return None;
    }
    // An onset is measured over a hop, not at its left edge. Snap a periodic
    // fit touching both ends as a whole instead of shortening its first beat.
    phase = (phase + 0.5).rem_euclid(period);
    if phase > period - 2.0 {
        phase -= period;
    }
    let extent = track.frames() as f64 / hop as f64;
    let beat_count = ((extent - phase) / period).round();
    if phase.abs() <= 1.5 && (beat_count * period - extent).abs() <= 1.5 {
        phase = 0.0;
        period = extent / beat_count;
    }
    let mut beats = Vec::new();
    let mut index = 0;
    while phase + index as f64 * period <= extent + 1.5 {
        let frame = (phase + index as f64 * period) * hop as f64;
        let frame = frame.round().clamp(0.0, track.frames() as f64) as u64;
        beats.push(Beat {
            frame: track.start + frame,
            downbeat: false,
        });
        index += 1;
    }
    let meter = accents(&mut beats, track.start, hop, blocks);
    Some(Rhythm {
        bpm: 60.0 * fps / period as f32,
        confidence,
        beats,
        meter,
    })
}

fn accents(beats: &mut [Beat], start: u64, hop: usize, blocks: &[Block]) -> Option<usize> {
    let mut best = (0.0, 0, 0);
    for meter in [3, 4] {
        if beats.len() < meter * 3 {
            continue;
        }
        let mut groups = [0.0; 4];
        let mut counts = [0; 4];
        for (i, beat) in beats.iter().enumerate() {
            let idx = (beat.frame - start) as usize / hop;
            // A synthetic grid endpoint is useful for alignment, not accent evidence.
            if idx + 2 >= blocks.len() {
                continue;
            }
            let energy = blocks[idx.saturating_sub(2)..(idx + 5).min(blocks.len())]
                .iter()
                .map(|b| b.rms * (1.0 + b.bass))
                .fold(0.0, f32::max);
            groups[i % meter] += energy;
            counts[i % meter] += 1;
        }
        if counts[..meter].iter().any(|&n| n < 3) {
            continue;
        }
        for i in 0..meter {
            groups[i] /= counts[i] as f32;
        }
        let mean = groups[..meter].iter().sum::<f32>() / meter as f32;
        for (i, &value) in groups[..meter].iter().enumerate() {
            let score = value / mean.max(1e-8) - 1.0;
            if score > best.0 {
                best = (score, meter, i);
            }
        }
    }
    if best.0 < 0.12 {
        return None;
    }
    for beat in beats.iter_mut().skip(best.2).step_by(best.1) {
        beat.downbeat = true;
    }
    Some(best.1)
}
