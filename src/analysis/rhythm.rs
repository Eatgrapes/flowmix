mod accents;
mod pulse;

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

pub(super) fn detect(
    track: TrackView<'_>,
    blocks: &[Block],
    hop: usize,
    side: crate::Boundary,
) -> Option<Rhythm> {
    let fps = track.format.sample_rate() as f64 / hop as f64;
    let mut grid = pulse::track(blocks, fps, side)?;
    for position in &mut grid.positions {
        *position *= hop as f64;
    }
    // Refine before clipping. A spectral peak just before frame zero can
    // otherwise shift the first interval twice and invalidate the tempo ramp.
    refine(track, &mut grid.positions);
    let tolerance = track.format.ms(4) as f64;
    let end = track.frames() as f64;
    let mut beats: Vec<_> = grid
        .positions
        .into_iter()
        .filter(|&pos| pos >= -tolerance && pos <= end + tolerance)
        .map(|pos| Beat {
            frame: track.start + pos.round().clamp(0.0, end) as u64,
            downbeat: false,
        })
        .collect();
    let meter = accents::detect(&mut beats, track.start, hop, blocks, side);
    Some(Rhythm {
        bpm: (60.0 * fps / grid.period) as f32,
        confidence: grid.confidence,
        beats,
        meter,
    })
}

// Spectral peaks can precede the actual drum by half a window. Vote with
// short-time waveform attacks, keeping offsets coherent across nearby beats.
fn refine(track: TrackView<'_>, beats: &mut [f64]) {
    const R: usize = 22;
    const SIDE: usize = 4;
    let step = track.format.ms(1);
    let channels = track.format.channels();
    let mut hits = Vec::with_capacity(beats.len());
    let mut peak = 0.0f32;
    for (i, beat) in beats.iter().enumerate() {
        let center = beat.round() as usize;
        let radius = (R + SIDE) * step;
        if center < radius || center + radius > track.frames() {
            continue;
        }
        let window = &track.samples[(center - radius) * channels..(center + radius) * channels];
        let mut energy = [0.0; 2 * (R + SIDE) + 1];
        for (j, part) in window.chunks_exact(step * channels).enumerate() {
            let power = part
                .iter()
                .zip(&part[channels..])
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>();
            energy[j + 1] = energy[j] + power;
        }
        let mut hit = (0, 0.0f32);
        for j in 0..=2 * R {
            let after = (energy[j + 2 * SIDE] - energy[j + SIDE]).sqrt();
            let before = (energy[j + SIDE] - energy[j]).sqrt();
            let strength =
                (after - before) * (1.0 - 0.35 * (j.abs_diff(R) as f32 / R as f32).powi(2));
            if strength > hit.1 {
                hit = (j, strength);
            }
        }
        peak = peak.max(hit.1);
        hits.push((i, hit.0, hit.1));
    }
    if peak < 1e-5 {
        return;
    }
    let mut shift = 0.0f32;
    for (i, beat) in beats.iter_mut().enumerate() {
        let mut votes = [0.0; 2 * R + 1];
        let mut total = 0.0;
        let begin = hits.partition_point(|&(j, _, _)| j + 24 < i);
        for &(j, x, w) in &hits[begin..] {
            let distance = i.abs_diff(j);
            if distance > 24 {
                break;
            }
            let weight = (w / (peak * 0.25)).min(1.0) * (1.0 - distance as f32 / 32.0);
            votes[x] += weight;
            total += weight;
        }
        let mut best = (0.0, 0.0);
        for (k, cluster) in votes.windows(5).enumerate() {
            let sum = cluster.iter().sum::<f32>();
            if sum > best.0 {
                let moment = cluster
                    .iter()
                    .enumerate()
                    .map(|(j, x)| x * (k + j) as f32)
                    .sum::<f32>();
                best = (sum, moment / sum - R as f32);
            }
        }
        let target = if best.0 >= 3.0f32.max(0.36 * total) {
            best.1
        } else {
            0.0
        };
        shift += if i == 0 {
            target
        } else {
            0.25 * (target - shift)
        };
        *beat += f64::from(shift) * step as f64;
    }
}
