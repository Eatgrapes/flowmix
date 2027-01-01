use super::Block;
use crate::Boundary;

pub(super) struct Grid {
    pub positions: Vec<f64>,
    pub period: f64,
    pub confidence: f32,
}

fn novelty(raw: &[f32], floor: f32) -> Vec<f32> {
    let mut curve = vec![0.0; raw.len()];
    for (i, &x) in raw.iter().enumerate() {
        let region = &raw[i.saturating_sub(8)..(i + 9).min(raw.len())];
        let background = region.iter().sum::<f32>() / region.len() as f32;
        let impulse = (x - 1.15 * background - floor).max(0.0);
        curve[i] += impulse;
        if i > 0 {
            curve[i - 1] += 0.42 * impulse;
        }
        if i + 1 < raw.len() {
            curve[i + 1] += 0.42 * impulse;
        }
    }
    curve
}

fn at(values: &[f32], time: f64) -> f32 {
    let i = time as usize;
    if i + 1 >= values.len() {
        return 0.0;
    }
    values[i] + (values[i + 1] - values[i]) * (time - i as f64) as f32
}

fn correlation(curve: &[f32], size: usize) -> Vec<f32> {
    let mut ac = vec![0.0; size];
    for (i, &value) in curve.iter().enumerate().filter(|(_, x)| **x > 0.0) {
        for (sum, &later) in ac.iter_mut().zip(&curve[i..]) {
            *sum += value * later;
        }
    }
    // Remove the expected coincidence rate of unrelated transients. Only
    // positive peaks contribute to the expensive lag accumulation above.
    let mean = curve.iter().sum::<f32>() / curve.len() as f32;
    let variance = (ac[0] - curve.len() as f32 * mean * mean).max(1e-7);
    for (lag, value) in ac.iter_mut().enumerate() {
        *value = (*value - curve.len().saturating_sub(lag) as f32 * mean * mean) / variance;
    }
    ac
}

fn tempo(curve: &[f32], bass: &[f32], fps: f64) -> Option<(f64, f32)> {
    if curve.iter().map(|x| x * x).sum::<f32>() < 0.02 {
        return None;
    }
    let fastest = 60.0 * fps / 202.0;
    let slowest = (60.0 * fps / 58.0).min(curve.len() as f64 / 3.0);
    let size = (8.0 * slowest).ceil() as usize + 2;
    let wide = correlation(curve, size);
    let low = correlation(bass, size);
    let ac: Vec<_> = wide
        .iter()
        .zip(&low)
        .map(|(a, b)| 0.70 * a + 0.30 * b)
        .collect();
    let weight = |period: f64| {
        let mut value = 0.0;
        let mut total = 0.0;
        for (k, w) in [(1, 0.36), (2, 0.26), (3, 0.08), (4, 0.20), (8, 0.10)] {
            let lag = period * k as f64;
            if lag < curve.len() as f64 * 0.84 {
                value += w * at(&ac, lag);
                total += w;
            }
        }
        let bpm = 60.0 * fps / period;
        let prior = 1.0 - 0.16 * (bpm / 125.0).log2().abs() as f32;
        value / total.max(0.01) * prior
    };
    // A regular subdivision distinguishes the beat from a strong 3:2 alias.
    // Do not count it twice when estimating grid reliability.
    let rank = |p: f64| {
        let subdivision = (at(&wide, p * 0.5) + at(&wide, p * 1.5)) * 0.5;
        weight(p) * (1.0 + 0.37 * ((subdivision - 0.15) / 0.4).clamp(0.0, 1.0))
    };
    let (mut period, best) = ((fastest * 8.0).ceil() as usize..=(slowest * 8.0) as usize)
        .map(|i| i as f64 / 8.0)
        .map(|p| (p, rank(p)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let double = period * 0.5;
    if double >= fastest
        && rank(double) > 0.90 * best
        && at(&ac, double) > 0.25
        && at(&low, double) > 0.25
    {
        period = double;
    }
    let strength = weight(period);
    (strength > 0.115).then_some((period, strength))
}

// Fit the phase over the full edge. A fractional hop error per beat is enough
// to miss a downbeat by several frames at the other end of a long search.
fn fit(curve: &[f32], coarse: f64, side: Boundary) -> (f64, f64) {
    let beats = curve.len() as f64 / coarse;
    let steps = (beats * 0.65).ceil().clamp(8.0, 96.0) as i32;
    let mut best = (0.0, coarse, 0.0);
    let mut votes = vec![0.0f32; coarse.ceil() as usize + 3];
    let peaks: Vec<_> = curve
        .iter()
        .enumerate()
        .filter(|(_, x)| **x > 0.01)
        .map(|(i, &x)| {
            // The near edge is the phase anchor. A syncopated section far away
            // should help estimate tempo without displacing the first/last phrase.
            let distance = if side == Boundary::Head {
                i
            } else {
                curve.len() - 1 - i
            };
            let bars = distance as f32 / (coarse as f32 * 4.0);
            (i, x * (0.12 + 0.88 / (1.0 + (bars / 9.0).powi(4))))
        })
        .collect();
    for d in -steps..=steps {
        let period = coarse + 0.65 * d as f64 / steps as f64;
        let cells = period.round() as usize;
        votes.fill(0.0);
        for &(i, x) in &peaks {
            let t = (i as f64 % period) * cells as f64 / period;
            let j = (t as usize).min(cells - 1);
            let part = (t - j as f64) as f32;
            votes[j] += x * (1.0 - part);
            votes[(j + 1) % cells] += x * part;
        }
        for i in 0..cells {
            let left = votes[(i + cells - 1) % cells];
            let right = votes[(i + 1) % cells];
            let score = votes[i] + 0.55 * (left + right);
            if score > best.0 {
                let delta = 0.5 * (right - left) / (2.0 * votes[i] - left - right).max(1e-7);
                best = (
                    score,
                    period,
                    (i as f64 + f64::from(delta.clamp(-0.5, 0.5))) * period / cells as f64,
                );
            }
        }
    }
    (best.1, best.2)
}

// Viterbi over small offsets from the fitted pulse. Weak or missing attacks
// inherit their neighbors' timing instead of snapping to a nearby syllable.
fn follow(curve: &[f32], period: f64, phase: f64, strength: f32) -> Option<Grid> {
    const R: usize = 5;
    const WIDTH: usize = 2 * R + 1;
    let mut first = (phase + 0.5).rem_euclid(period);
    if first > period - 2.75 {
        first -= period;
    }
    let count = ((curve.len() as f64 + 2.75 - first) / period).floor() as usize + 1;
    let mut path = Vec::with_capacity(count);
    let mut prev = [0.0; WIDTH];
    let ref_level = curve.iter().map(|x| x * x).sum::<f32>() / curve.iter().sum::<f32>().max(1e-7);
    let mut support = 0.0;
    for beat in 0..count {
        let center = first + beat as f64 * period - 0.5;
        let mut parent = [0u8; WIDTH];
        let mut next = [0.0; WIDTH];
        for j in 0..WIDTH {
            let mut best = f32::NEG_INFINITY;
            for (k, &score) in prev.iter().enumerate() {
                let total = score - 0.23 * (k.abs_diff(j) as f32).powi(2);
                if total > best {
                    best = total;
                    parent[j] = k as u8;
                }
            }
            let delta = j as f64 - R as f64;
            let local = at(curve, (center + delta).max(0.0)) / ref_level;
            next[j] = best + local.min(1.5) - 0.038 * (delta * delta) as f32;
            if j == R {
                support += (local * 1.35).min(1.0);
            }
        }
        path.push(parent);
        prev = next;
    }
    let mut index = (0..WIDTH).max_by(|&a, &b| prev[a].total_cmp(&prev[b]))?;
    let mut offsets = vec![0.0; count];
    for (i, parent) in path.iter().enumerate().rev() {
        offsets[i] = index as f64 - R as f64;
        index = parent[index] as usize;
    }
    let confidence = (0.54 * (strength / 0.40).min(1.0)
        + 0.46 * (support / count as f32 / 0.67).min(1.0))
    .min(1.0);
    if confidence < 0.39 {
        return None;
    }
    let positions = (0..count)
        .map(|i| {
            let local = &offsets[i.saturating_sub(2)..(i + 3).min(count)];
            let drift = local.iter().sum::<f64>() / local.len() as f64;
            first + i as f64 * period + if drift.abs() < 0.6 { 0.0 } else { drift }
        })
        .collect();
    Some(Grid {
        period,
        positions,
        confidence,
    })
}

pub(super) fn track(blocks: &[Block], fps: f64, side: Boundary) -> Option<Grid> {
    if blocks.len() < 150 {
        return None;
    }
    let peak = blocks.iter().map(|x| x.rms).fold(0.0, f32::max);
    let mut raw = Vec::with_capacity(blocks.len());
    let mut low = Vec::with_capacity(blocks.len());
    for b in blocks {
        let level = (b.rms / (0.2 * peak + 1e-7)).min(1.0);
        let kick = b.kick * b.bass.sqrt();
        low.push(level * kick);
        raw.push(level * (b.flux + 0.48 * (b.onset + kick)));
    }
    let curve = novelty(&raw, 0.02);
    let (coarse, strength) = tempo(&curve, &novelty(&low, 0.0), fps)?;
    let (period, phase) = fit(&curve, coarse, side);
    follow(&curve, period, phase, strength)
}
