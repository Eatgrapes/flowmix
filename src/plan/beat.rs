use super::{Candidate, Pair, score};
use crate::{
    Analyzed, Beat, Strategy,
    analysis::mean_square,
    playback::{Clock, Timeline, Warp},
};
use std::ops::Range;

fn grid(analysis: &Analyzed<'_>) -> Option<Vec<Beat>> {
    let rhythm = analysis.info.rhythm.as_ref()?;
    if rhythm.confidence() < 0.70 || rhythm.beats().len() < 4 {
        return None;
    }
    let mut grid = rhythm.beats().to_vec();
    let track = analysis.track;
    let tolerance = track.format.ms(32) as u64;
    let period =
        (60.0 * f64::from(track.format.sample_rate()) / f64::from(rhythm.bpm())).round() as u64;
    let last = grid.len() - 1;
    let tail = track.end() - grid[last].frame;
    // Preserve real pickups. Only extrapolate a missing final grid point.
    if tail.abs_diff(period) <= tolerance && tail + 1 >= period {
        let downbeat = rhythm
            .beats_per_bar()
            .is_some_and(|m| grid.len() >= m && grid[grid.len() - m].downbeat);
        grid.push(Beat {
            frame: grid[last].frame + period.min(tail),
            downbeat,
        });
    }
    Some(grid)
}

pub(super) fn drum_hit(a: &Analyzed<'_>, room: usize) -> Option<Range<usize>> {
    let track = a.track;
    let drums = track.drums?;
    let f = track.format;
    let c = f.channels();
    let rhythm = a.info.rhythm.as_ref()?;
    if rhythm.confidence() < 0.78 {
        return None;
    }
    let beats = grid(a)?;
    if track.end() - beats.last()?.frame > f.ms(32) as u64 {
        return None;
    }
    let period = 60.0 * f.sample_rate() as f32 / rhythm.bpm();
    beats.windows(2).rev().take(4).find_map(|beat| {
        let start = (beat[0].frame - track.start) as usize;
        let end = (beat[1].frame - track.start) as usize;
        let length = end - start;
        if length > room
            || track.frames() - start > a.info.clear_frames
            || (length as f32 - period).abs() > period * 0.05
        {
            return None;
        }
        let hit = &drums[start * c..end * c];
        let attack = mean_square(&hit[..f.ms(60) * c]);
        let decay = mean_square(&hit[f.ms(90) * c..]);
        let mix = mean_square(&track.samples[start * c..end * c]);
        // An empty stem or sustained leakage is not a usable drum attack.
        (attack > (mix * 0.01).max(1e-6) && decay < attack * 0.35).then_some(start..end)
    })
}

pub(super) fn aligned(pair: &Pair<'_>) -> Option<Candidate> {
    let a = pair.a;
    let b = pair.b;
    let ra = a.info.rhythm.as_ref()?;
    let rb = b.info.rhythm.as_ref()?;
    if let (Some(x), Some(y)) = (ra.beats_per_bar(), rb.beats_per_bar())
        && x != y
    {
        return None;
    }
    let meter = ra.beats_per_bar().or(rb.beats_per_bar()).unwrap_or(4);
    let left = grid(a)?;
    let right = grid(b)?;
    let start_b = right
        .iter()
        .take(meter)
        .position(|b| b.downbeat)
        .unwrap_or(0);
    let stop_a = left.len()
        - 1
        - left
            .iter()
            .rev()
            .take(meter)
            .position(|b| b.downbeat)
            .unwrap_or(0);
    let lead = right[start_b].frame as usize;
    let trail = (a.track.end() - left[stop_a].frame) as usize;
    let mut best: Option<Candidate> = None;
    for n in [meter * 4, meter * 2, meter, 2] {
        if n > stop_a || n + start_b >= right.len() {
            continue;
        }
        let left = &left[stop_a - n..=stop_a];
        let right = &right[start_b..=start_b + n];
        let Some((timeline, bend)) = synchronize(pair, left, right, lead, trail, 0.03) else {
            continue;
        };
        let Some(mut candidate) = pair.overlap(Strategy::BeatMatch, timeline) else {
            continue;
        };
        let downbeats = left[0].downbeat && right[0].downbeat;
        let active = candidate
            .time
            .frames()
            .saturating_sub(a.info.quiet_frames + b.info.quiet_frames);
        let audible = (active as f32 / a.track.format.ms(650) as f32).min(1.0);
        candidate.benefit += audible
            * (0.39 * ra.confidence().min(rb.confidence()) + if downbeats { 0.09 } else { 0.0 })
            - bend.abs() as f32 * 2.0;
        if n < meter {
            candidate.benefit -= 0.13;
        }
        if best
            .as_ref()
            .is_none_or(|prev| candidate.benefit > prev.benefit)
        {
            best = Some(candidate);
        }
    }
    best
}

pub(super) fn handoff(pair: &Pair<'_>, room: usize) -> Option<Candidate> {
    let (a, b) = (pair.a, pair.b);
    let f = a.track.format;
    let (ra, rb) = (a.info.rhythm.as_ref()?, b.info.rhythm.as_ref()?);
    let confidence = ra.confidence().min(rb.confidence());
    let meter = ra.beats_per_bar()?;
    let first = rb.beats().first()?;
    let period = (60.0 * f.sample_rate() as f64 / f64::from(ra.bpm())).round() as usize;
    let pickup = first.frame as usize;
    if confidence < 0.8
        || (ra.bpm() / rb.bpm() - 1.0).abs() > 0.015
        || rb.beats_per_bar()? != meter
        || !first.downbeat
        || pickup.abs_diff(b.info.quiet_frames) > period / 2
        || b.info.quiet_frames < f.ms(5)
        || a.info.quiet_frames < period / 2
    {
        return None;
    }

    // The detector can keep counting beats in the reverb. Anchor the pulse
    // near the last strong event, not the last prediction in the file.
    let recent = a.span(a.info.quiet_frames + 2 * meter * period);
    let peak = recent.iter().map(|x| x.rms).fold(0.0, f32::max);
    let last = recent.iter().rposition(|x| x.rms > peak * 0.125)?;
    let active_end = (a.blocks.len() - recent.len() + last + 1) * a.hop;
    let decay = a.track.frames().saturating_sub(active_end);
    let trail = ra
        .beats()
        .iter()
        .map(|beat| (a.track.end() - beat.frame) as usize)
        .min_by_key(|d| d.abs_diff(decay))?;
    if trail.abs_diff(decay) > period / 2 {
        return None;
    }
    // Grid confidence alone does not tell us how closely the audible release
    // and pickup land on that grid. Discount an imprecise handoff.
    let offset = trail
        .abs_diff(decay)
        .max(pickup.abs_diff(b.info.quiet_frames));
    let alignment = 1.0 - offset as f32 / period as f32;
    let intro = b
        .span(pickup + period)
        .iter()
        .map(|x| x.rms)
        .fold(0.0, f32::max);
    let ceiling = (peak * 0.06).min(intro * 0.125);
    let guard = f.ms(120);
    let clear = if a.info.used_lyrics {
        decay.min(a.info.clear_frames)
    } else {
        decay
    };
    let available = (clear + b.info.clear_frames.min(b.info.quiet_frames)).saturating_sub(guard);
    for beats in 1..=meter {
        let len = (trail + pickup).checked_sub(beats * period)?;
        let tail = len.checked_sub(b.info.quiet_frames)?;
        if tail < a.info.quiet_frames.saturating_sub(guard).max(f.ms(5)) {
            break;
        }
        if len > room.min(available) || a.span(tail).iter().any(|x| x.rms > ceiling) {
            continue;
        }
        let time = Timeline::overlap(len);
        let strategy = Strategy::BeatHandoff;
        let (benefit, _) = score::overlap(pair, strategy, &time)?;
        return Some(Candidate {
            strategy,
            time,
            fade: 0..len,
            layer: super::Layer::None,
            bass_swap: false,
            benefit: benefit + 0.39 * confidence * alignment,
        });
    }
    None
}

pub(super) fn synchronize(
    pair: &Pair<'_>,
    left: &[Beat],
    right: &[Beat],
    lead: usize,
    trail: usize,
    max_change: f64,
) -> Option<(Timeline, f64)> {
    let length = |grid: &[Beat]| (grid.last().unwrap().frame - grid[0].frame) as usize;
    let (da, db) = (length(left), length(right));
    if da.min(db) == 0
        || da.max(db) as f64 > (1.0 + max_change) * da.min(db) as f64
        || lead + da + trail > pair.available_a
        || lead + db + trail > pair.available_b
    {
        return None;
    }
    let (a, b) = (da as f64, db as f64);
    let bend = 2.0 * (a - b) / (a + b);
    let jitter = pair.a.track.format.ms(12) as u64;
    if left
        .iter()
        .zip(right)
        .all(|(x, y)| (x.frame - left[0].frame).abs_diff(y.frame - right[0].frame) <= jitter)
    {
        let len = lead + da.min(db) + trail;
        return (len <= pair.limit).then(|| (Timeline::overlap(len), bend));
    }
    let span = (2.0 * a * b / (a + b)).round() as usize;
    if !cfg!(feature = "stretch") || span + lead + trail > pair.limit {
        return None;
    }
    let clock = |grid: &[Beat], consumed: usize| {
        let beats: Vec<_> = grid
            .iter()
            .map(|b| (b.frame - grid[0].frame) as usize)
            .collect();
        stable(&beats, span, bend, max_change).then_some(Clock {
            offset: 0,
            length: lead + span + trail,
            consumed: lead + consumed + trail,
            warp: Some(Warp {
                lead,
                span,
                bend,
                beats,
            }),
        })
    };
    Some((Timeline::new(clock(left, da)?, clock(right, db)?), bend))
}

fn stable(beats: &[usize], span: usize, bend: f64, max_change: f64) -> bool {
    let n = (beats.len() - 1) as f64;
    let swing = bend.abs() * 0.5;
    beats.windows(2).all(|p| {
        let ratio = (p[1] - p[0]) as f64 * n / span as f64;
        ratio * (1.0 - swing) >= 0.998 - max_change && ratio * (1.0 + swing) <= 1.002 + max_change
    })
}
