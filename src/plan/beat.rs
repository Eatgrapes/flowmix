use super::{Candidate, Pair};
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
        let distances = |grid: &[Beat]| {
            grid.iter()
                .map(|b| (b.frame - grid[0].frame) as usize)
                .collect::<Vec<_>>()
        };
        let mut ba = distances(left);
        let mut bb = distances(right);
        let da = ba[n] as f64;
        let db = bb[n] as f64;
        if da <= 0.0 || db <= 0.0 || (da.max(db) / da.min(db)) > 1.0301 {
            continue;
        }
        if lead + ba[n] + trail > pair.available_a || lead + bb[n] + trail > b.track.frames() {
            continue;
        }
        let span = (2.0 * da * db / (da + db)).round() as usize;
        if span + lead + trail > pair.limit {
            continue;
        }
        let bend = 2.0 * (da - db) / (da + db);
        // Ignore sub-hop jitter shared by both beat grids. Re-synthesizing
        // two already synchronized recordings only adds phase errors.
        let same = ba
            .iter()
            .zip(&bb)
            .all(|(x, y)| x.abs_diff(*y) <= a.track.format.ms(4));
        let timeline = if same {
            Timeline::overlap(lead + ba[n].min(bb[n]) + trail)
        } else {
            if !cfg!(feature = "stretch") || !stable(&ba, span, bend) || !stable(&bb, span, bend) {
                continue;
            }
            let clock = |beats: &mut Vec<usize>| Clock {
                offset: 0,
                length: lead + span + trail,
                consumed: lead + beats[n] + trail,
                warp: Some(Warp {
                    lead,
                    span,
                    bend,
                    beats: std::mem::take(beats),
                }),
            };
            Timeline {
                a: clock(&mut ba),
                b: clock(&mut bb),
            }
        };
        let Some(mut candidate) = pair.overlap(Strategy::BeatMatch, timeline) else {
            continue;
        };
        let downbeats = left[0].downbeat && right[0].downbeat;
        candidate.benefit += 0.39 * ra.confidence().min(rb.confidence())
            + if downbeats { 0.09 } else { 0.0 }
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

fn stable(beats: &[usize], span: usize, bend: f64) -> bool {
    let n = (beats.len() - 1) as f64;
    let swing = bend.abs() * 0.5;
    beats.windows(2).all(|p| {
        let ratio = (p[1] - p[0]) as f64 * n / span as f64;
        ratio * (1.0 - swing) >= 0.968 && ratio * (1.0 + swing) <= 1.032
    })
}
