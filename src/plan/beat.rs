use super::{Candidate, Pair};
use crate::{
    Analyzed, Beat, Strategy,
    playback::{Clock, Timeline, Warp},
};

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
    if grid[0].frame - track.start <= tolerance {
        grid[0].frame = track.start;
    }
    let last = grid.len() - 1;
    let tail = track.end() - grid[last].frame;
    if tail <= tolerance {
        grid[last].frame = track.end();
    } else if tail.abs_diff(period) <= tolerance {
        let downbeat = rhythm
            .beats_per_bar()
            .is_some_and(|m| grid.len() >= m && grid[grid.len() - m].downbeat);
        grid.push(Beat {
            frame: track.end(),
            downbeat,
        });
    }
    Some(grid)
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
        if !stable(&ba, span, bend) || !stable(&bb, span, bend) {
            continue;
        }
        // Ignore sub-hop jitter shared by both beat grids. Re-synthesizing
        // two already synchronized recordings only adds phase errors.
        let same = ba
            .iter()
            .zip(&bb)
            .all(|(x, y)| x.abs_diff(*y) <= a.track.format.ms(4));
        let timeline = if same {
            Timeline::overlap(lead + ba[n].min(bb[n]) + trail)
        } else {
            if !cfg!(feature = "stretch") {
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
    beats.windows(2).enumerate().all(|(i, p)| {
        let x = (i as f64 + 0.5) / n;
        let speed = 1.0 + bend * (x * x * (3.0 - 2.0 * x) - 0.5);
        let ratio = (p[1] - p[0]) as f64 * n / span as f64 * speed;
        (0.968..=1.032).contains(&ratio)
    })
}
