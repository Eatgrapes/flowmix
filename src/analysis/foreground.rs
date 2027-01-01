use super::{Block, Boundary, mean_square};
use crate::{Error, TrackView};

pub(super) fn mark(
    track: TrackView<'_>,
    side: Boundary,
    hop: usize,
    blocks: &mut [Block],
    floor: f32,
) -> Result<(usize, bool), Error> {
    let frames = track.frames();
    let mut clear = frames;
    if let Some(stem) = track.vocals {
        let size = hop * track.format.channels();
        for ((block, voice), mix) in blocks
            .iter_mut()
            .zip(stem.chunks(size))
            .zip(track.samples.chunks(size))
        {
            let strength = mean_square(voice).sqrt();
            block.vocal_rms = strength;
            let backing = mix
                .iter()
                .zip(voice)
                .map(|(x, v)| (x - v).powi(2))
                .sum::<f32>();
            block.backing_rms = (backing / mix.len() as f32).sqrt();
            block.voice = if strength <= floor {
                0.0
            } else {
                (strength / (block.rms + 1e-6) * 2.6).min(1.0)
            };
        }
    } else {
        let mut smoothed = Vec::with_capacity(blocks.len());
        for i in 0..blocks.len() {
            let neighborhood = &blocks[i.saturating_sub(6)..(i + 7).min(blocks.len())];
            let energy =
                neighborhood.iter().map(|b| b.voice).sum::<f32>() / neighborhood.len() as f32;
            let sustained = neighborhood
                .iter()
                .filter(|b| b.voice > 0.20 && b.rms > floor)
                .count();
            let support = (sustained as f32 / (neighborhood.len() as f32 * 0.65)).min(1.0);
            smoothed.push(((energy - 0.10) * 2.35 * support).clamp(0.0, 1.0));
        }
        for (block, voice) in blocks.iter_mut().zip(smoothed) {
            block.voice = if block.rms <= floor { 0.0 } else { voice };
            block.vocal_rms = block.rms * block.voice * 0.75;
            block.backing_rms = (block.rms.powi(2) - block.vocal_rms.powi(2))
                .max(0.0)
                .sqrt();
        }
    }
    for (i, block) in blocks.iter().enumerate() {
        if block.voice >= 0.65 {
            let distance = match side {
                Boundary::Head => i * hop,
                Boundary::Tail => frames.saturating_sub((i + 1) * hop),
            };
            clear = clear.min(distance.saturating_sub(track.format.ms(30)));
        }
    }
    #[cfg(feature = "lyrics")]
    let used = protect_cues(track, side, hop, blocks, floor, &mut clear)?;
    #[cfg(not(feature = "lyrics"))]
    let used = false;
    Ok((clear, used))
}

#[cfg(feature = "lyrics")]
fn protect_cues(
    track: TrackView<'_>,
    side: Boundary,
    hop: usize,
    blocks: &mut [Block],
    floor: f32,
    clear: &mut usize,
) -> Result<bool, Error> {
    use crate::lyrics::{Role, Unit};
    let rate = track.format.sample_rate();
    let mut used = false;
    let mut intervals = Vec::new();
    for cue in track.lyrics {
        let (start, end) = cue.bounds(rate)?;
        let latest = end.unwrap_or_else(|| start.saturating_add(u64::from(rate) * 12));
        if start >= track.end() || latest <= track.start {
            continue;
        }
        let from = start.saturating_sub(track.start) as usize;
        let to = (latest.min(track.end()) - track.start) as usize;
        intervals.push((from, to, end.is_some(), cue.unit, cue.role));
    }
    if intervals.is_empty() {
        return Ok(false);
    }
    let shift = estimate_offset(&intervals, hop, blocks, floor);
    let audible = |b: &Block| b.rms > floor && (track.vocals.is_none() || b.voice > 0.10);
    let mut coverage = vec![0.0f32; blocks.len()];
    for (from, to, known_end, unit, role) in intervals {
        let from = from.saturating_add_signed(shift).min(track.frames());
        let to = to.saturating_add_signed(shift).min(track.frames());
        if from >= to {
            continue;
        }
        let first = from / hop;
        let last = to.div_ceil(hop);
        let near = &blocks[first..(first + 25).min(last)];
        let evidence = if known_end {
            &blocks[first..last]
        } else {
            near
        };
        if !evidence.iter().any(audible) {
            continue;
        }
        let mut stop = to;
        if !known_end {
            // Line onsets are not end times. Follow audible foreground until
            // a sustained break, without borrowing the next line's timestamp.
            let mut last_voice = first;
            for (i, b) in blocks.iter().enumerate().take(last).skip(first) {
                if b.voice > 0.30 || (i < first + 30 && audible(b)) {
                    last_voice = i;
                } else if i > last_voice + 18 {
                    break;
                }
            }
            stop = ((last_voice + 1) * hop).min(to);
        }
        let padding = track.format.ms(if unit == Unit::Line { 65 } else { 20 });
        let start = from.saturating_sub(padding);
        let stop = (stop + padding).min(track.frames());
        let weight = if role == Role::Backing { 0.48 } else { 1.0 };
        for x in &mut coverage[start / hop..stop.div_ceil(hop)] {
            *x = x.max(weight);
        }
        if role != Role::Backing {
            *clear = (*clear).min(match side {
                Boundary::Head => start,
                Boundary::Tail => track.frames() - stop,
            });
        }
        used = true;
    }
    for (b, v) in blocks.iter_mut().zip(coverage) {
        b.voice = b.voice.max(v);
        b.lyric = v > 0.5;
    }
    Ok(used)
}

#[cfg(feature = "lyrics")]
fn estimate_offset(
    intervals: &[(usize, usize, bool, crate::lyrics::Unit, crate::lyrics::Role)],
    hop: usize,
    blocks: &[Block],
    floor: f32,
) -> isize {
    let mut offsets = Vec::new();
    for &(start, _, _, unit, _) in intervals.iter().take(128) {
        if unit != crate::lyrics::Unit::Line || start < hop * 2 {
            continue;
        }
        let t = start / hop;
        let near = t.saturating_sub(35).max(1)..(t + 36).min(blocks.len());
        if let Some(onset) = near
            .filter(|&i| {
                blocks[i].rms > floor && blocks[i].voice > 0.35 && blocks[i - 1].voice <= 0.35
            })
            .min_by_key(|i| i.abs_diff(t))
        {
            offsets.push(onset as isize - t as isize);
        }
    }
    if offsets.len() < 3 {
        return 0;
    }
    offsets.sort_unstable();
    let median = offsets[offsets.len() / 2];
    let supporting = offsets.iter().filter(|x| x.abs_diff(median) <= 4).count();
    if supporting * 4 >= offsets.len() * 3 {
        median * hop as isize
    } else {
        0
    }
}
