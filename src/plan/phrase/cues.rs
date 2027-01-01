use crate::{Analyzed, Beat, Boundary, Format, analysis::chroma_similarity};

#[derive(Default)]
pub(super) struct Pulse {
    pub rms: f32,
    pub voice: f32,
    pub width: f32,
    pub bright: f32,
    pub pitch: [f32; 12],
    pub pattern: [f32; 8],
    pub lyric: bool,
    pub(super) low: f32,
    pub(super) attack: f32,
    early: Option<usize>,
}

pub(super) struct Cue {
    pub index: usize,
    pub rank: f32,
}

pub(super) fn describe(edge: &Analyzed<'_>, beats: &[Beat]) -> Vec<Pulse> {
    let hop = edge.hop;
    let f = edge.track.format;
    let mut pulses = Vec::with_capacity(beats.len() - 1);
    for pair in beats.windows(2) {
        let start = (pair[0].frame - edge.track.start) as usize;
        let end = (pair[1].frame - edge.track.start) as usize;
        let i = start / hop;
        let j = end.div_ceil(hop);
        let blocks = &edge.blocks[i..j];
        let mut p = Pulse::default();
        let mut total = 0.0;
        for (k, x) in blocks.iter().enumerate() {
            let weight = x.rms;
            total += weight;
            p.rms += weight * weight;
            p.voice += weight * x.voice;
            p.bright += weight * x.brightness;
            p.width += weight * x.width;
            p.low += weight * x.bass;
            p.lyric |= x.lyric;
            for (note, v) in p.pitch.iter_mut().zip(x.chroma) {
                *note += x.backing_rms * v;
            }
            let bin = (8 * k + blocks.len() / 2) / blocks.len() % 8;
            p.pattern[bin] += (x.flux + x.kick * x.bass.sqrt()) * weight.sqrt();
        }
        let weight = total.max(1e-8);
        p.rms = (p.rms / blocks.len() as f32).sqrt();
        p.voice /= weight;
        p.bright /= weight;
        p.width /= weight;
        p.low /= weight;
        let sum = p.pitch.iter().sum::<f32>().max(1e-8);
        for x in &mut p.pitch {
            *x /= sum;
        }
        let norm = p
            .pattern
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
            .max(1e-8);
        for x in &mut p.pattern {
            *x /= norm;
        }
        let mut early = 0.0f32;
        for k in i.saturating_sub(10)..(i + 5).min(edge.blocks.len()) {
            let x = edge.blocks[k];
            let distance = start.abs_diff(k * hop + hop / 2);
            let strength = x.onset.max(x.kick * x.bass.sqrt()) * (x.rms / 0.04).min(1.0);
            if distance <= f.ms(32) {
                p.attack = p.attack.max(strength);
            } else if k < i && distance <= f.ms(100) && strength > early.max(0.36) {
                early = strength;
                p.early = Some(distance);
            }
        }
        pulses.push(p);
    }
    pulses
}

fn average(pulses: &[Pulse]) -> Pulse {
    let mut p = Pulse::default();
    for x in pulses {
        p.rms += x.rms * x.rms;
        p.voice += x.voice;
        p.low += x.low;
        p.bright += x.bright;
        for (note, v) in p.pitch.iter_mut().zip(x.pitch) {
            *note += v;
        }
    }
    let inv = 1.0 / pulses.len() as f32;
    p.rms = (p.rms * inv).sqrt();
    p.voice *= inv;
    p.low *= inv;
    p.bright *= inv;
    p
}

// Compare the two halves of a local self-similarity kernel via their
// centroids. There is no track-sized similarity matrix to allocate.
fn novelty(left: &Pulse, right: &Pulse) -> f32 {
    let distance = 1.0 - chroma_similarity(&left.pitch, &right.pitch);
    (0.8 * distance
        + 0.65 * (left.voice - right.voice).abs()
        + 0.85 * (left.low - right.low).abs()
        + 0.5 * (left.bright - right.bright).abs())
    .min(1.0)
}

pub(super) fn select(
    edge: &Analyzed<'_>,
    pulses: &[Pulse],
    beats: &[Beat],
    meter: usize,
    n: usize,
    available: usize,
) -> Vec<Cue> {
    let tail = edge.side == Boundary::Tail;
    let mut choices = Vec::new();
    let reference = pulses.iter().map(|p| p.rms).fold(0.0, f32::max);
    let floor = (reference * 0.045).max(0.001);
    let last = pulses
        .iter()
        .rposition(|x| x.rms >= floor)
        .map_or(0, |i| i + 1);
    let first = pulses.iter().position(|x| x.rms >= floor).unwrap_or(last);
    for i in n..pulses.len() {
        let frame = (beats[i].frame - edge.track.start) as usize;
        if (tail && edge.track.end() - beats[i - n].frame > available as u64)
            || (!tail && frame > available)
            || (tail && i > last)
            || (!tail && i <= first)
        {
            continue;
        }
        if !tail && edge.info.used_lyrics {
            let start = beats[i - n].frame as usize / edge.hop;
            if edge.blocks[start.saturating_sub(2)..(start + 2).min(edge.blocks.len())]
                .iter()
                .any(|x| x.lyric)
            {
                continue;
            }
        }
        let before = average(&pulses[i - meter..i]);
        let after = average(&pulses[i..(i + meter).min(pulses.len())]);
        if before.rms < floor || (!tail && after.rms < floor) {
            continue;
        }
        let index = frame / edge.hop;
        let boundary = &edge.blocks[index.saturating_sub(10)..(index + 10).min(edge.blocks.len())];
        if boundary.iter().any(|x| x.lyric) {
            continue;
        }
        let valley = boundary
            .windows(4)
            .map(|w| w.iter().map(|x| x.voice).sum::<f32>() * 0.25)
            .fold(1.0, f32::min);
        let change = ((after.rms + 0.0001) / (before.rms + 0.0001)).log2();
        let direction = if tail { -change } else { change };
        if !beats[i].downbeat
            && (direction < 0.85 || beats[i - 1].downbeat || beats[i + 1].downbeat)
        {
            continue;
        }
        let close = novelty(&before, &after);
        let wide = novelty(
            &average(&pulses[i.saturating_sub(2 * meter)..i]),
            &average(&pulses[i..(i + 2 * meter).min(pulses.len())]),
        );
        let skipped = if tail {
            last.saturating_sub(i)
        } else {
            (i - n).saturating_sub(first)
        };
        let lost = (1.0 + skipped as f32 / (meter * 2) as f32).log2();
        let impact = if tail {
            (before.voice - after.voice).max(0.0).max(1.0 - valley)
        } else {
            pulses[i].attack.max((after.low - before.low).max(0.0))
        };
        let rank = 0.47 * direction.clamp(-1.0, 1.0)
            + 0.24 * close
            + 0.10 * wide
            + 0.19 * impact
            + 0.14 * (1.0 - valley)
            - 0.37 * lost
            - if beats[i].downbeat { 0.0 } else { 0.24 };
        choices.push(Cue { index: i, rank });
    }
    choices.sort_unstable_by(|a, b| b.rank.total_cmp(&a.rank));
    choices.truncate(20);
    choices
}

pub(super) fn conflicts(
    a: &[Pulse],
    b: &[Pulse],
    meter: usize,
    beats: &[usize],
    f: Format,
) -> Vec<usize> {
    let mut hits = Vec::new();
    for (i, (x, y)) in a.iter().zip(b).enumerate().skip(1) {
        if let Some(offset) = y.early
            && x.attack > 0.38
            && x.early
                .is_none_or(|other| other.abs_diff(offset) > f.ms(20))
        {
            hits.push((i, offset));
        }
    }
    hits.iter()
        .filter(|&&(i, offset)| {
            hits.iter()
                .filter(|&&(k, other)| k % meter == i % meter && other.abs_diff(offset) <= f.ms(18))
                .count()
                >= 3
        })
        .map(|&(i, offset)| beats[i].saturating_sub(offset))
        .collect()
}

// Change bass lines on a bar where the incoming pulse can carry the mix.
// An isolated kick or a sustained low note isn't enough evidence.
pub(super) fn bass_entry(pulses: &[Pulse], meter: usize) -> Option<usize> {
    let driving = |bar: &[Pulse]| {
        let hits = bar
            .iter()
            .filter(|p| p.low > 0.32 && p.attack > 0.42 && p.rms > 0.01)
            .count();
        hits * 3 >= meter * 2
    };
    let bars = pulses
        .rchunks_exact(meter)
        .take_while(|bar| driving(bar))
        .count();
    (bars >= 2).then_some(pulses.len() - bars * meter)
}
