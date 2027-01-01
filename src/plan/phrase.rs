mod cues;
mod pickup;

use super::{Candidate, Layer, Pair, beat, score};
use crate::{Strategy, analysis::chroma_similarity};
use cues::{Cue, Pulse};

pub(crate) struct Blend {
    pub beats: Vec<usize>,
    #[cfg(feature = "stretch")]
    pub percussive: [bool; 2],
    pub bar: usize,
    pub bass_at: usize,
    pub gain: f32,
    pub arrival_rms: f32,
    pub conflicts: Vec<usize>,
    pub pickup: Option<pickup::Pickup>,
}

impl Blend {
    // Map the same beat fraction into another bar on the rendered clock.
    pub fn adjacent_bar(&self, frame: usize, direction: isize) -> Option<usize> {
        let i = self
            .beats
            .partition_point(|&pos| pos <= frame)
            .checked_sub(1)?;
        let j = i.checked_add_signed(direction * self.bar as isize)?;
        let duration = self.beats.get(i + 1)? - self.beats[i];
        let target = self.beats.get(j + 1)? - self.beats[j];
        let offset = (frame - self.beats[i]) as u64 * target as u64 / duration as u64;
        Some(self.beats[j] + offset as usize)
    }
}

struct Match {
    score: f32,
    left: usize,
    right: usize,
    n: usize,
    gain: f32,
}

fn compare(a: &[Pulse], b: &[Pulse], exit: &Cue, entry: &Cue, meter: usize) -> Option<Match> {
    let mut shared = 0.0;
    let mut tonal = 0.0;
    let mut clashes = 0.0;
    let mut timbre = 0.0;
    let mut pattern = 0.0;
    let mut level_a = 0.0;
    let mut level_b = 0.0;
    let mut weight = 0.0;
    let n = a.len() as f32;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.lyric && y.lyric {
            return None;
        }
        let activity = x.rms.min(y.rms);
        let w = (activity / 0.025).min(1.0);
        shared += w * x.voice * y.voice;
        let similarity = chroma_similarity(&x.pitch, &y.pitch);
        let relation = score::affinity(&x.pitch, &y.pitch);
        tonal += w * (0.72 * similarity + 0.28 * relation.max(0.0).sqrt());
        clashes += w * (-3.5 * relation).clamp(0.0, 1.0);
        timbre += w * ((x.width - y.width).abs() + (x.bright - y.bright).abs());
        let dot = x
            .pattern
            .iter()
            .zip(y.pattern)
            .map(|(a, b)| a * b)
            .sum::<f32>();
        pattern += w * dot;
        // Weight the place where both beds will be audible, not the first
        // pickup or the impact on the following downbeat.
        if i >= a.len() / 4 {
            level_a += x.rms * x.rms;
            level_b += y.rms * y.rms;
        }
        weight += w;
    }
    if weight < n * 0.56 || level_a.min(level_b) < 1e-5 {
        return None;
    }
    let ratio = (level_a / level_b).sqrt();
    if !(0.18..=6.0).contains(&ratio) {
        return None;
    }
    let clarity = (tonal - 0.60 * clashes) / weight;
    let groove = pattern / weight;
    if clarity < 0.10 || groove < 0.25 {
        return None;
    }
    let structure = 0.5 * (exit.rank + entry.rank);
    let exposure = (n / (4 * meter) as f32).min(1.0);
    let score = 0.35 + 0.32 * structure + 0.18 * clarity + 0.18 * groove + 0.09 * exposure
        - (0.12 * shared + 0.12 * timbre) / weight
        - 0.015 * ratio.log2().abs();
    Some(Match {
        left: exit.index,
        right: entry.index,
        n: a.len(),
        score,
        gain: ratio.clamp(0.55, 2.55),
    })
}

pub(super) fn candidates(pair: &Pair<'_>, result: &mut Vec<Candidate>) {
    let (Some(a), Some(b)) = (&pair.a.info.rhythm, &pair.b.info.rhythm) else {
        return;
    };
    let Some(meter) = a.beats_per_bar() else {
        return;
    };
    let confidence = a.confidence().min(b.confidence());
    let change = a.bpm().max(b.bpm()) / a.bpm().min(b.bpm()) - 1.0;
    if b.beats_per_bar() != Some(meter) || confidence < 0.64 || change > 0.10 {
        return;
    }
    let f = pair.a.track.format;
    let beat = (60.0 * f.sample_rate() as f32 / a.bpm()) as usize;
    if pair.limit < meter * beat * 9 / 10 {
        return;
    }
    let left = cues::describe(pair.a, a.beats());
    let right = cues::describe(pair.b, b.beats());
    let mut shortlist = Vec::new();
    let permitted_change = |bars| {
        if bars >= 4 && confidence >= 0.84 {
            0.10
        } else {
            0.06
        }
    };
    for bars in [8, 4, 2, 1] {
        // A larger rate change needs a long ramp and two unambiguous grids.
        if f64::from(change) > permitted_change(bars) {
            continue;
        }
        let n = bars * meter;
        if n * beat * 9 / 10 > pair.limit || n > left.len().min(right.len()) {
            continue;
        }
        let exits = cues::select(pair.a, &left, a.beats(), meter, n, pair.available_a);
        let entries = cues::select(pair.b, &right, b.beats(), meter, n, pair.available_b);
        for exit in &exits {
            let i = exit.index;
            // A full-timeline blend may only hide the quiet handles. A clock
            // that keeps running under a muted final verse is still a cut.
            if !pair.allow_cut
                && pair.a.track.end() - a.beats()[i].frame
                    > (pair.a.info.quiet_frames + f.ms(60)) as u64
            {
                continue;
            }
            for entry in &entries {
                let j = entry.index;
                if !pair.allow_cut
                    && b.beats()[j - n].frame > (pair.b.info.quiet_frames + f.ms(60)) as u64
                {
                    continue;
                }
                if let Some(choice) = compare(&left[i - n..i], &right[j - n..j], exit, entry, meter)
                {
                    shortlist.push(choice);
                }
            }
        }
    }
    shortlist.sort_unstable_by(|x, y| y.score.total_cmp(&x.score));
    let mut chosen = Vec::with_capacity(2);
    for choice in shortlist {
        let (i, j, n) = (choice.left, choice.right, choice.n);
        if chosen.contains(&(i, j)) {
            continue;
        }
        let ga = &a.beats()[i - n..=i];
        let gb = &b.beats()[j - n..=j];
        let x = &left[i - n..i];
        let y = &right[j - n..j];
        let bass_beat = cues::bass_entry(y, meter).unwrap_or(n);
        let tail = (pair.a.track.end() - ga[n].frame) as usize;
        let entry = gb[n].frame as usize;
        let (start, post) = if pair.allow_cut {
            let from_a = (pair.a.track.end() - ga[0].frame) as usize;
            let from_b = gb[0].frame as usize;
            let longest = (from_a - tail).max(entry - from_b);
            let spare = pair.limit.saturating_sub(longest);
            let room = tail.min(pair.available_b - entry);
            let release = room.min(f.ms(260));
            // Open the crossover before the first transient, inside both search windows.
            let lead = if bass_beat == 0 {
                f.ms(85)
                    .min(from_b)
                    .min(pair.available_a - from_a)
                    .min(spare.saturating_sub(release))
            } else {
                0
            };
            let settle = room.min(spare.saturating_sub(lead)).min(2 * beat);
            let post = if x[n - 1].rms > 1.15 * right[j].rms && settle >= f.ms(500) {
                settle
            } else {
                release
            };
            (lead, post)
        } else {
            (gb[0].frame as usize, tail)
        };
        let Some((mut time, bend)) =
            beat::synchronize(pair, ga, gb, start, post, permitted_change(n / meter))
        else {
            continue;
        };
        let handover = time.frames() - post;
        if pair.allow_cut {
            time.trim_a = tail - post;
            time.trim_b = entry + post - time.b.consumed;
        }
        let mut beats = Vec::with_capacity(n + 1);
        beats.push(start);
        beats.extend(gb[1..n].iter().map(|beat| {
            time.b
                .output_at((beat.frame as usize).saturating_sub(time.trim_b))
        }));
        beats.push(handover);
        if beats.windows(2).any(|pair| pair[0] >= pair[1]) {
            continue;
        }
        let conflicts = cues::conflicts(x, y, meter, &beats, f);
        #[cfg(feature = "stretch")]
        let percussive =
            [x, y].map(|part| part.iter().filter(|p| p.attack > 0.32).count() * 2 >= n);
        let blend = Blend {
            bass_at: beats[bass_beat],
            beats,
            #[cfg(feature = "stretch")]
            percussive,
            bar: meter,
            gain: choice.gain,
            arrival_rms: right[j].rms,
            conflicts,
            pickup: if bass_beat == n {
                pickup::find(pair, &choice, meter, &time, &left, &right)
            } else {
                None
            },
        };
        result.push(Candidate {
            strategy: if pair.allow_cut {
                Strategy::AutoMix
            } else {
                Strategy::StemBlend
            },
            time,
            fade: start..handover,
            layer: Layer::Phrase(blend),
            bass_swap: true,
            benefit: choice.score + 0.12 * confidence - 1.9 * bend.abs() as f32,
        });
        chosen.push((i, j));
        if chosen.len() == 2 {
            break;
        }
    }
}
