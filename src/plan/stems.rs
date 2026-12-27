use super::{Candidate, Layer, Pair};
use crate::{
    Analyzed, Boundary, Rhythm, Strategy,
    analysis::Block,
    playback::{Clock, Timeline},
};

pub(crate) struct Blend {
    pub beat: usize,
    pub handover: usize,
    pub gain: f32,
    pub locked: bool,
    pub matching_attack: bool,
    pub part: Part,
}

pub(crate) enum Part {
    Intro,
    Backing {
        from: usize,
    },
    Cut {
        release: usize,
        attack: usize,
        instrumental: bool,
    },
}

struct Grid<'a> {
    left: &'a Rhythm,
    right: &'a Rhythm,
    beat: usize,
    bar: usize,
}

pub(super) fn plan(pair: &Pair<'_>) -> Option<(Candidate, Option<Candidate>)> {
    pair.a.vocals()?;
    pair.b.vocals()?;
    let left = pair.a.info.rhythm.as_ref()?;
    let right = pair.b.info.rhythm.as_ref()?;
    let meter = left.beats_per_bar()?;
    if right.beats_per_bar()? != meter
        || left.confidence().min(right.confidence()) < 0.78
        || (left.bpm() / right.bpm() - 1.0).abs() > 0.015
    {
        return None;
    }
    let beat =
        (60.0 * pair.a.track.format.sample_rate() as f64 / f64::from(left.bpm())).round() as usize;
    let grid = Grid {
        left,
        right,
        beat,
        bar: beat * meter,
    };
    let intro = grid.intro(pair);
    if pair.window > 0
        && let Some(cut) = grid.cut(pair)
    {
        return Some((cut, intro));
    }
    Some((intro?, None))
}

fn section<'a>(edge: &'a Analyzed<'_>, from: usize, to: usize) -> &'a [Block] {
    &edge.blocks[from / edge.hop..to.div_ceil(edge.hop).min(edge.blocks.len())]
}

fn level(blocks: &[Block], get: fn(&Block) -> f32) -> f32 {
    (blocks.iter().map(|x| get(x).powi(2)).sum::<f32>() / blocks.len().max(1) as f32).sqrt()
}

fn instrumental(blocks: &[Block]) -> bool {
    let reference = level(blocks, |x| x.rms);
    if blocks.iter().any(|x| x.lyric) || level(blocks, |x| x.vocal_rms) >= 0.53 * reference {
        return false;
    }
    // A short lead line can disappear in a multi-bar average. Check local
    // energy too, without treating a single drum transient as a singer.
    !blocks.windows(50).step_by(10).any(|span| {
        level(span, |x| x.vocal_rms) > 0.80 * level(span, |x| x.rms).max(0.4 * reference)
    })
}

fn layer_gain(outgoing: &[Block], incoming: &[Block], full: bool) -> Option<f32> {
    let a = level(outgoing, |x| x.rms);
    let b = if full {
        level(incoming, |x| x.rms)
    } else {
        level(incoming, |x| x.backing_rms)
    };
    if a < 0.003 || b < a * 0.085 {
        return None;
    }
    Some((0.53 * a / b).clamp(0.35, 2.25))
}

impl Grid<'_> {
    fn candidate(
        &self,
        time: Timeline,
        handover: usize,
        gain: f32,
        part: Part,
        quality: f32,
        matching_attack: bool,
    ) -> Candidate {
        let cut = matches!(part, Part::Cut { .. });
        let drift = (self.left.bpm() / self.right.bpm() - 1.0).abs() * handover as f32;
        let locked = self.left.confidence().min(self.right.confidence()) > 0.9
            && drift < 0.05 * self.beat as f32;
        Candidate {
            strategy: if cut {
                Strategy::AutoMix
            } else {
                Strategy::StemBlend
            },
            time,
            fade: 0..handover,
            layer: Layer::Stems(Blend {
                beat: self.beat,
                handover,
                gain,
                locked,
                matching_attack,
                part,
            }),
            bass_swap: true,
            benefit: 0.78 + 0.25 * quality,
        }
    }

    fn intro(&self, pair: &Pair<'_>) -> Option<Candidate> {
        let (a, b) = (pair.a, pair.b);
        let first = self.right.beats().first()?;
        let pickup = first.frame as usize;
        if !first.downbeat
            || pickup.abs_diff(b.info.quiet_frames) > self.beat / 2
            || a.info.quiet_frames < self.beat / 2
        {
            return None;
        }
        let last = self.left.beats().iter().rev().find(|x| x.downbeat)?;
        let trail = (a.track.end() - last.frame) as usize;
        if trail <= self.bar || trail > a.info.quiet_frames + self.bar {
            return None;
        }
        let room = pair.available_a.min(pair.limit);
        let span = self.bar * 2;
        let intro = section(b, pickup, pickup + span);
        if instrumental(intro) {
            let len = trail + span + pickup;
            if len > room || len > b.track.frames() {
                return None;
            }
            let from = a.track.frames() - len + pickup;
            let gain = layer_gain(section(a, from, from + span), intro, true)?;
            return Some(self.candidate(
                Timeline::overlap(len),
                span + pickup,
                gain,
                Part::Intro,
                0.95,
                false,
            ));
        }

        // Play the next song's accompaniment under A. Its lead and original
        // playback clock enter together on the following phrase.
        let rest = trail - self.bar;
        if rest > a.info.clear_frames || rest + pickup > b.track.frames() {
            return None;
        }
        for bars in [4, 2] {
            let lead = bars * self.bar;
            let len = lead + rest;
            if len > room
                || pickup >= lead
                || pickup + lead > b.track.frames()
                || (pair.window > 0 && pickup + lead > pair.window)
            {
                continue;
            }
            let from = a.track.frames() - len;
            let bed = section(b, pickup, pickup + lead);
            let Some(gain) = layer_gain(section(a, from, from + lead - self.bar), bed, false)
            else {
                continue;
            };
            let time = Timeline::new(
                Clock::linear(0, len),
                Clock::linear(lead - pickup, rest + pickup),
            );
            return Some(self.candidate(
                time,
                lead,
                gain,
                Part::Backing { from: pickup },
                0.95,
                false,
            ));
        }
        None
    }

    fn cut(&self, pair: &Pair<'_>) -> Option<Candidate> {
        let (a, b) = (pair.a, pair.b);
        let left = a.track.frames() - pair.window.min(pair.available_a);
        let right = b.track.frames().min(pair.window);
        let post = 2 * self.beat;
        let mut best: Option<(f32, Candidate)> = None;
        for bars in [4, 2, 1] {
            let lead = self.bar * bars;
            let len = lead + post;
            let drift = (self.left.bpm() / self.right.bpm() - 1.0).abs() * lead as f32;
            if len > pair.limit.min(right) || drift > self.beat as f32 * 0.08 {
                continue;
            }
            for x in self.left.beats().iter().filter(|x| x.downbeat) {
                let exit = (x.frame - a.track.start) as usize;
                if exit < left + lead || exit + post + a.info.quiet_frames >= a.track.frames() {
                    continue;
                }
                let Some((release, space)) = self.break_at(a, exit) else {
                    continue;
                };
                let outgoing = section(a, exit - lead, exit);
                for y in self.right.beats().iter().filter(|y| y.downbeat) {
                    let entry = y.frame as usize;
                    if entry < lead || entry + post > right {
                        continue;
                    }
                    let Some((attack, onset)) = self.break_at(b, entry) else {
                        continue;
                    };
                    let incoming = section(b, entry - lead, entry);
                    let full = instrumental(incoming);
                    let Some(gain) = layer_gain(outgoing, incoming, full) else {
                        continue;
                    };
                    let matching_attack = matching_attack(a, exit, b, entry, self.beat);
                    let next = section(b, entry, entry + post);
                    let lift = (level(next, |x| x.rms) / level(incoming, |x| x.rms).max(1e-5)
                        - 0.8)
                        .clamp(0.0, 1.0);
                    let trim =
                        (a.track.frames() - exit - post + entry - lead) as f32 / pair.window as f32;
                    let harmony = similarity(outgoing, incoming);
                    let quality = 0.29 * space
                        + 0.18 * onset
                        + 0.15 * lift
                        + 0.20 * harmony
                        + 0.045 * bars as f32
                        - 0.14 * trim;
                    if best.as_ref().is_some_and(|(q, _)| *q >= quality) {
                        continue;
                    }
                    let mut time = Timeline::overlap(len);
                    time.trim_a = a.track.frames() - exit - post;
                    time.trim_b = entry - lead;
                    let part = Part::Cut {
                        release: lead + release - exit,
                        attack: lead - (entry - attack),
                        instrumental: full,
                    };
                    best = Some((
                        quality,
                        self.candidate(time, lead, gain, part, quality, matching_attack),
                    ));
                }
            }
        }
        best.map(|(_, plan)| plan)
    }

    fn break_at(&self, edge: &Analyzed<'_>, beat: usize) -> Option<(usize, f32)> {
        let margin = edge.track.format.ms(40);
        let reference = level(section(edge, beat - self.bar, beat + self.beat), |x| x.rms);
        if reference < 0.003 {
            return None;
        }
        if edge.side == Boundary::Tail {
            // A sung phrase resolving on the downbeat is a stronger exit than
            // a quieter bar of reverb or instrumental space much later.
            let before = section(edge, beat - self.beat, beat - self.beat / 4);
            let after = section(edge, beat + margin, beat + 3 * self.beat / 4);
            let lead = level(before, |x| x.vocal_rms);
            let tail = level(after, |x| x.vocal_rms);
            if lead > 0.4 * reference
                && tail < lead * 0.3
                && !section(edge, beat, beat + 2 * margin)
                    .iter()
                    .any(|x| x.lyric)
            {
                return Some((beat + margin, 1.4 - tail / lead));
            }
        }
        let (frame, floor) = (beat - self.beat / 2..=beat)
            .step_by(edge.hop)
            .filter_map(|p| {
                let region = section(edge, p - margin, p + margin);
                (!region.iter().any(|x| x.lyric))
                    .then(|| (p, level(region, |x| x.vocal_rms) / reference))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        (floor < 0.37).then_some((frame, 1.0 - floor / 0.37))
    }
}

fn matching_attack(
    left: &Analyzed<'_>,
    left_frame: usize,
    right: &Analyzed<'_>,
    right_frame: usize,
    beat: usize,
) -> bool {
    let profile = |edge: &Analyzed<'_>, frame: usize| {
        let before = beat.min(edge.track.format.ms(50));
        let after = beat.min(edge.track.format.ms(110));
        let region = section(edge, frame.saturating_sub(before), frame + after);
        (
            region.iter().map(|x| x.onset).fold(0.0, f32::max),
            region.iter().map(|x| x.bass).fold(0.0, f32::max),
        )
    };
    let (onset_a, bass_a) = profile(left, left_frame);
    let (onset_b, bass_b) = profile(right, right_frame);
    onset_a >= 0.24
        && onset_b >= 0.24
        && (onset_a - onset_b).abs() <= 0.30
        && (bass_a - bass_b).abs() <= 0.30
}

fn similarity(a: &[Block], b: &[Block]) -> f32 {
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for (x, y) in a.iter().zip(b).step_by(4) {
        for (u, v) in x.chroma.iter().zip(y.chroma) {
            dot += u * v;
            norm_a += u * u;
            norm_b += v * v;
        }
    }
    dot / (norm_a * norm_b).sqrt().max(1e-8)
}
