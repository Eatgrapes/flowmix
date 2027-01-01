mod beat;
pub(crate) mod phrase;
mod score;
pub(crate) mod stems;

use crate::{Analyzed, Context, Reason, Strategy, playback::Timeline};
use std::ops::Range;

pub(crate) enum Layer {
    None,
    Drum(Range<usize>),
    Stems(stems::Blend),
    Phrase(phrase::Blend),
}

pub(crate) struct Candidate {
    pub strategy: Strategy,
    pub time: Timeline,
    pub fade: Range<usize>,
    pub layer: Layer,
    pub bass_swap: bool,
    pub benefit: f32,
}

impl Candidate {
    pub fn reason(&self) -> Reason {
        match self.strategy {
            Strategy::Gapless => Reason::OriginalPreferred,
            Strategy::Declick => Reason::Discontinuity,
            Strategy::Crossfade => Reason::SmoothEnvelope,
            Strategy::Phrase => Reason::AlignedPhrases,
            Strategy::BeatMatch | Strategy::BeatHandoff => Reason::StableBeatGrid,
            Strategy::StemBlend => Reason::SeparatedLayers,
            Strategy::AutoMix => Reason::PhraseCut,
            Strategy::ReverbTail => Reason::DecayingTail,
            Strategy::PercussionFill => Reason::RhythmicGap,
            Strategy::Skip => Reason::UserSkip,
        }
    }
}

pub(crate) struct Pair<'a> {
    pub a: &'a Analyzed<'a>,
    pub b: &'a Analyzed<'a>,
    pub available_a: usize,
    pub available_b: usize,
    pub limit: usize,
    pub allow_cut: bool,
}

impl<'a> Pair<'a> {
    pub fn new(a: &'a Analyzed<'a>, b: &'a Analyzed<'a>, context: Context) -> Self {
        let available = |edge: &Analyzed<'_>| {
            let n = edge.track.frames();
            context.mode.search(edge.side).map_or(n, |window| {
                window.frames(edge.track.format, edge.source_frames).min(n)
            })
        };
        let available_a =
            available(a).min((a.track.end() - context.committed_until.max(a.track.start)) as usize);
        let available_b = available(b);
        Self {
            a,
            b,
            available_a,
            available_b,
            limit: context
                .limit(a.track.format)
                .min(available_a)
                .min(available_b),
            allow_cut: context.mode.search(a.side).is_some(),
        }
    }

    pub fn baseline(&self) -> Reason {
        let guard = self.a.track.format.ms(10);
        if self.a.info.clear_frames.min(self.b.info.clear_frames) < guard {
            Reason::ProtectedVocals
        } else {
            Reason::OriginalPreferred
        }
    }

    fn overlap(&self, strategy: Strategy, time: Timeline) -> Option<Candidate> {
        let format = self.a.track.format;
        let frames = time.frames();
        if frames < format.ms(10)
            || frames > self.limit
            || time.extent_a() > self.available_a
            || time.resume_b() > self.available_b
        {
            return None;
        }
        let clear_a = self.a.info.clear_frames;
        let clear_b = self.b.info.clear_frames;
        let start = time.a.output_at(time.a.consumed.saturating_sub(clear_a));
        let end = time.b.output_at(clear_b);
        let minimum = format.ms(10);
        let both_vocal = clear_a < self.a.track.frames() && clear_b < self.b.track.frames();
        // Outside the rendered region both source clocks advance at unit speed.
        let gap = end.saturating_sub(start)
            + clear_a.saturating_sub(time.a.consumed)
            + clear_b.saturating_sub(time.b.consumed);
        if end.saturating_sub(start) < minimum || (both_vocal && gap < format.ms(120)) {
            return None;
        }
        let last_a = time
            .a
            .output_at(time.a.consumed.saturating_sub(self.a.info.quiet_frames));
        let first_b = time.b.output_at(self.b.info.quiet_frames);
        // A delayed fade must not silently discard an audible intro or outro.
        let tolerance = format.ms(60);
        if start > first_b + tolerance || last_a > end + tolerance {
            return None;
        }
        let (benefit, bass_swap) = score::overlap(self, strategy, &time)?;
        // If the quiet regions overlap, switch gain inside that shared silence.
        let fade = start.max(first_b.min(last_a))..end.min(first_b.max(last_a));
        let fade = if fade.len() >= minimum {
            fade
        } else {
            let center = (first_b + last_a) / 2;
            let from = center
                .saturating_sub(minimum / 2)
                .clamp(start, end - minimum);
            from..from + minimum
        };
        Some(Candidate {
            strategy,
            time,
            fade,
            layer: Layer::None,
            bass_swap,
            benefit,
        })
    }

    pub fn candidates(&self) -> Vec<Candidate> {
        let f = self.a.track.format;
        let mut result = Vec::with_capacity(5);
        let room = self.limit;
        if room < f.ms(10)
            || self.a.info.quiet_frames == self.a.track.frames()
            || self.b.info.quiet_frames == self.b.track.frames()
        {
            return result;
        }
        let quiet = self.a.info.quiet_frames + self.b.info.quiet_frames;
        let mut fallback = None;
        if let Some((blend, intro)) = stems::plan(self) {
            result.push(blend);
            fallback = intro;
        } else if self.a.vocals().is_none() || self.b.vocals().is_none() {
            phrase::candidates(self, &mut result);
        }
        if let Some(aligned) = beat::aligned(self).or_else(|| beat::handoff(self, room)) {
            result.push(aligned);
        }
        let max_clear =
            (self.a.info.clear_frames + self.b.info.clear_frames).saturating_sub(f.ms(120));
        let open = (self.a.info.clear_frames + self.b.info.quiet_frames)
            .min(self.b.info.clear_frames + self.a.info.quiet_frames);
        let lens = [
            f.ms(55),
            quiet + f.ms(55),
            quiet + f.ms(240),
            quiet + f.ms(950),
            quiet + f.ms(2500),
            quiet + f.ms(4200),
            open,
            max_clear,
            quiet.saturating_sub(f.ms(90)),
        ];
        let mut simple = Vec::new();
        for len in lens {
            let len = len.min(room);
            if simple.iter().any(|c: &Candidate| c.time.frames() == len) {
                continue;
            }
            if let Some(c) = self.overlap(Strategy::Crossfade, Timeline::overlap(len)) {
                simple.push(c);
            }
        }
        simple.sort_unstable_by(|a, b| b.benefit.total_cmp(&a.benefit));
        if let Some(best) = simple.first() {
            let len = best.time.frames();
            if let Some(short) = simple
                .iter()
                .position(|c| c.time.frames() < len / 2 && c.time.frames() <= f.ms(250))
            {
                result.push(simple.remove(short));
            }
            result.push(simple.remove(0));
        }
        if let Some(phrase) = self.phrase(room) {
            result.push(phrase);
        }
        if let Some(bridge) = self.bridge(room) {
            result.push(bridge);
        }
        result.sort_unstable_by(|a, b| b.benefit.total_cmp(&a.benefit));
        result.truncate(3);
        // Keep a full-timeline blend available if the early cut loses after rendering.
        result.extend(fallback);
        result.retain(|plan| {
            plan.time.extent_a() <= self.available_a && plan.time.resume_b() <= self.available_b
        });
        result
    }

    fn phrase(&self, room: usize) -> Option<Candidate> {
        let f = self.a.track.format;
        let boundary = |track: &Analyzed<'_>| {
            let max = track.span(room).iter().map(|b| b.rms).fold(0.0, f32::max);
            (f.ms(100)..room)
                .step_by(track.hop)
                .filter(|&i| {
                    let b = track.edge(i);
                    b.rms < max * 0.24 && track.edge(i + f.ms(80)).rms > b.rms * 2.5
                })
                .find(|&i| track.edge(i + f.ms(80)).rms > max * 0.28)
        };
        let a = boundary(self.a);
        let b = boundary(self.b);
        if a.is_none() && b.is_none() {
            return None;
        }
        let duration = a.unwrap_or(0) + b.unwrap_or(0) + f.ms(75);
        // A pickup in B alone is not a phrase transition if A would still
        // leave a longer, avoidable stretch of silence before that pickup.
        let quiet = self.a.info.quiet_frames + self.b.info.quiet_frames;
        if duration + f.ms(90) < quiet.min(room) {
            return None;
        }
        let mut c = self.overlap(Strategy::Phrase, Timeline::overlap(duration.min(room)))?;
        c.benefit += 0.13;
        Some(c)
    }

    fn bridge(&self, room: usize) -> Option<Candidate> {
        let f = self.a.track.format;
        let outgoing = self.a.info.clear_frames;
        if room < f.ms(550) || outgoing < f.ms(500) || self.a.info.quiet_frames > f.ms(100) {
            return None;
        }
        let recent = self.a.span(f.ms(500));
        let peak = recent.iter().map(|b| b.rms).fold(0.0, f32::max);
        let end = self.a.edge(0);
        if peak < 0.001 || end.voice > 0.25 {
            return None;
        }
        let gap = self.b.info.quiet_frames;
        let clear = self.b.info.clear_frames;
        let drum_hit = beat::drum_hit(self.a, room).filter(|hit| {
            let space = gap.min(clear).min(self.limit - hit.len());
            space >= hit.len() * 3 / 4
        });
        let (bridge, tail, head, benefit) = if let Some(hit) = &drum_hit {
            let n = hit.len();
            (Strategy::PercussionFill, n, n.min(gap), 0.65)
        } else {
            if end.rms > peak * 0.78 || end.rms < 0.0001 || end.bass > 0.82 {
                return None;
            }
            let benefit = 0.32 + (gap as f32 / f.ms(700) as f32).min(1.0) * 0.25;
            (Strategy::ReverbTail, f.ms(450), f.ms(450), benefit)
        };
        let head = head.min(clear).min(self.limit - tail);
        if head < f.ms(100) {
            return None;
        }
        let time = Timeline::consecutive(tail, head);
        Some(Candidate {
            strategy: bridge,
            time,
            fade: tail..tail + head,
            layer: drum_hit.map_or(Layer::None, Layer::Drum),
            bass_swap: false,
            benefit,
        })
    }
}
