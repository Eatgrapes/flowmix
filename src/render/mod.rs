mod bridge;
mod check;
mod gain;
mod phrase;
mod stems;
#[cfg(feature = "stretch")]
mod stretch;

use crate::{
    Context, Decision, Error, Prepared, Reason, Strategy, TrackView,
    plan::{Candidate, Layer, Pair},
    playback::Timeline,
};

#[derive(Default)]
pub(crate) struct Renderer {
    pub(crate) min_score: Option<f32>,
    phrase: phrase::Mixer,
    scratch: Vec<f32>,
    #[cfg(feature = "stretch")]
    left: Vec<f32>,
    #[cfg(feature = "stretch")]
    right: Vec<f32>,
}

impl Renderer {
    pub fn choose(&mut self, pair: Pair<'_>, context: Context) -> Result<Prepared, Error> {
        let format = pair.a.track.format;
        let end = pair.a.track.end();
        if pair.limit < format.ms(10) {
            return Ok(Prepared::direct(format, end, Reason::NoRoom));
        }
        let mut winner = Prepared::direct(format, end, pair.baseline());
        let reference = check::Reference::new(&pair);
        let mut best = f32::NEG_INFINITY;
        let mut evaluated = 0;
        for plan in pair.candidates() {
            if (plan.strategy == Strategy::StemBlend
                && winner.decision.strategy == Strategy::AutoMix)
                || !reference.can_beat(&plan, best)
            {
                continue;
            }
            if context.expired() || !self.render(&pair, &plan, context)? {
                break;
            }
            evaluated += 1;
            let c = format.channels();
            let cut = pair.a.track.frames() - plan.time.extent_a();
            let before = &pair.a.track.samples[..cut * c];
            let after = &pair.b.track.samples[plan.time.resume_b() * c..];
            let Some(true_peak) = check::control_peak(format, before, &mut self.scratch, after)?
            else {
                continue;
            };
            let score = reference.evaluate(&pair, &plan, &self.scratch);
            if score > best {
                best = score;
                if score <= 0.095 {
                    continue;
                }
                let decision = Decision {
                    strategy: plan.strategy,
                    reason: plan.reason(),
                    score: None,
                    evaluated,
                    true_peak: Some(true_peak),
                    bass_swap: plan.bass_swap,
                };
                std::mem::swap(&mut winner.audio, &mut self.scratch);
                winner.start_a = end - plan.time.extent_a() as u64;
                winner.timeline = plan.time;
                winner.decision = decision;
            }
        }
        let score = best.is_finite().then(|| check::points(best));
        if let Some(minimum) = self.min_score {
            if score.is_none_or(|value| value < minimum) {
                winner = Prepared::direct(format, end, Reason::BelowThreshold);
            }
        } else if winner.audio.is_empty() && !context.expired() {
            bridge::declick(&pair, &mut winner)?;
        }
        winner.decision.score = score;
        if context.expired() {
            winner = Prepared::direct(format, end, Reason::Deadline);
        }
        winner.decision.evaluated = evaluated;
        Ok(winner)
    }

    fn render(
        &mut self,
        pair: &Pair<'_>,
        plan: &Candidate,
        context: Context,
    ) -> Result<bool, Error> {
        let a = pair.a.track;
        let b = pair.b.track;
        let format = a.format;
        let samples = plan.time.frames() * format.channels();
        self.scratch.resize(samples, 0.0);
        if let Layer::Stems(blend) = &plan.layer {
            stems::render(pair, plan, blend, &mut self.scratch);
            return Ok(!context.expired());
        }
        if matches!(
            plan.strategy,
            Strategy::ReverbTail | Strategy::PercussionFill
        ) {
            bridge::render(pair, plan, &mut self.scratch);
            return Ok(!context.expired());
        }
        let from = a.frames() - plan.time.extent_a();
        let c = format.channels();
        let range_a = from * c..(a.frames() - plan.time.trim_a) * c;
        let range_b = plan.time.trim_b * c..plan.time.resume_b() * c;
        let left = &a.samples[range_a.clone()];
        let right = &b.samples[range_b.clone()];
        #[cfg(feature = "stretch")]
        let (left, right) = if plan.time.a.warp.is_some() {
            let a = a.window(0..a.frames() - plan.time.trim_a);
            let b = b.window(plan.time.trim_b..b.frames());
            let [drums_a, drums_b] = match &plan.layer {
                Layer::Phrase(blend) => blend.percussive,
                _ => [false; 2],
            };
            if !stretch::warp(a, &plan.time.a, false, drums_a, &mut self.left, context)
                || !stretch::warp(b, &plan.time.b, true, drums_b, &mut self.right, context)
            {
                return Ok(false);
            }
            (self.left.as_slice(), self.right.as_slice())
        } else {
            (left, right)
        };
        if let Layer::Phrase(blend) = &plan.layer {
            // A separated source remains phase-aligned only on a linear clock.
            let stems = if plan.time.a.warp.is_none() {
                [
                    pair.a.vocals().map(|x| &x[range_a]),
                    pair.b.vocals().map(|x| &x[range_b]),
                ]
            } else {
                [None, None]
            };
            return self.phrase.mix(
                [left, right],
                stems,
                format,
                blend,
                &mut self.scratch,
                context,
            );
        }
        let level = pair.a.info.short_term - pair.b.info.short_term;
        gain::mix(left, right, &mut self.scratch, format, plan, level);
        Ok(!context.expired())
    }

    pub fn skip(a: TrackView<'_>, b: TrackView<'_>, context: Context) -> Result<Prepared, Error> {
        let f = a.format;
        let start = context.committed_until.max(a.start);
        let left = (a.end() - start) as usize;
        let n = left.min(b.frames()).min(f.ms(45)).min(context.limit(f));
        if n < 2 {
            return Ok(Prepared::direct(f, start, Reason::UserSkip));
        }
        let cut = a.frames() - left;
        let before = &a.samples[..cut * f.channels()];
        let after = &b.samples[n * f.channels()..];
        let a = a.window(cut..cut + n);
        let b = b.window(0..n);
        a.check_signal()?;
        b.check_signal()?;
        let plan = Candidate {
            strategy: Strategy::Skip,
            time: Timeline::overlap(n),
            fade: 0..n,
            layer: Layer::None,
            bass_swap: false,
            benefit: 0.0,
        };
        let mut audio = vec![0.0; a.samples.len()];
        gain::mix(a.samples, b.samples, &mut audio, f, &plan, 0.0);
        let Some(peak) = check::control_peak(f, before, &mut audio, after)? else {
            return Ok(Prepared::direct(f, start, Reason::UserSkip));
        };
        Ok(Prepared {
            format: f,
            start_a: start,
            timeline: plan.time,
            audio,
            decision: Decision {
                strategy: Strategy::Skip,
                reason: Reason::UserSkip,
                score: None,
                evaluated: 1,
                true_peak: Some(peak),
                bass_swap: false,
            },
        })
    }
}
