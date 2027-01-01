use super::Pair;
use crate::{Strategy, analysis::Block, playback::Timeline};

// Dot product of tonal centroids (fifths, minor and major thirds) for two
// unit-sum chromagrams. Fold the symmetric interval classes to avoid trig.
pub(super) fn affinity(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let mut value = 0.0;
    for (i, x) in a.iter().enumerate() {
        let pair = |d: usize| b[(i + d) % 12] + b[(i + 12 - d) % 12];
        value += x
            * (b[i] - 0.44046 * pair(1) - 0.27778 * pair(2)
                + 0.11111 * pair(3)
                + 0.16667 * pair(4)
                + 0.32934 * pair(5)
                - 0.77778 * b[(i + 6) % 12]);
    }
    value
}

fn clash(a: Block, b: Block) -> f32 {
    let support = a.tonality.min(b.tonality);
    if support < 0.08 {
        return 0.0;
    }
    (-3.0 * affinity(&a.chroma, &b.chroma)).clamp(0.0, 1.0) * support
}

pub(super) fn overlap(
    pair: &Pair<'_>,
    strategy: Strategy,
    timeline: &Timeline,
) -> Option<(f32, bool)> {
    let len = timeline.frames();
    let hop = pair.a.hop;
    let mut voices = 0.0;
    let mut harmony = 0.0;
    let mut bass = 0.0;
    let mut collisions = 0.0;
    let mut count = 0.0f32;
    let mut loud_overlap = 0.0;
    for i in (0..len).step_by(hop) {
        let a = pair
            .a
            .edge(timeline.a.consumed.saturating_sub(timeline.a.at(i) + 1));
        let b = pair.b.edge(timeline.b.at(i));
        if a.rms.min(b.rms) > 0.0002 {
            let simultaneous = a.voice.min(b.voice);
            voices += simultaneous;
            harmony += clash(a, b);
            bass += a.bass.min(b.bass);
            collisions += (a.onset - b.onset).abs() * a.rms.min(b.rms) / a.rms.max(b.rms);
            loud_overlap += 1.0;
        }
        count += 1.0;
    }
    if voices > 0.38 * count && len > pair.a.track.format.ms(280) {
        return None;
    }
    let format = pair.a.track.format;
    let quiet = pair.a.info.quiet_frames + pair.b.info.quiet_frames;
    let duration = len.saturating_sub(quiet) as f32 / format.sample_rate() as f32;
    let open = (loud_overlap / count).min(1.0);
    let swap = bass > 0.16 * count && duration >= 0.8;
    let exposed = (duration / 1.4).min(1.0);
    let bass_cost = bass * if swap { 0.06 } else { 0.34 };
    let risk = (1.1 * voices + 0.88 * harmony + 0.42 * collisions + bass_cost) / count;
    let rhythmic = match (&pair.a.info.rhythm, &pair.b.info.rhythm) {
        (Some(a), Some(b)) if !matches!(strategy, Strategy::BeatMatch | Strategy::BeatHandoff) => {
            let mismatch = ((a.bpm() / b.bpm() - 1.0).abs() * 10.0).min(1.0);
            open * (0.16 + 0.5 * mismatch) * a.confidence().min(b.confidence())
        }
        _ => 0.0,
    };
    let coverage = 0.27 * len.min(quiet) as f32 / quiet.max(format.ms(800)) as f32;
    let benefit = 0.10 + 0.26 * (duration * 1.3).min(1.0) + 0.09 * (duration / 3.8).min(1.0)
        - 0.02 * duration
        + coverage
        - exposed * (risk + rhythmic);
    Some((benefit, swap))
}
