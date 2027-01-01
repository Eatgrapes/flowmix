use super::gain::smooth;
use crate::plan::{
    Candidate, Pair,
    stems::{Blend, Part},
};
use std::f32::consts::TAU;

pub(super) fn render(pair: &Pair<'_>, plan: &Candidate, blend: &Blend, output: &mut [f32]) {
    let (a, b) = (pair.a, pair.b);
    let f = a.track.format;
    let c = f.channels();
    let time = &plan.time;
    let from = (a.track.frames() - time.extent_a()) * c;
    let left = &a.track.samples[from..];
    let lead_a = &a.vocals().unwrap()[from..];
    let right = b.track.samples;
    let lead_b = b.vocals().unwrap();
    let pole = 1.0 - (-TAU * 145.0 / f.sample_rate() as f32).exp();
    let air = 1.0 - (-TAU * 8_000.0 / f.sample_rate() as f32).exp();
    let clean = matches!(
        blend.part,
        Part::Backing { .. }
            | Part::Cut {
                instrumental: false,
                ..
            }
    );
    let mut low_a = [0.0; 2];
    let mut low_b = [0.0; 2];
    let mut filtered = [0.0; 2];
    let mut bleed = 0.0;
    let follow = 1.0 - (-1.0 / f.ms(18) as f32).exp();
    let mut target = 0.0;
    let mut attack_strength = 0.0;
    let anticipate = f.ms(16);
    let decay = f.ms(100).min(blend.beat / 3);
    let count = output.len() / c;
    let beat = blend.beat as f32;
    let handover = blend.handover as f32;
    let cross = f.ms(40) as f32;
    for (i, frame) in output.chunks_exact_mut(c).enumerate() {
        let t = i as f32;
        let progress = smooth(t / handover);
        let arrival = smooth(t / (3.5 * beat));
        let settle = smooth((t - handover) / (count - 1 - blend.handover).max(1) as f32);
        let bass = smooth((t - handover + 0.25 * beat) / (0.25 * beat));
        let mut voice_a = 1.0 - 0.10 * arrival;
        let mut music_a = 1.0 - 0.16 * arrival - 0.37 * progress;
        let mut music_b = arrival * (blend.gain + (1.0 - blend.gain) * settle);
        // Keep the outgoing kick at unity on a locked grid. Make space for
        // its attack in the incoming backing, then exchange bass on the one.
        if blend.locked && i < blend.handover {
            let until = (blend.handover - i) % blend.beat;
            if until == anticipate || i == 0 {
                let hit = i + until;
                let distance = time.extent_a().saturating_sub(hit + f.ms(30));
                attack_strength = (a.edge(distance).bass * 2.0).min(1.0);
            }
            let envelope = if until <= anticipate {
                1.0 - smooth(until as f32 / anticipate as f32)
            } else {
                1.0 - smooth((blend.beat - until) as f32 / decay as f32)
            };
            let accent = envelope * attack_strength * (1.0 - bass);
            music_a += (1.0 - music_a) * accent;
            if !blend.matching_attack {
                music_b *= 1.0 - 0.25 * accent;
            }
        }
        let mut voice_b = music_b;
        let mut dry_b = 0.0;
        let mut index = time.trim_b + i;
        match blend.part {
            Part::Intro => {
                voice_a *= 1.0 - settle;
                music_a *= 1.0 - settle;
            }
            Part::Backing { from } => {
                index = from + i.min(blend.handover - 1);
                voice_b = 0.0;
                music_b *= 1.0 - smooth((t - handover + beat * 0.35) / (beat * 0.35));
                music_a *= 1.0 - settle;
                voice_a *= 1.0 - settle;
                dry_b = smooth(i.saturating_sub(time.b.offset) as f32 / f.ms(5) as f32);
            }
            Part::Cut {
                release,
                attack,
                instrumental,
            } => {
                voice_a *= 1.0 - 0.55 * smooth((t - (handover - beat)) / beat.max(1.0));
                music_a *= 1.0 - smooth((t - handover + 0.25 * beat) / (0.75 * beat));
                voice_a *= 1.0 - smooth(0.5 + (t - release as f32) / (2.0 * cross));
                music_b += (1.0 - music_b) * bass;
                voice_b = if instrumental {
                    music_b
                } else {
                    smooth(0.5 + (t - attack as f32) / (2.0 * cross)) * (0.40 + 0.60 * settle)
                };
            }
        }
        if clean && i < blend.handover && i.is_multiple_of(b.hop) {
            let from = index.saturating_sub(b.hop) * c;
            let to = (index + 2 * b.hop).min(b.track.frames()) * c;
            let mut shared = 0.0;
            let mut power = 0.0;
            for (&sample, &vocal) in right[from..to].iter().zip(&lead_b[from..to]) {
                shared += (sample - vocal) * vocal;
                power += vocal * vocal;
            }
            target = (shared / (power + 1e-6)).clamp(0.0, 0.30);
        }
        bleed += follow * (target - bleed);
        for ch in 0..c {
            let j = i * c + ch;
            let k = index * c + ch;
            let ma = left[j] - lead_a[j];
            let mb = right[k] - (1.0 + bleed * (1.0 - bass)) * lead_b[k];
            low_a[ch] += pole * (ma - low_a[ch]);
            low_b[ch] += pole * (mb - low_b[ch]);
            // Keep one bass line through the last beat, even under a sparse pickup.
            let outgoing =
                voice_a * lead_a[j] + music_a * (ma - low_a[ch]) + (1.0 - bass) * low_a[ch];
            filtered[ch] += air * (mb - filtered[ch]);
            let backing = mb + (filtered[ch] - mb) * (1.0 - bass);
            let incoming = voice_b * lead_b[k] + music_b * (backing - (1.0 - bass) * low_b[ch]);
            frame[ch] = outgoing + incoming;
            if dry_b > 0.0 {
                let p = (i - time.b.offset) * c + ch;
                frame[ch] += dry_b * (right[p] - 0.60 * (1.0 - settle) * lead_b[p]);
            }
        }
    }
    limit_transients(output, c, f.ms(3));
    output[..c].copy_from_slice(&left[..c]);
    let end = time.resume_b() * c;
    output[(count - 1) * c..].copy_from_slice(&right[end - c..end]);
}

// Use the same gain for both channels. Attack in advance of a transient and
// release across adjacent beats, leaving final intersample checks to the meter.
pub(super) fn limit_transients(pcm: &mut [f32], channels: usize, hop: usize) {
    let width = channels * hop;
    let mut gains = vec![1.0f32; pcm.len().div_ceil(width) + 1];
    for (i, block) in pcm.chunks(width).enumerate() {
        let peak = block.iter().map(|x| x.abs()).fold(0.0, f32::max);
        if peak > 0.93 {
            let scale = 0.93 / peak;
            gains[i] = gains[i].min(scale);
            gains[i + 1] = scale;
        }
    }
    for i in (0..gains.len() - 1).rev() {
        gains[i] = gains[i].min(gains[i + 1] + 0.13);
    }
    for i in 1..gains.len() {
        gains[i] = gains[i].min(gains[i - 1] + 0.018);
    }
    let frames = pcm.len() / channels;
    for (k, block) in pcm.chunks_mut(width).enumerate() {
        if gains[k] == 1.0 && gains[k + 1] == 1.0 {
            continue;
        }
        for (i, frame) in block.chunks_exact_mut(channels).enumerate() {
            let n = k * hop + i;
            let edge = smooth(n.min(frames - 1 - n) as f32 / (hop * 2) as f32);
            let gain = gains[k] + (gains[k + 1] - gains[k]) * (i as f32 / hop as f32);
            for sample in frame {
                *sample *= 1.0 + edge * (gain - 1.0);
            }
        }
    }
}
