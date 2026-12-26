use super::gain::smooth;
use crate::plan::{Candidate, Pair};

pub(super) fn render(pair: &Pair<'_>, plan: &Candidate, output: &mut [f32]) {
    let track = pair.a.track;
    let f = track.format;
    let c = f.channels();
    let count = plan.time.a.consumed;
    let (tail, head) = output.split_at_mut(count * c);
    tail.copy_from_slice(&track.samples[track.samples.len() - tail.len()..]);
    head.copy_from_slice(&pair.b.track.samples[..head.len()]);
    let n = head.len() / c;
    let ramp = f.ms(8).min(count);
    for (i, frame) in tail.chunks_exact_mut(c).rev().take(ramp).enumerate() {
        let g = smooth(i as f32 / ramp as f32);
        for sample in frame {
            *sample *= g;
        }
    }
    if head[..c].iter().any(|s| s.abs() > 1e-4) {
        let ramp = f.ms(2);
        for (i, frame) in head.chunks_exact_mut(c).take(ramp).enumerate() {
            let g = smooth(i as f32 / ramp as f32);
            for sample in frame {
                *sample *= g;
            }
        }
    }
    if let Some(hit) = &plan.drum_hit {
        let drums = track.drums.expect("fill candidates require a drum stem");
        let source = &drums[hit.start * c..hit.end * c];
        for i in 0..n {
            let attack = smooth(i as f32 / f.ms(3) as f32);
            let release = smooth((n - 1 - i) as f32 / f.ms(65) as f32);
            let gain = 0.55 * attack * release;
            for ch in 0..c {
                head[i * c + ch] += gain * source[i * c + ch];
            }
        }
        return;
    }

    let mut low = [0.0; 2];
    let dry = &track.samples[track.samples.len() - tail.len()..];
    let cutoff = 1.0 - (-std::f32::consts::TAU * 230.0 / f.sample_rate() as f32).exp();
    // Coprime-ish delays diffuse the last event. Feed only the wet signal
    // back into each line, never the next song.
    for (delay_ms, feedback) in [(29, 0.61), (37, 0.59), (43, 0.53), (53, 0.48)] {
        let delay = f.ms(delay_ms);
        let mut line = vec![0.0; delay * c];
        low.fill(0.0);
        for i in 0..count + n {
            let j = i % delay * c;
            if i < count {
                for ch in 0..c {
                    let x = dry[i * c + ch];
                    low[ch] += cutoff * (x - low[ch]);
                    line[j + ch] = (x - low[ch]) + feedback * line[j + ch];
                }
            } else {
                let t = i - count;
                let gain = 0.085
                    * smooth(t as f32 / f.ms(5) as f32)
                    * smooth((n - 1 - t) as f32 / n as f32);
                for ch in 0..c {
                    head[t * c + ch] += gain * line[j + ch];
                    line[j + ch] *= feedback;
                }
            }
        }
    }
}
