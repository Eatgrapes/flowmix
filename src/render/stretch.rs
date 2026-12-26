use crate::{Context, TrackView, playback::Clock};
use audio_stretch::{AudioInput, Stretch};

struct Interleaved<'a> {
    data: &'a [f32],
    channels: usize,
}

impl AudioInput<f32> for Interleaved<'_> {
    fn channels(&self) -> usize {
        self.channels
    }
    fn sample(&self, channel: usize, index: usize) -> f32 {
        self.data[index * self.channels + channel]
    }
}

/// Run from the unmodified end towards the quiet end of the fade. This keeps
/// any accumulated phase drift away from the splice back to the original B.
pub(super) fn warp(
    track: TrackView<'_>,
    clock: &Clock,
    reverse: bool,
    result: &mut Vec<f32>,
    context: Context,
) -> bool {
    let channels = track.format.channels();
    let mut stretch = Stretch::with_seed(1);
    stretch.preset_default(channels, track.format.sample_rate() as f32, false);
    if context.expired() {
        return false;
    }
    let lookahead = stretch.output_latency();
    let latency = stretch.input_latency();
    let preroll = stretch.block_samples();
    let source_at = |t: usize| {
        if t > clock.length {
            clock.consumed + t - clock.length
        } else if reverse {
            clock.consumed - clock.at(clock.length - t)
        } else {
            clock.at(t)
        }
    };
    let mut source = vec![0.0; (preroll + clock.consumed + latency + lookahead) * channels];
    let offset = track.frames() - clock.consumed;
    let available = preroll.min(offset);
    let begin = (preroll - available) * channels;
    let length = (available + clock.consumed) * channels;
    if reverse {
        let out = source[begin..begin + length].chunks_exact_mut(channels);
        for (dst, src) in out.zip(track.samples[..length].rchunks_exact(channels)) {
            dst.copy_from_slice(src);
        }
    } else {
        source[begin..begin + length]
            .copy_from_slice(&track.samples[track.samples.len() - length..]);
    }
    let output_frames = preroll + clock.length;
    result.resize(output_frames * channels, 0.0);
    let input_end = |out: usize| {
        let future = out + lookahead;
        latency
            + if future <= preroll {
                future
            } else {
                preroll + source_at(future - preroll)
            }
    };
    let mut read = input_end(0);
    stretch.output_seek(
        &Interleaved {
            data: &source,
            channels,
        },
        read,
    );
    let step = stretch.interval_samples();
    for i in (0..output_frames).step_by(step) {
        if context.expired() {
            return false;
        }
        let end = (i + step).min(output_frames);
        let next = input_end(end);
        stretch.process_interleaved(
            &source[read * channels..next * channels],
            next - read,
            &mut result[i * channels..end * channels],
            end - i,
        );
        read = next;
    }
    let blend = track.format.ms(40).min(clock.length);
    for i in 0..blend {
        let x = i as f32 / blend as f32;
        let wet = x * x * (3.0 - 2.0 * x);
        for ch in 0..channels {
            let index = (preroll + i) * channels + ch;
            result[index] = source[index] + wet * (result[index] - source[index]);
        }
    }
    result.copy_within(preroll * channels.., 0);
    result.truncate(clock.length * channels);
    if reverse {
        for i in 0..clock.length / 2 {
            for ch in 0..channels {
                result.swap(i * channels + ch, (clock.length - 1 - i) * channels + ch);
            }
        }
    }
    true
}
