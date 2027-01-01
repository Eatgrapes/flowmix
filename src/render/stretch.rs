use crate::{Context, TrackView, playback::Clock};
use audio_stretch::{AudioInput, AudioOutput, Stretch};

// Address preroll, zero padding and reverse playback without copying the source.
struct Interleaved<T> {
    data: T,
    channels: usize,
    padding: usize,
    offset: usize,
    reverse: bool,
}

impl<T: AsRef<[f32]>> Interleaved<T> {
    fn index(&self, channel: usize, frame: usize) -> Option<usize> {
        let from = (self.offset + frame).checked_sub(self.padding)? * self.channels;
        let len = self.data.as_ref().len();
        if from >= len {
            return None;
        }
        let base = if self.reverse {
            len - self.channels - from
        } else {
            from
        };
        Some(base + channel)
    }

    fn read(&self, channel: usize, frame: usize) -> f32 {
        self.index(channel, frame)
            .map_or(0.0, |i| self.data.as_ref()[i])
    }
}

impl AudioInput<f32> for Interleaved<&[f32]> {
    fn channels(&self) -> usize {
        self.channels
    }
    fn sample(&self, channel: usize, index: usize) -> f32 {
        self.read(channel, index)
    }
}

impl AudioOutput<f32> for Interleaved<&mut [f32]> {
    fn channels(&self) -> usize {
        self.channels
    }
    fn sample(&self, channel: usize, index: usize) -> f32 {
        self.read(channel, index)
    }
    fn set_sample(&mut self, channel: usize, index: usize, value: f32) {
        if let Some(i) = self.index(channel, index) {
            self.data[i] = value;
        }
    }
}

/// Run from the unmodified end towards the quiet end of the fade. This keeps
/// any accumulated phase drift away from the splice back to the original B.
pub(super) fn warp(
    track: TrackView<'_>,
    clock: &Clock,
    reverse: bool,
    percussive: bool,
    result: &mut Vec<f32>,
    context: Context,
) -> bool {
    let channels = track.format.channels();
    let mut stretch = Stretch::with_seed(1);
    if percussive {
        stretch.configure(channels, track.format.ms(64), track.format.ms(16), false);
    } else {
        stretch.preset_default(channels, track.format.sample_rate() as f32, false);
    }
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
    let available = preroll.min(track.frames() - clock.consumed);
    let length = (available + clock.consumed) * channels;
    let mut source = Interleaved {
        data: if reverse {
            &track.samples[..length]
        } else {
            &track.samples[track.samples.len() - length..]
        },
        channels,
        padding: preroll - available,
        offset: 0,
        reverse,
    };
    let output_frames = preroll + clock.length;
    result.resize(clock.length * channels, 0.0);
    let mut output = Interleaved {
        data: result.as_mut_slice(),
        channels,
        padding: preroll,
        offset: 0,
        reverse,
    };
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
    stretch.output_seek(&source, read);
    let step = stretch.interval_samples();
    for i in (0..output_frames).step_by(step) {
        if context.expired() {
            return false;
        }
        let end = (i + step).min(output_frames);
        let next = input_end(end);
        source.offset = read;
        output.offset = i;
        stretch.process(&source, next - read, &mut output, end - i);
        read = next;
    }
    source.offset = preroll;
    output.offset = preroll;
    let blend = track.format.ms(40).min(clock.length);
    for i in 0..blend {
        let x = i as f32 / blend as f32;
        let wet = x * x * (3.0 - 2.0 * x);
        for ch in 0..channels {
            let dry = source.read(ch, i);
            output.set_sample(ch, i, dry + wet * (output.read(ch, i) - dry));
        }
    }
    true
}
