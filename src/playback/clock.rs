/// The outgoing and incoming source frames heard at the same output instant.
/// A generated tail or percussion fill need not advance either track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourcePosition {
    pub a: Option<u64>,
    pub b: Option<u64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Clock {
    pub offset: usize,
    pub length: usize,
    pub consumed: usize,
    pub(crate) warp: Option<Warp>,
}

#[derive(Clone, Debug)]
pub(crate) struct Warp {
    pub lead: usize,
    pub span: usize,
    /// Relative change of beat rate across the common output interval.
    pub bend: f64,
    /// Source distances at consecutive beat boundaries, including both ends.
    pub beats: Vec<usize>,
}

impl Clock {
    pub fn linear(offset: usize, frames: usize) -> Self {
        Self {
            offset,
            length: frames,
            consumed: frames,
            warp: None,
        }
    }

    pub fn end(&self) -> usize {
        self.offset + self.length
    }

    pub fn at(&self, output: usize) -> usize {
        if output >= self.length {
            return self.consumed;
        }
        let Some(warp) = &self.warp else {
            return output;
        };
        if output <= warp.lead {
            return output;
        }
        if output >= warp.lead + warp.span {
            return self.consumed - (self.length - output);
        }
        let x = (output - warp.lead) as f64 / warp.span as f64;
        // Integral of a smoothstep tempo ramp with unit mean speed.
        let phase = x + warp.bend * (x * x * x * (1.0 - 0.5 * x) - 0.5 * x);
        let n = warp.beats.len() - 1;
        let beat = phase * n as f64;
        let i = (beat as usize).min(n - 1);
        let width = warp.beats[i + 1] - warp.beats[i];
        warp.lead + warp.beats[i] + ((beat - i as f64) * width as f64).round() as usize
    }

    pub fn position(&self, frame: usize) -> Option<usize> {
        (self.offset..self.end())
            .contains(&frame)
            .then(|| self.at(frame - self.offset).min(self.consumed - 1))
    }

    pub fn output_at(&self, source: usize) -> usize {
        if self.warp.is_none() {
            return self.offset + source.min(self.consumed);
        }
        let mut lo = 0;
        let mut hi = self.length;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.at(mid) < source {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        self.offset + lo
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Timeline {
    pub a: Clock,
    pub b: Clock,
    pub trim_a: usize,
    pub trim_b: usize,
}

impl Timeline {
    pub fn new(a: Clock, b: Clock) -> Self {
        Self {
            a,
            b,
            trim_a: 0,
            trim_b: 0,
        }
    }

    pub fn extent_a(&self) -> usize {
        self.trim_a + self.a.consumed
    }

    pub fn resume_b(&self) -> usize {
        self.trim_b + self.b.consumed
    }

    pub fn consecutive(tail: usize, head: usize) -> Self {
        Self::new(Clock::linear(0, tail), Clock::linear(tail, head))
    }

    pub fn overlap(frames: usize) -> Self {
        Self::new(Clock::linear(0, frames), Clock::linear(0, frames))
    }

    pub fn frames(&self) -> usize {
        self.a.end().max(self.b.end())
    }
}
