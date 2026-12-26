use super::{Prepared, SourcePosition};
use crate::{Error, TrackView};

/// A borrowing three-region reader. It owns no buffers and takes no locks.
pub struct Playback<'a> {
    prepared: &'a Prepared,
    regions: [&'a [f32]; 3],
    region: usize,
    offset: usize,
}

impl<'a> Playback<'a> {
    pub(super) fn new(
        prepared: &'a Prepared,
        a: TrackView<'a>,
        b: TrackView<'a>,
        cursor: u64,
    ) -> Result<Self, Error> {
        if a.format != prepared.format || b.format != prepared.format {
            return Err(Error::FormatMismatch);
        }
        let splice = prepared.splice();
        if cursor < a.start
            || cursor > splice.start_a
            || splice.start_a > a.end()
            || !(b.start..=b.end()).contains(&splice.resume_b)
        {
            return Err(Error::FrameRange);
        }
        let c = a.format.channels();
        let from = (cursor - a.start) as usize * c;
        let to = (splice.start_a - a.start) as usize * c;
        let after = (splice.resume_b - b.start) as usize * c;
        let mut reader = Self {
            prepared,
            regions: [&a.samples[from..to], prepared.audio(), &b.samples[after..]],
            region: 0,
            offset: 0,
        };
        reader.advance();
        Ok(reader)
    }

    fn advance(&mut self) {
        while self.region < 3 && self.offset == self.regions[self.region].len() {
            self.region += 1;
            self.offset = 0;
        }
    }

    pub fn is_finished(&self) -> bool {
        self.region == 3
    }

    /// Source clocks at the next unread output frame.
    pub fn position(&self) -> SourcePosition {
        let channels = self.prepared.format.channels();
        match self.region {
            0 => SourcePosition {
                a: Some(
                    self.prepared.start_a
                        - ((self.regions[0].len() - self.offset) / channels) as u64,
                ),
                b: None,
            },
            1 => self.prepared.position(self.offset / channels),
            2 => SourcePosition {
                a: None,
                b: Some((self.prepared.timeline.resume_b() + self.offset / channels) as u64),
            },
            _ => SourcePosition::default(),
        }
    }

    /// Copy whole interleaved frames and zero-fill an incomplete final block.
    /// Returns the actual number of frames, excluding any zero-fill.
    pub fn read(&mut self, output: &mut [f32]) -> Result<usize, Error> {
        let format = self.prepared.format;
        format.frames(output.len())?;
        let mut written = 0;
        while written < output.len() && self.region < 3 {
            let remaining = &self.regions[self.region][self.offset..];
            let count = remaining.len().min(output.len() - written);
            output[written..written + count].copy_from_slice(&remaining[..count]);
            self.offset += count;
            written += count;
            self.advance();
        }
        output[written..].fill(0.0);
        Ok(written / format.channels())
    }
}
