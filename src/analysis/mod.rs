mod foreground;
#[cfg(feature = "ai")]
mod inference;
#[cfg(feature = "neural-beats")]
mod neural;
mod rhythm;
mod spectrum;

#[cfg(feature = "ai")]
pub(crate) use inference::Inference;
#[cfg(feature = "neural-beats")]
pub use neural::NeuralBeats;
pub use rhythm::Rhythm;

use crate::{Context, Error, TrackView};
use ebur128::{EbuR128, Mode};
use spectrum::Spectrum;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    Head,
    Tail,
}

/// Lightweight descriptors for one boundary; loudness is in LUFS.
#[derive(Debug, Clone)]
pub struct Summary {
    pub rhythm: Option<Rhythm>,
    pub momentary: f32,
    pub short_term: f32,
    /// Number of low-energy frames at the edge, quantized to one analysis hop.
    pub quiet_frames: usize,
    /// Distance from this edge to the nearest protected foreground event.
    pub clear_frames: usize,
    pub used_lyrics: bool,
    pub used_vocal_stem: bool,
    /// At least one local model supplied a prediction, fresh or cached.
    pub used_ai: bool,
}

#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Block {
    pub rms: f32,
    pub onset: f32,
    pub bass: f32,
    pub flux: f32,
    pub kick: f32,
    pub width: f32,
    pub brightness: f32,
    pub chroma: [f32; 12],
    pub tonality: f32,
    pub voice: f32,
    pub vocal_rms: f32,
    pub backing_rms: f32,
    pub lyric: bool,
}

/// A reusable boundary analysis tied to the exact borrowed PCM it describes.
pub struct Analyzed<'a> {
    pub(crate) track: TrackView<'a>,
    pub(crate) source_frames: usize,
    pub(crate) side: Boundary,
    pub(crate) hop: usize,
    pub(crate) blocks: Arc<Vec<Block>>,
    pub(crate) info: Summary,
    #[cfg(feature = "ai")]
    predicted_vocals: Option<Arc<Vec<f32>>>,
}

impl Analyzed<'_> {
    pub fn summary(&self) -> &Summary {
        &self.info
    }
    pub fn boundary(&self) -> Boundary {
        self.side
    }

    pub(crate) fn vocals(&self) -> Option<&[f32]> {
        let vocals = self.track.vocals;
        #[cfg(feature = "ai")]
        let vocals = vocals.or(self.predicted_vocals.as_deref().map(Vec::as_slice));
        vocals
    }

    pub(crate) fn edge(&self, distance: usize) -> Block {
        let frame = match self.side {
            Boundary::Head => distance,
            Boundary::Tail => self.track.frames().saturating_sub(1 + distance),
        };
        self.blocks[(frame / self.hop).min(self.blocks.len() - 1)]
    }

    pub(crate) fn span(&self, frames: usize) -> &[Block] {
        let frames = frames.min(self.track.frames());
        match self.side {
            Boundary::Head => &self.blocks[..frames.div_ceil(self.hop)],
            Boundary::Tail if frames == 0 => &[],
            Boundary::Tail => &self.blocks[(self.track.frames() - frames) / self.hop..],
        }
    }
}

#[derive(Default)]
pub(crate) struct Analyzer {
    spectrum: Option<Spectrum>,
    #[cfg(feature = "ai")]
    pub(crate) inference: Inference,
}

impl Analyzer {
    pub fn run<'a>(
        &mut self,
        track: TrackView<'a>,
        side: Boundary,
        context: Context,
    ) -> Result<Option<Analyzed<'a>>, Error> {
        let format = track.format;
        let source_frames = track.frames();
        let frames = context.mode.search(side).map_or_else(
            || source_frames.min(format.ms(30_000)),
            |window| window.frames(format, source_frames),
        );
        let start = match side {
            Boundary::Tail => track.frames() - frames,
            Boundary::Head if track.start == 0 => 0,
            Boundary::Head => return Err(Error::FrameRange),
        };
        let track = track.window(start..start + frames);
        track.check_signal()?;
        if context.expired() {
            return Ok(None);
        }
        #[cfg(feature = "ai")]
        let key = self.inference.key(track);
        #[cfg(feature = "ai")]
        if let Some(cached) =
            key.and_then(|key| self.inference.recall(key, track, side, source_frames))
        {
            return Ok(Some(cached));
        }
        let hop = format.ms(10);
        let channels = format.channels();
        let mut blocks = Vec::with_capacity(frames.div_ceil(hop));
        let mut max_rms = 0.0f32;
        let mut previous = 0.0;
        for (i, pcm) in track.samples.chunks(hop * channels).enumerate() {
            let rms = mean_square(pcm).sqrt();
            let drum = track.drums.map_or(rms, |drums| {
                let from = i * hop * channels;
                mean_square(&drums[from..from + pcm.len()]).sqrt()
            });
            max_rms = max_rms.max(rms);
            let onset = ((drum - previous) / (drum + 1e-7)).max(0.0);
            previous = drum;
            blocks.push(Block {
                rms,
                onset,
                ..Block::default()
            });
        }
        #[cfg(feature = "ai")]
        let mut prediction = None;
        if max_rms > 1e-6 {
            let sign = stereo_polarity(track);
            #[cfg(feature = "ai")]
            if let Some(key) = key {
                prediction = self.inference.predict(key, track, sign, side, context)?;
                if context.expired() {
                    return Ok(None);
                }
            }
            let spectrum = self
                .spectrum
                .take()
                .filter(|s| s.rate == format.sample_rate())
                .unwrap_or_else(|| Spectrum::new(format));
            let spectrum = self.spectrum.insert(spectrum);
            spectrum.reset();
            for (i, block) in blocks.iter_mut().enumerate() {
                if i % 64 == 0 && context.expired() {
                    return Ok(None);
                }
                spectrum.measure(track, sign, (i * hop + hop / 2).min(frames), block);
                block.onset = block.onset.max(block.flux * 0.78);
            }
        }
        let floor = (max_rms * 0.005).clamp(0.00001, 0.0006);
        let quiet = |b: &&Block| b.rms <= floor;
        let quiet_blocks = match side {
            Boundary::Head => blocks.iter().take_while(quiet).count(),
            Boundary::Tail => blocks.iter().rev().take_while(quiet).count(),
        };
        let quiet_frames = match side {
            Boundary::Head => (quiet_blocks * hop).min(frames),
            Boundary::Tail => frames.saturating_sub((blocks.len() - quiet_blocks) * hop),
        };
        if context.expired() {
            return Ok(None);
        }
        #[cfg(feature = "ai")]
        let (input, used_ai) = (
            prediction.as_ref().map_or(track, |p| p.attach(track)),
            prediction.is_some(),
        );
        #[cfg(not(feature = "ai"))]
        let (input, used_ai) = (track, false);
        let (clear_frames, used_lyrics) = foreground::mark(input, side, hop, &mut blocks, floor)?;
        let rhythm = if !input.beats.is_empty() {
            Rhythm::supplied(input, input.beats)
        } else {
            rhythm::detect(track, &blocks, hop, side)
        };
        let (momentary, short_term) = loudness(track, side)?;
        let info = Summary {
            rhythm,
            momentary,
            short_term,
            quiet_frames,
            clear_frames,
            used_lyrics,
            used_vocal_stem: input.vocals.is_some(),
            used_ai,
        };
        let analyzed = Analyzed {
            track,
            source_frames,
            side,
            hop,
            blocks: Arc::new(blocks),
            info,
            #[cfg(feature = "ai")]
            predicted_vocals: prediction.as_ref().and_then(|p| p.vocals.clone()),
        };
        #[cfg(feature = "ai")]
        if let Some(prediction) = prediction {
            prediction.remember(&analyzed);
        }
        Ok(Some(analyzed))
    }
}

pub(crate) fn mean_square(samples: &[f32]) -> f32 {
    let mut sum = [0.0; 4];
    let (chunks, rest) = samples.as_chunks::<4>();
    for frame in chunks {
        for i in 0..4 {
            sum[i] += frame[i] * frame[i];
        }
    }
    (sum.iter().sum::<f32>() + rest.iter().map(|x| x * x).sum::<f32>())
        / samples.len().max(1) as f32
}

pub(crate) fn chroma_similarity(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    (ab / (aa * bb).sqrt().max(1e-9)).min(1.0)
}

fn stereo_polarity(track: TrackView<'_>) -> f32 {
    if track.format.channels() == 1 {
        return 1.0;
    }
    let pairs = track.samples.as_chunks::<2>().0;
    // Select one polarity for the whole track, including when it is streamed
    // in blocks. Treat a mid channel below 5% of stereo power as cancellation.
    let (mut mid, mut total) = (0.0, 0.0);
    for &[l, r] in pairs {
        mid += f64::from((l + r).powi(2));
        total += f64::from(l * l + r * r);
    }
    if mid < 0.1 * total { -1.0 } else { 1.0 }
}

fn loudness(track: TrackView<'_>, side: Boundary) -> Result<(f32, f32), Error> {
    let format = track.format;
    let n = track.frames().min(format.ms(3000));
    let mut meter = EbuR128::new(format.channels() as u32, format.sample_rate(), Mode::S)?;
    let from = if side == Boundary::Tail {
        track.frames() - n
    } else {
        0
    };
    let pcm = track.window(from..from + n).samples;
    let early = if side == Boundary::Head {
        n.min(format.ms(400))
    } else {
        n
    };
    let (first, rest) = pcm.split_at(early * format.channels());
    meter.add_frames_f32(first)?;
    let momentary = meter.loudness_momentary()? as f32;
    meter.add_frames_f32(rest)?;
    Ok((momentary, meter.loudness_shortterm()? as f32))
}
