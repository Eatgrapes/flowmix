use super::{Analyzed, Block, Boundary, Summary};
use crate::{Beat, Context, Error, Format, NeuralBeats, TrackView, VocalSeparator};
use std::{env, path::Path, sync::Arc};

#[derive(Default)]
pub(crate) enum Inference {
    #[default]
    Auto,
    Off,
    Loaded(Box<Models>),
}

pub(crate) struct Models {
    beats: NeuralBeats,
    separator: VocalSeparator,
    head: Option<Prediction>,
    tail: Option<Prediction>,
}

pub(super) struct Prediction {
    key: (Format, u64, usize, u128),
    beats: Option<Vec<Beat>>,
    pub(super) vocals: Option<Arc<[f32]>>,
    descriptors: Option<(Vec<Block>, Summary)>,
}

impl Prediction {
    fn plain(track: TrackView<'_>) -> bool {
        #[cfg(feature = "lyrics")]
        if !track.lyrics.is_empty() {
            return false;
        }
        track.beats.is_empty() && track.vocals.is_none() && track.drums.is_none()
    }

    pub(super) fn recall<'a>(&self, track: TrackView<'a>, side: Boundary) -> Option<Analyzed<'a>> {
        let (blocks, info) = self.descriptors.as_ref()?;
        Self::plain(track).then(|| Analyzed {
            track,
            side,
            hop: track.format.ms(10),
            blocks: blocks.clone(),
            info: info.clone(),
            predicted_vocals: self.vocals.clone(),
        })
    }

    pub(super) fn remember(&mut self, analyzed: &Analyzed<'_>) {
        if Self::plain(analyzed.track) {
            self.descriptors = Some((analyzed.blocks.clone(), analyzed.info.clone()));
        }
    }

    pub fn attach<'a>(&'a self, track: TrackView<'a>) -> TrackView<'a> {
        TrackView {
            beats: if track.beats.is_empty() {
                self.beats.as_deref().unwrap_or_default()
            } else {
                track.beats
            },
            vocals: track.vocals.or(self.vocals.as_deref()),
            ..track
        }
    }
}

impl Inference {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let beats = NeuralBeats::load(
            dir.join("mel_spectrogram.onnx"),
            dir.join("beat_this_small.onnx"),
        )?;
        let separator =
            VocalSeparator::load(dir.join("vocals.onnx"), dir.join("accompaniment.onnx"))?;
        Ok(Self::Loaded(Box::new(Models {
            beats,
            separator,
            head: None,
            tail: None,
        })))
    }

    pub(super) fn predict(
        &mut self,
        track: TrackView<'_>,
        mono: &[f32],
        side: Boundary,
        context: Context,
    ) -> Result<Option<&mut Prediction>, Error> {
        if context.expired() || (!track.beats.is_empty() && track.vocals.is_some()) {
            return Ok(None);
        }
        if matches!(self, Self::Auto) {
            *self = if let Some(dir) = env::var_os("FLOWMIX_MODEL_DIR") {
                Self::load(Path::new(&dir))?
            } else if Path::new("models/beat_this_small.onnx").is_file() {
                Self::load(Path::new("models"))?
            } else {
                Self::Off
            };
        }
        let Self::Loaded(models) = self else {
            return Ok(None);
        };
        // Decoders reuse buffers. Fingerprint all samples without retaining a PCM copy.
        let hash = xxhash_rust::xxh3::xxh3_128(bytemuck::cast_slice(track.samples));
        let key = (track.format, track.start, track.frames(), hash);
        let slot = match side {
            Boundary::Head => &mut models.head,
            Boundary::Tail => &mut models.tail,
        };
        if slot.as_ref().is_none_or(|p| p.key != key) {
            *slot = Some(Prediction {
                key,
                beats: None,
                vocals: None,
                descriptors: None,
            });
        }
        let prediction = slot.as_mut().unwrap();
        if track.beats.is_empty() && prediction.beats.is_none() && !context.expired() {
            let beats = models.beats.detect_mono(track, mono, context);
            if context.expired() {
                return Ok(None);
            }
            prediction.beats = Some(beats?);
        }
        if track.vocals.is_none() && prediction.vocals.is_none() && !context.expired() {
            prediction.vocals = models.separator.separate(track, context)?.map(Into::into);
        }
        Ok(Some(prediction))
    }
}
