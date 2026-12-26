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
    cache: [Option<Prediction>; 2],
}

type Key = (Format, u64, usize, u128);

pub(super) struct Prediction {
    key: Key,
    beats: Option<Vec<Beat>>,
    pub(super) vocals: Option<Arc<Vec<f32>>>,
    descriptors: Option<(Arc<Vec<Block>>, Summary)>,
}

impl Prediction {
    fn plain(track: TrackView<'_>) -> bool {
        #[cfg(feature = "lyrics")]
        if !track.lyrics.is_empty() {
            return false;
        }
        track.beats.is_empty() && track.vocals.is_none() && track.drums.is_none()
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
            vocals: track.vocals.or(self.vocals.as_deref().map(Vec::as_slice)),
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
            cache: [None, None],
        })))
    }

    pub(super) fn key(&self, track: TrackView<'_>) -> Option<Key> {
        if matches!(self, Self::Off)
            || track.frames() < track.format.ms(1000)
            || (!track.beats.is_empty() && track.vocals.is_some())
        {
            return None;
        }
        // Decoders reuse buffers. Fingerprint all samples without retaining a PCM copy.
        let hash = xxhash_rust::xxh3::xxh3_128(bytemuck::cast_slice(track.samples));
        Some((track.format, track.start, track.frames(), hash))
    }

    pub(super) fn recall<'a>(
        &self,
        key: Key,
        track: TrackView<'a>,
        side: Boundary,
    ) -> Option<Analyzed<'a>> {
        let Self::Loaded(models) = self else {
            return None;
        };
        let prediction = models.cache[side as usize].as_ref()?;
        let (blocks, info) = prediction.descriptors.as_ref()?;
        (prediction.key == key && Prediction::plain(track)).then(|| Analyzed {
            track,
            side,
            hop: track.format.ms(10),
            blocks: Arc::clone(blocks),
            info: info.clone(),
            predicted_vocals: prediction.vocals.clone(),
        })
    }

    pub(super) fn predict(
        &mut self,
        key: Key,
        track: TrackView<'_>,
        mono: &[f32],
        side: Boundary,
        context: Context,
    ) -> Result<Option<&mut Prediction>, Error> {
        if context.expired() {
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
        let slot = &mut models.cache[side as usize];
        if slot.as_ref().is_some_and(|p| p.key != key) {
            *slot = None;
        }
        let prediction = slot.get_or_insert_with(|| Prediction {
            key,
            beats: None,
            vocals: None,
            descriptors: None,
        });
        if track.beats.is_empty() && prediction.beats.is_none() && !context.expired() {
            let beats = models.beats.infer(track, Some(mono), context);
            if context.expired() {
                return Ok(None);
            }
            prediction.beats = Some(beats?);
        }
        if track.vocals.is_none() && prediction.vocals.is_none() && !context.expired() {
            prediction.vocals = models.separator.separate(track, context)?.map(Arc::new);
        }
        Ok(Some(prediction))
    }
}
