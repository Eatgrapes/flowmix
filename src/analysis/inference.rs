use crate::{Beat, Context, Error, NeuralBeats, TrackView, VocalSeparator};
use std::{env, path::Path};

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
}

pub(super) struct Prediction {
    beats: Vec<Beat>,
    pub(super) vocals: Option<Vec<f32>>,
}

impl Prediction {
    pub fn attach<'a>(&'a self, track: TrackView<'a>) -> TrackView<'a> {
        TrackView {
            beats: if track.beats.is_empty() {
                &self.beats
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
        Ok(Self::Loaded(Box::new(Models { beats, separator })))
    }

    pub(super) fn predict(
        &mut self,
        track: TrackView<'_>,
        context: Context,
    ) -> Result<Option<Prediction>, Error> {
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
        let beats = if track.beats.is_empty() && !context.expired() {
            models.beats.detect(track)?
        } else {
            Vec::new()
        };
        let vocals = if track.vocals.is_none() && !context.expired() {
            Some(models.separator.vocals(track)?)
        } else {
            None
        };
        Ok(Some(Prediction { beats, vocals }))
    }
}
