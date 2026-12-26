use super::transform::{BINS, STEPS};
use crate::runtime::options;
use anyhow::{Context, ensure};
use rten::{Model, NodeId, ValueOrView, ValueView};
use rten_tensor::prelude::*;
use std::{ops::Range, path::Path};

const SHAPE: [usize; 4] = [2, 1, STEPS, BINS];

pub(super) struct Network {
    model: Model,
    decoder: Option<[NodeId; 4]>,
}

impl Network {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let model =
            Model::load_file(path).with_context(|| format!("loading {}", path.display()))?;
        ensure!(
            model.input_ids().len() == 1 && model.output_ids().len() == 1,
            "expected a single-input, single-output Spleeter model"
        );
        let decoder = decoder_nodes(&model);
        Ok(Self { model, decoder })
    }

    pub fn predict(
        &self,
        data: &[f32],
        steps: Range<usize>,
        context: crate::Context,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        let input = ValueView::from_shape(SHAPE, data)?;
        let Some(ids) = self.decoder else {
            let output = self
                .model
                .run_one(input.into(), options())?
                .into_tensor::<f32>()
                .context("expected a float32 Spleeter mask")?;
            ensure!(
                output.shape() == SHAPE,
                "unexpected Spleeter shape {:?}",
                output.shape()
            );
            return Ok(Some(output.into_data()));
        };
        let values = self.model.run_n(
            vec![(self.model.input_ids()[0], input.into())],
            ids,
            options(),
        )?;
        let features = values
            .iter()
            .map(|v| {
                v.as_tensor_view::<f32>()
                    .context("expected float32 decoder features")
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // Decode only rows used for synthesis. Three extra rows at 1/8 resolution
        // cover the receptive field of the last three upsamplers and dilated conv.
        const ROWS: usize = STEPS / 8;
        const STRIP: usize = ROWS / 4;
        const HALO: usize = 3;
        ensure!(
            features
                .iter()
                .enumerate()
                .all(|(i, t)| t.ndim() == 4 && t.size(2) == ROWS << i),
            "unexpected Spleeter decoder layout"
        );
        let mut mask = vec![0.0; data.len()];
        let rows = steps.start / 8..steps.end.div_ceil(8);
        for first in (rows.start..rows.end).step_by(STRIP) {
            if context.expired() {
                return Ok(None);
            }
            let end = (first + STRIP).min(rows.end);
            let from = first.saturating_sub(HALO);
            let to = (end + HALO).min(ROWS);
            let inputs = ids
                .into_iter()
                .zip(&features)
                .enumerate()
                .map(|(i, (id, feature))| {
                    (
                        id,
                        ValueOrView::from(feature.slice_axis(2, (from << i)..(to << i))),
                    )
                })
                .collect();
            let [output] = self
                .model
                .run_n(inputs, [self.model.output_ids()[0]], options())?;
            let output = output
                .into_tensor::<f32>()
                .context("expected a float32 Spleeter mask")?;
            let height = (to - from) * 8;
            ensure!(
                output.shape() == [2, 1, height, BINS],
                "unexpected Spleeter strip shape"
            );
            let strip = output.into_data();
            for channel in 0..2 {
                let src = (channel * height + (first - from) * 8) * BINS;
                let dst = (channel * STEPS + first * 8) * BINS;
                let length = (end - first) * 8 * BINS;
                mask[dst..dst + length].copy_from_slice(&strip[src..src + length]);
            }
        }
        Ok(Some(mask))
    }
}

fn decoder_nodes(model: &Model) -> Option<[NodeId; 4]> {
    Some([
        model.find_node("/Concat_8_output_0")?,
        model.find_node("/conv1/Conv_output_0")?,
        model.find_node("/conv/Conv_output_0")?,
        model.find_node("/Transpose_output_0")?,
    ])
}
