use anyhow::{Context, ensure};
use rten::{Model, NodeId, Value, ValueOrView, ValueView};
use rten_tensor::{Tensor, prelude::*};

use crate::runtime::options;

pub(super) struct Attention {
    layers: [Layer; 3],
    positions: NodeId,
}

struct Layer {
    qkv: [NodeId; 3],
    residual: NodeId,
    norm: NodeId,
    output: NodeId,
}

impl Attention {
    // Only the standard Beat This! export has these cut points. Other graphs
    // run end to end through the normal RTen path.
    pub(super) fn find(model: &Model) -> Option<Self> {
        let layer = |index| {
            let node = |suffix: &str| {
                model.find_node(&format!(
                    "/model/frontend/blocks/blocks.{index}/partial/{suffix}_output_0"
                ))
            };
            Some(Layer {
                qkv: [
                    node("attnT/attend/Mul")?,
                    node("attnT/attend/Mul_1")?,
                    node("attnT/Squeeze_2")?,
                ],
                residual: node("Reshape_2")?,
                norm: node("attnT/norm/Mul_1")?,
                output: node("attnT/attend/MatMul_1")?,
            })
        };
        Some(Self {
            layers: [layer(0)?, layer(1)?, layer(2)?],
            positions: model
                .find_node("/model/frontend/blocks/blocks.0/partial/attnT/ScatterND_output_0")?,
        })
    }

    pub(super) fn run(
        &self,
        model: &Model,
        id: NodeId,
        input: ValueView<'_>,
        context: crate::Context,
    ) -> anyhow::Result<Vec<Value>> {
        let mut inputs = vec![(id, input.into())];
        for layer in &self.layers {
            ensure!(!context.expired(), "beat analysis deadline reached");
            let [q, k, v] = layer.qkv;
            let [query, key, value, residual, norm, positions] = model.run_n(
                inputs,
                [q, k, v, layer.residual, layer.norm, self.positions],
                options(),
            )?;
            let attended = layer.attend(model, [query, key, value], context)?;
            inputs = vec![
                (layer.output, attended.into()),
                (layer.residual, residual.into()),
                (layer.norm, norm.into()),
                (self.positions, positions.into()),
            ];
        }
        Ok(model.run(inputs, model.output_ids(), options())?)
    }
}

impl Layer {
    fn attend(
        &self,
        model: &Model,
        values: [Value; 3],
        context: crate::Context,
    ) -> anyhow::Result<Tensor<f32>> {
        // Temporal attention is independent across frequency bands. Keep
        // every time step but materialize only a few bands' score matrices.
        let tensors = values
            .iter()
            .map(|value| {
                value
                    .as_tensor_view::<f32>()
                    .context("expected float32 attention input")
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let shape = tensors[0].shape();
        ensure!(
            shape.len() == 4
                && tensors
                    .iter()
                    .all(|x| x.ndim() == 4 && x.size(0) == shape[0]),
            "unexpected attention layout"
        );
        let bands = shape[0];
        let width = bands.div_ceil(8).max(1);
        let mut joined = Vec::with_capacity(tensors[0].len());
        for start in (0..bands).step_by(width) {
            ensure!(!context.expired(), "beat analysis deadline reached");
            let end = (start + width).min(bands);
            let inputs = self
                .qkv
                .into_iter()
                .zip(&tensors)
                .map(|(id, t)| (id, ValueOrView::from(t.slice_axis(0, start..end))))
                .collect();
            let [result] = model.run_n(inputs, [self.output], options())?;
            let batch = result
                .into_tensor::<f32>()
                .context("expected float32 attention output")?;
            joined.extend_from_slice(&batch.into_data());
        }
        ensure!(
            joined.len() == tensors[0].len(),
            "unexpected attention output length"
        );
        Ok(Tensor::from_data(shape, joined))
    }
}
