use anyhow::Context;
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction, audioadapter_buffers::direct::InterleavedSlice,
};

pub(super) fn convert(
    data: &[f32],
    channels: usize,
    from: u32,
    to: u32,
) -> anyhow::Result<Vec<f32>> {
    let ratio = f64::from(to) / f64::from(from);
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler =
        Async::<f32>::new_sinc(ratio, 1.0, &params, 2048, channels, FixedAsync::Input)?;
    let frames = data.len() / channels;
    let want = (frames as f64 * ratio).ceil() as usize;
    let delay = resampler.output_delay();
    let mut input = vec![0.0; resampler.input_frames_max() * channels];
    let mut output = vec![0.0; resampler.output_frames_max() * channels];
    let mut result = Vec::with_capacity(want * channels);
    let mut taken = 0;
    let mut produced = 0;
    while result.len() < want * channels {
        let n = (data.len() - taken).min(input.len());
        input[..n].copy_from_slice(&data[taken..taken + n]);
        input[n..].fill(0.0);
        taken += n;
        let src = InterleavedSlice::new(&input, channels, input.len() / channels)
            .context("resampler input layout")?;
        let capacity = output.len() / channels;
        let mut dst = InterleavedSlice::new_mut(&mut output, channels, capacity)
            .context("resampler output layout")?;
        let (_, count) = resampler.process_into_buffer(&src, &mut dst, None)?;
        let start = delay.saturating_sub(produced).min(count);
        let end = (start + want - result.len() / channels).min(count);
        result.extend_from_slice(&output[start * channels..end * channels]);
        produced += count;
    }
    Ok(result)
}
