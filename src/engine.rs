use crate::{
    Analyzed, Boundary, Context, Error, Mode, Prepared, Reason, TrackView, analysis::Analyzer,
    plan::Pair, render::Renderer,
};

/// Worker-side planner. Reuse one per worker to share FFT plans and scratch
/// buffers. The prepared result borrows neither the engine nor its inputs.
#[derive(Default)]
pub struct Engine {
    analyzer: Analyzer,
    renderer: Renderer,
}

impl Engine {
    /// Require local Beat This! and both Spleeter stem weights. Load once and reuse.
    #[cfg(feature = "ai")]
    pub fn with_models(directory: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let mut engine = Self::default();
        engine.analyzer.inference = crate::analysis::Inference::load(directory.as_ref())?;
        Ok(engine)
    }

    /// Require local Beat This! and Spleeter vocal weights. Load once and reuse.
    /// Accompaniment is estimated from the mix, reducing model memory use.
    #[cfg(feature = "ai")]
    pub fn with_models_low_memory(directory: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let mut engine = Self::default();
        engine.analyzer.inference =
            crate::analysis::Inference::load_low_memory(directory.as_ref())?;
        Ok(engine)
    }

    /// Disable model discovery and inference, even when weights are installed.
    #[cfg(feature = "ai")]
    pub fn dsp() -> Self {
        let mut engine = Self::default();
        engine.analyzer.inference = crate::analysis::Inference::Off;
        engine
    }

    /// Prepare an original join, a rendered transition, or a manual skip.
    /// The host must only enqueue a result while its queue revision is current.
    pub fn prepare(
        &mut self,
        a: TrackView<'_>,
        b: TrackView<'_>,
        context: Context,
    ) -> Result<Prepared, Error> {
        if let Some(join) = direct(a, b, context)? {
            return Ok(join);
        }
        let deadline = || Prepared::direct(a.format, a.end(), Reason::Deadline);
        let Some(a) = self.analyzer.run(a, Boundary::Tail, context)? else {
            return Ok(deadline());
        };
        let Some(b) = self.analyzer.run(b, Boundary::Head, context)? else {
            return Ok(deadline());
        };
        self.renderer.choose(Pair::new(&a, &b, context), context)
    }

    /// Analyze at most 30 seconds at one boundary for reuse across queue changes.
    pub fn analyze<'a>(
        &mut self,
        track: TrackView<'a>,
        side: Boundary,
    ) -> Result<Analyzed<'a>, Error> {
        Ok(self
            .analyzer
            .run(track, side, Context::default())?
            .expect("no deadline supplied"))
    }

    /// Prepare a pair from reusable boundary analyses and the latest cursor.
    pub fn prepare_analyzed(
        &mut self,
        a: &Analyzed<'_>,
        b: &Analyzed<'_>,
        context: Context,
    ) -> Result<Prepared, Error> {
        if a.side != Boundary::Tail || b.side != Boundary::Head {
            return Err(Error::WrongBoundary);
        }
        if let Some(join) = direct(a.track, b.track, context)? {
            return Ok(join);
        }
        self.renderer.choose(Pair::new(a, b, context), context)
    }
}

fn direct(a: TrackView<'_>, b: TrackView<'_>, context: Context) -> Result<Option<Prepared>, Error> {
    if a.format != b.format {
        return Err(Error::FormatMismatch);
    }
    if b.start != 0 || context.committed_until > a.end() {
        return Err(Error::FrameRange);
    }
    let reason = match context.mode {
        Mode::Continuous => Reason::ContinuousRecording,
        Mode::Auto | Mode::AutoMix { .. }
            if a.album.zip(b.album).is_some_and(|(x, y)| x.followed_by(y)) =>
        {
            Reason::ConsecutiveAlbum
        }
        Mode::Skip => {
            if context.committed_until < a.start {
                return Err(Error::FrameRange);
            }
            if context.expired() {
                return Ok(Some(Prepared::direct(
                    a.format,
                    context.committed_until,
                    Reason::Deadline,
                )));
            }
            return Renderer::skip(a, b, context).map(Some);
        }
        _ if context.expired() => Reason::Deadline,
        _ if context.limit(a.format).min(a.frames()).min(b.frames()) < a.format.ms(10)
            || a.end() - context.committed_until < a.format.ms(10) as u64 =>
        {
            Reason::NoRoom
        }
        _ => return Ok(None),
    };
    Ok(Some(Prepared::direct(a.format, a.end(), reason)))
}
