use super::{Cue, Unit, finish};
use crate::Error;
use subtp::{
    srt::SubRip,
    vtt::{VttBlock, WebVtt},
};

pub fn parse_srt(text: &str) -> Result<Vec<Cue>, Error> {
    let subtitles =
        SubRip::parse(text.trim_start_matches('\u{feff}')).map_err(|_| Error::InvalidLyrics)?;
    let mut cues = Vec::with_capacity(subtitles.subtitles.len());
    for cue in subtitles.subtitles {
        cues.push(Cue::interval(cue.start.into(), cue.end.into(), Unit::Line)?);
    }
    finish(cues)
}

pub fn parse_webvtt(text: &str) -> Result<Vec<Cue>, Error> {
    let subtitles =
        WebVtt::parse(text.trim_start_matches('\u{feff}')).map_err(|_| Error::InvalidLyrics)?;
    let mut cues = Vec::with_capacity(subtitles.blocks.len());
    for block in subtitles.blocks {
        if let VttBlock::Que(cue) = block {
            cues.push(Cue::interval(
                cue.timings.start.into(),
                cue.timings.end.into(),
                Unit::Line,
            )?);
        }
    }
    finish(cues)
}
