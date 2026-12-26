use super::{Cue, Role, Unit, finish, timestamp};
use crate::Error;
use std::time::Duration;

/// Plaintext timing formats. The caller owns any file/container decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncedFormat {
    Yrc,
    Qrc,
    Krc,
    Lys,
    EsLrc,
    EnhancedLrc,
    Ass,
}

/// Extract only timing marks; no lyric strings or formatting are stored.
pub fn parse_synced(text: &str, format: SyncedFormat) -> Result<Vec<Cue>, Error> {
    let mut cues = Vec::new();
    let mut offset = 0i64;
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let line = raw.trim();
        if format == SyncedFormat::Ass {
            if let Some(row) = line.strip_prefix("Dialogue:") {
                dialogue(row, &mut cues)?;
            }
            continue;
        }
        let Some((header, body)) = line.strip_prefix('[').and_then(|line| line.split_once(']'))
        else {
            continue;
        };
        if let Some(value) = header.strip_prefix("offset:") {
            offset = value.trim().parse().map_err(|_| Error::InvalidLyrics)?;
            continue;
        }
        if !header.starts_with(|c: char| c.is_ascii_digit()) || body.trim().is_empty() {
            continue;
        }
        match format {
            SyncedFormat::EsLrc | SyncedFormat::EnhancedLrc => {
                tagged(header, body, format == SyncedFormat::EsLrc, &mut cues)?;
            }
            _ => syllables(header, body, format, &mut cues)?,
        }
    }
    if offset != 0 {
        let shift = Duration::from_millis(offset.unsigned_abs());
        let adjust = |t: Duration| {
            if offset > 0 {
                t.saturating_add(shift)
            } else {
                t.saturating_sub(shift)
            }
        };
        for cue in &mut cues {
            cue.start = adjust(cue.start);
            cue.end = cue.end.map(adjust);
        }
        cues.retain(|c| c.end.is_none_or(|end| end > c.start));
    }
    finish(cues)
}

fn syllables(
    header: &str,
    body: &str,
    format: SyncedFormat,
    cues: &mut Vec<Cue>,
) -> Result<(), Error> {
    let (open, close) = if format == SyncedFormat::Krc {
        ('<', '>')
    } else {
        ('(', ')')
    };
    let base = if format == SyncedFormat::Krc {
        header
            .split_once(',')
            .ok_or(Error::InvalidLyrics)?
            .0
            .parse::<u64>()
            .map_err(|_| Error::InvalidLyrics)?
    } else {
        0
    };
    for after in body.split(open).skip(1) {
        // Parenthesized backing vocals can surround several timed syllables.
        if !after.starts_with(|c: char| c.is_ascii_digit()) || !after.contains(',') {
            continue;
        }
        let (tag, _) = after.split_once(close).ok_or(Error::InvalidLyrics)?;
        if !tag.contains(',') {
            continue;
        }
        let mut parts = tag.split(',');
        let mut value = || {
            parts
                .next()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .ok_or(Error::InvalidLyrics)
        };
        let start = base.checked_add(value()?).ok_or(Error::InvalidLyrics)?;
        let end = start.checked_add(value()?).ok_or(Error::InvalidLyrics)?;
        if start != end {
            let mut cue = Cue::interval(
                Duration::from_millis(start),
                Duration::from_millis(end),
                Unit::Syllable,
            )?;
            if format == SyncedFormat::Lys && matches!(header, "6" | "7" | "8") {
                cue.role = Role::Backing;
            }
            cues.push(cue);
        }
    }
    Ok(())
}

fn tagged(header: &str, body: &str, es: bool, cues: &mut Vec<Cue>) -> Result<(), Error> {
    let (open, close) = if es { ('[', ']') } else { ('<', '>') };
    let mut start = timestamp(header).ok_or(Error::InvalidLyrics)?;
    let mut rest = body;
    while let Some((word, after)) = rest.split_once(open) {
        let (tag, next) = after.split_once(close).ok_or(Error::InvalidLyrics)?;
        let end = timestamp(tag).ok_or(Error::InvalidLyrics)?;
        if !word.trim().is_empty() && end > start {
            cues.push(Cue::interval(start, end, Unit::Word)?);
        }
        start = end;
        rest = next;
    }
    if !rest.trim().is_empty() {
        cues.push(Cue {
            unit: Unit::Word,
            ..Cue::line(start)
        });
    }
    Ok(())
}

fn dialogue(row: &str, cues: &mut Vec<Cue>) -> Result<(), Error> {
    let mut fields = row.splitn(10, ',').skip(1);
    let start = fields
        .next()
        .and_then(timestamp)
        .ok_or(Error::InvalidLyrics)?;
    let end = fields
        .next()
        .and_then(timestamp)
        .ok_or(Error::InvalidLyrics)?;
    let style = fields
        .next()
        .ok_or(Error::InvalidLyrics)?
        .to_ascii_lowercase();
    if style.contains("translat") || style.contains("roman") {
        return Ok(());
    }
    let body = fields.nth(5).ok_or(Error::InvalidLyrics)?;
    let before = cues.len();
    let mut time = start;
    for block in body
        .split('{')
        .skip(1)
        .filter_map(|s| s.split_once('}').map(|v| v.0))
    {
        for tag in block.split('\\') {
            if let Some(cs) = tag
                .strip_prefix(['k', 'K'])
                .and_then(|v| v.trim_start_matches(['f', 'o']).parse::<u32>().ok())
            {
                let next = time
                    .saturating_add(Duration::from_millis(u64::from(cs) * 10))
                    .min(end);
                if next > time {
                    cues.push(Cue::interval(time, next, Unit::Syllable)?);
                    time = next;
                }
            }
        }
    }
    if cues.len() == before && !body.trim().is_empty() {
        cues.push(Cue::interval(start, end, Unit::Line)?);
    }
    Ok(())
}
