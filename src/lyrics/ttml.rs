use super::{Cue, Role, Unit, finish, timestamp};
use crate::Error;
use roxmltree::{Document, Node};
use std::time::Duration;

fn timing(node: Node<'_, '_>, key: &str) -> Result<Option<Duration>, Error> {
    node.attribute(key)
        .map(|s| timestamp(s).ok_or(Error::InvalidLyrics))
        .transpose()
}

fn role(node: Node<'_, '_>) -> Option<Role> {
    let mut role = Role::Lead;
    for parent in node.ancestors() {
        for attr in parent.attributes().filter(|a| a.name() == "role") {
            match attr.value() {
                "x-translation" | "x-roman" | "x-romanization" | "x-transliteration" => {
                    return None;
                }
                "x-bg" | "background" => role = Role::Backing,
                _ => {}
            }
        }
    }
    Some(role)
}

/// Apple Music / AMLL-style TTML with absolute media-time `p` and `span` cues.
/// Accepts clock times, seconds and milliseconds. DTDs are disabled.
pub fn parse_ttml(text: &str) -> Result<Vec<Cue>, Error> {
    let doc = Document::parse(text).map_err(|_| Error::InvalidLyrics)?;
    let mut cues = Vec::new();
    for line in doc
        .descendants()
        .filter(|node| node.tag_name().name() == "p")
    {
        let Some(line_role) = role(line) else {
            continue;
        };
        let before = cues.len();
        for span in line
            .descendants()
            .filter(|node| node.tag_name().name() == "span" && node.has_attribute("begin"))
        {
            let Some(part) = role(span) else { continue };
            if span
                .children()
                .any(|child| child.is_element() && child.has_attribute("begin"))
            {
                continue;
            }
            if span
                .descendants()
                .any(|child| child.is_text() && child.text().is_some_and(|s| !s.trim().is_empty()))
            {
                push(&mut cues, span, Unit::Word, part)?;
            }
        }
        if !cues[before..].iter().any(|c| c.role == line_role)
            && line.has_attribute("begin")
            && line.children().any(|node| {
                node.is_text() && node.text().is_some_and(|s| !s.trim().is_empty())
                    || node.is_element() && role(node) == Some(line_role)
            })
        {
            push(&mut cues, line, Unit::Line, line_role)?;
        }
    }
    finish(cues)
}

fn push(cues: &mut Vec<Cue>, node: Node<'_, '_>, unit: Unit, role: Role) -> Result<(), Error> {
    let start = timing(node, "begin")?.ok_or(Error::InvalidLyrics)?;
    let end = if let Some(end) = timing(node, "end")? {
        Some(end)
    } else {
        timing(node, "dur")?
            .map(|d| start.checked_add(d).ok_or(Error::InvalidLyrics))
            .transpose()?
    };
    if end.is_some_and(|end| end <= start) {
        return Err(Error::InvalidLyrics);
    }
    cues.push(Cue {
        start,
        end,
        unit,
        role,
    });
    Ok(())
}
