use super::Block;
use crate::{Beat, Boundary, analysis::chroma_similarity};

struct Accent {
    level: f32,
    strength: f32,
    features: [f32; 5],
}

pub(super) fn detect(
    beats: &mut [Beat],
    start: u64,
    hop: usize,
    blocks: &[Block],
    side: Boundary,
) -> Option<usize> {
    if beats.len() < 8 {
        return None;
    }
    let mut accents = Vec::with_capacity(beats.len());
    let mut previous = [0.0; 12];
    let mut last_level = 0.0;
    let mut peak = 0.0f32;
    for beat in beats.iter().take(beats.len() - 1) {
        let idx = (beat.frame - start) as usize / hop;
        let mut level = 0.0f32;
        let mut attack = 0.0f32;
        let mut bass = 0.0f32;
        let mut transient = 0.0f32;
        for block in &blocks[idx.saturating_sub(3)..(idx + 6).min(blocks.len())] {
            level = level.max(block.rms);
            attack = attack.max(block.onset);
            bass = bass.max(block.kick * block.bass.sqrt());
            transient = transient.max(block.flux);
        }
        let mut pitch = [0.0; 12];
        let body = &blocks[idx..(idx + 24).min(blocks.len())];
        for block in body {
            for (p, x) in pitch.iter_mut().zip(block.chroma) {
                *p += x;
            }
        }
        let low = body.iter().take(10).map(|b| b.bass).sum::<f32>() / 10.0;
        let change = 1.0 - chroma_similarity(&pitch, &previous);
        let contrast = (level - last_level).abs() / (level + last_level + 1e-7);
        let strength = 1.3 * bass + 0.5 * attack + 0.65 * change + 0.35 * contrast + 0.4 * low;
        accents.push(Accent {
            level,
            strength,
            features: [bass, attack, change, transient, low],
        });
        peak = peak.max(level);
        previous = pitch;
        last_level = level;
    }
    // The first observation of a cropped tail has no preceding harmony.
    let skip = usize::from(side == Boundary::Tail && accents.len() > 8);
    let active = accents
        .iter()
        .enumerate()
        .skip(skip)
        .filter(|(_, a)| a.level > 0.045 * peak);
    let (quality, meter, phase) = [4, 3]
        .into_iter()
        .filter_map(|meter| {
            let mut count = [0.0f32; 4];
            let mut strength = [0.0; 4];
            let mut sums = [[0.0; 5]; 4];
            let mut square = [0.0; 5];
            for (i, accent) in active.clone() {
                let k = i % meter;
                count[k] += 1.0;
                strength[k] += accent.strength;
                for (j, x) in accent.features.into_iter().enumerate() {
                    sums[k][j] += x;
                    square[j] += x * x;
                }
            }
            if count[..meter].iter().any(|&v| v < 2.0) {
                return None;
            }
            let mut phase = 0;
            for k in 0..meter {
                strength[k] /= count[k];
                if strength[k] > strength[phase] {
                    phase = k;
                }
            }
            // Explained variance per feature rewards recurring accents, even if
            // a snare is louder than the first beat in every bar.
            let observations = count.iter().sum::<f32>();
            let mut repeat = 0.0;
            for (j, total) in square.into_iter().enumerate() {
                let center = sums.iter().map(|row| row[j]).sum::<f32>().powi(2) / observations;
                let explained = (0..meter)
                    .map(|k| sums[k][j].powi(2) / count[k])
                    .sum::<f32>()
                    - center;
                repeat += (explained / (total - center).max(1e-4)).clamp(0.0, 1.0);
            }
            let mean = strength.iter().sum::<f32>() / meter as f32;
            let quality = strength[phase] / mean.max(1e-7) - 1.0 + 0.44 * repeat
                - if meter == 3 { 0.10 } else { 0.0 };
            Some((quality, meter, phase))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))?;
    if quality < 0.04 {
        return None;
    }
    for beat in beats.iter_mut().skip(phase).step_by(meter) {
        beat.downbeat = true;
    }
    Some(meter)
}
