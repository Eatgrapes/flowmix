use anyhow::{Context as _, Result, ensure};
use flowmix::{Boundary, Playback};
use std::{
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};

pub const RATE: u32 = 44_100;
const SECONDS: usize = 16;
const FRAME_BYTES: usize = 2 * size_of::<f32>();

fn ffmpeg() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-n"]);
    cmd
}

pub fn decode(path: &Path, side: Boundary) -> Result<Vec<f32>> {
    ensure!(path.is_file(), "Input file not found: {}", path.display());
    let mut cmd = ffmpeg();
    cmd.arg("-i")
        .arg(std::path::absolute(path)?)
        .args(["-map", "0:a:0"]);
    if side == Boundary::Head {
        cmd.args(["-t", &SECONDS.to_string()]);
    }
    // Apply identical headroom to every version, including the direct join.
    cmd.args([
        "-af",
        "volume=-2dB",
        "-ar",
        &RATE.to_string(),
        "-ac",
        "2",
        "-f",
        "f32le",
        "pipe:1",
    ]);
    let mut child = cmd
        .stdout(Stdio::piped())
        .spawn()
        .context("starting FFmpeg decoder")?;
    let mut pipe = child.stdout.take().unwrap();
    // Decode through EOF so VBR seeking and duration estimates cannot move the tail.
    let mut bytes = vec![0; SECONDS * RATE as usize * FRAME_BYTES];
    let mut cursor = 0;
    let mut full = false;
    loop {
        let n = pipe.read(&mut bytes[cursor..])?;
        if n == 0 {
            break;
        }
        cursor += n;
        if cursor == bytes.len() {
            full = true;
            cursor = 0;
        }
    }
    ensure!(
        child.wait()?.success(),
        "Failed to decode {}",
        path.display()
    );
    if full {
        bytes.rotate_left(cursor);
    } else {
        bytes.truncate(cursor);
    }
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(FRAME_BYTES),
        "Invalid PCM from {}",
        path.display()
    );
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

pub fn write(mut playback: Playback<'_>, path: &Path) -> Result<()> {
    let mut child = ffmpeg()
        .args([
            "-f",
            "f32le",
            "-ar",
            &RATE.to_string(),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "pcm_s24le",
            "-f",
            "wav",
        ])
        .arg(std::path::absolute(path)?)
        .stdin(Stdio::piped())
        .spawn()
        .context("starting FFmpeg encoder")?;
    let mut pipe = child.stdin.take().unwrap();
    let mut samples = [0.0; 4096];
    let mut bytes = [0; 4096 * size_of::<f32>()];
    let result = (|| -> Result<()> {
        while !playback.is_finished() {
            let frames = playback.read(&mut samples)?;
            let out = &mut bytes[..frames * FRAME_BYTES];
            for (dest, sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(&samples) {
                *dest = sample.to_le_bytes();
            }
            pipe.write_all(out)?;
        }
        Ok(())
    })();
    drop(pipe);
    ensure!(
        child.wait()?.success(),
        "Could not write {}. Choose a new output path.",
        path.display()
    );
    result
}
