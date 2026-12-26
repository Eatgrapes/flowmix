use anyhow::{Context as _, Result, ensure};
use flowmix::{Boundary, Playback};
use std::{
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};

pub const RATE: u32 = 44_100;
const PCM: &str = if cfg!(target_endian = "little") {
    "f32le"
} else {
    "f32be"
};
const FRAME_BYTES: usize = 2 * size_of::<f32>();

fn ffmpeg() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-n"]);
    cmd
}

pub fn decode(path: &Path, side: Boundary, seconds: usize) -> Result<Vec<f32>> {
    ensure!(path.is_file(), "Input file not found: {}", path.display());
    let mut cmd = ffmpeg();
    cmd.arg("-i")
        .arg(std::path::absolute(path)?)
        .args(["-map", "0:a:0"]);
    if side == Boundary::Head {
        cmd.args(["-t", &seconds.to_string()]);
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
        PCM,
        "pipe:1",
    ]);
    let mut child = cmd
        .stdout(Stdio::piped())
        .spawn()
        .context("starting FFmpeg decoder")?;
    let mut pipe = child.stdout.take().unwrap();
    // Decode through EOF so VBR seeking and duration estimates cannot move the tail.
    let mut samples = vec![0.0f32; seconds * RATE as usize * 2];
    let bytes = bytemuck::cast_slice_mut(&mut samples);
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
    ensure!(
        (full || cursor > 0) && cursor.is_multiple_of(FRAME_BYTES),
        "Invalid PCM from {}",
        path.display()
    );
    if full {
        bytes.rotate_left(cursor);
    } else {
        samples.truncate(cursor / size_of::<f32>());
    }
    Ok(samples)
}

pub fn write(mut playback: Playback<'_>, path: &Path) -> Result<()> {
    let mut child = ffmpeg()
        .args([
            "-f",
            PCM,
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
    let result = (|| -> Result<()> {
        while !playback.is_finished() {
            let frames = playback.read(&mut samples)?;
            pipe.write_all(bytemuck::cast_slice(&samples[..frames * 2]))?;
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
