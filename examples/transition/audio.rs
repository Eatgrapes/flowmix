use anyhow::{Context as _, Result, ensure};
use flowmix::{Boundary, Format, Playback, SearchWindow};
use std::{
    io::{self, Read, Write},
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

pub fn decode(path: &Path, side: Boundary, window: SearchWindow) -> Result<Vec<f32>> {
    ensure!(path.is_file(), "Input file not found: {}", path.display());
    let mut cmd = ffmpeg();
    cmd.arg("-i")
        .arg(std::path::absolute(path)?)
        .args(["-map", "0:a:0"]);
    if let SearchWindow::Time(duration) = window
        && side == Boundary::Head
    {
        cmd.args(["-t", &duration.as_secs().to_string()]);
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
    cmd.stdout(Stdio::piped());
    let capacity = match window {
        SearchWindow::Time(duration) => {
            usize::try_from(duration.as_secs())?.saturating_mul(RATE as usize * 2)
        }
        SearchWindow::Percent(100) => usize::MAX,
        SearchWindow::Percent(_) => {
            // Count decoded frames first. Metadata may include padding or be
            // approximate on VBR files. Keep only the requested PCM on pass two.
            let mut count = cmd.spawn().context("starting FFmpeg decoder")?;
            let bytes = io::copy(&mut count.stdout.take().unwrap(), &mut io::sink())?;
            ensure!(
                count.wait()?.success(),
                "Failed to decode {}",
                path.display()
            );
            let frames = usize::try_from(bytes / FRAME_BYTES as u64)?;
            window.frames(Format::new(RATE, 2)?, frames) * 2
        }
    };
    ensure!(capacity > 0, "The search window contains no frames");
    let mut child = cmd.spawn().context("starting FFmpeg decoder")?;
    let mut pipe = child.stdout.take().unwrap();
    // Decode through EOF so VBR seeking and duration estimates cannot move the tail.
    let reserve = if matches!(window, SearchWindow::Percent(1..=99)) {
        capacity
    } else {
        capacity.min(2 * RATE as usize * 30)
    };
    let mut samples = Vec::<f32>::with_capacity(reserve);
    let mut cursor = 0;
    let mut full = false;
    loop {
        if cursor == samples.len() * size_of::<f32>() {
            samples.resize((samples.len() + 65536).min(capacity), 0.0);
        }
        let bytes = bytemuck::cast_slice_mut(&mut samples);
        let n = pipe.read(&mut bytes[cursor..])?;
        if n == 0 {
            break;
        }
        cursor += n;
        if cursor == bytes.len() && samples.len() == capacity {
            full = true;
            cursor = 0;
            if side == Boundary::Head {
                io::copy(&mut pipe, &mut io::sink())?;
                break;
            }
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
        samples.rotate_left(cursor / size_of::<f32>());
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
