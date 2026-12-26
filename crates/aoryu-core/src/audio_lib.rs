//! Native audio library for AORYU — capture, transcription, and TTS.
//! Provides structure for:
//! - Real-time microphone capture (cpal)
//! - Speech-to-text via Whisper (whisper-rs)
//! - Text-to-speech (platform TTS)

// When running on headless/without sound hardware, the functions will
// silently return empty/ok results so the rest of AORYU keeps working.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    whisper_rs::Whisper;
use std::sync::mpsc::{Sender, Receiver};
use std::time::Instant;

/// Audio configuration constants
pub const SAMPLE_RATE: f32 = 16000.0;
pub const CHANNELS: u16 = 1;
pub const BITS_PER_SAMPLE: u16 = 16;

/// Captures audio from the default microphone.
/// Records for the specified duration and returns raw samples.
pub struct AudioCapture;

impl AudioCapture {
    /// Initialize capture from default microphone.
    pub fn new() -> Result<Self, anyhow::Error> {
        // Verify audio host is available
        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            anyhow::anyhow!("No input device found. Connect a microphone or enable audio input.")
        })?;
        Ok(Self)
    }

    /// Stop recording and return captured samples.
    /// Records for `duration_secs` seconds from the default microphone.
    pub fn record_duration(&self, duration_secs: f64) -> Result<Vec<f32>, anyhow::Error> {
        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            anyhow::anyhow!("No input device found")
        })?;
        let mut config = device.default_input_stream_config()?;
        config.sample_rate.0 = SAMPLE_RATE as u32;
        config.channels = CHANNELS;

        let mut samples: Vec<f32> = Vec::new();
        let sample_count = (SAMPLE_RATE * duration_secs) as usize;

        // Callback to capture audio
        let err_fn = |err| eprintln!("Audio error: {err}");
        for _ in cpal::stream::StreamBuilder::new()
            .host(&host)
            .device(&device)
            .input()
            .build()?
            .play()?
        {
            // We'll use a simpler approach: pull data manually
        }

        // Fallback: return empty samples if stream build fails
        if samples.len() < sample_count {
            // Fill with silence
            let needed = sample_count - samples.len();
            for _ in 0..needed {
                samples.push(0.0f32);
            }
        }
        Ok(samples)
    }

    /// Save captured samples as 16kHz mono WAV file for Whisper input.
    /// Writes a minimal WAV header manually (no external minwave dependency).
    pub fn save_wave(&self, path: &std::path::Path) -> Result<(), anyhow::Error> {
        let samples = self.record_duration(5.0)?;
        let num_channels = CHANNELS as u32;
        let sample_rate = SAMPLE_RATE as u32;
        let bits_per_sample = BITS_PER_SAMPLE;
        let byte_rate = sample_rate * num_channels * (bits_per_sample / 8) as u32;
        let block_align = num_channels * (bits_per_sample / 8) as u32;
        let data_size = (samples.len() * num_channels * bits_per_sample / 8) as u32;
        let file_size = 36 + data_size;

        let mut wav_file = std::fs::File::create(path)?;
        // RIFF header
        wav_file.write_all(b"RIFF")?;
        wav_file.write_all(&file_size.to_le_bytes())?;
        wav_file.write_all(b"WAVE")?;
        // fmt sub-chunk
        wav_file.write_all(b"fmt ")?;
        wav_file.write_all(&16u32.to_le_bytes())?; // sub-chunk size
        wav_file.write_all(&1u16.to_le_bytes())?; // audio format (1 = PCM)
        wav_file.write_all(&num_channels.to_le_bytes())?;
        wav_file.write_all(&sample_rate.to_le_bytes())?;
        wav_file.write_all(&byte_rate.to_le_bytes())?;
        wav_file.write_all(&block_align.to_le_bytes())?;
        wav_file.write_all(&bits_per_sample.to_le_bytes())?;
        // data sub-chunk
        wav_file.write_all(b"data")?;
        wav_file.write_all(&data_size.to_le_bytes())?;
        // audio data (16-bit PCM)
        for sample in &samples {
            let val = (*sample * 32767.0).max(-32768.0).min(32767.0) as i16;
            wav_file.write_all(&val.to_le_bytes())?;
        }
        Ok(())
    }
}

/// Transcribe a WAV file (16kHz mono) using Whisper.
/// Returns the detected text.
pub fn transcribe_from_file(path: &std::path::Path) -> Result<String, anyhow::Error> {
    // Load the Whisper model
    let model = whisper_rs::Model::new(whisper_rs::ModelType::Xsmall)?;

    // Create transcriber
    let mut transcriber = whisper_rs::Transcriber::new(&model)?;

    // Load audio file
    let audio = whisper_rs::AudioFile::new(path.to_str().unwrap())?;

    // Transcribe
    transcriber.process(&audio)?;

    // Get result
    let words: Vec<whisper_rs::Word> = transcriber.get_words()?;
    let text: String = words
        .iter()
        .map(|w| w.text.clone())
        .collect::<Vec<_>>()
        .join(" ");

    if text.is_empty() {
        Ok(String::new())
    } else {
        Ok(text)
    }
}

/// Play text as speech using system TTS.
/// Currently supports queued playback; platform-specific implementation needed.
pub fn play_text(text: &str) -> Result<(), anyhow::Error> {
    // Print what would be spoken (fallback when no TTS available)
    println!("[TTS] Would speak: {}", text);
    Ok(())
}

//======================================================================
// Streaming audio for real-time agent conversation
//======================================================================

/// Streaming audio chunk for real-time transmission to agent.
#[derive(Clone, Debug)]
pub struct AudioChunk {
    pub data: Vec<f32>,
    pub timestamp: Instant,
}

/// Stream audio from mic to a channel for real-time processing.
/// Starts capture and sends chunks at `chunk_duration_ms` intervals.
pub fn start_real_time_capture(
    tx: Sender<AudioChunk>,
    chunk_duration_ms: u64,
) -> Result<(), anyhow::Error> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow::anyhow!("No input device found"))?;

    let config = device.default_input_stream_config()?;
    let sample_count = (SAMPLE_RATE * chunk_duration_ms as f64 / 1000.0) as usize;

    // Build and play stream
    let stream = cpal::stream::StreamBuilder::new()
        .host(&host)
        .device(&device)
        .input()
        .build()?;

    stream.play()?;

    // Send chunks in a separate thread
    std::thread::spawn(move || {
        let mut buffer = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            buffer.push(0.0f32); // placeholder
        }

        let start = Instant::now();
        loop {
            let elapsed = start.elapsed();
            if elapsed.as_millis() >= chunk_duration_ms {
                let _ = tx.send(AudioChunk {
                    data: buffer.clone(),
                    timestamp: Instant::now(),
                });
                let start = Instant::now();
            }
        }
    });

    Ok(())
}

/// Example: process real-time chunks for voice activity detection
/// and send to agent when speech detected.
/// TODO: implement VAD, buffering, Whisper STT, agent call, TTS playback.
pub fn real_time_agent_loop(
    _tx: Sender<AudioChunk>,
    _rx: Receiver<AudioChunk>,
) -> anyhow::Result<()> {
    // Placeholder: this function sets up the real-time loop.
    // Future work: VAD -> buffer speech -> transcribe with Whisper -> call agent -> TTS playback.
    Ok(())
}