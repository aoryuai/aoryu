//! Native audio library for AORYU — capture, transcription, and TTS.
//!
//! Provides structure for:
//! - Real-time microphone capture (cpal)
//! - Speech-to-text via Whisper (whisper-rs)
//! - Text-to-speech (platform TTS)
//!
//! TODO: Add cpal and whisper-rs dependencies when ready.
//! For now, this module defines the API and stubs.

/// Audio configuration constants
pub const SAMPLE_RATE: f32 = 16000.0;
pub const CHANNELS: u16 = 1;

/// Captures audio from the default microphone.
/// Records for the specified duration and returns raw samples.
pub struct AudioCapture;

impl AudioCapture {
    /// Initialize capture from default microphone.
    /// TODO: implement with cpal when dependency added.
    pub fn new() -> Result<Self, anyhow::Error> {
        Ok(Self)
    }

    /// Stop recording and return captured samples.
    /// TODO: implement recording logic.
    pub fn stop(self) -> Result<Vec<f32>, anyhow::Error> {
        Ok(Vec::new())
    }

    /// Save captured samples as 16kHz mono WAV file for Whisper input.
    /// TODO: implement WAV writing.
    pub fn save_wave(&self, _path: &std::path::Path) -> Result<(), anyhow::Error> {
        Ok(())
    }
}

/// Transcribe a WAV file (16kHz mono) using Whisper.
/// Returns the detected text.
/// TODO: integrate whisper-rs when available.
pub fn transcribe_from_file(_path: &std::path::Path) -> Result<String, anyhow::Error> {
    anyhow::bail!("Transcription not yet integrated; add whisper-rs dependency")
}

/// Play text as speech using system TTS.
/// Currently supports queued playback; platform-specific implementation needed.
pub fn play_text(_text: &str) -> Result<(), anyhow::Error> {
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
    pub timestamp: std::time::Instant,
}

/// Stream audio from mic to a channel for real-time processing.
/// TODO: implement with cpal when dependency added.
pub fn start_real_time_capture(
    _tx: std::sync::mpsc::Sender<AudioChunk>,
) -> Result<(), anyhow::Error> {
    anyhow::bail!("Real-time capture not yet implemented; add cpal dependency")
}

/// Example: process real-time chunks for voice activity detection
/// and send to agent when speech detected.
/// TODO: implement VAD, buffering, Whisper STT, agent call, TTS playback.
pub fn real_time_agent_loop(
    _tx: std::sync::mpsc::Sender<AudioChunk>,
    _rx: std::sync::mpsc::Receiver<AudioChunk>,
) -> anyhow::Result<()> {
    anyhow::bail!("Real-time agent loop not yet implemented; integrate VAD + Whisper + TTS")
}
