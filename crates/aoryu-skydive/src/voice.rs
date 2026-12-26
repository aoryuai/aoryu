use anyhow::{anyhow, Result};

/// Placeholder para input por voz (STT) do Skydive.
///
/// A integração real deve reutilizar o pipeline de áudio do AORYU
/// (`audio_lib` / crates existentes) e um transcritor (ex.: Whisper).
/// Este módulo define a interface para a Fase 6.
pub struct VoiceInput {
    listening: bool,
}

impl VoiceInput {
    pub fn new() -> Result<Self> {
        Ok(Self { listening: false })
    }

    pub fn start_listening(&mut self) -> Result<()> {
        self.listening = true;
        Ok(())
    }

    pub fn stop_listening(&mut self) -> Result<String> {
        if !self.listening {
            return Err(anyhow!("voice input não está escutando"));
        }
        self.listening = false;
        // STT real será conectado na Fase 6 (integração com Whisper/audio existente).
        Ok(String::new())
    }

    pub fn is_listening(&self) -> bool {
        self.listening
    }
}
