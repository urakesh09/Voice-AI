from faster_whisper import WhisperModel
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioTranscriber:
    """
    Transcription engine. 
    We use faster-whisper because, well, it's faster.
    """
    def __init__(self, model_size="base", device="cpu", compute_type="int8"):
        logger.info(f"Booting up Faster-Whisper ({model_size})")
        
        # Dev Note: If you have a powerful Mac with enough RAM, 
        # you could try device="cuda" or similar, but "cpu" is the safest bet for everyone.
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: str) -> str:
        """
        Takes an audio path and returns the full text string.
        """
        if not os.path.exists(audio_path):
            logger.error(f"Missing file: {audio_path}")
            raise FileNotFoundError(f"Missing file: {audio_path}")
            
        # Human touch: Catch empty files before Whisper breaks
        if os.path.getsize(audio_path) == 0:
            logger.error(f"File {os.path.basename(audio_path)} is empty! Make sure you actually recorded something.")
            return "EMPTY_AUDIO"

        logger.info(f"Transcribing {os.path.basename(audio_path)} now...")
        
        # We use a beam_size of 5 for a good balance of speed and accuracy.
        segments, info = self.model.transcribe(audio_path, beam_size=5)
        
        # Stitching the segments together into one clear transcript
        text = " ".join([segment.text for segment in segments])
        return text.strip()
