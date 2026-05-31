"""
SmartTurn end-of-turn analyzer.

Wraps the pipecat-ai/smart-turn ONNX model v3.
Predicts whether a user's speech segment represents a complete utterance.

Model + weights: https://huggingface.co/pipecat-ai/smart-turn
    Download: smart-turn-v3.1.onnx  →  settings.MODELS_DIR_PATH / "smart_turn" / "smart-turn-v3.1.onnx"

Input:  16 kHz mono PCM int16 bytes  (same sample rate as the rest of JARVIS)
Output: (is_complete: bool, probability: float)

Usage:
    analyzer = SmartTurnAnalyzer(settings.MODELS_DIR_PATH / "smart_turn" / "smart-turn-v3.1.onnx")
    analyzer.load()                          # once, at startup
    complete, prob = await analyzer.analyze(pcm_bytes)
"""

import asyncio

import numpy as np
import onnxruntime as ort
from loguru import logger
from transformers import WhisperFeatureExtractor

from app.core.config import settings

_MAX_SECONDS = 8  # model supports up to 8 s of context
_SAMPLE_RATE = settings.PIPELINE_INPUT_SAMPLE_RATE

MODEL_DIR = settings.MODELS_DIR_PATH / "smart_turn" / "smart-turn-v3.2-cpu.onnx"


class SmartTurnAnalyzer:
    def __init__(self):
        self._session: ort.InferenceSession | None = None
        self._extractor: WhisperFeatureExtractor | None = None

    async def load(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._load)
                                        
    def _load(self):
        logger.info("[SmartTurn]: Loading ONNX model...")

        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(MODEL_DIR, sess_options=opts)
        self._extractor = WhisperFeatureExtractor(chunk_length=_MAX_SECONDS)

        logger.info("[SmartTurn]: Loaded")

    # ── sync inference (run in executor) ─────────────────────────────────────

    @staticmethod
    def _truncate_or_pad(audio_f32: np.ndarray) -> np.ndarray:
        """
        Keeps the last _MAX_SECONDS (tail matters most for turn detection).
        Pads short audio with leading zeros so the model always sees a full 8 s window.
        """
        max_samples = _MAX_SECONDS * _SAMPLE_RATE
        if len(audio_f32) > max_samples:
            return audio_f32[-max_samples:]
        elif len(audio_f32) < max_samples:
            padding = max_samples - len(audio_f32)
            return np.pad(audio_f32, (padding, 0), mode="constant")
        return audio_f32

    def _infer(self, audio_f32: np.ndarray) -> tuple[bool, float]:
        """Sync. Takes float32 numpy array at 16 kHz."""
        audio_f32 = self._truncate_or_pad(audio_f32)

        max_samples = _MAX_SECONDS * _SAMPLE_RATE
        features = self._extractor(
            audio_f32,
            sampling_rate=_SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=max_samples,
            truncation=True,
            do_normalize=True,
        ).input_features  # (1, 80, 3000)

        features = features.squeeze(0).astype(np.float32)
        features = np.expand_dims(features, axis=0)  # batch dim

        outputs = self._session.run(None, {"input_features": features})
        prob = outputs[0][0].item()
        complete = prob >= settings.TURN_THRESHOLD
        return complete, prob

    async def analyze(self, pcm_array: np.ndarray) -> tuple[bool, float]:
        """
        Convert int16 PCM bytes to float32, run inference off the event loop.
        Returns (is_complete, probability).
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._infer, pcm_array)
