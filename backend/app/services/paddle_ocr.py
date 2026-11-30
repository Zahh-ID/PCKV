"""CPU line recognition using the official English PP-OCRv5 ONNX export."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def decode_ctc(scores: np.ndarray, alphabet: list[str]) -> str:
    indices = scores.argmax(axis=-1)
    return "".join(alphabet[index] for i, index in enumerate(indices)
                   if index and (i == 0 or index != indices[i - 1]))


class PaddleRecognizer:
    def __init__(self, directory: Path):
        try:
            import onnxruntime as ort
            import yaml
        except ImportError as exc:
            raise RuntimeError("Install the Paddle OCR requirements first.") from exc
        config = yaml.safe_load((directory / "inference.yml").read_text(encoding="utf-8"))
        self.alphabet = ["", *config["PostProcess"]["character_dict"], " "]
        model = directory / "inference.onnx"
        if not model.is_file():
            raise FileNotFoundError(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        if self.session.get_outputs()[0].shape[-1] != len(self.alphabet):
            raise RuntimeError("Paddle OCR model and alphabet sizes differ.")
        path = directory / "adapter.npz"
        self.adapter = None
        if path.exists():
            with np.load(path, allow_pickle=False) as weights:
                self.adapter = tuple(weights[key] for key in ("down", "up", "bias"))
            down, up, bias = self.adapter
            count = len(self.alphabet)
            if (down.ndim != 2 or down.shape[0] not in (count, count * 3)
                    or up.shape != (down.shape[1], count) or bias.shape != (count,)):
                raise RuntimeError("Paddle OCR adapter dimensions do not match the model.")

    def probabilities(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        size = (max(32, min(2048, round(width * 48 / height))), 48)
        pixels = cv2.resize(image, size).transpose(2, 0, 1)[None].astype(np.float32)
        return self.session.run(None, {self.input_name: pixels / 127.5 - 1.0})[0][0]

    def recognize(self, image: np.ndarray) -> tuple[str, str]:
        probabilities = self.probabilities(image)
        original = decode_ctc(probabilities, self.alphabet)
        if self.adapter is None:
            return original, original
        down, up, bias = self.adapter
        features = probabilities
        if down.shape[0] == probabilities.shape[1] * 3:
            before = np.concatenate((np.zeros_like(probabilities[:1]), probabilities[:-1]))
            after = np.concatenate((probabilities[1:], np.zeros_like(probabilities[:1])))
            features = np.concatenate((before, probabilities, after), axis=1)
        logits = np.log(np.maximum(probabilities, 1e-8)) + features @ down @ up + bias
        return decode_ctc(logits, self.alphabet), original


@lru_cache(maxsize=3)
def load_paddle(directory: str) -> PaddleRecognizer:
    try:
        return PaddleRecognizer(Path(directory))
    except (OSError, KeyError, ValueError) as exc:
        raise RuntimeError(f"Invalid Paddle OCR model directory: {exc}") from exc
