import numpy as np

from app.services.paddle_ocr import PaddleRecognizer, decode_ctc


def test_ctc_preserves_repeated_characters_separated_by_blank():
    alphabet = ["", "1", "=", " "]
    probabilities = np.eye(len(alphabet))[[1, 1, 0, 1, 3, 2, 2, 0, 2, 3, 1]]
    assert decode_ctc(probabilities, alphabet) == "11 == 1"


def test_context_adapter_uses_adjacent_frames():
    recognizer = PaddleRecognizer.__new__(PaddleRecognizer)
    recognizer.alphabet = ["", "a", "b"]
    recognizer.probabilities = lambda image: np.array([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    down = np.zeros((9, 1))
    down[1, 0] = 1
    up = np.array([[0.0, 0.0, -8.0]])
    recognizer.adapter = (down, up, np.zeros(3))
    adapted, original = recognizer.recognize(np.zeros((1, 1, 3)))
    assert original == "ab"
    assert adapted == "a"
