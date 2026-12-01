"""Torch-free helpers for CodeOCR fine-tuning.

Everything here runs without PyTorch so it can be unit tested on any machine:
split loading, character error metrics, photo-style augmentation and rendering
of synthetic handwritten Python lines.
"""

from __future__ import annotations

import json
import random
import re
import string
import sysconfig
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # Same post-processing the API applies to OCR output.
    from app.services.code_transcription import format_token_spacing
except ImportError:  # pragma: no cover - only when run outside backend/
    format_token_spacing = None


NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
REQUIRED_GLYPHS = string.ascii_letters + string.digits + "()[]{}:=+-*/%<>!_.,'\"#"
WINDOWS_HANDWRITING = ("segoepr.ttf", "segoeprb.ttf", "segoesc.ttf", "comic.ttf", "Inkfree.ttf", "mvboli.ttf")


# --------------------------------------------------------------------------- splits


def load_splits(dataset: Path) -> dict[str, list[dict]]:
    """Read manifest.json from prepare_codeocr.py and check that splits share no page."""
    rows = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
    splits: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        splits[row["split"]].append(row)
    pages = {name: {row["page_id"] for row in items} for name, items in splits.items()}
    names = sorted(pages)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = pages[left] & pages[right]
            if shared:
                raise ValueError(f"Splits {left} and {right} share pages {sorted(shared)}")
    return dict(splits)


def limit_per_page(rows: list[dict], per_page: int | None, seed: int) -> list[dict]:
    """Keep at most ``per_page`` random lines per page (None keeps everything)."""
    if per_page is None:
        return list(rows)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["page_id"]].append(row)
    rng = random.Random(seed)
    return [row for group in grouped.values() for row in rng.sample(group, min(len(group), per_page))]


# --------------------------------------------------------------------------- metrics


def distance(reference, prediction) -> int:
    """Levenshtein distance between two sequences."""
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def _nonspace(text: str) -> str:
    return "".join(text.split())


def _formatted(text: str) -> str:
    return format_token_spacing(text) if format_token_spacing else text


def _bootstrap(per_page: dict[int, tuple[int, int]], samples: int = 2000, seed: int = 0) -> list[float] | None:
    """95% interval of pooled error rate when whole pages are resampled."""
    pages = list(per_page.values())
    if len(pages) < 2:
        return None
    rng = np.random.default_rng(seed)
    errors = np.array([e for e, _ in pages], dtype=float)
    counts = np.array([n for _, n in pages], dtype=float)
    picks = rng.integers(0, len(pages), size=(samples, len(pages)))
    rates = errors[picks].sum(axis=1) / np.maximum(counts[picks].sum(axis=1), 1)
    return [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)]


def score(rows: list[dict], predictions: list[str]) -> dict:
    """Character error rates for generated lines.

    cer            strict, spaces included
    nonspace_cer   whitespace removed from both sides (model selection metric)
    formatted_cer  prediction passed through the API's format_token_spacing first
    """
    pairs = [{**row, "prediction": prediction} for row, prediction in zip(rows, predictions, strict=True)]
    totals = defaultdict(int)
    pages: dict[str, dict[int, list[int]]] = {"cer": defaultdict(lambda: [0, 0]), "nonspace_cer": defaultdict(lambda: [0, 0])}
    for pair in pairs:
        reference, prediction = pair["text"], pair["prediction"]
        strict = distance(reference, prediction)
        nonspace = distance(_nonspace(reference), _nonspace(prediction))
        formatted = distance(reference, _formatted(prediction))
        pair["edits"] = strict
        totals["strict"] += strict
        totals["nonspace"] += nonspace
        totals["formatted"] += formatted
        totals["chars"] += len(reference)
        totals["nonspace_chars"] += len(_nonspace(reference))
        totals["number_edits"] += distance(NUMBER.findall(reference), NUMBER.findall(prediction))
        totals["number_tokens"] += len(NUMBER.findall(reference))
        page = pair["page_id"]
        pages["cer"][page][0] += strict
        pages["cer"][page][1] += len(reference)
        pages["nonspace_cer"][page][0] += nonspace
        pages["nonspace_cer"][page][1] += len(_nonspace(reference))
    chars = max(totals["chars"], 1)
    return {
        "lines": len(pairs),
        "pages": len({p["page_id"] for p in pairs}),
        "cer": totals["strict"] / chars,
        "nonspace_cer": totals["nonspace"] / max(totals["nonspace_chars"], 1),
        "formatted_cer": totals["formatted"] / chars,
        "cer_95ci": _bootstrap({k: tuple(v) for k, v in pages["cer"].items()}),
        "nonspace_cer_95ci": _bootstrap({k: tuple(v) for k, v in pages["nonspace_cer"].items()}),
        "exact_lines": sum(p["text"] == p["prediction"] for p in pairs),
        "number_edits": totals["number_edits"],
        "number_tokens": totals["number_tokens"],
        "predictions": pairs,
    }


def summary(metrics: dict | None) -> dict | None:
    """Metrics without the per-line predictions, for printing."""
    if metrics is None:
        return None
    return {key: value for key, value in metrics.items() if key != "predictions"}


# --------------------------------------------------------------------------- augmentation


def _affine(image: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = image.shape[:2]
    angle = np.deg2rad(rng.uniform(-2.5, 2.5) * strength)
    shear = rng.uniform(-0.3, 0.3) * strength
    stretch = rng.uniform(1 - 0.15 * strength, 1 + 0.15 * strength)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix = matrix @ np.array([[stretch, shear], [0.0, 1.0]])
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=float) @ matrix.T
    low, high = corners.min(axis=0), corners.max(axis=0)
    full = np.hstack([matrix, (-low)[:, None]])
    size = (max(8, int(np.ceil(high[0] - low[0]))), max(8, int(np.ceil(high[1] - low[1]))))
    return cv2.warpAffine(image, full, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _wave(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    amplitude = rng.uniform(0.01, 0.035) * h
    period = rng.uniform(0.6, 2.0) * w
    phase = rng.uniform(0, 2 * np.pi)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ys = ys + amplitude * np.sin(2 * np.pi * xs / period + phase).astype(np.float32)
    return cv2.remap(image, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def augment(image: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Photo-like distortions for an RGB uint8 line crop.

    Mimics what differs between training crops and real uploads: crop margins
    from a different line segmenter, slant, phone blur, lighting, paper colour,
    ink thickness and JPEG artefacts.
    """
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    # Margins: the API segmenter pads differently from the rectified Azure boxes.
    top, bottom = (int(rng.uniform(0, 0.06) * h) for _ in range(2))
    left, right = (int(rng.uniform(0, 0.08) * h) for _ in range(2))
    if h - top - bottom > 16 and w - left - right > 16:
        image = image[top:h - bottom, left:w - right]
    pads = [int(rng.uniform(0, 0.3) * h) for _ in range(4)]
    image = cv2.copyMakeBorder(image, *pads, cv2.BORDER_REPLICATE)
    image = _affine(image, rng, strength)
    if rng.random() < 0.3:
        image = _wave(image, rng)
    if rng.random() < 0.3 and image.shape[0] >= 40:
        kernel = np.ones((2, 2), np.uint8)
        image = cv2.erode(image, kernel) if rng.random() < 0.5 else cv2.dilate(image, kernel)
    if rng.random() < 0.3:
        factor = rng.uniform(0.35, 0.8)
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.2))

    pixels = image.astype(np.float32)
    pixels = pixels * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30)
    if rng.random() < 0.3:
        pixels += rng.uniform(-20, 20, size=3)
    if rng.random() < 0.25:  # uneven lighting / shadow
        hh, ww = pixels.shape[:2]
        direction = rng.uniform(0, 2 * np.pi)
        ramp = np.cos(direction) * np.linspace(0, 1, ww)[None, :] + np.sin(direction) * np.linspace(0, 1, hh)[:, None]
        ramp = (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-6)
        pixels *= (1 - rng.uniform(0.15, 0.4) * ramp)[..., None]
    pixels = np.clip(pixels, 0, 255)
    if rng.random() < 0.5:
        pixels = 255 * (pixels / 255) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.3:
        pixels += rng.normal(0, rng.uniform(2, 10), size=pixels.shape)
    image = np.clip(pixels, 0, 255).astype(np.uint8)

    if rng.random() < 0.15:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if rng.random() < 0.4:  # the API retries with an Otsu-binarised crop
            gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.3:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        if ok:
            image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image


# --------------------------------------------------------------------------- synthetic text

WORDS = (
    "num number total sum count result word string text list nums max min digit value index "
    "freq item key data char letter vowel new my final temp left right row column tower beeper "
    "step year leap divisor common smaller largest smallest even odd user input answer ans score "
    "grade name age price first last middle reversed sorted unique target found current prev next "
    "line size length guess random secret low high mid start end"
).split()
SHORT = ["i", "j", "k", "n", "x", "y", "a", "b", "s", "c", "ch", "elem", "num", "item", "val"]
KAREL_ACTIONS = [
    "move()", "turn_left()", "put_beeper()", "pick_beeper()", "turn_right()", "turn_around()",
]
KAREL_TESTS = [
    "front_is_clear()", "front_is_blocked()", "beepers_present()", "no_beepers_present()",
    "left_is_clear()", "left_is_blocked()", "right_is_clear()", "right_is_blocked()",
    "facing_east()", "facing_north()", "facing_west()", "facing_south()",
]
BUILTINS = ["len", "int", "str", "float", "abs", "sum", "max", "min", "sorted", "list", "range", "round"]
METHODS = ["append", "pop", "lower", "upper", "split", "strip", "sort", "reverse", "count", "index", "isdigit", "isalpha", "keys", "values", "items"]
PHRASES = [
    "Enter a number: ", "Enter string: ", "Enter a word", "Input: ", "Result:", "The sum is",
    "Hello, World!", "yes", "No", "Thank you!", "Invalid input", "Try again", "even", "odd",
    "is a leap year", "is not a palindrome", "Enter the year: ", "Answer: ", "Number of vowels:",
    "Game over", "You win!", "Please type a number.", "a", "e", ", ", "",
]
COMMENT_WORDS = (
    "karel moves to the next row and puts a beeper check if the number is even return the "
    "largest value in list loop over each character pre post condition facing east at corner "
    "count vowels in a string reverse the word main function helper"
).split()


def _name(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return rng.choice(SHORT)
    parts = rng.sample(WORDS, rng.choice((1, 1, 2, 2, 3)))
    name = "_".join(parts)
    roll = rng.random()
    if roll < 0.06:
        name = name.capitalize()
    elif roll < 0.1:
        name += str(rng.randint(1, 9))
    return name


def _func(rng: random.Random) -> str:
    name = _name(rng)
    return name if rng.random() < 0.85 else "".join(part.capitalize() for part in name.split("_"))


def _number(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.6:
        return str(rng.randint(0, 10))
    if roll < 0.85:
        return str(rng.randint(11, 1000))
    if roll < 0.95:
        return f"{rng.uniform(0, 100):.{rng.randint(1, 2)}f}"
    return str(-rng.randint(1, 20))


def _string(rng: random.Random) -> str:
    quote = '"' if rng.random() < 0.75 else "'"
    return f"{quote}{rng.choice(PHRASES)}{quote}"


def _atom(rng: random.Random, depth: int = 0) -> str:
    roll = rng.random()
    if roll < 0.35:
        return _name(rng)
    if roll < 0.6:
        return _number(rng)
    if roll < 0.7:
        return f"{_name(rng)}[{rng.choice([_name(rng), _number(rng), '-1', 'i', 'i + 1'])}]"
    if roll < 0.8:
        return f"{rng.choice(BUILTINS)}({_name(rng)})"
    if roll < 0.87:
        return f"{_name(rng)}.{rng.choice(METHODS)}()"
    if roll < 0.95 or depth:
        return _string(rng)
    return f"({_expr(rng, depth + 1)})"


def _expr(rng: random.Random, depth: int = 0) -> str:
    out = _atom(rng, depth)
    for _ in range(rng.choice((0, 0, 1, 1, 2))):
        out += f" {rng.choice(['+', '-', '*', '/', '//', '%', '+', '-'])} {_atom(rng, depth)}"
    return out


def _cond(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.15:
        return rng.choice(KAREL_TESTS) if rng.random() < 0.7 else "not " + rng.choice(KAREL_TESTS)
    if roll < 0.25:
        return f"{_name(rng)} in {_name(rng)}"
    if roll < 0.3:
        return f"not {_name(rng)}"
    cond = f"{_expr(rng)} {rng.choice(['==', '!=', '<', '>', '<=', '>='])} {_atom(rng)}"
    if rng.random() < 0.2:
        cond += f" {rng.choice(['and', 'or'])} {_name(rng)} {rng.choice(['==', '!=', '<', '>'])} {_atom(rng)}"
    return cond


def _args(rng: random.Random, low: int = 0, high: int = 3) -> str:
    return ", ".join(_atom(rng) for _ in range(rng.randint(low, high)))


def synthetic_line(rng: random.Random) -> str:
    """One plausible line of introductory Python (student style)."""
    kind = rng.random()
    name = _name(rng)
    if kind < 0.14:
        return f"{name} = {_expr(rng)}"
    if kind < 0.19:
        return f"{name} {rng.choice(['+=', '-=', '*=', '/='])} {_atom(rng)}"
    if kind < 0.27:
        return f"{rng.choice(['if', 'if', 'elif', 'while'])} {_cond(rng)}:"
    if kind < 0.29:
        return "else:"
    if kind < 0.35:
        var = rng.choice(SHORT[:4] + [_name(rng)])
        target = f"range({_args(rng, 1, 2)})" if rng.random() < 0.6 else _name(rng)
        return f"for {var} in {target}:"
    if kind < 0.42:
        params = ", ".join(_name(rng) for _ in range(rng.choice((0, 0, 1, 1, 2, 3))))
        return f"def {_func(rng)}({params}):"
    if kind < 0.48:
        values = [_expr(rng) for _ in range(rng.choice((1, 1, 1, 2)))]
        return "return " + ", ".join(values) if rng.random() < 0.9 else "return"
    if kind < 0.56:
        return f"print({_args(rng, 1, 3)})"
    if kind < 0.6:
        cast = rng.choice(["int", "int", "float", "str"])
        return f"{name} = {cast}(input({_string(rng)}))"
    if kind < 0.64:
        return f"{name}.{rng.choice(['append', 'remove', 'insert', 'extend'])}({_atom(rng)})"
    if kind < 0.68:
        return f"{name}[{_atom(rng)}] = {_expr(rng)}"
    if kind < 0.72:
        values = ", ".join(_number(rng) for _ in range(rng.randint(2, 9)))
        return f"{name} = [{values}]"
    if kind < 0.75:
        return f"{name} = {rng.choice(['[]', '{}', '0', '1', chr(34) * 2, 'True', 'False', 'None'])}"
    if kind < 0.8:
        return "# " + " ".join(rng.choice(COMMENT_WORDS) for _ in range(rng.randint(2, 9)))
    if kind < 0.9:
        return rng.choice(KAREL_ACTIONS) if rng.random() < 0.6 else f"{_func(rng)}()"
    if kind < 0.93:
        return f"{_func(rng)}({_args(rng, 1, 3)})"
    if kind < 0.95:
        return rng.choice(["from karel.stanfordkarel import *", "import random", "import math",
                           'if __name__ == "__main__":', "break", "continue", "pass"])
    if kind < 0.97:
        return f"{name}, {_name(rng)} = {_atom(rng)}, {_atom(rng)}"
    return f"{name} = {_atom(rng)} if {_cond(rng)} else {_atom(rng)}"


def stdlib_lines(limit: int, seed: int) -> list[str]:
    """Short code lines from the local Python standard library (no download)."""
    root = Path(sysconfig.get_paths()["stdlib"])
    printable = set(string.printable) - set("\t\r\x0b\x0c")
    found: set[str] = set()
    for path in sorted(root.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for line in text.splitlines():
            line = line.strip()
            if 3 <= len(line) <= 60 and set(line) <= printable and not line.startswith(('"""', "'''", "@")):
                found.add(line)
    lines = sorted(found)
    random.Random(seed).shuffle(lines)
    return lines[:limit]


def build_corpus(train_texts: list[str], exclude: set[str], size: int, seed: int,
                 stdlib_fraction: float = 0.2, train_fraction: float = 0.2) -> list[str]:
    """Text pool for synthetic rendering.

    Mixes generated student-style lines, standard-library lines and training
    transcriptions. Lines that occur verbatim in validation or test are removed
    so synthetic data never shows the model held-out text.
    """
    rng = random.Random(seed)
    corpus: list[str] = []
    train_pool = [t for t in train_texts if t.strip() and t not in exclude]
    if train_pool:
        corpus += [rng.choice(train_pool) for _ in range(int(size * train_fraction))]
    stdlib = [t for t in stdlib_lines(int(size * stdlib_fraction) * 2, seed) if t not in exclude]
    corpus += stdlib[:int(size * stdlib_fraction)]
    while len(corpus) < size:
        line = synthetic_line(rng)
        if line not in exclude and len(line) <= 70:
            corpus.append(line)
    rng.shuffle(corpus)
    return corpus


# --------------------------------------------------------------------------- fonts & rendering


def _covers(path: Path) -> bool:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return True
    try:
        cmap = TTFont(str(path), fontNumber=0, lazy=True).getBestCmap() or {}
    except Exception:
        return False
    return all(ord(ch) in cmap for ch in REQUIRED_GLYPHS)


def find_fonts(sources: list[Path] | None) -> list[str]:
    """Font files from the given files/folders, or Windows handwriting fonts by default."""
    candidates: list[Path] = []
    if not sources:
        windows = Path("C:/Windows/Fonts")
        candidates = [windows / name for name in WINDOWS_HANDWRITING if (windows / name).exists()]
    for source in sources or []:
        source = Path(source)
        if source.is_dir():
            candidates += sorted(p for p in source.rglob("*") if p.suffix.lower() in (".ttf", ".otf"))
        elif source.exists():
            candidates.append(source)
    return [str(path) for path in dict.fromkeys(candidates) if _covers(path)]


@lru_cache(maxsize=512)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _paper(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    palette = [(250, 250, 248), (244, 240, 228), (236, 236, 236), (226, 205, 212),
               (205, 205, 210), (232, 238, 246), (248, 244, 210)]
    base = np.array(palette[rng.integers(len(palette))], dtype=np.float32) + rng.uniform(-12, 8, size=3)
    paper = np.empty((height, width, 3), dtype=np.float32)
    paper[:] = base
    paper += rng.normal(0, rng.uniform(1, 5), size=paper.shape)
    if rng.random() < 0.2:  # notebook rule under the text
        y = int(height * rng.uniform(0.72, 0.92))
        colour = np.array([(150, 170, 210), (170, 170, 170), (210, 150, 150)][rng.integers(3)], dtype=np.float32)
        paper[max(0, y - 1):y + 1] = colour
    return np.clip(paper, 0, 255).astype(np.uint8)


def render_line(text: str, fonts: list[str], rng: np.random.Generator) -> np.ndarray:
    """Render ``text`` as a hand-written looking RGB line image.

    Characters are placed one by one with jittered baseline, spacing and word gaps
    so the result looks less like typeset text than a plain ``draw.text`` call.
    """
    if not fonts:
        raise ValueError("No fonts available for synthetic rendering.")
    font = _font(fonts[int(rng.integers(len(fonts)))], int(rng.integers(28, 60)))
    ascent, descent = font.getmetrics()
    size = ascent + descent
    jitter = rng.uniform(0.0, 0.05) * size
    track = rng.uniform(-0.03, 0.1) * size
    space_scale = rng.uniform(0.7, 1.8)
    slope = rng.uniform(-0.03, 0.03)
    pad = int(rng.uniform(0.15, 0.35) * size) + 2
    stroke = int(rng.random() < 0.25)

    placed = []
    x = float(pad)
    for ch in text:
        advance = font.getlength(ch)
        if ch.isspace():
            x += advance * space_scale + track
            continue
        placed.append((x + rng.normal(0, jitter * 0.4), slope * (x - pad) + rng.normal(0, jitter), ch))
        x += advance + track + rng.normal(0, jitter * 0.3)
    if not placed:
        placed.append((x, 0.0, " "))
    offsets = [y for _, y, _ in placed]
    shift = -min(offsets)
    width = int(x + pad + size * 0.2)
    height = int(size + max(offsets) + shift + 2 * pad)

    canvas = Image.fromarray(_paper(rng, max(width, 16), max(height, 16)))
    draw = ImageDraw.Draw(canvas)
    kind = rng.random()
    if kind < 0.5:
        ink = tuple(int(v) for v in (rng.uniform(10, 60), rng.uniform(20, 70), rng.uniform(100, 190)))
    elif kind < 0.85:
        ink = tuple(int(v) for v in rng.uniform(10, 50, size=3))
    else:
        ink = tuple(int(v) for v in rng.uniform(70, 115, size=3))
    for px, py, ch in placed:
        draw.text((px, pad + py + shift), ch, font=font, fill=ink, stroke_width=stroke, stroke_fill=ink)
    return np.asarray(canvas)
