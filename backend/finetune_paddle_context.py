"""Train a residual CTC output adapter while keeping PP-OCRv5 frozen."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from app.services.paddle_ocr import PaddleRecognizer, decode_ctc
from collections import defaultdict
import random
import re

def distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def sample_lines(rows, split, per_page, seed):
    grouped = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            grouped[row["page_id"]].append(row)
    rng = random.Random(seed)
    return [row for group in grouped.values() for row in rng.sample(group, min(len(group), per_page))]


def score(rows, predictions):
    pairs = [{**row, "prediction": prediction} for row, prediction in zip(rows, predictions, strict=True)]
    count = sum(len(p["text"]) for p in pairs)
    number = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
    normalized = lambda code: "".join(code.split())
    return {
        "lines": len(pairs),
        "pages": len({p["page_id"] for p in pairs}),
        "cer": sum(distance(p["text"], p["prediction"]) for p in pairs) / count,
        "nonspace_cer": sum(distance(normalized(p["text"]), normalized(p["prediction"])) for p in pairs)
        / sum(len(normalized(p["text"])) for p in pairs),
        "exact_lines": sum(p["text"] == p["prediction"] for p in pairs),
        "number_edits": sum(distance(number.findall(p["text"]), number.findall(p["prediction"])) for p in pairs),
        "number_tokens": sum(len(number.findall(p["text"])) for p in pairs),
        "predictions": pairs,
    }





def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "adapter.npz").exists():
        parser.error("Use a fresh output directory.")
    torch.set_num_threads(2)
    torch.manual_seed(28)
    recognizer = PaddleRecognizer(args.model)
    alphabet = recognizer.alphabet
    rows = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    groups = {
        "train": [row for row in rows if row["split"] == "train"],
        "validation": [row for row in rows if row["split"] == "validation"],
        "test": sample_lines(rows, "test", 5, 764),
    }
    features = {
        split: [torch.from_numpy(recognizer.probabilities(cv2.imread(str(args.dataset / row["image"]))))
                for row in records]
        for split, records in groups.items()
    }
    chars = {char: i for i, char in enumerate(alphabet) if char}
    training = []
    for row, probabilities in zip(groups["train"], features["train"], strict=True):
        if not all(char in chars for char in row["text"]):
            continue
        labels = [chars[char] for char in row["text"]]
        if probabilities.size(0) >= len(labels) + sum(a == b for a, b in zip(labels, labels[1:])):
            training.append((probabilities, torch.tensor(labels, dtype=torch.long)))

    down = torch.nn.Linear(len(alphabet) * 3, 32, bias=False)
    up = torch.nn.Linear(32, len(alphabet))
    torch.nn.init.zeros_(up.weight)
    torch.nn.init.zeros_(up.bias)
    optimizer = torch.optim.AdamW([*down.parameters(), *up.parameters()], lr=0.002)

    def context(p):
        before = torch.cat((torch.zeros_like(p[:1]), p[:-1]), dim=0)
        after = torch.cat((p[1:], torch.zeros_like(p[:1])), dim=0)
        return torch.cat((before, p, after), dim=-1)

    def evaluate(split, adapted):
        with torch.no_grad():
            predictions = [
                decode_ctc((p.clamp_min(1e-8).log() + up(down(context(p)))).numpy() if adapted else p.numpy(), alphabet)
                for p in features[split]
            ]
        return score(groups[split], predictions)

    validation = evaluate("validation", False)
    history = [{"epoch": 0, **{key: value for key, value in validation.items() if key != "predictions"}}]
    best = history[0]
    snapshot = None
    print(f"Training on {len(training)} real line crops", flush=True)
    for epoch in range(1, 41):
        for indices in torch.randperm(len(training)).split(16):
            batch = [training[i] for i in indices.tolist()]
            probs = pad_sequence([p for p, _ in batch])
            logits = probs.clamp_min(1e-8).log() + up(down(context(probs)))
            log_probs = F.log_softmax(logits, dim=-1)
            sizes = torch.tensor([len(p) for p, _ in batch])
            lengths = torch.tensor([len(y) for _, y in batch])
            targets = torch.cat([y for _, y in batch])
            ctc = F.ctc_loss(log_probs, targets, sizes, lengths, zero_infinity=True)
            measured = torch.arange(probs.size(0))[:, None] < sizes[None, :]
            stay_close = F.kl_div(log_probs[measured], probs[measured], reduction="batchmean")
            optimizer.zero_grad()
            (ctc + 0.3 * stay_close).backward()
            optimizer.step()
        if epoch % 2:
            continue
        metrics = evaluate("validation", True)
        result = {"epoch": epoch, **{key: value for key, value in metrics.items() if key != "predictions"}}
        history.append(result)
        if result["number_edits"] <= history[0]["number_edits"] and (
            result["nonspace_cer"], result["cer"]
        ) < (best["nonspace_cer"], best["cer"]):
            best = result
            snapshot = [parameter.detach().clone() for parameter in (down.weight, up.weight, up.bias)]
        print(result, flush=True)

    original = evaluate("test", False)
    tuned = original
    if snapshot:
        with torch.no_grad():
            for parameter, value in zip((down.weight, up.weight, up.bias), snapshot, strict=True):
                parameter.copy_(value)
        tuned = evaluate("test", True)
        np.savez(args.output / "adapter.npz", down=snapshot[0].numpy().T,
                 up=snapshot[1].numpy().T, bias=snapshot[2].numpy())
    report = {"training_lines": len(training), "validation": history, "selected": best,
              "original": original, "tuned": tuned}
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("original", "tuned"):
        print(key, {name: value for name, value in report[key].items() if name != "predictions"}, flush=True)


if __name__ == "__main__":
    main()
