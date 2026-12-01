"""Fine-tune TrOCR on real handwritten code lines and evaluate on disjoint CodeOCR pages.

Unlike the earlier head-only experiment (a rank-12 update to the output
projection trained on 6 lines per page), this script trains the whole
encoder-decoder so the visual encoder can adapt to phone photos of student
handwriting and the decoder learns Python symbols and spacing. It uses:

* every aligned training line, repeated with photo-style augmentation;
* synthetic handwritten Python lines rendered with handwriting fonts
  (texts that appear in validation/test are excluded);
* label smoothing, warmup + cosine learning-rate decay and mixed precision on GPU;
* validation CER of generated text (whitespace excluded) for checkpoint
  selection and early stopping; the test pages are only decoded at the end.

Example (GPU recommended, see notebooks/finetune_codeocr_colab.ipynb):

    python finetune_codeocr.py ../../codeocr-lines --base-model microsoft/trocr-base-handwritten \
        --output ../../codeocr-run --fonts ../../fonts
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from codeocr_data import augment, build_corpus, find_fonts, limit_per_page, load_splits, render_line, score, summary

LEGACY_TEST = (5, 764)  # lines per page and seed used by the previous script's test subset
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # tokenizer runs inside DataLoader workers


# --------------------------------------------------------------------------- data


class LineDataset(torch.utils.data.Dataset):
    """Items for every epoch, laid out back to back so workers can persist.

    Each item is (kind, image path or None, text, augment). Randomness is
    derived from the item index, so results do not depend on worker count.
    """

    def __init__(self, root: Path, fonts: list[str], items: list[tuple], seed: int):
        self.root, self.fonts, self.items, self.seed = root, fonts, items, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        kind, path, text, do_augment = self.items[index]
        rng = np.random.default_rng([self.seed, index])
        if kind == "real":
            image = np.asarray(Image.open(self.root / path).convert("RGB"))
        else:
            image = render_line(text, self.fonts, rng)
        if do_augment:
            image = augment(image, rng)
        return image, text


def encode_targets(tokenizer, texts, use_bos: bool, max_tokens: int) -> torch.Tensor:
    ids = tokenizer(list(texts), add_special_tokens=False).input_ids
    rows = []
    for tokens in ids:
        tokens = tokens[: max_tokens - 2]
        rows.append([*([tokenizer.bos_token_id] if use_bos else []), *tokens, tokenizer.eos_token_id])
    width = max(map(len, rows))
    return torch.tensor([row + [-100] * (width - len(row)) for row in rows])


class Collator:
    def __init__(self, processor, use_bos: bool, max_tokens: int):
        self.processor, self.use_bos, self.max_tokens = processor, use_bos, max_tokens

    def __call__(self, batch):
        images, texts = zip(*batch)
        pixels = self.processor(images=[Image.fromarray(image) for image in images], return_tensors="pt").pixel_values
        return pixels, encode_targets(self.processor.tokenizer, texts, self.use_bos, self.max_tokens)


def epoch_items(train, pool, args, rng: random.Random) -> list[tuple]:
    real = [("real", row["image"], row["text"], rng.random() < args.augment_prob)
            for row in train for _ in range(args.real_repeat)]
    synthetic = [("synthetic", None, text, True) for text in rng.sample(pool, min(len(pool), args.synthetic_per_epoch))]
    items = real + synthetic
    rng.shuffle(items)
    usable = len(items) - len(items) % args.batch_size
    return items[:usable]


# --------------------------------------------------------------------------- model helpers


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_precision(name: str, device: torch.device):
    if device.type != "cuda" or name == "fp32":
        return None
    # Native bf16 needs Ampere (compute capability 8.x) or newer; a T4 would emulate it slowly.
    if name == "bf16" or (name == "auto" and torch.cuda.get_device_capability(device)[0] >= 8):
        return torch.bfloat16
    return torch.float16


def autocast(device: torch.device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_scaler(dtype):
    enabled = dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)  # torch < 2.3


def load_model(name, processor, device):
    model = VisionEncoderDecoderModel.from_pretrained(name)
    start = model.generation_config.decoder_start_token_id
    model.config.decoder_start_token_id = start if start is not None else processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    return model.to(device).eval()


def freeze_encoder_layers(model, count: int):
    if count <= 0:
        return
    encoder = model.encoder
    for parameter in getattr(encoder, "embeddings", torch.nn.Module()).parameters():
        parameter.requires_grad = False
    layers = getattr(getattr(encoder, "encoder", None), "layer", [])
    for layer in list(layers)[:count]:
        for parameter in layer.parameters():
            parameter.requires_grad = False


def optimizer_for(model, args):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = args.lr * (args.encoder_lr_scale if name.startswith("encoder.") else 1.0)
        decay = 0.0 if parameter.ndim < 2 or "norm" in name.lower() else args.weight_decay
        groups.setdefault((lr, decay), []).append(parameter)
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()]
    )


def schedule(optimizer, total_steps: int, warmup: float):
    warm = max(1, int(total_steps * warmup))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def generate(model, processor, rows, root, device, dtype, beams, batch_size, max_new_tokens):
    predictions = []
    options = {"max_new_tokens": max_new_tokens, "num_beams": beams}
    if beams > 1:
        options["early_stopping"] = True
    model.eval()
    with torch.inference_mode(), autocast(device, dtype):
        for start in range(0, len(rows), batch_size):
            images = [Image.open(root / row["image"]).convert("RGB") for row in rows[start:start + batch_size]]
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            ids = model.generate(pixels, **options)
            predictions.extend(text.strip() for text in processor.batch_decode(ids, skip_special_tokens=True))
    return predictions


def evaluate(model, processor, rows, args, device, dtype, beams):
    return score(rows, generate(model, processor, rows, args.dataset, device, dtype, beams,
                                args.eval_batch_size, args.max_new_tokens))


def selection_key(metrics):
    return (round(metrics["nonspace_cer"], 6), round(metrics["cer"], 6))


def short(metrics):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in summary(metrics).items()
            if k in ("cer", "nonspace_cer", "formatted_cer", "exact_lines", "lines", "number_edits")}


# --------------------------------------------------------------------------- main


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="Folder written by prepare_codeocr.py")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fonts", type=Path, nargs="*", default=None,
                        help="Font files/folders for synthetic lines (default: Windows handwriting fonts)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5, help="Stop after this many epochs without improvement")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.05, help="Fraction of steps used for warmup")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--freeze-encoder-layers", type=int, default=0)
    parser.add_argument("--real-repeat", type=int, default=3, help="Augmented copies of each real line per epoch")
    parser.add_argument("--augment-prob", type=float, default=0.85)
    parser.add_argument("--synthetic-per-epoch", type=int, default=1500)
    parser.add_argument("--synthetic-pool", type=int, default=30000)
    parser.add_argument("--train-per-page", type=int, default=None, help="Limit lines per training page (debug)")
    parser.add_argument("--val-beams", type=int, default=1)
    parser.add_argument("--beams", type=int, default=4, help="Beam width for the final test evaluation")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-target-tokens", type=int, default=96)
    parser.add_argument("--target-cer", type=float, default=0.08)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads when training without a GPU")
    parser.add_argument("--seed", type=int, default=21)
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "model.safetensors").exists():
        parser.error("Use a new output folder to preserve the previous model.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = pick_precision(args.precision, device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
        print("WARNING: training on CPU is very slow; a GPU (e.g. free Colab T4) is recommended.", flush=True)
    print(f"Device {device}, autocast {dtype}", flush=True)

    splits = load_splits(args.dataset)
    train = limit_per_page(splits["train"], args.train_per_page, 710)
    validation, test = splits["validation"], splits["test"]
    legacy = {row["image"] for row in limit_per_page(test, *LEGACY_TEST)}
    held_out = {row["text"] for row in validation + test}
    print(f"{len(train)} training lines ({len({r['page_id'] for r in train})} pages), "
          f"{len(validation)} validation, {len(test)} test lines", flush=True)

    fonts = find_fonts(args.fonts) if args.synthetic_per_epoch else []
    if args.synthetic_per_epoch and not fonts:
        parser.error("No handwriting fonts found. Run download_fonts.py and pass --fonts, "
                     "or use --synthetic-per-epoch 0.")
    pool = build_corpus([row["text"] for row in train], held_out, args.synthetic_pool, args.seed) if fonts else []
    print(f"{len(fonts)} fonts, {len(pool)} synthetic texts", flush=True)

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    model = load_model(args.base_model, processor, device)
    with torch.inference_mode(), autocast(device, dtype):
        probe = [Image.open(args.dataset / row["image"]).convert("RGB") for row in validation[:4]]
        first = model.generate(processor(images=probe, return_tensors="pt").pixel_values.to(device), max_new_tokens=8)
    use_bos = first.shape[1] > 1 and int((first[:, 1] == processor.tokenizer.bos_token_id).sum()) >= min(2, len(probe))
    print(f"Inferred decoder target BOS policy: {use_bos}", flush=True)

    print("Evaluating the base model", flush=True)
    base_val = evaluate(model, processor, validation, args, device, dtype, args.val_beams)
    base_test = {"greedy": evaluate(model, processor, test, args, device, dtype, 1)}
    if args.beams > 1:
        base_test["beam"] = evaluate(model, processor, test, args, device, dtype, args.beams)
    print(f"base validation {short(base_val)}", flush=True)
    print(f"base test {({k: short(v) for k, v in base_test.items()})}", flush=True)

    freeze_encoder_layers(model, args.freeze_encoder_layers)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    rng = random.Random(args.seed)
    plan = [epoch_items(train, pool, args, rng) for _ in range(args.epochs)]
    steps_per_epoch = len(plan[0]) // args.batch_size
    if steps_per_epoch == 0:
        parser.error("Fewer training items per epoch than --batch-size.")
    dataset = LineDataset(args.dataset, fonts, [item for epoch in plan for item in epoch], args.seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=Collator(processor, use_bos, args.max_target_tokens),
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
    )
    optimizer = optimizer_for(model, args)
    total_updates = math.ceil(steps_per_epoch / args.grad_accum) * args.epochs
    scheduler = schedule(optimizer, total_updates, args.warmup)
    scaler = make_scaler(dtype)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{steps_per_epoch} batches per epoch, {total_updates} optimizer updates, "
          f"{trainable / 1e6:.1f}M trainable parameters", flush=True)

    best_key, best_epoch, stale, history = selection_key(base_val), 0, 0, []
    batches = iter(loader)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step in range(steps_per_epoch):
            pixels, labels = next(batches)
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast(device, dtype):
                logits = model(pixel_values=pixels, labels=labels, use_cache=False).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                   ignore_index=-100, label_smoothing=args.label_smoothing)
            scaler.scale(loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == steps_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            total += loss.item() * len(labels)
            seen += len(labels)
            if (step + 1) % 50 == 0:
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} loss {total / seen:.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} {time.time() - started:.0f}s", flush=True)
        val = evaluate(model, processor, validation, args, device, dtype, args.val_beams)
        improved = selection_key(val) < best_key
        history.append({"epoch": epoch, "train_loss": total / seen, "seconds": round(time.time() - started),
                        **{k: v for k, v in summary(val).items()}})
        print(f"Epoch {epoch}: train loss {total / seen:.4f} validation {short(val)}"
              f"{' (best, saved)' if improved else ''}", flush=True)
        if improved:
            best_key, best_epoch, stale = selection_key(val), epoch, 0
            model.save_pretrained(args.output)
            processor.save_pretrained(args.output)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping: no validation improvement for {args.patience} epochs", flush=True)
                break
    del batches, loader, optimizer

    tuned_test = None
    if best_epoch:
        print(f"Evaluating epoch {best_epoch} on the held-out test pages", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = load_model(args.output, processor, device)
        tuned_test = {"greedy": evaluate(model, processor, test, args, device, dtype, 1)}
        if args.beams > 1:
            tuned_test["beam"] = evaluate(model, processor, test, args, device, dtype, args.beams)
    else:
        print("No epoch beat the base model on validation; no model was exported.", flush=True)

    def legacy_subset(results):
        if results is None:
            return None
        out = {}
        for mode, metrics in results.items():
            pairs = [p for p in metrics["predictions"] if p["image"] in legacy]
            out[mode] = summary(score(pairs, [p["prediction"] for p in pairs]))
        return out

    final = (tuned_test or {}).get("beam") or (tuned_test or {}).get("greedy")
    report = {
        "source": "https://github.com/mdoumbouya/codeocr",
        "method": "full encoder-decoder fine-tuning with augmentation and synthetic handwritten code",
        "config": json.loads(json.dumps(vars(args), default=str)),
        "fonts": [Path(font).name for font in fonts],
        "training_lines": len(train),
        "training_pages": sorted({r["page_id"] for r in train}),
        "validation_pages": sorted({r["page_id"] for r in validation}),
        "test_pages": sorted({r["page_id"] for r in test}),
        "use_bos": use_bos,
        "base": {"validation": summary(base_val), "test": base_test, "test_legacy_subset": legacy_subset(base_test)},
        "history": history,
        "selected_epoch": best_epoch,
        "tuned": {"test": tuned_test, "test_legacy_subset": legacy_subset(tuned_test)},
        "target": None if final is None else {
            "threshold": args.target_cer,
            "cer_met": final["cer"] < args.target_cer,
            "nonspace_cer_met": final["nonspace_cer"] < args.target_cer,
        },
    }
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Held-out test pages ===")
    for label, results in (("base", base_test), ("tuned", tuned_test)):
        for mode, metrics in (results or {}).items():
            s = summary(metrics)
            print(f"{label:5s} {mode:6s} CER {s['cer']:.2%} {s['cer_95ci']}  non-space CER {s['nonspace_cer']:.2%} "
                  f"{s['nonspace_cer_95ci']}  formatted CER {s['formatted_cer']:.2%}  exact {s['exact_lines']}/{s['lines']}")
    if final is not None:
        verdict = "MET" if final["cer"] < args.target_cer else "NOT met"
        print(f"Target CER < {args.target_cer:.0%}: {verdict} (strict CER {final['cer']:.2%}, "
              f"non-space {final['nonspace_cer']:.2%})")


if __name__ == "__main__":
    main()
