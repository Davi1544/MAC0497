#!/usr/bin/env python
"""
See what the LoRA learned: inpaint held-out strikes with the BASE model and with the
trained LoRA (same starting noise), next to the clean target.

    CUDA_VISIBLE_DEVICES=1 python infer_compare.py \
        --run /scratch/davi1420/run1 --data /scratch/davi1420/MAC0497/data --n 8

Writes to <run>/samples_<which>/:
    sample_XX.png   [ struck | base model | + LoRA | clean target ]   (one row per sample)
    overview.png    all rows stacked (downscaled)
    metrics.json    error inside the mask: leaving the strike / base / LoRA

Images are prepared exactly like in training (256 -> 512, same resizing) and the model
is run at 512 with the same (empty) prompt. Only the masked region of the result is
pasted back, so the rest of the image is the untouched input.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from strike_train.data import load_pil_triplet, load_records
from strike_train.models import BASE


def build_pipe(base, device):
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        base, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def pick_records(data, split_file, split, n):
    records = load_records(data)
    split_d = json.load(open(split_file))
    stems = [s for s in split_d[split] if s in records]
    flat = [r for s in stems for r in records[s]]
    if not flat:
        raise SystemExit(f"no samples for split '{split}' in {split_file}")
    idx = np.unique(np.linspace(0, len(flat) - 1, min(n, len(flat))).astype(int))
    return [flat[i] for i in idx]


def composite(result, struck, mask, feather=1.5):
    """Keep the model output only inside the mask (slightly feathered); the rest is the input."""
    return Image.composite(result, struck, mask.filter(ImageFilter.GaussianBlur(feather)))


def region_error(img, gt, mask):
    """(MAE, PSNR) over the pixels inside the mask, 0-255 scale."""
    a, b = np.asarray(img, np.float64), np.asarray(gt, np.float64)
    m = np.asarray(mask) > 127
    d = (a - b)[m]
    mse = float((d ** 2).mean())
    return float(np.abs(d).mean()), float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))


def run_pass(pipe, items, args, tag):
    outs = []
    for k, (rec, gt, st, mk) in enumerate(items):
        g = torch.Generator(device="cpu").manual_seed(args.seed + k)      # same noise for base and LoRA
        img = pipe(prompt=args.prompt, image=st, mask_image=mk, height=args.size, width=args.size,
                   num_inference_steps=args.steps, guidance_scale=1.0,    # empty prompt: guidance would do nothing
                   generator=g).images[0]
        outs.append(composite(img.convert("RGB"), st, mk))
        print(f"  [{tag}] {k + 1}/{len(items)}", end="\r")
    print()
    return outs


def label(img, text):
    img = img.copy()
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 * len(text) + 8, 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training output folder (has best/, final/, split.json)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--split", default="val", choices=["val", "train"],
                    help="train = strikes the model has seen (to check it can fit at all)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="", help="must match the training prompt")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    run = Path(args.run)
    out = Path(args.out) if args.out else run / f"samples_{args.which}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    recs = pick_records(args.data, run / "split.json", args.split, args.n)
    items = []
    for r in recs:
        gt, st, mk = load_pil_triplet(args.data, r, args.size)
        items.append((r, gt, st, mk.point(lambda v: 255 if v > 127 else 0)))
    print(f"{len(items)} samples from the {args.split} split -> {out}")

    pipe = build_pipe(args.base, args.device)
    base_out = run_pass(pipe, items, args, "base model")                  # before any LoRA is loaded

    weights = run / args.which
    pipe.load_lora_weights(str(weights / "unet_lora"))
    if (weights / "vae_lora.safetensors").exists():
        from strike_train.lora import load_vae_lora
        load_vae_lora(pipe.vae, weights)
    lora_out = run_pass(pipe, items, args, f"LoRA ({args.which})")

    rows, per_sample = [], []
    for (rec, gt, st, mk), b, l in zip(items, base_out, lora_out):
        e = {name: region_error(img, gt, mk) for name, img in (("struck", st), ("base", b), ("lora", l))}
        per_sample.append({"id": rec["id"], **{f"{k}_mae": v[0] for k, v in e.items()},
                           **{f"{k}_psnr": v[1] for k, v in e.items()}})
        row = Image.new("RGB", (4 * args.size, args.size))
        for c, (img, t) in enumerate([(st, "struck (input)"), (b, "base model"),
                                      (l, f"+ LoRA ({args.which})"), (gt, "clean (target)")]):
            row.paste(label(img, t), (c * args.size, 0))
        row.save(out / f"sample_{len(rows):02d}.png")
        rows.append(row)

    sheet = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * r.height))
    sheet.resize((1600, int(1600 * sheet.height / sheet.width)), Image.LANCZOS).save(out / "overview.png")

    mean = lambda key: float(np.mean([s[key] for s in per_sample]))
    summary = {k: {"mae": mean(f"{k}_mae"), "psnr": mean(f"{k}_psnr")} for k in ("struck", "base", "lora")}
    json.dump({"summary": summary, "per_sample": per_sample, "args": vars(args)},
              open(out / "metrics.json", "w"), indent=2)
    print("\nerror inside the mask (lower MAE / higher PSNR is better), mean over samples:")
    for k, name in (("struck", "leave the strike"), ("base", "base model"), ("lora", f"LoRA ({args.which})")):
        print(f"  {name:20s} MAE {summary[k]['mae']:6.2f}   PSNR {summary[k]['psnr']:5.2f} dB")
    print(f"look at {out}/overview.png")


if __name__ == "__main__":
    main()
