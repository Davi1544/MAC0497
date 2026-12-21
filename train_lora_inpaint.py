#!/usr/bin/env python
"""
LoRA fine-tuning of Stable Diffusion Inpainting for strike-through recovery.

    python train_lora_inpaint.py --data data --out lora_out

Interrupted for any reason (ctrl-c, OOM, crash, preemption)? Run the SAME command
again: it resumes from the last checkpoint (use --resume none to refuse resuming).

Memory knobs, in order of preference:
    --micro_batch_size 1|2|4   forward/backward chunk; does NOT change training
                               (an OOM halves it automatically and retries)
    --unet_targets attn        fewer adapted layers
    --no_vae_lora              skip the VAE decoder LoRA and its pixel loss
Training knob:
    --batch_size 8             samples per optimizer step

Output layout (<out>):
    checkpoints/step_XXXXXX/   resumable state (last --keep_last kept)
    steps.jsonl                one line per step: loss, lr, micro size, ids of all samples used
    val.jsonl                  validation loss (held-out source images)
    best/  final/              inference weights (see strike_train/lora.py for loading)
    split.json  bad_samples.jsonl
"""
import argparse
import json
from pathlib import Path

import torch

from strike_train.checkpoint import CheckpointManager
from strike_train.data import StrikeDataset, load_records, split_stems
from strike_train.lora import UNET_PRESETS
from strike_train.models import BASE, load_pretrained
from strike_train.trainer import Trainer, TrainingAborted


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="lora_out")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--size", type=int, default=512, help="training resolution (files are resized to this)")
    # batch
    ap.add_argument("--batch_size", type=int, default=8, help="samples per optimizer step")
    ap.add_argument("--micro_batch_size", type=int, default=None,
                    help="samples per forward pass (default 2, or the size saved in the checkpoint)")
    # lora
    ap.add_argument("--rank", type=int, default=16, help="UNet LoRA rank (alpha = rank)")
    ap.add_argument("--unet_targets", default="attn_conv", choices=list(UNET_PRESETS))
    ap.add_argument("--no_vae_lora", dest="vae_lora", action="store_false",
                    help="don't train the VAE decoder LoRA")
    ap.add_argument("--vae_rank", type=int, default=8)
    ap.add_argument("--vae_loss_every", type=int, default=1, help="pixel loss for the VAE every N steps")
    # optimisation
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vae_lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--lr_scheduler", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--mask_weight", type=float, default=5.0, help="diffusion-loss weight inside the mask")
    ap.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--no_mask_jitter", dest="mask_jitter", action="store_false")
    ap.add_argument("--prompt", default="")
    # durability
    ap.add_argument("--save_every_steps", type=int, default=200)
    ap.add_argument("--keep_last", type=int, default=3)
    ap.add_argument("--resume", default="auto", help="auto | none | path to a checkpoint folder")
    ap.add_argument("--max_new_steps", type=int, default=0, help="stop after N steps in this run (0 = no limit)")
    # validation / misc
    ap.add_argument("--val_frac", type=float, default=0.1, help="fraction of SOURCE IMAGES held out")
    ap.add_argument("--val_every_steps", type=int, default=200, help="0 disables validation")
    ap.add_argument("--val_max_samples", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda; never falls back to CPU silently)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def make_datasets(cfg, out):
    """Split by source image; the split is frozen in split.json so resumes never reshuffle it."""
    records = load_records(cfg.data)
    if not records:
        raise SystemExit(f"no <image>/manifest.jsonl found under {cfg.data}")
    split_file = out / "split.json"
    if split_file.exists():
        split = json.load(open(split_file))
        unknown = set(records) - set(split["train"]) - set(split["val"])
        if unknown:
            print(f"note: {len(unknown)} image folders are newer than split.json and are ignored")
        train_stems = [s for s in split["train"] if s in records]
        val_stems = [s for s in split["val"] if s in records]
    else:
        train_stems, val_stems = split_stems(list(records), cfg.val_frac, cfg.seed)
        json.dump({"train": train_stems, "val": val_stems}, open(split_file, "w"), indent=2)

    flat = lambda stems: [r for s in stems for r in records[s]]
    bad_log = out / "bad_samples.jsonl"
    train_ds = StrikeDataset(cfg.data, flat(train_stems), cfg.size, True, cfg.mask_jitter, cfg.seed, bad_log)
    val_recs = flat(val_stems)
    if cfg.val_max_samples and len(val_recs) > cfg.val_max_samples:       # fixed, evenly spaced subset
        step = len(val_recs) / cfg.val_max_samples
        val_recs = [val_recs[int(i * step)] for i in range(cfg.val_max_samples)]
    val_ds = StrikeDataset(cfg.data, val_recs, cfg.size, False, False, cfg.seed, bad_log)
    print(f"train: {len(train_stems)} images / {len(train_ds)} samples | "
          f"val: {len(val_stems)} images / {len(val_ds)} samples")
    return train_ds, val_ds


def main(argv=None):
    cfg = get_args(argv)
    if cfg.device is None:
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is not available to PyTorch, so training would run on the CPU (far too slow).\n"
                f"  torch {torch.__version__}, built for CUDA {torch.version.cuda}; compare with the driver's CUDA version in nvidia-smi.\n"
                "  Reinstall a torch build the driver supports, or pass --device cpu if you really want the CPU.")
        cfg.device = "cuda"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    dev_name = torch.cuda.get_device_name(0) if cfg.device.startswith("cuda") else "CPU (this will be very slow)"
    print(f"device: {cfg.device} - {dev_name} | torch {torch.__version__} (CUDA {torch.version.cuda})")

    resume_path = None
    if cfg.resume == "auto":
        resume_path = CheckpointManager(out).latest()
    elif cfg.resume == "none":
        if CheckpointManager(out).latest():
            raise SystemExit(f"{out} already has checkpoints; use another --out or --resume auto")
    else:
        resume_path = Path(cfg.resume)

    train_ds, val_ds = make_datasets(cfg, out)
    if cfg.device == "cpu" and cfg.mixed_precision != "no":
        print("no GPU: using fp32 (--mixed_precision no)")
        cfg.mixed_precision = "no"
    unet, vae, sched, text_emb = load_pretrained(cfg.device, cfg.mixed_precision, cfg.prompt, cfg.base)
    trainer = Trainer(cfg, unet, vae, sched, text_emb, train_ds, val_ds, out)

    if resume_path:
        trainer.load_checkpoint(resume_path)
        print(f"resumed from {resume_path} (step {trainer.global_step}, epoch {trainer.epoch}, "
              f"micro_batch_size {trainer.micro})")
    n_unet = sum(p.numel() for p in trainer.unet_params) / 1e6
    n_vae = sum(p.numel() for p in trainer.vae_params) / 1e6
    print(f"trainable: UNet LoRA {n_unet:.1f}M, VAE LoRA {n_vae:.1f}M | "
          f"{trainer.steps_per_epoch} steps/epoch x {cfg.epochs} epochs | "
          f"batch {cfg.batch_size} (micro {trainer.micro})")
    try:
        trainer.fit()
    except TrainingAborted as e:
        raise SystemExit(f"\nSTOPPED: {e}")


if __name__ == "__main__":
    main()
