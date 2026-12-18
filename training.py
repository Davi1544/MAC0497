"""
LoRA fine-tuning of Stable Diffusion Inpainting for strike-through recovery.

Expected layout (edit the FILENAME PATTERNS below if yours differ):
    data/img1/gt.png            ground-truth (clean) image
    data/img1/mask_0.png        white = struck-through region to recover
    data/img1/struck_0.png      struck image matching mask_0
    data/img1/mask_1.png ...    (any number of mask_k / struck_k pairs)

Split is done by FOLDER (source image), never by mask, to avoid leakage.

Usage:
    accelerate launch train_lora_inpaint.py --data data --out lora_out
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import (AutoencoderKL, DDPMScheduler, StableDiffusionInpaintPipeline,
                       UNet2DConditionModel)
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

BASE = "stable-diffusion-v1-5/stable-diffusion-inpainting"

# ---- FILENAME PATTERNS -------------------------------------------------------
GT_GLOB = "gt.*"
MASK_PREFIX = "mask_"
STRUCK_PREFIX = "struck_"
# ------------------------------------------------------------------------------


def find_pairs(folder: Path):
    gts = sorted(folder.glob(GT_GLOB))
    if not gts:
        return []
    gt = gts[0]
    pairs = []
    for m in sorted(folder.glob(f"{MASK_PREFIX}*")):
        key = m.stem[len(MASK_PREFIX):]
        s = next(iter(folder.glob(f"{STRUCK_PREFIX}{key}.*")), None)
        if s is not None:
            pairs.append((gt, s, m))
    return pairs


class StrikeDataset(Dataset):
    def __init__(self, folders, size=512, scale=1.0, train=True, mask_jitter=True):
        self.items = [p for f in folders for p in find_pairs(Path(f))]
        self.size, self.scale, self.train, self.mask_jitter = size, scale, train, mask_jitter

    def __len__(self):
        return len(self.items)

    def _resize(self, img, resample):
        if self.scale == 1.0:
            return img
        w, h = img.size
        return img.resize((round(w * self.scale), round(h * self.scale)), resample)

    def __getitem__(self, i):
        gt_p, st_p, mk_p = self.items[i]
        gt = self._resize(Image.open(gt_p).convert("RGB"), Image.LANCZOS)
        st = self._resize(Image.open(st_p).convert("RGB"), Image.LANCZOS)
        mk = self._resize(Image.open(mk_p).convert("L"), Image.NEAREST)

        gt, st = np.asarray(gt), np.asarray(st)
        mk = (np.asarray(mk) > 127).astype(np.uint8)

        # pad (edge) if smaller than the crop size
        S = self.size
        ph, pw = max(S - gt.shape[0], 0), max(S - gt.shape[1], 0)
        if ph or pw:
            gt = np.pad(gt, ((0, ph), (0, pw), (0, 0)), mode="edge")
            st = np.pad(st, ((0, ph), (0, pw), (0, 0)), mode="edge")
            mk = np.pad(mk, ((0, ph), (0, pw)), mode="constant")

        # crop a window that contains (part of) the mask
        H, W = mk.shape
        ys, xs = np.nonzero(mk)
        if len(ys) == 0:
            cy, cx = H // 2, W // 2
        elif self.train:
            j = random.randrange(len(ys))
            cy, cx = ys[j], xs[j]
        else:
            cy, cx = int(ys.mean()), int(xs.mean())
        if self.train:  # random offset so the mask isn't always centered
            cy += random.randint(-S // 4, S // 4)
            cx += random.randint(-S // 4, S // 4)
        y0 = int(np.clip(cy - S // 2, 0, H - S))
        x0 = int(np.clip(cx - S // 2, 0, W - S))
        gt, st, mk = (a[y0:y0 + S, x0:x0 + S] for a in (gt, st, mk))

        # light augmentation (no flips: they'd break letterform statistics)
        gt_t = torch.from_numpy(gt.copy()).permute(2, 0, 1).float() / 127.5 - 1
        st_t = torch.from_numpy(st.copy()).permute(2, 0, 1).float() / 127.5 - 1
        mk_t = torch.from_numpy(mk.copy()).float()[None]

        # mask jitter: real masks will be imperfect, so train on slightly dilated ones
        if self.train and self.mask_jitter:
            k = random.choice([1, 1, 3, 5, 9])
            if k > 1:
                mk_t = F.max_pool2d(mk_t[None], k, 1, k // 2)[0]

        masked = st_t * (1 - mk_t)  # standard inpainting input: masked area zeroed
        return {"gt": gt_t, "masked": masked, "mask": mk_t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="lora_out")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="upscale source images before cropping (helps if letters are small)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--mask_weight", type=float, default=5.0,
                    help="loss weight inside the mask (1 = uniform)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    acc = Accelerator(gradient_accumulation_steps=args.grad_accum,
                      mixed_precision=args.mixed_precision)

    # ---- split by source folder ----
    folders = sorted(p for p in Path(args.data).iterdir() if p.is_dir())
    random.Random(args.seed).shuffle(folders)
    n_val = max(1, int(len(folders) * args.val_frac))
    val_f, train_f = folders[:n_val], folders[n_val:]
    if acc.is_main_process:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        json.dump({"train": [str(f) for f in train_f], "val": [str(f) for f in val_f]},
                  open(Path(args.out) / "split.json", "w"), indent=2)

    train_ds = StrikeDataset(train_f, args.size, args.scale, train=True)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                        num_workers=4, drop_last=True)

    # ---- model ----
    wdtype = torch.float16 if args.mixed_precision == "fp16" else (
        torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32)
    tok = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder").to(acc.device, wdtype)
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae").to(acc.device, wdtype)
    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet")  # fp32 master weights
    sched = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    assert sched.config.prediction_type == "epsilon"
    assert unet.config.in_channels == 9, "need an inpainting UNet (9 input channels)"

    for m in (text_enc, vae, unet):
        m.requires_grad_(False)

    unet.add_adapter(LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0",
                        "ff.net.0.proj", "ff.net.2",
                        "conv1", "conv2"],
    ))
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    if acc.is_main_process:
        print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    unet, opt, loader = acc.prepare(unet, opt, loader)

    # constant prompt embedding
    with torch.no_grad():
        ids = tok(args.prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(acc.device)
        text_emb = text_enc(ids)[0]

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total = steps_per_epoch * args.epochs
    sf = vae.config.scaling_factor
    step = 0
    bar = tqdm(total=total, disable=not acc.is_main_process)

    def save(tag):
        if not acc.is_main_process:
            return
        u = acc.unwrap_model(unet)
        sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(u))
        StableDiffusionInpaintPipeline.save_lora_weights(
            Path(args.out) / tag, unet_lora_layers=sd, safe_serialization=True)

    for epoch in range(args.epochs):
        unet.train()
        for batch in loader:
            with acc.accumulate(unet):
                with torch.no_grad():
                    gt = batch["gt"].to(wdtype)
                    masked = batch["masked"].to(wdtype)
                    latents = vae.encode(gt).latent_dist.sample().float() * sf
                    masked_lat = vae.encode(masked).latent_dist.sample().float() * sf
                mask = F.interpolate(batch["mask"], size=latents.shape[-2:], mode="nearest")

                noise = torch.randn_like(latents)
                t = torch.randint(0, sched.config.num_train_timesteps,
                                  (latents.shape[0],), device=latents.device).long()
                noisy = sched.add_noise(latents, noise, t)

                # channel order for SD inpainting: [noisy latent | mask | masked-image latent]
                inp = torch.cat([noisy, mask, masked_lat], dim=1)
                pred = unet(inp, t, encoder_hidden_states=text_emb.expand(len(t), -1, -1)).sample

                per_px = F.mse_loss(pred.float(), noise.float(), reduction="none")
                w = 1 + (args.mask_weight - 1) * mask  # upweight the region we must recover
                loss = (per_px * w).mean()

                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

            if acc.sync_gradients:
                step += 1
                bar.update(1)
                bar.set_postfix(loss=f"{loss.item():.4f}", epoch=epoch)

        if (epoch + 1) % args.save_every == 0:
            save(f"epoch_{epoch+1}")
    save("final")
    acc.print("done")


if __name__ == "__main__":
    main()