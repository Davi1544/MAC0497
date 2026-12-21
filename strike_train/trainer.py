"""
Training loop with durability built in.

Batch size:
    batch_size        = samples per optimizer step (changes the training dynamics)
    micro_batch_size  = samples per forward/backward pass (changes only memory)
  The loss of each micro-batch is scaled so the result is the same for any micro size.

Out-of-memory:
  A step that runs out of memory is rolled back (nothing was applied), the micro
  batch is halved, and the SAME step is retried with the same data. The smaller
  micro size is stored in the checkpoints. At micro size 1 the trainer saves an
  emergency checkpoint and stops with a clear message instead of crashing.

Resuming:
  The sample order is a function of (seed, epoch); a checkpoint stores
  (epoch, step_in_epoch) plus weights, optimizer, scheduler, scaler and RNG state.
  steps.jsonl logs the ids of every sample used at every step.
"""
import gc
import math
import random
import signal
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import CheckpointManager, append_jsonl, truncate_jsonl
from .data import make_batches
from .lora import (add_unet_lora, add_vae_decoder_lora, export_lora, load_lora_state_dict,
                   lora_params, lora_state_dict)
from .models import DTYPES

# settings that cannot change when resuming (they change shapes / data / the schedule of samples)
STRUCTURAL = ("rank", "unet_targets", "vae_lora", "vae_rank", "size", "seed", "batch_size", "val_frac")


class TrainingAborted(Exception):
    pass


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


class Trainer:
    def __init__(self, cfg, unet, vae, sched, text_emb, train_ds, val_ds, out_dir):
        self.cfg, self.out = cfg, out_dir
        self.dev = torch.device(cfg.device)
        self.wdtype = DTYPES[cfg.mixed_precision]
        self.amp = cfg.mixed_precision != "no" and self.dev.type == "cuda"
        self.unet, self.vae, self.sched, self.text_emb = unet, vae, sched, text_emb
        self.train_ds, self.val_ds = train_ds, val_ds
        self.sf = vae.config.scaling_factor
        self.use_vae = bool(cfg.vae_lora)

        for m in (unet, vae):
            m.requires_grad_(False)
        add_unet_lora(unet, cfg.rank, cfg.unet_targets)
        if self.use_vae:
            add_vae_decoder_lora(vae, cfg.vae_rank)
        if cfg.grad_ckpt:
            unet.enable_gradient_checkpointing()
            if self.use_vae:
                vae.enable_gradient_checkpointing()

        self.unet_params = lora_params(unet)
        self.vae_params = lora_params(vae) if self.use_vae else []
        groups = [{"params": self.unet_params, "lr": cfg.lr}]
        if self.vae_params:
            groups.append({"params": self.vae_params, "lr": cfg.vae_lr})
        self.params = self.unet_params + self.vae_params
        self.opt = torch.optim.AdamW(groups, weight_decay=1e-2)

        n = len(train_ds)
        self.steps_per_epoch = n // cfg.batch_size
        if self.steps_per_epoch == 0:
            raise ValueError(f"{n} training samples < batch_size {cfg.batch_size}")
        self.total_steps = self.steps_per_epoch * cfg.epochs
        self.lr_sched = torch.optim.lr_scheduler.LambdaLR(self.opt, self._lr_lambda)
        self.scaler = torch.amp.GradScaler(
            device=self.dev.type, enabled=(cfg.mixed_precision == "fp16" and self.dev.type == "cuda"))

        self.ckpt = CheckpointManager(out_dir, cfg.keep_last)
        self.steps_log, self.val_log = out_dir / "steps.jsonl", out_dir / "val.jsonl"
        self.epoch = self.step_in_epoch = self.global_step = 0
        self.micro = cfg.micro_batch_size or 2
        self.best_val = float("inf")
        self.stop_requested = False
        self.nonfinite = 0
        self._last_val_step = -1

    # ------------------------------------------------------------------ utils
    def _lr_lambda(self, step):
        w = self.cfg.warmup_steps
        if step < w:
            return (step + 1) / max(1, w)
        if self.cfg.lr_scheduler == "constant":
            return 1.0
        p = min(1.0, (step - w) / max(1, self.total_steps - w))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    def _autocast(self):
        return torch.autocast(self.dev.type, dtype=self.wdtype, enabled=self.amp)

    def _weighted_mse(self, pred, noise, mask_lat):
        per_px = F.mse_loss(pred.float(), noise.float(), reduction="none")
        w = 1 + (self.cfg.mask_weight - 1) * mask_lat            # focus on the region to recover
        return (per_px * w).sum() / (w.sum() * per_px.shape[1])

    # --------------------------------------------------------------- state io
    def save_checkpoint(self, reason=""):
        extras = {
            "optimizer": self.opt.state_dict(), "lr_scheduler": self.lr_sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        state = {"global_step": self.global_step, "epoch": self.epoch,
                 "step_in_epoch": self.step_in_epoch, "micro_batch_size": self.micro,
                 "best_val": self.best_val, "reason": reason, "args": vars(self.cfg)}
        path = self.ckpt.save(self.global_step, lora_state_dict(self.unet),
                              lora_state_dict(self.vae) if self.use_vae else None, extras, state)
        return path

    def load_checkpoint(self, path):
        unet_sd, vae_sd, extras, state = CheckpointManager.load(path)
        old = state["args"]
        bad = [k for k in STRUCTURAL if k in old and old[k] != getattr(self.cfg, k)]
        if bad:
            raise ValueError("cannot resume: these settings differ from the checkpoint: "
                             + ", ".join(f"{k} ({old[k]} -> {getattr(self.cfg, k)})" for k in bad)
                             + ". Use a new --out for a different setup.")
        load_lora_state_dict(self.unet, unet_sd)
        if self.use_vae:
            load_lora_state_dict(self.vae, vae_sd)
        self.opt.load_state_dict(extras["optimizer"])
        self.lr_sched.load_state_dict(extras["lr_scheduler"])
        self.scaler.load_state_dict(extras["scaler"])
        torch.set_rng_state(extras["rng"]["torch"])
        random.setstate(extras["rng"]["python"])
        if extras["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(extras["rng"]["cuda"])
        self.global_step, self.epoch = state["global_step"], state["epoch"]
        self.step_in_epoch, self.best_val = state["step_in_epoch"], state["best_val"]
        if self.cfg.micro_batch_size is None:                   # keep the (possibly OOM-reduced) size
            self.micro = state["micro_batch_size"]
        for log in (self.steps_log, self.val_log):
            truncate_jsonl(log, self.global_step)

    # ------------------------------------------------------------------- step
    def _micro_forward(self, mb, frac):
        dev = self.dev
        gt, masked, mask = (mb[k].to(dev, non_blocking=True) for k in ("gt", "masked", "mask"))
        with torch.no_grad(), self._autocast():
            lat = self.vae.encode(gt).latent_dist.sample() * self.sf
            mlat = self.vae.encode(masked).latent_dist.sample() * self.sf
        lat, mlat = lat.float(), mlat.float()
        mask_lat = F.interpolate(mask, size=lat.shape[-2:], mode="nearest")

        noise = torch.randn_like(lat)
        t = torch.randint(0, self.sched.config.num_train_timesteps, (lat.shape[0],), device=dev)
        noisy = self.sched.add_noise(lat, noise, t)
        inp = torch.cat([noisy, mask_lat, mlat], 1).to(self.wdtype)   # SD-inpaint channel order
        with self._autocast():
            pred = self.unet(inp, t, encoder_hidden_states=self.text_emb.expand(len(t), -1, -1)).sample
        loss_diff = self._weighted_mse(pred, noise, mask_lat)
        loss, l1 = loss_diff, None

        if self.use_vae and self.global_step % self.cfg.vae_loss_every == 0:
            with self._autocast():                                    # decoder LoRA: pixel loss on clean latents
                rec = self.vae.decode(lat / self.sf).sample
            l1 = (rec.float() - gt.float()).abs().mean()
            loss = loss + l1

        self.scaler.scale(loss * frac).backward()
        return loss_diff.item() * frac, (l1.item() * frac if l1 is not None else 0.0)

    def train_step(self, batch):
        B = len(batch["id"])
        self.opt.zero_grad(set_to_none=True)
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        diff = vae_l1 = 0.0
        keys = ("gt", "masked", "mask")
        for parts in zip(*(torch.split(batch[k], self.micro) for k in keys)):
            mb = dict(zip(keys, parts))
            d, v = self._micro_forward(mb, len(parts[0]) / B)
            diff, vae_l1 = diff + d, vae_l1 + v
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        if self.scaler.is_enabled() or torch.isfinite(gn):
            self.scaler.step(self.opt)
            self.scaler.update()
            self.lr_sched.step()
            self.nonfinite = 0
        else:                                                         # NaN/inf gradients: skip, don't poison weights
            self.nonfinite += 1
            if self.nonfinite >= 20:
                raise TrainingAborted("20 consecutive non-finite gradients: training has diverged")
        self.opt.zero_grad(set_to_none=True)
        mem = torch.cuda.max_memory_allocated(self.dev) / 1e9 if self.dev.type == "cuda" else None
        return {"loss": diff, "vae_l1": vae_l1, "grad_norm": float(gn),
                "peak_mem_gb": round(mem, 2) if mem is not None else None}

    @torch.no_grad()
    def validate(self):
        self.unet.eval()
        gen = torch.Generator().manual_seed(1234)                    # same noise/timesteps every time
        loader = DataLoader(self.val_ds, batch_size=self.micro, shuffle=False,
                            num_workers=self.cfg.num_workers, generator=torch.Generator())
        tot = {"val_loss": 0.0, "val_vae_l1": 0.0}
        n = 0
        for b in loader:
            gt, masked, mask = (b[k].to(self.dev) for k in ("gt", "masked", "mask"))
            with self._autocast():
                lat = self.vae.encode(gt).latent_dist.mode() * self.sf
                mlat = self.vae.encode(masked).latent_dist.mode() * self.sf
            lat, mlat = lat.float(), mlat.float()
            mask_lat = F.interpolate(mask, size=lat.shape[-2:], mode="nearest")
            noise = torch.randn(lat.shape, generator=gen).to(self.dev)
            t = torch.randint(0, self.sched.config.num_train_timesteps, (lat.shape[0],),
                              generator=gen).to(self.dev)
            inp = torch.cat([self.sched.add_noise(lat, noise, t), mask_lat, mlat], 1).to(self.wdtype)
            with self._autocast():
                pred = self.unet(inp, t, encoder_hidden_states=self.text_emb.expand(len(t), -1, -1)).sample
                if self.use_vae:
                    rec = self.vae.decode(lat / self.sf).sample
            k = len(t)
            tot["val_loss"] += self._weighted_mse(pred, noise, mask_lat).item() * k
            if self.use_vae:
                tot["val_vae_l1"] += (rec.float() - gt.float()).abs().mean().item() * k
            n += k
        self.unet.train()
        return {k: v / max(n, 1) for k, v in tot.items()}

    # --------------------------------------------------------------- OOM logic
    def _run_guarded(self, fn, *a):
        """Run fn; on CUDA OOM shrink the micro batch and retry the same work."""
        while True:
            oom = False
            try:
                return fn(*a)
            except Exception as e:                                    # noqa: BLE001
                if not is_oom(e):
                    raise
                oom = True
            if oom:                                                   # outside `except` so tensors can be freed
                self.opt.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self.micro > 1:
                    self.micro = max(1, self.micro // 2)
                    msg = {"step": self.global_step, "event": "oom", "new_micro_batch_size": self.micro}
                    append_jsonl(self.steps_log, msg)
                    print(f"\n[OOM] retrying step {self.global_step + 1} with micro_batch_size={self.micro}")
                else:
                    path = self.save_checkpoint("oom")
                    raise TrainingAborted(
                        f"out of memory even with micro_batch_size=1. Progress saved to {path}. "
                        "Lower --size, use --unet_targets attn, drop --vae_lora, or use a bigger GPU, "
                        "then rerun the same command to continue.")

    # -------------------------------------------------------------------- loop
    def _install_signals(self):
        def handler(signum, frame):
            if self.stop_requested:
                raise KeyboardInterrupt
            self.stop_requested = True
            print("\n[signal] finishing the current step, then saving and stopping "
                  "(press ctrl-c again to force quit)")
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(s, handler)
            except ValueError:                                        # not in the main thread
                pass

    def _log_val(self):
        if self._last_val_step == self.global_step:                  # already validated at this step
            return
        self._last_val_step = self.global_step
        res = self._run_guarded(self.validate)
        res.update({"step": self.global_step, "epoch": self.epoch})
        res["best"] = res["val_loss"] < self.best_val
        append_jsonl(self.val_log, res)
        if res["best"]:
            self.best_val = res["val_loss"]
            export_lora(self.unet, self.vae, self.out / "best", self.cfg.vae_rank if self.use_vae else None)
        print(f"\n[val] step {self.global_step}: {res}")

    def fit(self):
        cfg = self.cfg
        self._install_signals()
        self.unet.train()
        if self.use_vae:       # no dropout/BN in the VAE; older diffusers only checkpoints the decoder in train mode
            self.vae.train()
        n_new = 0
        t_ready = time.time()
        bar = tqdm(total=self.total_steps, initial=self.global_step, dynamic_ncols=True)
        while self.epoch < cfg.epochs:
            self.train_ds.set_epoch(self.epoch)
            batches = make_batches(len(self.train_ds), cfg.batch_size, cfg.seed,
                                   self.epoch, self.step_in_epoch)
            # own generator: creating a DataLoader iterator must not consume the global RNG,
            # otherwise a resumed run would drift from an uninterrupted one
            loader = DataLoader(self.train_ds, batch_sampler=batches, num_workers=cfg.num_workers,
                                pin_memory=self.dev.type == "cuda",
                                generator=torch.Generator().manual_seed(cfg.seed + self.epoch))
            for batch in loader:
                wait = time.time() - t_ready          # time spent waiting for the data loader
                t0 = time.time()
                m = self._run_guarded(self.train_step, batch)
                self.step_in_epoch += 1
                self.global_step += 1
                n_new += 1
                append_jsonl(self.steps_log, {
                    "step": self.global_step, "epoch": self.epoch, "step_in_epoch": self.step_in_epoch,
                    **m, "lr": self.lr_sched.get_last_lr()[0], "micro": self.micro,
                    "sec": round(time.time() - t0, 2), "data_wait_sec": round(wait, 2), "ids": batch["id"]})
                bar.update(1)
                bar.set_postfix(loss=f"{m['loss']:.4f}", epoch=self.epoch, micro=self.micro)

                if self.global_step % cfg.save_every_steps == 0:
                    self.save_checkpoint("periodic")
                if cfg.val_every_steps and len(self.val_ds) and self.global_step % cfg.val_every_steps == 0:
                    self._log_val()
                t_ready = time.time()
                if self.stop_requested or (cfg.max_new_steps and n_new >= cfg.max_new_steps):
                    path = self.save_checkpoint("stop")
                    print(f"\nstopped at step {self.global_step}; checkpoint {path}. "
                          "Run the same command again to continue.")
                    return "stopped"
            self.epoch += 1
            self.step_in_epoch = 0
            self.save_checkpoint("epoch_end")
        if len(self.val_ds):
            self._log_val()
        export_lora(self.unet, self.vae, self.out / "final", cfg.vae_rank if self.use_vae else None)
        self.save_checkpoint("final")
        print(f"\ndone. Final LoRA weights: {self.out / 'final'}")
        return "done"
