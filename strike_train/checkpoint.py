"""
Crash-safe checkpoints + append-only logs.

A checkpoint is written to a temp folder and renamed into place only when every
file is complete, then `latest.json` is updated. A run killed at any moment
(OOM, power, ctrl-c, preemption) therefore always leaves a loadable checkpoint.

    <out>/checkpoints/step_000400/{unet_lora,vae_lora}.safetensors, train_state.pt, state.json
    <out>/checkpoints/latest.json
"""
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()


def truncate_jsonl(path, max_step):
    """Drop log lines for steps newer than the checkpoint we resume from (they will be redone)."""
    path = Path(path)
    if not path.exists():
        return
    keep = []
    for line in open(path):
        try:
            if json.loads(line).get("step", 0) <= max_step:
                keep.append(line)
        except json.JSONDecodeError:
            pass                                          # half-written last line
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(keep))
    os.replace(tmp, path)


class CheckpointManager:
    def __init__(self, out_dir, keep_last=3):
        self.dir = Path(out_dir) / "checkpoints"
        self.keep_last = keep_last
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _step_of(p):
        return int(p.name.split("_")[1])

    def _complete(self):
        return sorted((p for p in self.dir.glob("step_*") if (p / "COMPLETE").exists()),
                      key=self._step_of)

    def save(self, step, unet_sd, vae_sd, extras, state):
        tmp = self.dir / f".tmp_step_{step:06d}"
        final = self.dir / f"step_{step:06d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        save_file(unet_sd, str(tmp / "unet_lora.safetensors"))
        if vae_sd:
            save_file(vae_sd, str(tmp / "vae_lora.safetensors"))
        torch.save(extras, tmp / "train_state.pt")
        json.dump(state, open(tmp / "state.json", "w"), indent=2)
        (tmp / "COMPLETE").write_text("ok")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        pointer = self.dir / "latest.tmp"
        pointer.write_text(json.dumps({"path": final.name, "step": step}))
        os.replace(pointer, self.dir / "latest.json")
        for old in self._complete()[:-self.keep_last]:
            shutil.rmtree(old, ignore_errors=True)
        return final

    def latest(self):
        """Newest complete checkpoint directory, or None."""
        ptr = self.dir / "latest.json"
        if ptr.exists():
            try:
                p = self.dir / json.loads(ptr.read_text())["path"]
                if (p / "COMPLETE").exists():
                    return p
            except (json.JSONDecodeError, KeyError):
                pass
        done = self._complete()
        return done[-1] if done else None

    @staticmethod
    def load(path):
        p = Path(path)
        vae_p = p / "vae_lora.safetensors"
        return (load_file(str(p / "unet_lora.safetensors")),
                load_file(str(vae_p)) if vae_p.exists() else None,
                torch.load(p / "train_state.pt", weights_only=False),
                json.load(open(p / "state.json")))