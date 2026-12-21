"""
Dataset + deterministic sampling.

Reads the manifests written by generate_dataset():
    <data>/<image_stem>/manifest.jsonl     (paths inside are relative to <data>)

Everything that involves randomness is a pure function of (seed, epoch, index),
so a run that is stopped and resumed sees exactly the same samples, in the same
order, with the same augmentation, as an uninterrupted run.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def load_records(data_root):
    """{image_stem: [record, ...]} from <data_root>/<stem>/manifest.jsonl."""
    out = {}
    for m in sorted(Path(data_root).glob("*/manifest.jsonl")):
        recs = [json.loads(line) for line in open(m) if line.strip()]
        if recs:
            out[m.parent.name] = recs
    return out


def split_stems(stems, val_frac, seed):
    """Split BY SOURCE IMAGE (never by sample: variants of one box are near-duplicates)."""
    stems = sorted(stems)
    random.Random(seed).shuffle(stems)
    n_val = int(round(len(stems) * val_frac)) if val_frac > 0 else 0
    if val_frac > 0 and len(stems) > 1:
        n_val = max(1, n_val)
    return stems[n_val:], stems[:n_val]          # train, val


def make_batches(n, batch_size, seed, epoch, start_step=0):
    """
    Index lists for the optimizer steps of one epoch, from step `start_step` on.
    One list = one full (effective) batch; the incomplete tail is dropped.
    """
    perm = np.random.default_rng([seed, epoch]).permutation(n)
    return [perm[s * batch_size:(s + 1) * batch_size].tolist()
            for s in range(start_step, n // batch_size)]


def load_pil_triplet(root, rec, size):
    """
    (clean, struck, mask) as PIL images at size x size. Images use bicubic resizing, the
    mask bilinear (still grey-valued: threshold at 127 to get it binary). Shared by training
    and inference so both prepare images identically.
    """
    root = Path(root)
    gt = Image.open(root / rec["clean"]).convert("RGB")
    st = Image.open(root / rec["struck"]).convert("RGB")
    mk = Image.open(root / rec["mask"]).convert("L")
    if not (gt.size == st.size == mk.size):
        raise ValueError(f"size mismatch {gt.size} {st.size} {mk.size}")
    if gt.size != (size, size):
        gt, st = gt.resize((size, size), Image.BICUBIC), st.resize((size, size), Image.BICUBIC)
        mk = mk.resize((size, size), Image.BILINEAR)
    return gt, st, mk


class StrikeDataset(Dataset):
    """
    Returns {"gt", "masked", "mask", "id"}:
        gt      clean target, [-1, 1], (3, S, S)
        masked  struck image with the mask area zeroed (the inpainting input)
        mask    binary (1, S, S), 1 = region to recover
    Files may be smaller than `size` (e.g. 256 -> 512): images are resized with
    bicubic, the mask with bilinear and re-thresholded so it stays binary. All
    three go through the same code path, so they stay aligned.
    """
    JITTER = (1, 1, 3, 5, 9)     # mask dilation kernels (px at training resolution)

    def __init__(self, root, records, size=512, train=True, mask_jitter=True,
                 seed=0, bad_log=None):
        self.root, self.records = Path(root), list(records)
        self.size, self.train, self.mask_jitter = size, train, mask_jitter
        self.seed, self.epoch, self.bad_log = seed, 0, bad_log

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.records)

    def _get(self, i):
        rec = self.records[i]
        gt, st, mk = load_pil_triplet(self.root, rec, self.size)

        to_t = lambda im: torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 127.5 - 1
        gt, st = to_t(gt), to_t(st)
        mk = torch.from_numpy((np.asarray(mk) > 127).astype(np.float32))[None]

        # real masks will be imperfect: train on slightly dilated ones (deterministic per sample)
        if self.train and self.mask_jitter:
            k = int(np.random.default_rng([self.seed, self.epoch, i]).choice(self.JITTER))
            if k > 1:
                mk = F.max_pool2d(mk[None], k, 1, k // 2)[0]
        return {"gt": gt, "masked": st * (1 - mk), "mask": mk, "id": rec["id"]}

    def __getitem__(self, i):
        err = None
        for k in range(5):                       # a corrupt file must not kill a long run
            j = (i + k) % len(self)
            try:
                return self._get(j)
            except Exception as e:               # noqa: BLE001
                err = e
                if self.bad_log:
                    with open(self.bad_log, "a") as f:
                        f.write(json.dumps({"id": self.records[j].get("id"), "error": repr(e)}) + "\n")
        raise RuntimeError(f"5 consecutive unreadable samples starting at index {i}") from err
