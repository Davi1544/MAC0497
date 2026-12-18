"""
LoRA wiring: which layers get adapters, state-dict helpers, export/import.

UNet  - standard diffusers/peft LoRA, trained with the diffusion loss.
VAE   - decoder ONLY, trained with a pixel reconstruction loss. The encoder is
        left alone on purpose: changing it would move the latent space the
        UNet is being trained on.

Using the exported weights at inference:

    pipe = StableDiffusionInpaintPipeline.from_pretrained(BASE, torch_dtype=torch.float16)
    pipe.load_lora_weights("lora_out/final/unet_lora")
    load_vae_lora(pipe.vae, "lora_out/final")          # only if trained with the VAE LoRA
    # use the same prompt as in training (default: the empty string)
"""
import json
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file, save_file

_ATTN = ["to_q", "to_k", "to_v", "to_out.0"]
UNET_PRESETS = {
    "attn": _ATTN,                                            # attention projections only
    "attn_conv": _ATTN + ["conv1", "conv2"],                  # + ResNet convs (local texture/strokes)
    "all": _ATTN + ["conv1", "conv2", "ff.net.0.proj", "ff.net.2", "proj_in", "proj_out"],
}
# decoder-only (mid block + up blocks): ResNet convs and the mid-block attention
VAE_DECODER_REGEX = (r"decoder\.(?:mid_block|up_blocks)\..*\."
                     r"(?:conv1|conv2|to_q|to_k|to_v|to_out\.0)")


def add_unet_lora(unet, rank, preset="attn_conv"):
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=UNET_PRESETS[preset]))
    cast_lora_fp32(unet)


def add_vae_decoder_lora(vae, rank):
    cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=VAE_DECODER_REGEX)
    inject_adapter_in_model(cfg, vae)
    for n, p in vae.named_parameters():
        p.requires_grad = "lora_" in n
    cast_lora_fp32(vae)
    return cfg


def lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]


def cast_lora_fp32(model):
    """Frozen base weights may be fp16/bf16; the trainable adapters stay fp32."""
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()


def lora_state_dict(model):
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model, sd):
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if "lora_" in k]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"LoRA state mismatch: missing={missing[:3]} unexpected={res.unexpected_keys[:3]}")


def export_lora(unet, vae, out_dir, vae_rank=None):
    """Write the weights you actually use at inference to <out_dir>."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:                                                    # diffusers format (pipe.load_lora_weights)
        from diffusers import StableDiffusionInpaintPipeline
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft.utils import get_peft_model_state_dict
        sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        StableDiffusionInpaintPipeline.save_lora_weights(
            out / "unet_lora", unet_lora_layers=sd, safe_serialization=True)
    except Exception as e:                                  # noqa: BLE001
        print(f"[export] diffusers-format save failed ({e!r}); saving raw peft weights instead")
        save_file(lora_state_dict(unet), str(out / "unet_lora_peft.safetensors"))
    if vae_rank:
        save_file(lora_state_dict(vae), str(out / "vae_lora.safetensors"))
        json.dump({"rank": vae_rank, "target_modules": VAE_DECODER_REGEX},
                  open(out / "vae_lora_config.json", "w"))


def load_vae_lora(vae, directory):
    """Inject the decoder LoRA into `vae` and load the exported weights."""
    d = Path(directory)
    cfg = json.load(open(d / "vae_lora_config.json"))
    add_vae_decoder_lora(vae, cfg["rank"])
    sd = load_file(str(d / "vae_lora.safetensors"))
    load_lora_state_dict(vae, {k: v.to(next(vae.parameters()).device) for k, v in sd.items()})
    return vae