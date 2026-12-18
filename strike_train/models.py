"""Loading the pretrained SD-inpainting components."""
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

BASE = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DTYPES = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_pretrained(device, mixed_precision="fp16", prompt="", base=BASE):
    """
    Returns (unet, vae, noise_scheduler, text_emb).
      - UNet: frozen weights in fp16/bf16 (halves memory; LoRA params are cast to fp32 later)
      - VAE:  fp32 weights, run under autocast (it holds trainable decoder LoRA)
      - text_emb: the (constant) prompt embedding. The text encoder is deleted afterwards.
    """
    wdtype = DTYPES[mixed_precision]
    tok = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    enc = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device, wdtype)
    with torch.no_grad():
        ids = tok(prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(device)
        text_emb = enc(ids)[0]
    del enc
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device, wdtype)
    sched = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    assert sched.config.prediction_type == "epsilon"
    assert unet.config.in_channels == 9, "need an inpainting UNet (9 input channels)"
    return unet, vae, sched, text_emb