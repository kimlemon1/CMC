"""The shared CogVideoX-2B backbone for training and sampling."""

import os
from itertools import islice

import torch
from diffusers import CogVideoXPipeline
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageSequence

from .diffusion import Schedule
from .motion import flow

DTYPE = torch.bfloat16
HEIGHT, WIDTH = 480, 720
FRAMES = 16


class VideoModel:
    def __init__(self, prompt, config, checkpoint=None):
        self.guidance_scale = config["guidance_scale"]
        self.block_index = config["block_index"]
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CMC requires a CUDA device with BF16 support.")
        model = os.getenv("CMC_MODEL", "THUDM/CogVideoX-2b")
        pipe = CogVideoXPipeline.from_pretrained(model, torch_dtype=DTYPE).to("cuda")
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        self.pipe = pipe
        self.schedule = Schedule(pipe.scheduler, "cuda")
        with torch.no_grad():
            self.text, self.empty = pipe.encode_prompt(
                prompt=prompt, device="cuda", do_classifier_free_guidance=True
            )
        if checkpoint is None:
            adapter = LoraConfig(
                r=32, lora_alpha=32, lora_dropout=0.1,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
            self.net = get_peft_model(pipe.transformer, adapter)
        else:
            self.net = PeftModel.from_pretrained(pipe.transformer, str(checkpoint))
        self.net.eval()

    def predict(self, x, t, text):
        return self.net(
            hidden_states=x, timestep=t.expand(len(x)),
            encoder_hidden_states=text, return_dict=False,
        )[0]

    def predict_with_flow(self, x, t, text, *, hard):
        outputs = []
        block = self.net.get_base_model().transformer_blocks[self.block_index]
        # The last batch entry is the conditional branch of classifier-free guidance.
        handle = block.register_forward_hook(lambda _, args, out: outputs.append(out[0][-1]))
        try:
            velocity = self.predict(x, t, text)
        finally:
            handle.remove()
        return velocity, flow(outputs[0], x.shape[-2] // 2, x.shape[-1] // 2, hard=hard)

    @torch.no_grad()
    def reference(self, video, caption):
        with Image.open(video) as gif:
            frames = [f.convert("RGB").resize((WIDTH, HEIGHT))
                      for f in islice(ImageSequence.Iterator(gif), FRAMES)]
        if len(frames) != FRAMES:
            raise ValueError(f"{video} must contain at least {FRAMES} frames")
        pixels = self.pipe.video_processor.preprocess_video(frames).to("cuda", DTYPE)
        vae = self.pipe.vae
        latent = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
        tokens = self.pipe.tokenizer(caption, padding="max_length", max_length=226,
                                     truncation=True, return_tensors="pt").to("cuda")
        text = self.pipe.text_encoder(**tokens)[0]
        with self.net.disable_adapter():
            _, target = self.predict_with_flow(
                latent.transpose(1, 2), torch.zeros(1, device="cuda", dtype=torch.long),
                text, hard=True,
            )
        return target

    def initial_noise(self, generator):
        return self.pipe.prepare_latents(
            1, 16, FRAMES, HEIGHT, WIDTH, DTYPE, "cuda", generator
        )

    @torch.no_grad()
    def advance(self, x, t, prediction, generator):
        empty, text = prediction.float().chunk(2)
        guided = empty + self.guidance_scale * (text - empty)
        mean, sigma = self.schedule.transition(x, guided.to(DTYPE), t)
        noise = torch.randn(x.shape, device=x.device, dtype=DTYPE, generator=generator)
        return (mean + sigma * noise).to(DTYPE)

    @torch.no_grad()
    def generate(self, seed):
        rng = torch.Generator("cuda").manual_seed(seed)
        x = self.initial_noise(rng)
        context = torch.cat([self.empty, self.text])
        for t in self.schedule.times:
            x = self.advance(x, t, self.predict(torch.cat([x, x]), t, context), rng)
        video = self.pipe.decode_latents(x)
        return self.pipe.video_processor.postprocess_video(video, output_type="pil")[0]
