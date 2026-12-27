# CMC

Transfer motion from a reference GIF to a video described by a text prompt.
CMC learns one LoRA adapter per reference and target prompt using hidden-state
correspondences and adjoint matching on CogVideoX-2B.

| Example | Reference | Target |
| --- | --- | --- |
| `tiger` | [Car turning on a road](examples/car-turn_16.gif) | Tiger following a curved jungle path |
| `panda` | [Wolf turning its head](examples/sample_wolf_16.gif) | Panda turning its head |
| `car` | [Camera orbiting a house](examples/camera_1_24.gif) | Camera orbiting a car in a garage |

## Installation

Use a CUDA GPU with BF16 support. The training and generation commands were
smoke-tested on one H100 80 GB with Python 3.12 and PyTorch 2.6.0 (CUDA 12.4).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first run loads [CogVideoX-2B](https://huggingface.co/THUDM/CogVideoX-2b)
from the Hugging Face Hub. To use a local Diffusers snapshot, set
`CMC_MODEL` to its root directory for both commands.

## Quick check

Run two optimizer steps and sample a short MP4. The learning rate starts at
zero, so the second step is the first weight update. This checks the pipeline
only. Learning the reference motion requires longer training.

```bash
python train.py panda --steps 2 --output outputs/check
python generate.py outputs/check/step-0002 --output outputs/check/panda.mp4
```

## Train and generate

```bash
python train.py tiger
python generate.py outputs/tiger/step-0500 --seed 42 --output outputs/tiger.mp4
```

Training runs for 500 steps by default and saves a PEFT adapter every 30 steps and at the final step. Each
checkpoint takes about 57 MiB. You can sample any saved step. The final step
is a convenient starting point and may not give the best motion or quality.
Use a different `--output` directory for another run.

Generation reads the target text from `prompt.txt` in the run directory.
Use `--prompt "Your text"` to override it or when using a standalone adapter.
Changing the seed creates another sample. Output is a 720 × 480 MP4 at 8 fps.

## Your own reference

Add an entry under `examples` in [config.yaml](config.yaml) following any of
the three examples. Set `video` to a GIF path relative to this repository,
`reference` to a caption describing its content and motion, and `prompt` to
the desired scene. The loader reads the first 16 frames and resizes each
to 720 × 480. Use a 3:2 source to avoid stretching. Pass the entry name to
`python train.py`.

The shared configuration controls the step count, learning rate, motion
weight, checkpoint interval, and training seed.
n- `guidance_scale` controls classifier-free guidance during training rollouts and generation.
- `block_index` selects the zero-based transformer block (0–29) for reference and generated motion features.
- `timestep_weighting` sets one motion cost multiplier per training denoising step, in order from the first to the tenth.

## Implementation

- [model.py](cmc/model.py) shares the frozen backbone between training and
  generation. Disabling the rank-32 adapter recovers the base model.
- [motion.py](cmc/motion.py) matches patches from the configured transformer block over
  a 9 × 9 neighborhood. Hard matches define reference displacements.
  Soft matches allow gradients to flow through the generated features.
- [training.py](cmc/training.py) uses the first 10 of 50 denoising steps,
  propagates cost gradients backward and optimizes the adapter with AdamW.
- [diffusion.py](cmc/diffusion.py) implements the stochastic DDIM transition
  shared by training and the full 50-step sampler.

Run the CPU tests with `python -m unittest discover -s tests`.
