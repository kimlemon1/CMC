<p align="center"> <h2 align="center">Diverse Motion Customization via Control-based Dynamic Optimization</h2> </p> <p align="center"> <p align="center"> <a href="https://youngyoon911.github.io/">Youngyoon Choi</a><sup>1*</sup> · <a href="https://github.com/kimlemon1">Kihyun Kim</a><sup>1,2*</sup> · <a href="https://swswss.github.io/">Jeongwoo Shin</a><sup>1†</sup> · <a href="http://www.joonseok.net/home.html">Joonseok Lee</a><sup>1,3†</sup><br> <sup>1</sup>Seoul National University <sup>2</sup>AIM Intelligence <sup>3</sup>Hanwha Aerospace<br> <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author </p> <h3 align="center"><a href="https://arxiv.org/abs/2610.07911">Paper</a> | <a href="https://control-based-mc.github.io/">Website</a></h3> </p>

 
## 💡 TL;DR
 
Motion customization suffers from content leakage, where the appearance of the reference video carries
over into the output. We trace this not to imperfect motion-appearance disentanglement but to
objectives that regress directly on the reference, which make generation collapse toward it.
**CMC (Control-based Motion Customization)** instead casts the task as Stochastic Optimal Control: it
learns a control that steers the pre-trained model toward the target motion while penalizing deviation
from its original dynamics. Samples thus stay within the prompt-conditional distribution, where
appearance is set by the text prompt rather than the reference. We tailor this formulation by
(1) removing the need for an explicit reward and (2) applying the motion cost only in the early
denoising steps, where motion structure forms, making training 2.5× faster than using the full
denoising sequence. The result: competitive motion fidelity with less content leakage, while
preserving the diversity of the base model.
 
## TABLE OF CONTENTS
1. [Examples](#-examples)
2. [Requirements](#-requirements)
3. [Installation](#-installation)
4. [Quick Start](#-quick-start)
5. [Your Own Reference](#-your-own-reference)
6. [Repository Layout](#-repository-layout)
7. [Acknowledgements](#-acknowledgements)
8. [Citation](#-citation)
9. [License](#-license)
 
## 🎬 Examples
 
| Example | Reference | Target |
| --- | --- | --- |
| `tiger` | [Car turning on a road](examples/car-turn_16.gif) | Tiger following a curved jungle path |
| `panda` | [Wolf turning its head](examples/sample_wolf_16.gif) | Panda turning its head |
| `car` | [Camera orbiting a house](examples/camera_1_24.gif) | Camera orbiting a car in a garage |
 
 
## 💻 Requirements
 
- One NVIDIA GPU with BF16 support (smoke-tested on one H100 80 GB)
- Python 3.12, PyTorch 2.6.0 (CUDA 12.4)
 
## 📦 Installation
 
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
 
## 🚀 Quick Start
 
### 1. Download Checkpoints
 
The first run loads [CogVideoX-2B](https://huggingface.co/THUDM/CogVideoX-2b) from the Hugging Face
Hub, so no manual download is needed.
 
To use a local Diffusers snapshot instead, set `CMC_MODEL` to its root directory for both training
and generation:
 
```bash
export CMC_MODEL=/path/to/CogVideoX-2b
```
 
### 2. Check the Pipeline
 
Run two optimizer steps and sample a short MP4:
 
```bash
python train.py panda --steps 2 --output outputs/check
python generate.py outputs/check/step-0002 --output outputs/check/panda.mp4
```
 
The learning rate starts at zero, so the second step is the first weight update. This checks the
pipeline only. Learning the reference motion requires longer training.
 
### 3. Train
 
Pass the name of an example (`tiger`, `panda` or `car`):
 
```bash
python train.py tiger
```
 
Training runs for 500 steps by default and saves a PEFT adapter every 30 steps and at the final step.
Use a different `--output` directory for another run.
 
```
outputs/tiger/
├── prompt.txt        target prompt, read by generate.py
├── step-0030/        PEFT adapter
├── ...
└── step-0500/        final adapter
```
 
### 4. Generate
 
```bash
python generate.py outputs/tiger/step-0500 --seed 42 --output outputs/tiger.mp4
```
 
You can sample any saved step. The final step is a convenient starting point and may not give the
best motion or quality. Changing the seed creates another sample.
 
**With another prompt, or a standalone adapter:**
```bash
python generate.py outputs/tiger/step-0500 --prompt "Your text" --output outputs/custom.mp4
```
 
### Options
 
| Option | Used by | Meaning |
|---|---|---|
| `--steps` | `train.py` | number of optimizer steps (500 by default) |
| `--output` | `train.py` | run directory for the adapters and `prompt.txt` |
| `--output` | `generate.py` | path of the output MP4 |
| `--seed` | `generate.py` | sampling seed |
| `--prompt` | `generate.py` | target text; overrides `prompt.txt` in the run directory |
| `CMC_MODEL` | both | environment variable; root directory of a local CogVideoX-2B Diffusers snapshot |
 
## 🎨 Your Own Reference
 
Add an entry under `examples` in [config.yaml](config.yaml), following any of the three examples:
 
| Key | Meaning |
|---|---|
| `video` | GIF path relative to this repository |
| `reference` | caption describing the content and motion of the GIF |
| `prompt` | the desired scene |
 
Then pass the entry name to `train.py`:
 
```bash
python train.py <entry name>
```
 
The loader reads the first 16 frames and resizes each to 720 × 480. Use a 3:2 source to avoid
stretching.
 
The shared configuration in the same file controls the step count, learning rate, motion weight,
checkpoint interval and training seed, as well as:
 
| Key | Meaning |
|---|---|
| `guidance_scale` | classifier-free guidance during training rollouts and generation |
| `block_index` | zero-based transformer block (0–29) that provides the reference and generated motion features |
| `timestep_weighting` | one motion cost multiplier per training denoising step, in order from the first to the tenth |
 
## 📂 Repository Layout
 
```
train.py             trains one LoRA adapter for an entry of config.yaml
generate.py          samples a video from a saved adapter
config.yaml          example entries and shared configuration
cmc/model.py         frozen backbone shared by training and generation, rank-32 adapter
cmc/motion.py        patch matching and reference displacements
cmc/training.py      adjoint matching and adapter optimization
cmc/diffusion.py     stochastic DDIM transition and full 50-step sampler
examples/            reference GIFs
tests/               CPU tests
```
 
- [cmc/motion.py](cmc/motion.py) matches patches from the configured transformer block over a 9 × 9
  neighborhood. Hard matches define reference displacements. Soft matches allow gradients to flow
  through the generated features.
- [cmc/training.py](cmc/training.py) uses the first 10 of 50 denoising steps, propagates cost
  gradients backward and optimizes the adapter with AdamW.
- [cmc/diffusion.py](cmc/diffusion.py) implements the stochastic DDIM transition shared by training
  and the full 50-step sampler.
 
Run the CPU tests with:
 
```bash
python -m unittest discover -s tests
```
 
## 🙏 Acknowledgements
 
This project builds upon the following works:
 
- [**CogVideoX**](https://github.com/THUDM/CogVideo): base video diffusion model
- [**Adjoint Matching**]([https://arxiv.org/abs/2409.08861](https://github.com/microsoft/soc-fine-tuning-sd?tab=coc-ov-file)): fine-tuning of flow and diffusion models with stochastic optimal control
- [**Diffusers**](https://github.com/huggingface/diffusers) and [**PEFT**](https://github.com/huggingface/peft): model loading and LoRA adapters
 
## 📄 Citation
 
If you find this work useful, please consider citing:
 
```bibtex
@article{cmc2026,
  title     = {Diverse Motion Customization via Control-based Dynamic Optimization},
  author    = {Choi, Youngyoon and Kim, Kihyun and Shin, Jeongwoo and Lee, Joonseok},
  booktitle = {arXiv preprint arXiv:2610.07911},
  year      = {2026}
}
```
 
## 📝 License
 
This project is released under the [Apache License 2.0](LICENSE).
