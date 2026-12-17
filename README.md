<p align="center">
  <img src="src/trainer_app/brand/spiral.svg" width="80" height="80" alt="Diffusion Wave">
</p>

# Diffusion Wave Trainer

Train image and video models on NVIDIA GPUs, from a local Windows PC to a Linux server. The web interface is available in English and Spanish. Export LoRAs as `.safetensors` files for ComfyUI without installing it on the training machine.

**[Windows](INSTRUCTIONS.md#windows) · [Linux](INSTRUCTIONS.md#linux) · [JupyterLab, RunPod and Vast.ai](INSTRUCTIONS.md#jupyterlab) · [First training run](INSTRUCTIONS.md#first-training-run)**

## Supported models

| Model | Task | LoRA | Full fine-tuning |
| --- | --- | --- | --- |
| [Ideogram 4.6](INSTRUCTIONS.md#ideogram-46) | Image generation | Web and CLI | Distributed CLI |
| [Krea 2](INSTRUCTIONS.md#krea-2) | Text to image | Web and CLI | Web and CLI |
| [MiniMax H3](INSTRUCTIONS.md#minimax-h3) | Video with audio from text, images or references | Web and CLI | CLI with Diffusers weights |

Krea 2 and MiniMax H3 support is **experimental**. MiniMax H3 INT8 ConvRot is limited to Ref2VA LoRA training with Training Adapter v3.

## What you can do

- **Review datasets at native resolution.** Detect missing captions and audio issues. The trainer groups files by resolution and frame count without resizing the originals.
- **Control training and memory use.** Set batch size, gradient accumulation, learning rate schedules and gradient checkpointing. Reuse cached latents and text embeddings from disk.
- **Track each run.** Monitor loss, learning rate, hardware usage and estimated time remaining.
- **Schedule LoRA exports** by epoch or step. Save separate EMA weights for supported models and resume interrupted runs from full checkpoints.

The installers set up Python and training dependencies. Supply your own [model weights](INSTRUCTIONS.md#model-weights) and [dataset](INSTRUCTIONS.md#datasets).

Each model opens with a [single-GPU RTX 5090 profile](INSTRUCTIONS.md#rtx-5090-starting-profiles). Choose a dataset and review the settings before training.

[Installation and user guide](INSTRUCTIONS.md)

## License

Diffusion Wave Trainer’s original code is licensed under the [Apache License 2.0](LICENSE). [Third-party assets](INSTRUCTIONS.md#assets-and-notices) and model weights retain their respective licenses.
