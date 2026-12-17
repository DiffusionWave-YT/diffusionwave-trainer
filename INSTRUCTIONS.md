# Installation and user guide

[Diffusion Wave Trainer](README.md) runs on the computer that holds your model weights and dataset. If you use a cloud GPU, put your files on that server and open the interface in your browser.

**Install** · [Windows](#windows) · [Linux](#linux) · [JupyterLab](#jupyterlab)

**Prepare** · [Model weights](#model-weights) · [Datasets](#datasets) · [First training run](#first-training-run)

**Manage** · [Outputs and checkpoints](#outputs-and-checkpoints) · [Training settings](#training-settings) · [Command line](#command-line) · [Troubleshooting](#troubleshooting)

## Requirements

- Windows x64 or Linux x86-64, an NVIDIA GPU with native BF16 support and a driver compatible with the CUDA build below.
- Internet access during installation and enough disk space for dependencies, model weights, cache files, checkpoints and exports. VRAM requirements vary with the model, resolution, batch size and training method.
- A complete checkout or extracted copy of the project. Run commands from the folder containing `install.cmd` and `install.sh`. On a rented instance, use persistent storage.

The installers create a separate Python 3.13 environment and install PyTorch 2.10.0 and the training dependencies. **Model weights and datasets are separate downloads.** You can train without installing ComfyUI.

Choose one setup method. Run one server and one job at a time per project.

## Windows

1. Double-click [install.cmd](install.cmd). Wait for the installation check to finish.
2. Double-click [start.cmd](start.cmd). Use this launcher for subsequent starts.
3. If the browser does not open, visit [the local trainer](http://127.0.0.1:7860/). Keep the console open.

The installer uses CUDA 13.0 and creates `.venv/`. It looks for `uv` and can install it using WinGet or Python with pip. If the Visual C++ runtime is missing and WinGet is unavailable, install Microsoft Visual C++ Redistributable x64 first.

To verify the installation without starting a training run, open PowerShell in the project folder.

```powershell
.\start.cmd --check
```

For an unattended installation, run `.\install.cmd --no-pause`. For the optional Ideogram desktop interface, run `.\start.cmd --desktop`.

## Linux

Open a terminal in the project folder. If `uv` is missing, the installer needs `curl` or Python 3 with pip.

```bash
bash install.sh
bash start.sh --check
bash start.sh
```

The installer creates `.venv-linux/` and uses CUDA 12.8 by default. For CUDA 13.0, replace the first command with `DW_CUDA=cu130 bash install.sh`.

On subsequent starts, run `bash start.sh` and open [the local trainer](http://127.0.0.1:7860/). Keep the terminal open. For a remote server, follow the next section.

## JupyterLab

### Notebook setup

1. Open [JupyterLab.ipynb](JupyterLab.ipynb) from the JupyterLab file browser on your Linux instance.
2. Run **Install** once with Shift + Enter. Run **Start** each time you need a server.
3. Click **Open Diffusion Wave Trainer** in the cell output. Keep the instance and notebook kernel running.

The default mode uses Jupyter Server Proxy. The extension must be installed in the environment running **the Jupyter server**. If Jupyter has a path prefix, preserve it in the notebook's `base` setting.

### Terminal setup

Alternatively, run these commands in a JupyterLab terminal. Skip the first command after installation.

```bash
bash install.sh
bash start.sh --jupyter --no-browser --port 7860
```

Keep the part of your JupyterLab URL before `/lab` and replace the rest with `/proxy/7860/`. Include the trailing slash. For example, `/user/demo/lab/tree/project` becomes `/user/demo/proxy/7860/`.

### RunPod and Vast.ai

Use an authenticated Jupyter proxy when available. If your provider has an HTTPS endpoint for port 7860, set `modo = "puerto"` in the notebook before starting. RunPod can supply the endpoint automatically. On other hosts, supply its HTTPS URL when prompted or set `DW_PUBLIC_URL`.

The private link expires after five minutes and works once. Run `abrir_entrenador()` for a fresh link. Keep links private and clear notebook outputs before sharing. Avoid exposing a raw TCP port to the internet.

For a terminal behind a managed HTTPS endpoint, you can explicitly enable external access with `bash start.sh --host 0.0.0.0 --port 7860 --no-browser`. Use the private link shown in the terminal.

## Model weights

Copy files into the appropriate folder on the training machine. In the catalog, select **English** if needed and click **Open trainer**. Under **Models**, refresh the file list, choose each component and click **Check models**. Use **Save profile** to remember your choices.

### Ideogram 4.6

Place the following files directly in `models/ideogram4.6/`.

| Component | Example filename |
| --- | --- |
| Diffusion transformer (DiT) | `ideogram_4.6_bf16.safetensors` |
| Text encoder | `qwen3vl_8b_bf16.safetensors` |
| VAE | `flux2-vae.safetensors` |

The RTX 5090 starting profile selects Ostris V1. The separate official Ideogram preset turns off the training adapter. To use an adapter, place the file in `models/ideogram4.6/` and choose it under **Models → Training Adapter** after applying any preset. The selector checks the tensor layout, so renamed files work too.

| Adapter | Rank | Frozen projections | Example filename |
| --- | ---: | ---: | --- |
| Fizgig V1 | 16 | 170 | `fizgig_ideogram_4.6_training_adapter.safetensors` |
| Fizgig V2 | 4 | 170 | `fizgig_ideogram_4.6_training_adapter_v2.safetensors` |
| Ostris V1 | 32 | 204 | `ostris_ideogram46_training_adapter_v1.safetensors` |

Ostris V1 adds AdaLN modulation in all 34 blocks. Its A/B pairs have no explicit alpha, so a strength of 1.0 applies the unscaled update. The adapter uses about 202 MiB of BF16 buffers. Your LoRA rank and projection choices remain independent. Both regular and EMA exports exclude the adapter. Keep the same adapter file and strength when resuming from a checkpoint.

### Krea 2

Place the following files directly in `models/models_krea2/`.

| Component | Example filename |
| --- | --- |
| RAW DiT | `krea2_raw_bf16.safetensors` |
| Text encoder | `qwen3vl_4b_bf16.safetensors` |
| VAE | `qwen_image_vae.safetensors` |

Use RAW for training. Verify the variant at its source because file headers alone cannot reliably identify distilled weights. Choose **LoRA** or **Full Fine-Tuning** under **Models**. Both modes keep the text encoder and VAE frozen.

### MiniMax H3

Choose T2VA, I2VA or Ref2VA before selecting files. **Powered by MiniMax H3.**

For **Ref2VA LoRA with INT8 ConvRot**, review the [MiniMax H3 license and territory restrictions](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) first. If you are eligible to use these assets, [activate the installed environment](#command-line) and run this command once from the project root. It retrieves eight tokenizer and configuration files from the [official repository](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc). No model weights are downloaded.

```text
hf download MiniMaxAI/MiniMax-H3 processor/tokenizer.json processor/tokenizer_config.json processor/preprocessor_config.json processor/video_preprocessor_config.json text_encoder/config.json transformer_ref/config.json vae/config.json audio_vae/config.json --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir src/minimax_h3/assets
```

Place all five weight files directly in `models/minimax_h3/`.

```text
minimax_h3_ref2va_pruned_int8_convrot.safetensors
qwen3vl_32b_minimax_h3_int8_convrot.safetensors
minimax_h3_video_vae_fp16.safetensors
minimax_h3_audio_vae_fp32.safetensors
minimax_h3_ref2va_training_adapter_v3.safetensors
```

Select the pruned INT8 ConvRot option with [Training Adapter v3](https://huggingface.co/ostris/minimax_h3_training_adapter). The base model and adapter stay frozen and separate from the exported LoRA. The v3 file is required even if you set its strength to zero. The video VAE also encodes the reference images.

For **T2VA, I2VA, Ref2VA without the adapter or full fine-tuning**, use [MiniMax H3 in Diffusers format](https://huggingface.co/MiniMaxAI/MiniMax-H3). Keep the complete `text_encoder/`, `tokenizer/`, `processor/`, `vae/` and `audio_vae/` folders under `models/minimax_h3/`. Add `transformer/` for T2VA or I2VA, or `transformer_ref/` for Ref2VA. Select each folder with its configuration, index and weight shards intact.

## Datasets

Use one folder per dataset under `dataset/`. The folder name determines the LoRA output name. Supply a UTF-8 caption for each target. The trainer groups matching dimensions into native-resolution buckets and leaves original files unchanged.

### Images

For Ideogram and Krea 2, use 8-bit RGB PNG, JPEG or WebP images. Both dimensions must be multiples of 16. Remove transparency, animation and EXIF rotation before review. Match each caption to its image by filename.

```text
dataset/character/
├── 001.png
├── 001.txt
├── 002.jpg
└── 002.txt
```

### Video and audio

| Mode | Example files | Conditioning |
| --- | --- | --- |
| T2VA | `clip.mp4`, `clip.txt` | Text |
| I2VA with an external image | `clip.mp4`, `clip.txt`, `clip.png` | An RGB first frame matching the video dimensions |
| I2VA with frames from the video | `clip.mp4`, `clip.txt` | First frame, last frame or both |
| Ref2VA with one image | `clip.mp4`, `clip.txt`, `clip.jpg` | An independent visual reference |
| Ref2VA with separate folders | `video/clip.mp4`, `txt/clip.txt`, `refs/clip.jpg` | One image or video reference per target |
| Ref2VA with multiple references | `clip.mp4`, `clip.txt`, `clip.refs/01.png`, `clip.refs/02.mp4` | Images or videos with optional audio references |

Choose one layout per dataset. Match the full filename stem, including leading zeros. For separate folders, select their parent. Ref2VA images may have a different valid resolution from the target. Avoid supplying both a matching image and a `clip.refs/` folder.

- **Target video** · MP4, MOV, MKV or WebM at 24 FPS with 32 kHz stereo audio. Each dimension must be a multiple of 32, with aspect ratio between 1:4 and 4:1.
- **Frame counts** · Use `17 × n + 5` frames within the supported duration range. Valid targets have 73, 90, 107, 124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328 or 345 frames. Reference videos can also have 56 frames.
- **Multiple references** · Use up to 9 RGB images, 3 videos and 3 audio files, with at most 12 files total. Reference clips last 2–15 seconds, up to 15 seconds combined per media type. Standalone audio supports WAV, FLAC, M4A and OGG.

Each width, height and frame count combination forms a bucket. **Review dataset without models** checks metadata before weights are available. Check the models and review again before caching. Decoding errors may still surface during cache preparation.

For incompatible mono or stereo audio, select **Fix audio**, wait for completion and select **Verify again**. The trainer stores corrected 32 kHz stereo tracks in `cache/minimax_h3/audio/`. Missing tracks, multichannel audio, synchronization errors and frame count issues need manual attention.

## RTX 5090 starting profiles

The web interface and the optional Ideogram desktop app load a starting profile when you open a model or restore its initial settings. All three use AdamW, a constant learning rate of 0.0001, rank and alpha 32, batch size 1, accumulation 1 and gradient checkpointing. They export a LoRA every 5 epochs and save a resumable checkpoint every 10 epochs.

| Model | Epochs | Starting configuration |
| --- | ---: | --- |
| [Ideogram 4.6](presets/Base_RTX5090_Ideogram46.toml) | 60 | Ostris V1 at strength 1, DW bell centered at 0.65, constant Shift 1, 10% caption dropout and EMA in RAM |
| [Krea 2](presets/Base_RTX5090_Krea2.toml) | 20 | RAW BF16, 8 frozen blocks in RAM, logit-normal sampling and EMA in RAM |
| [MiniMax H3](presets/Base_RTX5090_H3_Ref2VA.toml) | 20 | Ref2VA INT8 ConvRot, Training Adapter v3 at strength 1 and block streaming |

Select your dataset before training. The templates in `presets/` have no selected dataset or checkpoint. The installer creates editable copies under `profiles/<model>/` and preserves existing files. Use **Save as** to keep your own settings. Memory use depends on resolution, video length and reference inputs.

For Ideogram, supply the Ostris adapter or disable **Training Adapter** under **Models**. The separate [official recipe](#ideogram-lora-preset) uses different settings.

## First training run

1. **Models** — Select the architecture and verify the [required files](#model-weights).
2. **Dataset** — Choose the dataset folder and click **Review dataset**. Resolve any issues and repeat the review.
3. **Settings** — Choose the duration, batch size, gradient accumulation and save interval. Check the summary for at least one planned export. Save the profile if you want to reuse it.
4. **Cache** — Click **Prepare cache** and confirm. Wait for completion. Valid entries can be reused on later runs.
5. **Train** — Review the plan, memory estimate and output paths. Confirm when you are ready to start.
6. **Chart** — Track progress, loss, learning rate, throughput and estimated time remaining.

One step means one optimizer update. On a single GPU, a batch size of 1 with accumulation of 4 normally uses four examples per update. The final update in an epoch may use fewer.

## Outputs and checkpoints

The trainer groups exports by model, dataset and training type. This example shows the same Krea 2 dataset after a LoRA run with EMA and a separate full fine-tuning run. Each folder appears when its first file is saved.

```text
output/krea2/character/
├── lora/
│   ├── character_epoch_0000000010.safetensors
│   ├── character_epoch_0000000020.safetensors
│   └── ema/
│       ├── character_ema_epoch_0000000010.safetensors
│       └── character_ema_epoch_0000000020.safetensors
└── finetuning/
    └── character_epoch_0000000020.safetensors
```

Step-based exports use names such as `character_steps_0000050000.safetensors`. Only completed save intervals produce scheduled exports. If the interval exceeds the entire run, you may get **zero LoRA files**. Check **Output** before starting. Existing files are protected from overwrites.

| Folder | Purpose |
| --- | --- |
| `output/<model>/<dataset>/lora/` | LoRAs for `ideogram4.6`, `krea2` or `minimax_h3` |
| `output/<model>/<dataset>/lora/ema/` | Optional EMA copies for Ideogram and Krea 2 |
| `output/<model>/<dataset>/finetuning/` | Full model exports |
| `profiles/<model>/` | Saved TOML profiles with project-relative paths |
| `cache/` | Reusable text embeddings, image or video latents and corrected audio |
| `runs/` | Run history, metrics and full checkpoints for resuming |
| `exports/` | Additional Ideogram copies that passed optional local validation |

Existing exports stay in their original folders. **New stage from LoRA** also recognizes older Ideogram exports in `output/<dataset>/` and `output/<dataset>/ema/`.

**To resume an interrupted run**, enable checkpoints before training and keep the run folder. In **History**, select a complete checkpoint and choose **Load to resume**. Preserve the original weights, dataset and compatible settings. The planned duration includes the work already completed. A standalone LoRA export contains no optimizer state.

**To start a new Ideogram stage**, select **New stage** from a checkpoint or **New stage from LoRA** from an export. Review the new dataset and set only the additional duration. Epoch and step numbering continue from the source. The learning rate schedule starts over. Only a compatible checkpoint can carry the optimizer state into the new stage. Keep the base model, adapter, rank, alpha, blocks and projections consistent.

**Ideogram checkpoint retention** is independent of LoRA exports. Automatic deletion is off by default. When enabled, it keeps the configured number of recent checkpoints from the current run and verifies the new checkpoint before removing an old one. Leave enough disk space for one extra copy. Optional validation uses candidates in `runs/<id>/staging/`.

## Training settings

### Memory and multiple GPUs

- **Gradient checkpointing** saves VRAM by recomputing activations during backpropagation. Expect a trade-off in step time. The base memory estimate excludes activations and temporary buffers.
- **Krea 2 LoRA** can move frozen matrices from 1–28 blocks into RAM with gradient checkpointing enabled. Each offloaded block reduces estimated base VRAM by about 0.81 GiB and adds transfers. Adjusting this split preserves the trainable projections and disk cache.
- **Krea 2 multi-GPU** distributes 28 blocks across visible GPUs on one machine. A single process shares the batch across devices. Cache preparation uses the first GPU. With AdamW, full fine-tuning needs an estimated 191 GiB of combined base VRAM, about 24 GiB per BF16 export and 143 GiB per full checkpoint.
- **MiniMax H3** can stream frozen blocks for LoRA. Video length, resolution and references affect peak VRAM. The optional RTX 5090 preset is experimental. Full fine-tuning requires Diffusers weights, `stream = false` and enough GPU memory for the selected distribution.
- **Ideogram full fine-tuning** targets a distributed eight-GPU server using FSDP2 and NCCL. The CLI writes the candidate to `runs/<run>/staging/`. Run `ideogram46_trainer.verify` to publish it to `finetuning/` after validation. New cache indexes provide the dataset name. For older indexes or candidates, pass `--output-name character` to `full` or `verify`. Without a dataset name, verified legacy candidates stay under `exports/<run>/`.

### Optimization and noise

LoRA supports AdamW, 8-bit AdamW, Adam, RAdam, Adafactor and AdamW_adv with BF16 optimizer state. Adafactor uses the scheduled rate as a relative update cap. Keep the same optimizer when resuming. Distributed Ideogram full fine-tuning uses AdamW.

Choose a constant, linear, cosine, quadratic or exponential learning rate schedule. The exponential option uses two positive learning rates and starts after warmup. Other variable schedules use a final percentage of the initial rate.

Ideogram and Krea 2 support stratified uniform, logit-normal and **DW-expotencial** noise sampling. Choose a rising, falling, adjustable peak or bell curve. For a bell, set the starting, peak and ending weights, peak position and curvature on each side. A larger curvature narrows that side.

The preview shows the estimated distribution **after Shift** across 40 intervals. Shift 1 preserves the selected distribution. Higher values favor more noise and lower values favor less. Shift schedules can be constant, linear, cosine, exponential or staged. MiniMax H3 has separate video and audio shifts.

### Ideogram LoRA preset

The built-in preset adapts the [Ideogram 4.6 recipe](https://github.com/ideogram-oss/ideogram4.6/blob/main/examples/lora_training/README.md) to one GPU with accumulation. Applying it starts a new plan and detaches any selected checkpoint. Use **Save as** to retain your current profile.

| Setting | Preset |
| --- | --- |
| Rank and alpha | 256 / 256, all blocks and projections, auxiliary adapter off |
| Duration | 2,500 updates, exports and checkpoints every 500 steps |
| Effective batch | 48, using batch size 1 and 48 accumulation steps |
| AdamW | Constant LR 0.00001, no warmup, betas 0.9 and 0.95, epsilon 1e-15, weight decay 0 |
| Noise | Logit-normal mean 1, standard deviation 1, constant Shift 1 |
| Regularization | Caption dropout 0.1 and EMA decay 0.999 in system RAM |
| Precision | BF16 base, FP32 trainable parameters, autocast off, gradient checkpointing on |

Caption dropout omits the text and references together. Prepare the cache again when enabling it so the trainer can add the empty text embedding. EMA averages trainable weights over time. Compare the regular and EMA files separately at the same point in training.

## Command line

Run commands from the project root. Activate the installed environment with `source .venv-linux/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

For Ideogram, inspect the available preparation, training and verification options.

```bash
python -m ideogram46_trainer.prepare --help
python -m ideogram46_trainer.cli --help
python -m ideogram46_trainer.verify --help
```

| Ideogram option | Effect |
| --- | --- |
| `--lora-every-epochs 10 --output-name character` | Export every 10 epochs |
| `--lora-every-steps 500 --output-name character` | Export every 500 updates |
| `--save-every N` or `--save-every-epochs N` | Save resumable checkpoints by update or epoch |
| `--keep-checkpoints N` | Retain the latest N checkpoints for this run |
| `--no-checkpoints` | Disable resumable checkpoints and omit checkpoint intervals and retention |
| `--stage-final` or `--stage-every-save` | Prepare final or intermediate candidates for local validation |
| `--stage-source PATH` | Start a new stage from a checkpoint or LoRA. Only checkpoints support `--keep-optimizer`. Use `--resume` separately for exact continuation. |

For Krea 2 and MiniMax H3, replace `example.toml` with a saved profile. Run the cache command first. **The train commands below start real jobs.** Krea 2 uses the training type saved in its profile.

```bash
python -m krea2.worker cache profiles/krea2/example.toml
python -m krea2.worker train profiles/krea2/example.toml
```

```bash
python -m minimax_h3.worker cache profiles/minimax_h3/example.toml
python -m minimax_h3.worker train profiles/minimax_h3/example.toml
```

For MiniMax H3 full fine-tuning, replace `train` with `full` after preparing a compatible profile and cache. The final model is saved in `output/minimax_h3/<dataset>/finetuning/` using the duration unit selected in the profile.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The browser cannot connect | Keep the server running, check the port and open the local URL on the same machine. Use `--port 7861` if 7860 is busy. |
| Jupyter returns 404 | Check the proxy extension in the Jupyter server environment, restart Jupyter after installation and preserve the URL prefix and trailing slash. |
| Model files are missing | Check the selected model folder, refresh it and choose compatible files. Keep sharded model folders intact. |
| Cache preparation is unavailable | Check the models and repeat dataset review after changes. Resolve all reported issues. |
| No exported LoRA appeared | Compare the run duration and export interval in the same unit. Resume checkpoints and LoRA exports have separate schedules. |

## Shutdown and updates

Closing the browser tab leaves the server running. Finish or stop the active job in the interface first. In a terminal, press **Ctrl+C**. In the notebook, run the **Stop** cell to define the shutdown function, then execute `cerrar_entrenador()` in a new cell.

Before updating, stop the server and back up your profiles, datasets and runs. Rerun the installer after updating. If you move to another machine, keep the project layout and recreate the environment there. Leave behind `.venv/`, `.venv-linux/` and temporary build folders. Rerun the Windows installer after moving the project to refresh its shortcut.

## Assets and notices

- Ideogram compatibility data in `ideogram4.6/assets/` uses [ComfyUI revision 96489a7](https://github.com/Comfy-Org/ComfyUI/tree/96489a738aa2b10cf8505d63348543d5d9e0595a). `qwen.json` contains Qwen tokenizer data converted with Transformers 5.0.0 from `comfy/text_encoders/qwen25_tokenizer/`. `latent.json` contains the 128 scale and shift values from `Ideogram46` in `comfy/latent_formats.py`.
- MiniMax H3 tokenizer, processor and configuration files are obtained separately. See the [license](src/minimax_h3/assets/LICENSE) and [notice](src/minimax_h3/assets/NOTICE).
- Manrope ships under the [SIL Open Font License](src/trainer_app/brand/Manrope-LICENCIA-OFL.txt).
