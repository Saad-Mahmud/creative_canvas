# Environment Handoff

This file captures the working environment used for the MONET/Qwen/HPS benchmark in `creative_canvas`.

## Machine

- Repo path: `/home/smahmud/Documents/saadprojects/creative_canvas`
- GPU: NVIDIA RTX 6000 Ada, 48 GB VRAM (`49140 MiB` from `nvidia-smi`)
- Driver: `560.35.05`
- CUDA reported by driver: `12.6`
- Conda env: `nlp`
- Conda binary: `/home/smahmud/anaconda3/bin/conda`
- Main wrapper: `scripts/run_monet_100_judge_correlation.sh`

## Hugging Face Cache And Auth

- Use `HF_HOME=/data/huggingface`.
- `scripts/run_monet_100_judge_correlation.sh` defaults `HF_HOME` to `/data/huggingface`.
- `geneval2_pilot.py` also defaults `DEFAULT_HF_HOME = Path("/data/huggingface")`.
- HF auth is expected through `HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, or the standard Hugging Face CLI token file at `~/.cache/huggingface/token`.
- SD3.5 Large requires a Hugging Face account with accepted model access terms.

## Third-Party Dependency

`third_party/HiDream-O1-Image` is tracked as a submodule at upstream commit `4e56686b857587e6723eb542f73bcab48b19c9ee`.

After cloning, run:

```bash
git submodule update --init --recursive
cd third_party/HiDream-O1-Image
git apply ../HiDream-O1-Image-local.patch
```

Patch details:

- `inference.py`: adds `--num_inference_steps` so benchmark runs can override the default HiDream step count.
- `models/pipeline.py`: adds `build_t2i_text_batch(...)` and `generate_images_t2i_batch(...)` for batched text-to-image generation with per-image seeds.
- `models/pipeline.py`: disables HiDream's internal `tqdm` so benchmark logs show only the wrapper's model-level progress bars.
- `models/pipeline.py`: forces `use_flash_attn=False`; flash attention was installed but did not work correctly for this HiDream path on this machine.
- `models/qwen3_vl_transformers.py`: adds an attention-mask fix for batched variable-length prompts so padded text tokens do not leak into attention after image tokens are appended.
- The raw patch is larger than the semantic change because the vendored Qwen3-VL file has line-ending/format churn; with whitespace ignored, the meaningful Qwen3-VL change is about 22 lines.

## Current Qwen/vLLM Package State

After HPS scoring, the env was restored for Qwen-Image-Bench vLLM:

```text
torch 2.10.0+cu128
transformers 5.9.0
tokenizers 0.22.1
huggingface_hub 1.17.0
vllm 0.19.1
flash-attn 2.8.3
```

Check with:

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp python - <<'PY'
import torch, transformers, tokenizers, huggingface_hub, vllm
print('torch', torch.__version__)
print('transformers', transformers.__version__)
print('tokenizers', tokenizers.__version__)
print('huggingface_hub', huggingface_hub.__version__)
print('vllm', vllm.__version__)
PY
```

## HPSv3 Compatibility Warning

`hpsv3` is installed, but it is not compatible with the current Qwen/vLLM `transformers 5.9.0` stack. It expects old Transformers trainer symbols and hard-pins `transformers==4.45.2`.

To rerun HPS in this shared env, temporarily switch package versions, run HPS, then restore Qwen/vLLM versions.

Switch to HPS-compatible versions:

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp pip install \
  'transformers==4.45.2' \
  'tokenizers==0.20.3' \
  'huggingface-hub==0.36.2' \
  'trl==0.12.2'
```

Run HPS:

```bash
bash scripts/run_monet_100_judge_correlation.sh score-hps
```

Restore Qwen/vLLM-compatible versions:

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp pip install --upgrade \
  'transformers==5.9.0' \
  'tokenizers==0.22.1' \
  'huggingface-hub==1.17.0' \
  'trl==1.2.0'
```

## Installed Or Changed During This Work

- Installed `flash-attn 2.8.3`.
- Installed `hpsv3` from `git+https://github.com/MizzenAI/HPSv3.git`.
- Installed `tensorboard`, required by HPSv3 import path.
- HPSv3 also installed `deepspeed`, `omegaconf`, `fire`, `hjson`, and `antlr4-python3-runtime`.
- `transformers` was moved between `4.45.2`, `5.2.0`, and final `5.9.0` during compatibility debugging.
- `huggingface-hub`, `tokenizers`, and `trl` were restored after HPS.

## Downloaded Model Caches

Observed relevant cache sizes:

```text
/data/huggingface/hub/models--Qwen--Qwen-Image-Bench              51G
/data/huggingface/hub/models--MizzenAI--HPSv3                    16G
/data/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct         16G
```

Relevant generation model cache directories:

```text
models--black-forest-labs--FLUX.2-klein-4B
models--Tongyi-MAI--Z-Image-Turbo
models--stabilityai--stable-diffusion-3.5-large
models--Qwen--Qwen-Image-2512
models--unsloth--Qwen-Image-2512-FP8
models--HiDream-ai--HiDream-O1-Image
models--HiDream-ai--HiDream-O1-Image-Dev
```

## Disk Cleanup Done Earlier

- Removed Ollama model `R1D-llama70:latest`.
- Removed Isaac Sim zip.
- Removed Ubuntu ISO.
- Ran `uv cache clean`, removing about 164.7 GiB.
- After cleanup, root had about 260 GB free; `/data` had about 2.5 TB free during this benchmark.

## Known Pitfalls

- The sandbox often fails with `bwrap: loopback: Failed RTM_NEWADDR`; many Codex shell commands needed escalation.
- `apply_patch` failed for the same sandbox reason; some repo edits were made with scoped Python scripts.
- `source activate nlp` does not work here. Use `/home/smahmud/anaconda3/bin/conda run ...` or properly initialize conda.
- Do not leave the env in HPS package state before running Qwen vLLM.
