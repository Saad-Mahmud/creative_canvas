# Benchmark Commands And Code Map

This file is the operational guide for rerunning and understanding the MONET/Qwen/HPS benchmark scripts.

## Fresh Clone Setup

The HiDream dependency is stored as a git submodule so the public repo does not vendor its large assets. After cloning, initialize the submodule and apply the local benchmark patch:

```bash
git submodule update --init --recursive
cd third_party/HiDream-O1-Image
git apply ../HiDream-O1-Image-local.patch
```

The patch preserves the local benchmark changes used here: HiDream batch generation support, disabled internal tqdm output, `--num_inference_steps`, and the Qwen3-VL compatibility edits used by the local pipeline.

## Main Output Directory

```text
outputs/monet_100_judge_correlation_seed42
```

Important files:

```text
prompts.jsonl                         sampled MONET prompts
generation_times.jsonl                generation metadata and timings
generations/<model>/*.png             generated images
hpsv3_scores.jsonl                    HPSv3 scores
qwen_image_bench_scores.jsonl         Qwen judge scores from Transformers
qwen_image_bench_vllm_scores.jsonl    Qwen judge scores from vLLM
judge_image_scores_vllm.jsonl         merged Qwen/HPS scores
pairwise_preferences_vllm.jsonl       same-prompt pairwise preferences
correlation_summary_vllm.md           final human-readable report
logs/*.log                            command logs
```

## Status Commands

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp \
  python monet_benchmark.py verify \
  --out-dir outputs/monet_100_judge_correlation_seed42

wc -l \
  outputs/monet_100_judge_correlation_seed42/generation_times.jsonl \
  outputs/monet_100_judge_correlation_seed42/hpsv3_scores.jsonl \
  outputs/monet_100_judge_correlation_seed42/qwen_image_bench_vllm_scores.jsonl

pgrep -af 'monet_benchmark.py|geneval2_pilot.py|vllm'
nvidia-smi
tail -f outputs/monet_100_judge_correlation_seed42/logs/score_qwen_image_bench_vllm.log
```

## Main Wrapper

```bash
scripts/run_monet_100_judge_correlation.sh STEP [ARGS]
```

Defaults:

```text
OUT=outputs/monet_100_judge_correlation_seed42
CONDA=/home/smahmud/anaconda3/bin/conda
ENV_NAME=nlp
HF_HOME=/data/huggingface
PYTHONPATH=.
```

Steps:

```bash
bash scripts/run_monet_100_judge_correlation.sh prepare
bash scripts/run_monet_100_judge_correlation.sh generate
bash scripts/run_monet_100_judge_correlation.sh generate-model flux2_klein_4b
bash scripts/run_monet_100_judge_correlation.sh generate-model z_image_turbo_6b
bash scripts/run_monet_100_judge_correlation.sh generate-model sd35_large
bash scripts/run_monet_100_judge_correlation.sh generate-model qwen_image_2512_fp8
bash scripts/run_monet_100_judge_correlation.sh generate-model hidream_o1_8b
bash scripts/run_monet_100_judge_correlation.sh score-hps
bash scripts/run_monet_100_judge_correlation.sh score-qwen
bash scripts/run_monet_100_judge_correlation.sh score-qwen-vllm
bash scripts/run_monet_100_judge_correlation.sh correlate
bash scripts/run_monet_100_judge_correlation.sh correlate-vllm
bash scripts/run_monet_100_judge_correlation.sh verify
```

Extra args pass through for:

```text
score-qwen
score-qwen-vllm
score-hps
correlate
correlate-vllm
```

## Full Benchmark Flow

Prepare prompts:

```bash
bash scripts/run_monet_100_judge_correlation.sh prepare
```

Generate images:

```bash
bash scripts/run_monet_100_judge_correlation.sh generate
```

Score with HPS:

```bash
bash scripts/run_monet_100_judge_correlation.sh score-hps
```

Score with Qwen vLLM:

```bash
bash scripts/run_monet_100_judge_correlation.sh score-qwen-vllm \
  --qwen-vllm-batch-size 4 \
  --qwen-vllm-disable-thinking \
  --qwen-max-new-tokens 1024
```

Correlate and verify:

```bash
bash scripts/run_monet_100_judge_correlation.sh correlate-vllm
bash scripts/run_monet_100_judge_correlation.sh verify
```

## HPSv3 Workflow

HPSv3 requires old Transformers. If rerunning HPS on this machine:

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp pip install \
  'transformers==4.45.2' \
  'tokenizers==0.20.3' \
  'huggingface-hub==0.36.2' \
  'trl==0.12.2'

bash scripts/run_monet_100_judge_correlation.sh score-hps

/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp pip install --upgrade \
  'transformers==5.9.0' \
  'tokenizers==0.22.1' \
  'huggingface-hub==1.17.0' \
  'trl==1.2.0'
```

HPS bug fixed in `monet_benchmark.py`:

```python
rewards = inferencer.reward(prompts, image_paths)
```

HPS expects `(prompts, image_paths)`.

## Qwen vLLM Workflow

Preferred Qwen judge command:

```bash
bash scripts/run_monet_100_judge_correlation.sh score-qwen-vllm \
  --qwen-vllm-batch-size 4 \
  --qwen-vllm-disable-thinking \
  --qwen-max-new-tokens 1024
```

Implementation:

- `score_with_qwen_vllm(args)` in `monet_benchmark.py`
- `load_qwen_vllm_judge(args)` loads vLLM with BitsAndBytes
- `qwen_vllm_messages(prompt, image, level1_dim)` builds each judge prompt
- `load_qwen_vllm_image(path, max_side)` loads images for vLLM
- Writes `qwen_image_bench_vllm_raw.jsonl` and `qwen_image_bench_vllm_scores.jsonl`
- Resumes by skipping `(model, sample_idx)` already scored

Batching:

- `--qwen-vllm-batch-size 4` batches images.
- Each image is judged for 5 dimensions.
- Each progress-bar batch does 5 vLLM calls: one call per dimension, each with up to 4 images.
- A full 4-image progress batch is conceptually 20 image-dimension evaluations.

Tokenizer patch:

- Qwen-Image-Bench had `tokenizer_class: TokenizersBackend`.
- The repo creates `outputs/qwen_image_bench_tokenizer_patch`.
- Function: `ensure_qwen_vllm_tokenizer_patch(args)`.
- The HF cache is left untouched.

## Transformers Qwen Workflow

Debug-only Qwen command:

```bash
bash scripts/run_monet_100_judge_correlation.sh score-qwen \
  --limit-images 5 \
  --qwen-disable-thinking \
  --qwen-max-new-tokens 1024
```

Implementation:

- `score_with_qwen(args)`
- `load_qwen_judge(args)`
- `qwen_messages(prompt, image_path, level1_dim)`
- `generate_qwen_text(processor, model, messages, args)`
- Writes `qwen_image_bench_raw.jsonl` and `qwen_image_bench_scores.jsonl`

Fix made:

- `qwen_messages` passes a plain local image path string, not a `file://` URI.
- `generate_qwen_text` supports `--qwen-disable-thinking`.

## Correlation Workflow

Use vLLM scores:

```bash
bash scripts/run_monet_100_judge_correlation.sh correlate-vllm
```

Equivalent raw command:

```bash
/home/smahmud/anaconda3/bin/conda run --no-capture-output -n nlp python monet_benchmark.py correlate \
  --out-dir outputs/monet_100_judge_correlation_seed42 \
  --qwen-scores-file qwen_image_bench_vllm_scores.jsonl
```

Outputs:

```text
judge_image_scores_vllm.jsonl
pairwise_preferences_vllm.jsonl
correlation_summary_vllm.json
correlation_summary_vllm.md
```

Correlation computes:

- Image-level Pearson and Spearman
- Same-prompt pairwise agreement
- Non-tie pairwise agreement
- Prompt-level Spearman and Kendall
- Per-model Qwen/HPS mean and std
- Per-model preference rankings

Preference score:

```text
(wins + 0.5 * ties) / comparisons
```

## `monet_benchmark.py` Function Map

- `sample_monet_prompts(args)`: samples 100 diverse MONET prompts and writes `prompts.jsonl`.
- `run_generate(args, one_model=None)`: dispatches model generation.
- `load_generation_rows(out_dir)`: reads generated image metadata.
- `score_with_qwen(args)`: Qwen judge with Transformers.
- `score_with_qwen_vllm(args)`: Qwen judge with vLLM.
- `score_with_hps(args)`: HPSv3 scoring.
- `correlate(args)`: joins Qwen/HPS and computes correlations/rankings.
- `verify(args)`: prints counts, runtime summaries, and markdown summaries.
- `aggregate_qwen_image_score(dim_raw_scores)`: aggregates Qwen rubric levels into image score.
- `judge_runtime_summary(path)`: summarizes timing from score JSONL files.

## `geneval2_pilot.py` Function Map

Important constants:

- `DEFAULT_HF_HOME = Path('/data/huggingface')`
- `MODEL_ORDER`
- `MODEL_LABELS`

Generation functions:

- `generate_flux2_klein(...)`: `black-forest-labs/FLUX.2-klein-4B`
- `generate_z_image(...)`: `Tongyi-MAI/Z-Image-Turbo`
- `generate_sd35(...)`: `stabilityai/stable-diffusion-3.5-large`
- `generate_qwen_image(...)`: `unsloth/Qwen-Image-2512-FP8` plus `Qwen/Qwen-Image-2512`
- `generate_hidream(...)`: local `third_party/HiDream-O1-Image` plus `HiDream-ai/HiDream-O1-Image`

Shared helpers:

- `set_hf_env()`: sets HF defaults.
- `quiet_library_progress()`: suppresses noisy library progress bars.
- `cleanup_cuda(...)`: frees GPU memory.
- `sync_cuda()`: synchronizes CUDA for timing.
- `run_model_worker(...)`: launches isolated model workers.
- `read_jsonl`, `write_jsonl`, `append_jsonl`, `jdump`: JSONL helpers.

## Progress Behavior

- Generation progress bars count prompts/images, not diffusion steps.
- Diffusers internal denoising progress bars are suppressed.
- Wrapper prints which model is running.
- Qwen vLLM progress counts vLLM batches, not images. With 500 images and batch size 4, total batches are about `ceil(remaining_images / 4)`.
