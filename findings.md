# Findings Handoff

This file summarizes the main research questions, benchmark answers, and measured results from the image-generation work in this repo.

## Main Benchmark Setup

Benchmark output directory:

```text
outputs/monet_100_judge_correlation_seed42
```

Actual completed generation:

```text
100 MONET prompts x 5 models x 1 image each = 500 generated images
```

Models:

- `flux2_klein_4b` - FLUX.2 Klein 4B
- `z_image_turbo_6b` - Z-Image-Turbo 6B
- `sd35_large` - SD3.5 Large
- `qwen_image_2512_fp8` - Unsloth Qwen-Image-2512 FP8
- `hidream_o1_8b` - HiDream-O1 8B

## Final Artifact State

After running generation, HPS, Qwen vLLM, correlation, and verify:

```text
prompts: 100
generated images: 500
generation rows: 500
HPSv3 scores: 500
Qwen vLLM scores: 500
merged judge image scores: 500
same-prompt pairwise comparisons: 1000
```

Final report:

```text
outputs/monet_100_judge_correlation_seed42/correlation_summary_vllm.md
```

## Generation Timing Results

Actual MONET generation timings from `generation_times.jsonl`:

| Model | Images | Mean sec/image | Std | Load seconds | Key settings |
|---|---:|---:|---:|---:|---|
| FLUX.2 Klein 4B | 100 | 1.7797 | 0.1042 | 126.0911 | 1024x1024, 4 steps, guidance 1.0 |
| Z-Image-Turbo 6B | 100 | 5.7651 | 0.1817 | 163.7629 | 1024x1024, 9 steps, guidance 0.0 |
| SD3.5 Large | 100 | 37.6389 | 0.3289 | 222.9611 | 1024x1024, 28 steps, guidance 3.5 |
| Qwen-Image-2512 FP8 | 100 | 84.9523 | 1.0175 | 314.0929 | 1024x1024, 50 steps, true CFG 4.0, batch 2 |
| HiDream-O1 8B | 100 | 80.0279 | 0.8965 | 12.4808 | 2048x2048, 50 steps, guidance 5.0, batch 1 |

Takeaways:

- FLUX.2 Klein was the fastest model by a large margin.
- Z-Image-Turbo was second fastest.
- SD3.5 Large was much slower but manageable.
- Qwen-Image FP8 and HiDream-O1 full were slow, around 80-85 seconds per image.
- HiDream scored best under both judges despite slow generation.

## Judge Runtime Results

Final judge runtime from `verify`:

| Judge | Images | Load seconds | Eval total seconds | Mean sec/image | Std |
|---|---:|---:|---:|---:|---:|
| HPSv3 | 500 | 43.1321 | 113.0164 | 0.2260 | 0.0507 |
| Qwen-Image-Bench vLLM | 500 | 129.8088 | 17551.0598 | 35.1021 | 3.9274 |
| Qwen-Image-Bench Transformers test | 5 | 17.8491 | 337.1737 | 67.4347 | 0.4174 |

Takeaways:

- HPSv3 is very fast and can be run first.
- Qwen vLLM is slow but about 2x faster than the Transformers path.
- vLLM has a larger startup cost but wins after a few images.
- Qwen vLLM used batch size 4 and took about 4.9 hours of eval time for 500 images.


## Correlation Results

Latest report source:

```text
outputs/monet_100_judge_correlation_seed42/correlation_summary_vllm.md
```

### MONET Judge Correlation Summary

- Qwen score file: `qwen_image_bench_vllm_scores.jsonl`
- Images scored: `500`
- Same-prompt pairs: `1000`
- Image-level Pearson r: `0.1535`
- Image-level Spearman rho: `0.1115`
- Pairwise agreement, all pairs: `0.5350`
- Pairwise agreement, non-tie pairs: `0.6073`
- Mean prompt Spearman: `0.2699`
- Mean prompt Kendall: `0.2110`

Interpretation:

- Qwen-Image-Bench and HPSv3 have weak image-level correlation.
- Non-tie pairwise agreement is above chance, around 60.7%.
- The two judges agree most strongly on HiDream-O1 being best.
- They disagree on middle rankings: Qwen judge likes Z-Image-Turbo more; HPS likes Qwen-Image FP8 more.

### Model Judge Scores

| Model | Images | Qwen judge mean | Qwen judge std | HPSv3 mean | HPSv3 std |
|---|---:|---:|---:|---:|---:|
| FLUX.2 Klein 4B | 100 | 80.4843 | 17.5355 | 11.1461 | 2.6057 |
| Z-Image-Turbo 6B | 100 | 84.5395 | 14.4765 | 11.2578 | 2.3428 |
| SD3.5 Large | 100 | 81.4109 | 16.8551 | 10.4543 | 2.1970 |
| Unsloth Qwen-Image-2512 FP8 | 100 | 82.6268 | 15.9524 | 11.7557 | 2.4357 |
| HiDream-O1 8B | 100 | 85.2265 | 16.1966 | 12.6833 | 1.8769 |

### Model Preference Rankings

Preference score is `(wins + 0.5 * ties) / comparisons` over same-prompt cross-model pairs.

| Model | Qwen rank | Qwen pref score | Qwen W/L/T | HPSv3 rank | HPSv3 pref score | HPSv3 W/L/T | Cross-model comps |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 Klein 4B | 5 | 0.4375 | 153/203/44 | 4 | 0.4100 | 164/236/0 | 400 |
| Z-Image-Turbo 6B | 2 | 0.5212 | 183/166/51 | 3 | 0.4350 | 174/226/0 | 400 |
| SD3.5 Large | 4 | 0.4512 | 156/195/49 | 5 | 0.2550 | 102/298/0 | 400 |
| Unsloth Qwen-Image-2512 FP8 | 3 | 0.4537 | 156/193/51 | 2 | 0.5875 | 235/165/0 | 400 |
| HiDream-O1 8B | 1 | 0.6362 | 233/124/43 | 1 | 0.8125 | 325/75/0 | 400 |

Main conclusion:

- Both judges rank HiDream-O1 first.
- HPS gives HiDream a much stronger preference margin.
- Qwen judge separates models less strongly and produces many ties.
- HPS ranks Qwen-Image FP8 second; Qwen judge ranks Z-Image-Turbo second.

## Qwen Judge Implementation Findings

- Qwen-Image-Bench evaluates 5 top-level dimensions per image: Quality, Aesthetics, Alignment, Real-world Fidelity, and Creative Generation.
- In the vLLM implementation, each image gets 5 multimodal judge passes.
- With `--qwen-vllm-batch-size 4`, each progress-bar batch is up to 4 images and 5 dimension calls.
- Conceptually that is 20 image-dimension evaluations per progress batch, but implemented as 5 batched `llm.chat(...)` calls.
- vLLM prefix caching was not enabled in logs (`enable_prefix_caching=False`), so repeating the same image across dimensions does not currently get a KV-cache speedup.

## Qwen vLLM vs Transformers

Benchmark settings:

```text
Qwen judge model: Qwen/Qwen-Image-Bench
quantization: 4-bit/BitsAndBytes
thinking disabled
max_new_tokens: 1024
vLLM batch size: 4
```

Results on 5 images:

| Engine | Load seconds | Eval mean | Parse failures |
|---|---:|---:|---:|
| Transformers 4-bit | 17.8491 | 67.4347 sec/image | 0 |
| vLLM BitsAndBytes | 129.8088 | 33.2016 sec/image | 0 |

Conclusion:

- Use vLLM for Qwen-Image-Bench full runs.
- Use Transformers only for debugging if vLLM fails.
- Keep `--qwen-vllm-disable-thinking` and `--qwen-max-new-tokens 1024`.

## GenEval / GenEval++ Research Notes

- GenEval-style evaluation uses multiple images per prompt to reduce sampling noise.
- Original GenEval commonly asks for 4 images per prompt because one image can fail by chance.
- GenEval++ uses VQA-style atom checks and Soft-TIFA-like scoring.
- Soft-TIFA decomposes prompts into atomic facts/questions, asks a VQA model, and scores atom satisfaction.
- A Qwen multimodal model can be used as the VQA judge, but this changes score distributions and needs calibration.

## Architecture Research Notes

- Modern image generation often happens in VAE latent space, not pixel space.
- The VAE encoder maps images to latents for training; the decoder maps generated latents back to pixels.
- Text is injected into the denoiser through cross-attention, adaptive normalization, pooled conditioning, or unified multimodal token streams depending on architecture.
- Classifier-free guidance runs conditional and unconditional predictions at each denoising step and combines them as `uncond + scale * (cond - uncond)`.
- DiT means Diffusion Transformer: transformer blocks replace U-Net convolutional denoisers.
- Patchify means splitting the latent feature map into latent tokens, similar to ViT patches.
- U-DiT keeps a U-Net-like multiscale hierarchy with transformer blocks.
- Flow matching trains a velocity/vector field from noise to data rather than a classic DDPM epsilon predictor.

## HiDream Notes

- HiDream-O1 was discussed as a unified transformer-style image model.
- HiDream-O1 full in this repo used 50 steps and guidance 5.0 at 2048x2048.
- HiDream-O1 Dev was separately tested at 2048x2048 with 28 steps and guidance off, and was much faster.
- Dev recommended `guidance_scale=0.0`.
- HiDream local code did not naturally use FlashAttention; forcing it gave only minor changes in earlier tests.

## Practical Takeaways

- For speed: FLUX.2 Klein and Z-Image-Turbo are the practical generation models.
- For judged quality in this MONET run: HiDream-O1 was best under both Qwen and HPS.
- For judging: HPS is fast; Qwen vLLM is slow but more detailed.
- For final comparisons: use `correlate-vllm`, not plain `correlate`, when using vLLM Qwen scores.
