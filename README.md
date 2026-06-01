# Creative Canvas Benchmark

This repo contains small benchmark scripts and handoff notes for comparing modern open-source image-generation models on MONET/GenEval-style prompts, then scoring generations with HPSv3 and Qwen-Image-Bench.

## Layout

- `monet_benchmark.py` - MONET generation, HPSv3 scoring, Qwen judge scoring, correlation, and verification.
- `geneval2_pilot.py` - GenEval2 pilot generation and Soft-TIFA-style VQA evaluation.
- `scripts/` - wrapper commands for reproducible benchmark runs.
- `env.md` - machine/package/cache handoff notes.
- `findings.md` - measured benchmark findings and correlation summaries.
- `documents.md` - command reference and code map.
- `third_party/HiDream-O1-Image-local.patch` - local patch for the HiDream submodule used by the benchmark.

Generated images, logs, model caches, and checkpoint files are intentionally ignored by git.

## Fresh Clone Notes

Initialize the HiDream dependency and apply the local benchmark patch:

```bash
git submodule update --init --recursive
cd third_party/HiDream-O1-Image
git apply ../HiDream-O1-Image-local.patch
```

The benchmark scripts default to `HF_HOME=/data/huggingface`; override `HF_HOME`, `CONDA`, or `ENV_NAME` in the wrapper environment for a different machine.
