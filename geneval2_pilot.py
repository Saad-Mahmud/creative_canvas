#!/usr/bin/env python3
"""Small GenEval2 pilot for image generation timing and Qwen-VL Soft-TIFA eval."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

GENEVAL2_COMMIT = "a6e82d2289e8d418f27f0adee77908b07060eea3"
GENEVAL2_URL = (
    "https://raw.githubusercontent.com/facebookresearch/GenEval2/"
    f"{GENEVAL2_COMMIT}/geneval2_data.jsonl"
)

ROOT = Path(__file__).resolve().parent
DEFAULT_HF_HOME = Path("/data/huggingface")
DEFAULT_OUT_DIR = ROOT / "outputs" / "geneval2_pilot" / "seed42"
DEFAULT_DATA_PATH = ROOT / "data" / "geneval2" / "geneval2_data.jsonl"

MODEL_ORDER = [
    "flux2_klein_4b",
    "z_image_turbo_6b",
    "sd35_large",
    "qwen_image_2512_fp8",
    "hidream_o1_8b",
]

MODEL_LABELS = {
    "flux2_klein_4b": "FLUX.2 Klein 4B",
    "z_image_turbo_6b": "Z-Image-Turbo 6B",
    "sd35_large": "SD3.5 Large",
    "qwen_image_2512_fp8": "Unsloth Qwen-Image-2512 FP8",
    "hidream_o1_8b": "HiDream-O1 8B",
}

NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(jdump(row) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(jdump(row) + "\n")


def set_hf_env() -> None:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")


def quiet_library_progress() -> None:
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        transformers_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        from diffusers.utils import logging as diffusers_logging

        diffusers_logging.disable_progress_bar()
        diffusers_logging.set_verbosity_error()
    except Exception:
        pass


def read_hf_token() -> str | None:
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_token:
        return env_token.strip() or None

    token_path = Path(os.environ.get("HF_TOKEN_PATH", Path.home() / ".cache" / "huggingface" / "token"))
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        return token or None
    return None


def download_geneval2(data_path: Path) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if data_path.exists() and data_path.stat().st_size > 0:
        return
    with urllib.request.urlopen(GENEVAL2_URL, timeout=60) as response:
        data = response.read()
    data_path.write_bytes(data)


def select_prompt_rows(
    rows: list[dict[str, Any]],
    num_prompts: int,
    sample_seed: int,
    sampling_strategy: str,
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, Any]]:
    if num_prompts <= 0:
        raise ValueError("--num-prompts must be positive")
    if num_prompts > len(rows):
        raise ValueError(f"Requested {num_prompts} prompts, but dataset only has {len(rows)} rows")

    rng = random.Random(sample_seed)
    indexed_rows = list(enumerate(rows))
    if sampling_strategy == "random":
        return rng.sample(indexed_rows, num_prompts), {"sampling_strategy": sampling_strategy}

    if sampling_strategy != "atom-balanced":
        raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")

    by_atom: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for source_idx, row in indexed_rows:
        atom_count = int(row.get("atom_count", len(row.get("vqa_list", []))))
        by_atom.setdefault(atom_count, []).append((source_idx, row))

    atom_counts = sorted(by_atom)
    base_quota = num_prompts // len(atom_counts)
    remainder = num_prompts % len(atom_counts)
    quotas = {
        atom_count: base_quota + (1 if atom_idx < remainder else 0)
        for atom_idx, atom_count in enumerate(atom_counts)
    }

    selected: list[tuple[int, dict[str, Any]]] = []
    used_source_idxs: set[int] = set()
    for atom_count in atom_counts:
        bucket = by_atom[atom_count][:]
        rng.shuffle(bucket)
        quota = min(quotas[atom_count], len(bucket))
        selected.extend(bucket[:quota])
        used_source_idxs.update(source_idx for source_idx, _ in bucket[:quota])

    if len(selected) < num_prompts:
        remaining = [(source_idx, row) for source_idx, row in indexed_rows if source_idx not in used_source_idxs]
        rng.shuffle(remaining)
        selected.extend(remaining[: num_prompts - len(selected)])

    rng.shuffle(selected)
    return selected, {
        "sampling_strategy": sampling_strategy,
        "quotas_by_atom_count": quotas,
        "atom_count_buckets": atom_counts,
    }


def sample_prompts(
    data_path: Path,
    out_path: Path,
    num_prompts: int,
    sample_seed: int,
    images_per_prompt: int = 1,
    sampling_strategy: str = "random",
) -> list[dict[str, Any]]:
    if images_per_prompt <= 0:
        raise ValueError("--images-per-prompt must be positive")

    rows = read_jsonl(data_path)
    selected, sample_info = select_prompt_rows(rows, num_prompts, sample_seed, sampling_strategy)
    unique_prompts = []
    prompts = []
    for base_prompt_idx, (source_idx, row) in enumerate(selected):
        unique_prompt = {
            "base_prompt_idx": base_prompt_idx,
            "source_idx": source_idx,
            "prompt": row["prompt"],
            "vqa_list": row["vqa_list"],
            "skills": row.get("skills", ["unknown"] * len(row["vqa_list"])),
            "atom_count": row.get("atom_count", len(row["vqa_list"])),
        }
        unique_prompts.append(unique_prompt)
        for sample_variant in range(images_per_prompt):
            sample_idx = base_prompt_idx * images_per_prompt + sample_variant
            prompts.append(
                {
                    **unique_prompt,
                    "sample_idx": sample_idx,
                    "sample_variant": sample_variant,
                    "images_per_prompt": images_per_prompt,
                }
            )

    write_jsonl(out_path, prompts)
    write_jsonl(out_path.parent / "unique_prompts.jsonl", unique_prompts)
    (out_path.parent / "sample_manifest.json").write_text(
        jdump(
            {
                "geneval2_commit": GENEVAL2_COMMIT,
                "dataset_rows": len(rows),
                "unique_prompts": len(unique_prompts),
                "images_per_prompt": images_per_prompt,
                "expanded_prompt_rows": len(prompts),
                "sample_seed": sample_seed,
                **sample_info,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return prompts


def sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def image_seed(prompt_row: dict[str, Any]) -> int:
    return 1000 + int(prompt_row["sample_idx"])


def model_output_path(out_dir: Path, model_slug: str, prompt_row: dict[str, Any]) -> Path:
    return out_dir / "generations" / model_slug / f"{int(prompt_row['sample_idx']):04d}.png"


def batched(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    batch_size = max(1, int(batch_size))
    return [rows[idx : idx + batch_size] for idx in range(0, len(rows), batch_size)]


def disable_diffusers_progress(pipe: Any) -> None:
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)


def make_prompt_progress(model_slug: str, prompts: list[dict[str, Any]]) -> dict[str, Any]:
    from tqdm.auto import tqdm

    target_by_prompt: dict[int, int] = {}
    for row in prompts:
        base_prompt_idx = int(row.get("base_prompt_idx", row["sample_idx"]))
        target_by_prompt[base_prompt_idx] = max(
            target_by_prompt.get(base_prompt_idx, 0),
            int(row.get("images_per_prompt", 1)),
        )
    bar = tqdm(
        total=len(target_by_prompt),
        desc=MODEL_LABELS[model_slug],
        unit="prompt",
        leave=True,
        dynamic_ncols=True,
        position=MODEL_ORDER.index(model_slug),
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} prompts [{elapsed}<{remaining}]",
    )
    return {
        "model_slug": model_slug,
        "target_by_prompt": target_by_prompt,
        "seen_by_prompt": {},
        "completed_prompt_idxs": set(),
        "bar": bar,
    }


def note_prompt_progress(progress: dict[str, Any], prompt_row: dict[str, Any]) -> None:
    base_prompt_idx = int(prompt_row.get("base_prompt_idx", prompt_row["sample_idx"]))
    if base_prompt_idx in progress["completed_prompt_idxs"]:
        return
    sample_variant = int(prompt_row.get("sample_variant", 0))
    seen_by_prompt = progress["seen_by_prompt"]
    seen = seen_by_prompt.setdefault(base_prompt_idx, set())
    seen.add(sample_variant)
    target = int(progress["target_by_prompt"].get(base_prompt_idx, 1))
    if len(seen) >= target:
        progress["completed_prompt_idxs"].add(base_prompt_idx)
        progress["bar"].update(1)


def close_prompt_progress(progress: dict[str, Any]) -> None:
    progress["bar"].close()

def run_generation_worker(args: argparse.Namespace) -> None:
    set_hf_env()
    quiet_library_progress()
    prompts = read_jsonl(Path(args.prompts_file))
    out_dir = Path(args.out_dir)
    model_slug = args.worker_model
    model_dir = out_dir / "generations" / model_slug
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    times_path = out_dir / f"generation_times.{model_slug}.jsonl"
    if times_path.exists():
        times_path.unlink()

    if model_slug == "flux2_klein_4b":
        records = generate_flux2_klein(prompts, out_dir)
    elif model_slug == "z_image_turbo_6b":
        records = generate_z_image(prompts, out_dir)
    elif model_slug == "sd35_large":
        records = generate_sd35(prompts, out_dir)
    elif model_slug == "qwen_image_2512_fp8":
        records = generate_qwen_fp8(prompts, out_dir, batch_size=args.qwen_batch_size)
    elif model_slug == "hidream_o1_8b":
        records = generate_hidream(prompts, out_dir, batch_size=args.hidream_batch_size)
    else:
        raise ValueError(f"Unknown model: {model_slug}")

    write_jsonl(times_path, records)


def generation_record(
    model_slug: str,
    prompt_row: dict[str, Any],
    output_path: Path,
    width: int,
    height: int,
    load_seconds: float,
    image_seconds: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model_slug,
        "model_label": MODEL_LABELS[model_slug],
        "sample_idx": prompt_row["sample_idx"],
        "base_prompt_idx": prompt_row.get("base_prompt_idx", prompt_row["sample_idx"]),
        "sample_variant": prompt_row.get("sample_variant", 0),
        "source_idx": prompt_row["source_idx"],
        "prompt": prompt_row["prompt"],
        "seed": image_seed(prompt_row),
        "width": width,
        "height": height,
        "pixels": width * height,
        "output_path": str(output_path),
        "load_seconds": round(load_seconds, 4),
        "image_seconds": round(image_seconds, 4),
        "settings": settings,
    }


def generate_flux2_klein(prompts: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    import torch
    from diffusers import Flux2KleinPipeline

    model_slug = "flux2_klein_4b"
    settings = {"width": 1024, "height": 1024, "num_inference_steps": 4, "guidance_scale": 1.0}
    load_start = time.perf_counter()
    pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    disable_diffusers_progress(pipe)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    records = []
    progress = make_prompt_progress(model_slug, prompts)
    for prompt_row in prompts:
        output_path = model_output_path(out_dir, model_slug, prompt_row)
        generator = torch.Generator(device="cuda").manual_seed(image_seed(prompt_row))
        sync_cuda()
        start = time.perf_counter()
        image = pipe(
            prompt=prompt_row["prompt"],
            height=settings["height"],
            width=settings["width"],
            num_inference_steps=settings["num_inference_steps"],
            guidance_scale=settings["guidance_scale"],
            generator=generator,
        ).images[0]
        sync_cuda()
        image_seconds = time.perf_counter() - start
        image.save(output_path)
        records.append(
            generation_record(
                model_slug,
                prompt_row,
                output_path,
                settings["width"],
                settings["height"],
                load_seconds,
                image_seconds,
                settings,
            )
        )
        note_prompt_progress(progress, prompt_row)
    close_prompt_progress(progress)
    cleanup_cuda(pipe)
    return records


def generate_z_image(prompts: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    import torch
    from diffusers import ZImagePipeline

    model_slug = "z_image_turbo_6b"
    settings = {"width": 1024, "height": 1024, "num_inference_steps": 9, "guidance_scale": 0.0}
    load_start = time.perf_counter()
    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16, low_cpu_mem_usage=False
    )
    pipe.to("cuda")
    disable_diffusers_progress(pipe)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    records = []
    progress = make_prompt_progress(model_slug, prompts)
    for prompt_row in prompts:
        output_path = model_output_path(out_dir, model_slug, prompt_row)
        generator = torch.Generator(device="cuda").manual_seed(image_seed(prompt_row))
        sync_cuda()
        start = time.perf_counter()
        image = pipe(
            prompt=prompt_row["prompt"],
            height=settings["height"],
            width=settings["width"],
            num_inference_steps=settings["num_inference_steps"],
            guidance_scale=settings["guidance_scale"],
            generator=generator,
        ).images[0]
        sync_cuda()
        image_seconds = time.perf_counter() - start
        image.save(output_path)
        records.append(
            generation_record(
                model_slug,
                prompt_row,
                output_path,
                settings["width"],
                settings["height"],
                load_seconds,
                image_seconds,
                settings,
            )
        )
        note_prompt_progress(progress, prompt_row)
    close_prompt_progress(progress)
    cleanup_cuda(pipe)
    return records


def generate_sd35(prompts: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    import torch
    from diffusers import StableDiffusion3Pipeline

    model_slug = "sd35_large"
    settings = {"width": 1024, "height": 1024, "num_inference_steps": 28, "guidance_scale": 3.5}
    token = read_hf_token()
    load_start = time.perf_counter()
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16, token=token
    )
    pipe.enable_model_cpu_offload()
    disable_diffusers_progress(pipe)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    records = []
    progress = make_prompt_progress(model_slug, prompts)
    for prompt_row in prompts:
        output_path = model_output_path(out_dir, model_slug, prompt_row)
        generator = torch.Generator(device="cuda").manual_seed(image_seed(prompt_row))
        sync_cuda()
        start = time.perf_counter()
        image = pipe(
            prompt_row["prompt"],
            height=settings["height"],
            width=settings["width"],
            num_inference_steps=settings["num_inference_steps"],
            guidance_scale=settings["guidance_scale"],
            generator=generator,
        ).images[0]
        sync_cuda()
        image_seconds = time.perf_counter() - start
        image.save(output_path)
        records.append(
            generation_record(
                model_slug,
                prompt_row,
                output_path,
                settings["width"],
                settings["height"],
                load_seconds,
                image_seconds,
                settings,
            )
        )
        note_prompt_progress(progress, prompt_row)
    close_prompt_progress(progress)
    cleanup_cuda(pipe)
    return records


def patch_fp8_linear() -> None:
    import torch
    import torch.nn.functional as F

    if getattr(F.linear, "_qwen_fp8_safe", False):
        return
    original_linear = F.linear
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)

    def fp8_safe_linear(input_tensor, weight, bias=None):
        if weight.dtype in fp8_dtypes:
            weight = weight.to(input_tensor.dtype)
            if bias is not None and bias.dtype != input_tensor.dtype:
                bias = bias.to(input_tensor.dtype)
        return original_linear(input_tensor, weight, bias)

    fp8_safe_linear._qwen_fp8_safe = True  # type: ignore[attr-defined]
    F.linear = fp8_safe_linear


def cast_qwen_non_linear_fp8_params(transformer: Any) -> dict[str, int]:
    import torch
    import torch.nn as nn

    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    kept = 0
    cast = 0
    for module in transformer.modules():
        keep_weight_fp8 = isinstance(module, nn.Linear)
        for name, param in list(module.named_parameters(recurse=False)):
            if param.dtype in fp8_dtypes and not (keep_weight_fp8 and name == "weight"):
                param.data = param.data.to(torch.bfloat16)
                cast += param.numel()
            elif param.dtype in fp8_dtypes:
                kept += param.numel()
    return {"linear_fp8_params_kept": kept, "nonlinear_fp8_params_cast_to_bf16": cast}


def generate_qwen_fp8(prompts: list[dict[str, Any]], out_dir: Path, batch_size: int = 1) -> list[dict[str, Any]]:
    import torch
    from diffusers import QwenImagePipeline, QwenImageTransformer2DModel
    from huggingface_hub import hf_hub_download

    model_slug = "qwen_image_2512_fp8"
    batch_size = max(1, int(batch_size))
    settings = {
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 50,
        "true_cfg_scale": 4.0,
        "batch_size": batch_size,
    }
    patch_fp8_linear()
    load_start = time.perf_counter()
    fp8_path = hf_hub_download("unsloth/Qwen-Image-2512-FP8", filename="qwen-image-2512-fp8.safetensors")
    transformer = QwenImageTransformer2DModel.from_single_file(
        fp8_path,
        config="Qwen/Qwen-Image-2512",
        subfolder="transformer",
        torch_dtype=torch.float8_e4m3fn,
        low_cpu_mem_usage=True,
    )
    fp8_stats = cast_qwen_non_linear_fp8_params(transformer)
    pipe = QwenImagePipeline.from_pretrained(
        "Qwen/Qwen-Image-2512", transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.to("cuda")
    disable_diffusers_progress(pipe)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    records = []
    progress = make_prompt_progress(model_slug, prompts)
    for prompt_batch in batched(prompts, batch_size):
        generators = [
            torch.Generator(device="cuda").manual_seed(image_seed(prompt_row)) for prompt_row in prompt_batch
        ]
        sync_cuda()
        start = time.perf_counter()
        images = pipe(
            prompt=[prompt_row["prompt"] for prompt_row in prompt_batch],
            negative_prompt=["low quality, blurry"] * len(prompt_batch),
            width=settings["width"],
            height=settings["height"],
            num_inference_steps=settings["num_inference_steps"],
            true_cfg_scale=settings["true_cfg_scale"],
            generator=generators,
        ).images
        sync_cuda()
        batch_seconds = time.perf_counter() - start
        image_seconds = batch_seconds / len(prompt_batch)
        for prompt_row, image in zip(prompt_batch, images, strict=True):
            output_path = model_output_path(out_dir, model_slug, prompt_row)
            image.save(output_path)
            merged_settings = dict(settings)
            merged_settings.update(fp8_stats)
            merged_settings["actual_batch_size"] = len(prompt_batch)
            merged_settings["batch_seconds"] = round(batch_seconds, 4)
            records.append(
                generation_record(
                    model_slug,
                    prompt_row,
                    output_path,
                    settings["width"],
                    settings["height"],
                    load_seconds,
                    image_seconds,
                    merged_settings,
                )
            )
            note_prompt_progress(progress, prompt_row)
    close_prompt_progress(progress)
    cleanup_cuda(pipe, transformer)
    return records


def generate_hidream(prompts: list[dict[str, Any]], out_dir: Path, batch_size: int = 1) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoProcessor

    hidream_root = ROOT / "third_party" / "HiDream-O1-Image"
    sys.path.insert(0, str(hidream_root))
    from inference import add_special_tokens, get_tokenizer
    from models.pipeline import generate_image, generate_images_t2i_batch
    from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration

    model_slug = "hidream_o1_8b"
    batch_size = max(1, int(batch_size))
    settings = {
        "width": 2048,
        "height": 2048,
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
        "shift": 3.0,
        "batch_size": batch_size,
    }
    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained("HiDream-ai/HiDream-O1-Image")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "HiDream-ai/HiDream-O1-Image", torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    tokenizer = get_tokenizer(processor)
    add_special_tokens(tokenizer)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    records = []
    progress = make_prompt_progress(model_slug, prompts)
    for prompt_batch in batched(prompts, batch_size):
        sync_cuda()
        start = time.perf_counter()
        if len(prompt_batch) == 1:
            images = [
                generate_image(
                    model=model,
                    processor=processor,
                    prompt=prompt_batch[0]["prompt"],
                    ref_image_paths=[],
                    height=settings["height"],
                    width=settings["width"],
                    num_inference_steps=settings["num_inference_steps"],
                    guidance_scale=settings["guidance_scale"],
                    shift=settings["shift"],
                    timesteps_list=None,
                    scheduler_name="default",
                    seed=image_seed(prompt_batch[0]),
                )
            ]
        else:
            images = generate_images_t2i_batch(
                model=model,
                processor=processor,
                prompts=[prompt_row["prompt"] for prompt_row in prompt_batch],
                height=settings["height"],
                width=settings["width"],
                num_inference_steps=settings["num_inference_steps"],
                guidance_scale=settings["guidance_scale"],
                shift=settings["shift"],
                timesteps_list=None,
                scheduler_name="default",
                seeds=[image_seed(prompt_row) for prompt_row in prompt_batch],
            )
        sync_cuda()
        batch_seconds = time.perf_counter() - start
        image_seconds = batch_seconds / len(prompt_batch)
        for prompt_row, image in zip(prompt_batch, images, strict=True):
            output_path = model_output_path(out_dir, model_slug, prompt_row)
            image.save(output_path)
            merged_settings = dict(settings)
            merged_settings["actual_batch_size"] = len(prompt_batch)
            merged_settings["batch_seconds"] = round(batch_seconds, 4)
            records.append(
                generation_record(
                    model_slug,
                    prompt_row,
                    output_path,
                    settings["width"],
                    settings["height"],
                    load_seconds,
                    image_seconds,
                    merged_settings,
                )
            )
            note_prompt_progress(progress, prompt_row)
    close_prompt_progress(progress)
    cleanup_cuda(model)
    return records


def cleanup_cuda(*objects: Any) -> None:
    import torch

    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_model_worker(model_slug: str, prompts_file: Path, out_dir: Path, args: argparse.Namespace) -> None:
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    env.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-model",
        model_slug,
        "--prompts-file",
        str(prompts_file),
        "--out-dir",
        str(out_dir),
        "--qwen-batch-size",
        str(args.qwen_batch_size),
        "--hidream-batch-size",
        str(args.hidream_batch_size),
    ]
    print(f"\n[generate] {MODEL_LABELS[model_slug]}")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def combine_generation_times(out_dir: Path, models: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_slug in models:
        rows.extend(read_jsonl(out_dir / f"generation_times.{model_slug}.jsonl"))
    write_jsonl(out_dir / "generation_times.jsonl", rows)
    return rows


def answer_variants(answer: str) -> list[str]:
    answer = str(answer).strip()
    lower = answer.lower()
    variants = {answer, lower, answer.capitalize()}
    if lower in {"yes", "no"}:
        variants.update({lower, lower.capitalize(), lower.upper()})
    if lower in NUMBER_WORDS:
        variants.add(NUMBER_WORDS[lower])
    if lower in {v for v in NUMBER_WORDS.values()}:
        for word, digit in NUMBER_WORDS.items():
            if lower == digit:
                variants.add(word)
                variants.add(word.capitalize())
    with_spaces = set()
    for variant in variants:
        if variant:
            with_spaces.add(variant)
            with_spaces.add(" " + variant)
    return sorted(with_spaces)


def first_token_ids(tokenizer: Any, variants: list[str]) -> dict[int, str]:
    token_ids: dict[int, str] = {}
    for variant in variants:
        try:
            ids = tokenizer.encode(variant, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(variant)
        if ids:
            token_ids[int(ids[0])] = variant
    return token_ids


def normalize_logprobs(logprobs: Any) -> dict[int, Any]:
    if not logprobs:
        return {}
    first = logprobs[0]
    return {int(token_id): value for token_id, value in first.items()}


def logprob_value(entry: Any) -> float:
    if hasattr(entry, "logprob"):
        return float(entry.logprob)
    if isinstance(entry, dict):
        return float(entry["logprob"])
    return float(entry)


def decoded_token(entry: Any) -> str | None:
    if hasattr(entry, "decoded_token"):
        return entry.decoded_token
    if isinstance(entry, dict):
        return entry.get("decoded_token")
    return None


def soft_score_from_logprobs(logprobs: Any, token_ids: dict[int, str]) -> tuple[float, bool]:
    normalized = normalize_logprobs(logprobs)
    score = 0.0
    matched = False
    for token_id in token_ids:
        if token_id in normalized:
            score += math.exp(logprob_value(normalized[token_id]))
            matched = True
    return min(score, 1.0), not matched


def normalize_vqa_item(item: Any, skills: list[str], atom_idx: int) -> tuple[str, str, str]:
    if isinstance(item, dict):
        question = item.get("question") or item.get("q")
        answer = item.get("answer") or item.get("a")
        skill = item.get("skill") or (skills[atom_idx] if atom_idx < len(skills) else "unknown")
    else:
        question = item[0]
        answer = item[1]
        skill = skills[atom_idx] if atom_idx < len(skills) else "unknown"
    return str(question), str(answer), str(skill)


def eval_with_vllm(prompts: list[dict[str, Any]], generation_rows: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    from vllm import LLM, SamplingParams

    eval_path = out_dir / "eval_atom_scores.jsonl"
    if eval_path.exists():
        eval_path.unlink()

    print("\n[eval] loading Qwen3-VL-8B-Instruct in vLLM")
    load_start = time.perf_counter()
    llm = LLM(
        model="Qwen/Qwen3-VL-8B-Instruct",
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        max_logprobs=100,
        limit_mm_per_prompt={"image": 1},
        allowed_local_media_path=str(ROOT),
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()
    eval_model_load_seconds = time.perf_counter() - load_start
    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprobs=100)

    prompt_by_idx = {int(row["sample_idx"]): row for row in prompts}
    rows = []
    for gen in generation_rows:
        prompt_row = prompt_by_idx[int(gen["sample_idx"])]
        image_path = Path(gen["output_path"]).resolve()
        skills = prompt_row.get("skills", [])
        for atom_idx, item in enumerate(prompt_row["vqa_list"]):
            question, answer, skill = normalize_vqa_item(item, skills, atom_idx)
            variants = answer_variants(answer)
            variant_token_ids = first_token_ids(tokenizer, variants)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_path.as_uri()}},
                        {"type": "text", "text": f"{question} Answer in one word."},
                    ],
                }
            ]
            start = time.perf_counter()
            outputs = llm.chat(
                messages,
                sampling_params=sampling,
                use_tqdm=False,
                chat_template_content_format="openai",
            )
            eval_seconds = time.perf_counter() - start
            choice = outputs[0].outputs[0]
            score, missing = soft_score_from_logprobs(choice.logprobs, variant_token_ids)
            normalized = normalize_logprobs(choice.logprobs)
            generated_token = None
            if normalized:
                best_id = max(normalized, key=lambda token_id: logprob_value(normalized[token_id]))
                generated_token = decoded_token(normalized[best_id])
            row = {
                "model": gen["model"],
                "model_label": gen["model_label"],
                "sample_idx": gen["sample_idx"],
                "source_idx": gen["source_idx"],
                "prompt": gen["prompt"],
                "image_path": gen["output_path"],
                "atom_idx": atom_idx,
                "skill": skill,
                "question": question,
                "answer": answer,
                "answer_variants": variants,
                "answer_token_ids": sorted(variant_token_ids),
                "answer_token_missing": missing,
                "score": round(score, 8),
                "generated_text": choice.text,
                "generated_top_token": generated_token,
                "eval_seconds": round(eval_seconds, 4),
                "eval_model_load_seconds": round(eval_model_load_seconds, 4),
            }
            rows.append(row)
            append_jsonl(eval_path, row)
    cleanup_cuda(llm)
    return rows


def geometric_mean(scores: list[float]) -> float:
    if not scores:
        return 0.0
    if any(score <= 0 for score in scores):
        return 0.0
    return math.exp(sum(math.log(score) for score in scores) / len(scores))


def summarize(
    out_dir: Path,
    prompts: list[dict[str, Any]],
    generation_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_image: dict[tuple[str, int], list[float]] = {}
    by_model_eval_seconds: dict[str, float] = {}
    for row in eval_rows:
        key = (row["model"], int(row["sample_idx"]))
        by_image.setdefault(key, []).append(float(row["score"]))
        by_model_eval_seconds[row["model"]] = by_model_eval_seconds.get(row["model"], 0.0) + float(row["eval_seconds"])

    image_scores = []
    for (model_slug, sample_idx), scores in sorted(by_image.items()):
        image_scores.append(
            {
                "model": model_slug,
                "sample_idx": sample_idx,
                "soft_tifa_am": sum(scores) / len(scores),
                "soft_tifa_gm": geometric_mean(scores),
                "atom_count": len(scores),
            }
        )

    unique_prompt_ids = {int(row.get("base_prompt_idx", row["sample_idx"])) for row in prompts}
    images_per_prompt = max((int(row.get("images_per_prompt", 1)) for row in prompts), default=1)
    summary: dict[str, Any] = {
        "geneval2_commit": GENEVAL2_COMMIT,
        "num_prompts": len(unique_prompt_ids),
        "images_per_prompt": images_per_prompt,
        "num_prompt_rows": len(prompts),
        "num_images": len(generation_rows),
        "models": {},
    }
    for model_slug in MODEL_ORDER:
        gen = [row for row in generation_rows if row["model"] == model_slug]
        if not gen:
            continue
        scores = [row for row in image_scores if row["model"] == model_slug]
        image_seconds = [float(row["image_seconds"]) for row in gen]
        load_seconds = float(gen[0]["load_seconds"])
        mean_gen = sum(image_seconds) / len(image_seconds)
        pixels = int(gen[0]["pixels"])
        eval_seconds = by_model_eval_seconds.get(model_slug, 0.0)
        summary["models"][model_slug] = {
            "label": MODEL_LABELS[model_slug],
            "images": len(gen),
            "width": int(gen[0]["width"]),
            "height": int(gen[0]["height"]),
            "pixels_per_image": pixels,
            "load_seconds": round(load_seconds, 4),
            "total_generation_seconds": round(sum(image_seconds), 4),
            "mean_generation_seconds_per_image": round(mean_gen, 4),
            "projected_800_image_generation_seconds": round(mean_gen * 800, 4),
            "projected_800_image_pixels": pixels * 800,
            "eval_seconds": round(eval_seconds, 4),
            "eval_seconds_per_image": round(eval_seconds / len(gen), 4) if gen else 0.0,
            "soft_tifa_am": round(sum(row["soft_tifa_am"] for row in scores) / len(scores), 6) if scores else 0.0,
            "soft_tifa_gm": round(sum(row["soft_tifa_gm"] for row in scores) / len(scores), 6) if scores else 0.0,
        }
    write_jsonl(out_dir / "image_scores.jsonl", image_scores)
    (out_dir / "model_summary.json").write_text(jdump(summary) + "\n", encoding="utf-8")
    write_summary_md(out_dir / "model_summary.md", summary, prompts)
    return summary


def write_summary_md(path: Path, summary: dict[str, Any], prompts: list[dict[str, Any]]) -> None:
    lines = [
        "# GenEval2 Pilot Summary",
        "",
        f"- GenEval2 commit: `{summary['geneval2_commit']}`",
        f"- Unique prompts sampled: `{summary['num_prompts']}`",
        f"- Images per prompt: `{summary.get('images_per_prompt', 1)}`",
        f"- Prompt rows: `{summary.get('num_prompt_rows', summary['num_prompts'])}`",
        f"- Images generated: `{summary['num_images']}`",
        "",
        "## Sampled Prompts",
        "",
    ]
    seen_prompt_ids = set()
    for row in prompts:
        base_prompt_idx = int(row.get("base_prompt_idx", row["sample_idx"]))
        if base_prompt_idx in seen_prompt_ids:
            continue
        seen_prompt_ids.add(base_prompt_idx)
        lines.append(f"- `{base_prompt_idx}` source `{row['source_idx']}`: {row['prompt']}")
    lines.extend(
        [
            "",
            "## Model Results",
            "",
            "| Model | Resolution | Load s | Gen s/img | Gen s total | Eval s/img | AM | GM | Projected 800 gen h | Projected 800 pixels |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model_slug in MODEL_ORDER:
        model = summary["models"].get(model_slug)
        if not model:
            continue
        projected_hours = model["projected_800_image_generation_seconds"] / 3600
        lines.append(
            "| {label} | {width}x{height} | {load_seconds:.2f} | {mean_generation_seconds_per_image:.2f} | "
            "{total_generation_seconds:.2f} | {eval_seconds_per_image:.2f} | {soft_tifa_am:.4f} | "
            "{soft_tifa_gm:.4f} | {projected_hours:.2f} | {projected_800_image_pixels} |".format(
                projected_hours=projected_hours, **model
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_main(args: argparse.Namespace) -> None:
    set_hf_env()
    out_dir = Path(args.out_dir)
    prompts_file = out_dir / "prompts.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    download_geneval2(Path(args.data_path))
    prompts = sample_prompts(
        Path(args.data_path),
        prompts_file,
        args.num_prompts,
        args.sample_seed,
        images_per_prompt=args.images_per_prompt,
        sampling_strategy=args.sampling_strategy,
    )

    if args.prepare_only:
        print(f"[done] wrote {prompts_file}")
        print(f"[done] wrote {out_dir / 'unique_prompts.jsonl'}")
        print(f"[done] wrote {out_dir / 'sample_manifest.json'}")
        return

    models = args.models or MODEL_ORDER
    if not args.skip_generation:
        for model_slug in models:
            run_model_worker(model_slug, prompts_file, out_dir, args)
    generation_rows = combine_generation_times(out_dir, models)

    if args.skip_eval:
        print("[done] generation only")
        return
    eval_rows = eval_with_vllm(prompts, generation_rows, out_dir)
    summary = summarize(out_dir, prompts, generation_rows, eval_rows)
    print("\n[done] wrote", out_dir / "model_summary.md")
    print(jdump(summary["models"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--num-prompts", type=int, default=5)
    parser.add_argument("--images-per-prompt", type=int, default=1)
    parser.add_argument("--sampling-strategy", choices=["random", "atom-balanced"], default="random")
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--worker-model", choices=MODEL_ORDER)
    parser.add_argument("--prompts-file")
    parser.add_argument("--qwen-batch-size", type=int, default=1)
    parser.add_argument("--hidream-batch-size", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.worker_model:
        if not parsed.prompts_file:
            raise SystemExit("--prompts-file is required with --worker-model")
        run_generation_worker(parsed)
    else:
        run_main(parsed)
