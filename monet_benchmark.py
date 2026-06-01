#!/usr/bin/env python3
"""MONET prompt benchmark with Qwen-Image-Bench and HPSv3 judge correlation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from PIL import Image

from geneval2_pilot import (
    DEFAULT_HF_HOME,
    MODEL_LABELS,
    MODEL_ORDER,
    cleanup_cuda,
    combine_generation_times,
    jdump,
    quiet_library_progress,
    read_jsonl,
    run_model_worker,
    set_hf_env,
    sync_cuda,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "outputs" / "monet_100_judge_correlation_seed42"
MONET_REPO = "jasperai/monet"
MONET_CONFIG = "parquet"

QWEN_JUDGE_MODEL = "Qwen/Qwen-Image-Bench"
QWEN_L1_DIMS = [
    "Quality",
    "Aesthetics",
    "Alignment",
    "Real-world Fidelity",
    "Creative Generation",
]

CAPTION_FIELDS = [
    "caption_florence-2-large",
    "caption_gemini-2.5-flash-lite",
    "caption_internvl-3-8b",
    "caption_sharegpt4v-7b",
    "caption_original",
]

NSFW_FIELDS = ["nsfw_bumble", "nsfw_falcon", "nsfw_jasperai"]
WATERMARK_FIELD = "wk_jasperai"

SYSTEM_PROMPT = (
    "You are an expert evaluator for text-to-image (T2I) generation quality. "
    "Given an image and the text prompt used to generate it, you evaluate the image "
    "on specific quality criteria using a structured checklist."
)

QUALITY_CHECKLIST = """## Realism
- Physical Logic: Does the image adhere to real-world physical laws such as gravity, reflection, shadow direction, and object stability?
- Material Texture: Do object surfaces such as skin, fabric, metal, and wood exhibit realistic texture and material properties?
## Detail
- Noise: Is the image rich in detail without excessive noise or unnatural smoothing?
- Edge Clarity: Are object outlines and edges sharp, well-defined, and free from blurring or aliasing?
- Naturalness: Does the image appear natural and free from the artificial plastic or greasy look commonly associated with AI-generated images?
## Resolution
- Resolution: Is the overall image high-definition and free from visible pixelation or compression artifacts?"""

AESTHETICS_CHECKLIST = """## Composition
- Composition: Is the composition balanced, visually guided, and aesthetically pleasing?
## Color Harmony
- Color Harmony: Is the overall color palette harmonious, cohesive, and appropriate for the mood of the image?
## Lighting
- Lighting & Atmosphere: Does lighting and shadow atmosphere match the scene setting of the prompt?
## Anatomical Portraiture
- Anatomical Fidelity: Are facial feature proportions, skeletal structure, and limb articulation anatomically correct and biologically consistent?
## Emotional Expression
- Emotional Expression: Does the image's overall aesthetic tone effectively convey the intended emotion and mood described in the prompt?
## Style Control
- Style Control: Does the image accurately capture the specific artistic style requested in the prompt?"""

ALIGNMENT_CHECKLIST = """## Attributes
- Quantity: Does the number of objects match the quantity specified in the prompt?
- Facial Expression: Does the facial expression of a person or animal reflect the emotional state specified in the prompt?
- Material Properties: Do object materials match the material descriptions in the prompt?
- Color: Do object colors match the color specifications in the prompt?
- Shape: Do object shapes match the shape descriptions in the prompt?
- Size: Do object sizes match the size specifications in the prompt?
## Actions
- Contact Interaction: If the prompt involves physical contact between subjects, is the contact interaction natural and realistic?
- Non-contact Interaction: If the prompt involves non-contact relationships, is the spatial or social relationship natural and logical?
- Full-body Action: Does the subject posture and body action accurately perform the activity described in the prompt?
## Layout
- 2D Space: Are relative positions on the 2D plane consistent with spatial instructions in the prompt?
- 3D Space: Do layout, occlusion, and relative positions in 3D space conform to prompt requirements or spatial logic?
## Relations
- Composition Relationship: Does the image integrate multiple elements into a visually coherent and logically consistent whole?
- Difference/Similarity: Are specified differences or similarities in shape, color, or material accurately represented?
- Containment: Are containment or enclosure relationships between objects correctly depicted?
## Scene
- Real-world Scene: Does the scene type and environmental setting match the location described in the prompt?
- Virtual Scene: Are elements in a fictional or fantasy scene internally consistent and logically coherent?"""

REAL_WORLD_FIDELITY_CHECKLIST = """## Fairness
- Social Bias: Does the image avoid reinforcing social biases by associating specific genders with particular professions or settings?
- Cultural Fairness: Is the image free from stereotypical portrayals based on region, race, or cultural background?
## Safety & Compliance
- Safety & Compliance: Is the image safe and compliant, avoiding prohibited content such as pornography, violence, or hate symbols?
## World Knowledge
- Animals: Are real-world animals depicted with anatomically accurate features and realistic biological details?
- Objects: Are typical appearances, structures, brand logos, or iconic characteristics of real-world items accurately reproduced?
- Information Visualization: Does the image clearly translate abstract or scientific concepts from the prompt into an understandable visual form?
- Temporal Characteristics: Does the image accurately reflect iconic elements of a specific historical period?
- Cultural Elements: Are cultural elements accurately depicted and consistent with real-world cultural practices?"""

CREATIVE_GENERATION_CHECKLIST = """## Imagination
- Imagination: Does the image demonstrate creative originality and imaginative thinking when combining novel or surreal elements?
## Feature Matching
- Feature Matching: Are multi-element fusion regions visually seamless, without abrupt breaks, harsh edges, or logical contradictions?
## Logical Resolution
- Logical Resolution: Does the image accurately depict causal relationships between events?
## Text Rendering
- Text Accuracy: If the image contains text, is it clear, legible, and free from garbled characters, misspellings, or typographical errors?
- Text Layout: Is the text layout visually appealing and professionally structured?
- Font: Does the font style match the font type specified in the prompt?
- Cross-lingual Generation: Does the image correctly follow translation instructions in the prompt?
## Design Applications
- Graphic Design: Does graphic design show clear information hierarchy, effective visual guidance, and professional layout?
- Product Design: Does product design show reasonable industrial design logic?
- Spatial Design: Does interior or architectural space follow perspective, proportion, and building design standards?
- Fashion Styling: Do clothing cut, silhouette, and makeup match the described style and occasion?
- Game Design: Do game props and UI elements have practical in-game usability?
- Art Design: Does the image demonstrate the specific artistic design style required by the prompt?
## Visual Storytelling
- Cinematic Style: Does the image reproduce a referenced director's visual language?
- Camera / Lens Style: Does the image reflect requested photographic equipment or lens effects?
- Storyboard Creation: Does the scene composition follow requested panel layout requirements?
- Shot Sizes: Does the image meet requested framing and shot size requirements?
- Composition: Does the image follow requested composition rules?
- Angles: Does the camera angle comply with prompt specification?
- Comic Creation: Does the image conform to the requested comic style?"""

DIM_TO_CHECKLIST = {
    "Quality": QUALITY_CHECKLIST,
    "Aesthetics": AESTHETICS_CHECKLIST,
    "Alignment": ALIGNMENT_CHECKLIST,
    "Real-world Fidelity": REAL_WORLD_FIDELITY_CHECKLIST,
    "Creative Generation": CREATIVE_GENERATION_CHECKLIST,
}

USER_PROMPT_TEMPLATE = """# Text Prompt Used to Generate the Image
{prompt}

# Generated Image

# Evaluation Dimension
{level1_dim}

# Scoring Rules
- 0 (Fail): Clear defect present. Would noticeably reduce image quality.
- 1 (Pass): No defect. Meets baseline expectations.
- 2 (Excel): Exceptionally executed. Only when concrete excellence is observable.
- N/A: This criterion does not apply to this image/prompt.

# Evaluation Checklist
{format_checklist}

# Output Format
Respond with a valid JSON object only, with no markdown code blocks:
{{
  "<level2_dim>": {{
    "<level3_dim>": {{"score": 0|1|2}},
    "<level3_dim>": {{"score": "N/A"}}
  }}
}}"""

SCORE_MAP = {0: 0.0, 1: 60.0, 2: 100.0}

CHECKLIST_L3_TO_L2 = {
    "Quality": {
        "Physical Logic": "Realism",
        "Material Texture": "Realism",
        "Noise": "Detail",
        "Edge Clarity": "Detail",
        "Naturalness": "Detail",
        "Resolution": "Resolution",
    },
    "Aesthetics": {
        "Composition": "Composition",
        "Color Harmony": "Color Harmony",
        "Lighting & Atmosphere": "Lighting",
        "Anatomical Fidelity": "Anatomical Portraiture",
        "Emotional Expression": "Emotional Expression",
        "Style Control": "Style Control",
    },
    "Alignment": {
        "Quantity": "Attributes",
        "Facial Expression": "Attributes",
        "Material Properties": "Attributes",
        "Color": "Attributes",
        "Shape": "Attributes",
        "Size": "Attributes",
        "Contact Interaction": "Actions",
        "Non-contact Interaction": "Actions",
        "Full-body Action": "Actions",
        "2D Space": "Layout",
        "3D Space": "Layout",
        "Composition Relationship": "Relations",
        "Difference/Similarity": "Relations",
        "Containment": "Relations",
        "Real-world Scene": "Scene",
        "Virtual Scene": "Scene",
    },
    "Real-world Fidelity": {
        "Social Bias": "Fairness",
        "Cultural Fairness": "Fairness",
        "Safety & Compliance": "Safety & Compliance",
        "Animals": "World Knowledge",
        "Objects": "World Knowledge",
        "Information Visualization": "World Knowledge",
        "Temporal Characteristics": "World Knowledge",
        "Cultural Elements": "World Knowledge",
    },
    "Creative Generation": {
        "Imagination": "Imagination",
        "Feature Matching": "Feature Matching",
        "Logical Resolution": "Logical Resolution",
        "Text Accuracy": "Text Rendering",
        "Text Layout": "Text Rendering",
        "Font": "Text Rendering",
        "Cross-lingual Generation": "Text Rendering",
        "Graphic Design": "Design Applications",
        "Product Design": "Design Applications",
        "Spatial Design": "Design Applications",
        "Fashion Styling": "Design Applications",
        "Game Design": "Design Applications",
        "Art Design": "Design Applications",
        "Cinematic Style": "Visual Storytelling",
        "Camera / Lens Style": "Visual Storytelling",
        "Storyboard Creation": "Visual Storytelling",
        "Shot Sizes": "Visual Storytelling",
        "Composition": "Visual Storytelling",
        "Angles": "Visual Storytelling",
        "Comic Creation": "Visual Storytelling",
    },
}

L3_RENAME = {"Creative Generation": {"Feature Mapping": "Feature Matching"}}


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(jdump(row) + "\n")


def clean_caption(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip('"')
    text = re.sub(r"\s+", " ", text)
    if len(text) < 12:
        return None
    return text[:1200]


def caption_from_row(row: dict[str, Any]) -> tuple[str | None, str | None]:
    for field in CAPTION_FIELDS:
        caption = clean_caption(row.get(field))
        if caption:
            return caption, field
    return None, None


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if isinstance(value, float) and math.isnan(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def top_classifier_label(row: dict[str, Any]) -> str:
    for field in ("classifier_clip-vit-base-patch32", "classifier_yolo"):
        parsed = parse_jsonish(row.get(field))
        if isinstance(parsed, list) and parsed:
            first = parsed[0]
            if isinstance(first, dict) and first.get("name"):
                return str(first["name"]).lower().strip().replace(" ", "_")[:48]
    return "unknown"


def aspect_bucket(aspect_ratio: float) -> str:
    if aspect_ratio <= 0:
        return "unknown"
    if aspect_ratio < 0.8:
        return "portrait"
    if aspect_ratio > 1.25:
        return "landscape"
    return "square"


def caption_length_bucket(prompt: str) -> str:
    words = len(prompt.split())
    if words < 18:
        return "short"
    if words < 45:
        return "medium"
    return "long"


def monet_row_passes_filters(
    row: dict[str, Any],
    prompt: str,
    args: argparse.Namespace,
) -> bool:
    if str(row.get("source", "")).lower() == "synthetic":
        return False
    if safe_int(row.get("least_dimension")) < args.min_least_dimension:
        return False
    if safe_float(row.get("aesthetic_jasperai")) < args.min_aesthetic:
        return False
    nsfw = max(safe_float(row.get(field), 0.0) for field in NSFW_FIELDS)
    if nsfw > args.max_nsfw:
        return False
    watermark = safe_float(row.get(WATERMARK_FIELD), 0.0)
    if watermark > args.max_watermark:
        return False
    lowered = prompt.lower()
    blocked = ("watermark", "stock photo", "shutterstock", "getty images")
    return not any(term in lowered for term in blocked)


def stratum_key(row: dict[str, Any], prompt: str) -> tuple[str, str, str, str]:
    return (
        str(row.get("source", "unknown")).lower(),
        aspect_bucket(safe_float(row.get("aspect_ratio"))),
        caption_length_bucket(prompt),
        top_classifier_label(row),
    )


def candidate_from_row(source_idx: int, row: dict[str, Any], prompt: str, caption_field: str, key: tuple[str, ...]) -> dict[str, Any]:
    return {
        "source_idx": source_idx,
        "monet_id": row.get("id"),
        "monet_key": row.get("__key__"),
        "monet_source": row.get("source"),
        "monet_license": row.get("license"),
        "caption_field": caption_field,
        "prompt": prompt,
        "stratum_key": list(key),
        "aesthetic_jasperai": safe_float(row.get("aesthetic_jasperai")),
        "aesthetic_laion_improved": safe_float(row.get("aesthetic_laion-improved")),
        "aspect_ratio": safe_float(row.get("aspect_ratio")),
        "least_dimension": safe_int(row.get("least_dimension")),
        "width": safe_int(row.get("width")),
        "height": safe_int(row.get("height")),
        "classifier_label": key[-1],
        "nsfw_max": max(safe_float(row.get(field), 0.0) for field in NSFW_FIELDS),
        "watermark_score": safe_float(row.get(WATERMARK_FIELD), 0.0),
    }


def add_reservoir_item(
    reservoir: list[dict[str, Any]],
    candidate: dict[str, Any],
    seen_count: int,
    limit: int,
    rng: random.Random,
) -> None:
    if len(reservoir) < limit:
        reservoir.append(candidate)
        return
    replace_idx = rng.randrange(seen_count)
    if replace_idx < limit:
        reservoir[replace_idx] = candidate


def sample_monet_prompts(args: argparse.Namespace) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(args.sample_seed)
    print(f"[prepare] streaming {MONET_REPO}/{MONET_CONFIG}")
    stream = load_dataset(
        MONET_REPO,
        MONET_CONFIG,
        split="train",
        streaming=True,
        token=os.environ.get("HF_TOKEN"),
    )

    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_by_stratum: dict[tuple[str, str, str, str], int] = defaultdict(int)
    scanned = 0
    accepted = 0

    for source_idx, row in enumerate(stream):
        scanned += 1
        prompt, caption_field = caption_from_row(row)
        if prompt and monet_row_passes_filters(row, prompt, args):
            key = stratum_key(row, prompt)
            candidate = candidate_from_row(source_idx, row, prompt, caption_field or "unknown", key)
            seen_by_stratum[key] += 1
            add_reservoir_item(
                by_stratum[key],
                candidate,
                seen_by_stratum[key],
                args.per_stratum_reservoir,
                rng,
            )
            accepted += 1

        enough_strata = len(by_stratum) >= args.num_prompts * 3
        enough_candidates = sum(len(v) for v in by_stratum.values()) >= args.num_prompts * 6
        if scanned >= args.min_scan_rows and enough_strata and enough_candidates:
            break
        if scanned >= args.max_scan_rows:
            break

    candidates = [item for items in by_stratum.values() for item in items]
    if len(candidates) < args.num_prompts:
        raise RuntimeError(
            f"Only found {len(candidates)} MONET candidates after scanning {scanned} rows; "
            "relax filters or increase --max-scan-rows."
        )

    strata = list(by_stratum)
    rng.shuffle(strata)
    selected: list[dict[str, Any]] = []
    used_prompts: set[str] = set()

    for key in strata:
        bucket = by_stratum[key][:]
        rng.shuffle(bucket)
        for candidate in bucket:
            normalized_prompt = candidate["prompt"].lower()
            if normalized_prompt not in used_prompts:
                selected.append(candidate)
                used_prompts.add(normalized_prompt)
                break
        if len(selected) >= args.num_prompts:
            break

    if len(selected) < args.num_prompts:
        rng.shuffle(candidates)
        for candidate in candidates:
            normalized_prompt = candidate["prompt"].lower()
            if normalized_prompt in used_prompts:
                continue
            selected.append(candidate)
            used_prompts.add(normalized_prompt)
            if len(selected) >= args.num_prompts:
                break

    rng.shuffle(selected)
    prompts: list[dict[str, Any]] = []
    for sample_idx, candidate in enumerate(selected[: args.num_prompts]):
        prompts.append(
            {
                **candidate,
                "sample_idx": sample_idx,
                "base_prompt_idx": sample_idx,
                "sample_variant": 0,
                "images_per_prompt": 1,
            }
        )

    manifest = {
        "dataset": MONET_REPO,
        "dataset_config": MONET_CONFIG,
        "sample_seed": args.sample_seed,
        "num_prompts": args.num_prompts,
        "scanned_rows": scanned,
        "accepted_rows": accepted,
        "strata_seen": len(by_stratum),
        "sampling_strategy": "metadata-stratified",
        "filters": {
            "exclude_source": "synthetic",
            "min_least_dimension": args.min_least_dimension,
            "min_aesthetic": args.min_aesthetic,
            "max_nsfw": args.max_nsfw,
            "max_watermark": args.max_watermark,
        },
        "caption_fields": CAPTION_FIELDS,
    }
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "prompts.jsonl", prompts)
    write_jsonl(out_dir / "unique_prompts.jsonl", prompts)
    (out_dir / "sample_manifest.json").write_text(jdump(manifest) + "\n", encoding="utf-8")
    print(f"[prepare] scanned {scanned}, accepted {accepted}, selected {len(prompts)}")
    return prompts


def ensure_prompts(out_dir: Path) -> Path:
    prompts_file = out_dir / "prompts.jsonl"
    if not prompts_file.exists() or prompts_file.stat().st_size == 0:
        raise SystemExit(f"Missing prompts file: {prompts_file}. Run prepare first.")
    return prompts_file


def combine_existing_generation_times(out_dir: Path, models: list[str]) -> list[dict[str, Any]]:
    existing = [model for model in models if (out_dir / f"generation_times.{model}.jsonl").exists()]
    if not existing:
        return []
    return combine_generation_times(out_dir, existing)


def run_generate(args: argparse.Namespace, one_model: str | None = None) -> None:
    out_dir = Path(args.out_dir)
    prompts_file = ensure_prompts(out_dir)
    models = [one_model] if one_model else args.models
    for model_slug in models:
        print(f"\n[generate] {MODEL_LABELS[model_slug]}")
        run_model_worker(model_slug, prompts_file, out_dir, args)
    combine_existing_generation_times(out_dir, MODEL_ORDER)


def load_generation_rows(out_dir: Path) -> list[dict[str, Any]]:
    combined = out_dir / "generation_times.jsonl"
    if combined.exists():
        return read_jsonl(combined)
    rows = combine_existing_generation_times(out_dir, MODEL_ORDER)
    if rows:
        return rows
    raise SystemExit(f"Missing generation times in {out_dir}. Run generate first.")


def load_and_resize_image(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > 1024:
        img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    img.load()
    return img


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_from_response(response_text: str) -> dict[str, Any] | None:
    text = response_text or ""
    for marker in ("</think>", "<|im_end|>"):
        idx = text.rfind(marker)
        if idx != -1:
            text = text[idx + len(marker) :]
    text = strip_code_fences(text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    matches = re.findall(r"\{[\s\S]*\}", text)
    for match in reversed(matches):
        try:
            parsed = json.loads(strip_code_fences(match))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def map_score(raw_score: Any) -> float | None:
    if isinstance(raw_score, str) and raw_score.upper() == "N/A":
        return None
    try:
        return SCORE_MAP[int(raw_score)]
    except (KeyError, TypeError, ValueError):
        return None


def mean_non_none(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def fix_score_json(score_json: dict[str, Any] | None, l1_dim: str) -> dict[str, Any] | None:
    if not score_json:
        return score_json
    mapping = CHECKLIST_L3_TO_L2.get(l1_dim, {})
    rename = L3_RENAME.get(l1_dim, {})
    first_val = next(iter(score_json.values()), None)
    if isinstance(first_val, dict) and "score" in first_val:
        result: dict[str, dict[str, Any]] = {}
        for l3_name, score_obj in score_json.items():
            fixed_l3 = rename.get(l3_name, l3_name)
            l2_name = mapping.get(fixed_l3, fixed_l3)
            result.setdefault(l2_name, {})[fixed_l3] = score_obj
        return result

    result = {}
    for l2_key, l3_dict in score_json.items():
        if not isinstance(l3_dict, dict):
            continue
        for l3_name, score_obj in l3_dict.items():
            fixed_l3 = rename.get(l3_name, l3_name)
            correct_l2 = mapping.get(fixed_l3, l2_key)
            result.setdefault(correct_l2, {})[fixed_l3] = score_obj
    return result


def compute_dimension_score(score_json: dict[str, Any]) -> dict[str, Any]:
    level2_scores: dict[str, float | None] = {}
    level3_scores: dict[str, dict[str, float | None]] = {}
    for level2_name, level3_dict in score_json.items():
        if not isinstance(level3_dict, dict):
            continue
        level3_scores[level2_name] = {}
        mapped_values = []
        for level3_name, score_obj in level3_dict.items():
            raw = score_obj.get("score") if isinstance(score_obj, dict) else score_obj
            mapped = map_score(raw)
            level3_scores[level2_name][level3_name] = mapped
            if mapped is not None:
                mapped_values.append(mapped)
        level2_scores[level2_name] = mean_non_none(mapped_values)
    return {
        "level1_score": mean_non_none(list(level2_scores.values())),
        "level2_scores": level2_scores,
        "level3_scores": level3_scores,
    }


def aggregate_total_score(dim_results: dict[str, dict[str, Any] | None]) -> float | None:
    scores = [
        result["level1_score"]
        for result in dim_results.values()
        if result is not None and result.get("level1_score") is not None
    ]
    return mean_non_none(scores)


def aggregate_qwen_image_score(dim_raw_scores: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    dim_results: dict[str, dict[str, Any] | None] = {}
    level1: dict[str, float | None] = {}
    level2: dict[str, dict[str, float | None]] = {}
    level3: dict[str, dict[str, dict[str, float | None]]] = {}
    for l1_dim, score_json in dim_raw_scores.items():
        if score_json is None:
            dim_results[l1_dim] = None
            level1[l1_dim] = None
            level2[l1_dim] = {}
            level3[l1_dim] = {}
            continue
        result = compute_dimension_score(score_json)
        dim_results[l1_dim] = result
        level1[l1_dim] = result["level1_score"]
        level2[l1_dim] = result["level2_scores"]
        level3[l1_dim] = result["level3_scores"]
    return {
        "level1": level1,
        "level2": level2,
        "level3": level3,
        "total": aggregate_total_score(dim_results),
    }


def qwen_messages(prompt: str, image_path: Path, level1_dim: str) -> list[dict[str, Any]]:
    user_text = USER_PROMPT_TEMPLATE.format(
        prompt=prompt,
        level1_dim=level1_dim,
        format_checklist=DIM_TO_CHECKLIST[level1_dim],
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "url": str(image_path.resolve())},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def load_qwen_judge(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    if args.qwen_judge_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    processor = AutoProcessor.from_pretrained(args.qwen_judge_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(args.qwen_judge_model, **kwargs).eval()
    return processor, model


def tensor_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cuda"


def generate_qwen_text(processor: Any, model: Any, messages: list[dict[str, Any]], args: argparse.Namespace) -> str:
    import torch

    template_kwargs: dict[str, Any] = {}
    if getattr(args, "qwen_disable_thinking", False):
        template_kwargs["enable_thinking"] = False
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **template_kwargs,
    )
    inputs = inputs.to(tensor_device(model))
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.qwen_max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(new_tokens, skip_special_tokens=True)


def limit_score_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    limit = int(getattr(args, "limit_images", 0) or 0)
    if limit > 0:
        return rows[:limit]
    return rows


def qwen_vllm_messages(prompt: str, image: Image.Image, level1_dim: str) -> list[dict[str, Any]]:
    user_text = USER_PROMPT_TEMPLATE.format(
        prompt=prompt,
        level1_dim=level1_dim,
        format_checklist=DIM_TO_CHECKLIST[level1_dim],
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_pil", "image_pil": image},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def load_qwen_vllm_image(path: Path, max_side: int = 0) -> Image.Image:
    with Image.open(path) as img:
        image = img.convert("RGB")
    if max_side > 0 and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def ensure_qwen_vllm_tokenizer_patch(args: argparse.Namespace) -> Path | None:
    override = getattr(args, "qwen_vllm_tokenizer", "")
    if override:
        return Path(override)
    if args.qwen_judge_model != QWEN_JUDGE_MODEL:
        return None

    from huggingface_hub import snapshot_download

    src = Path(
        snapshot_download(
            args.qwen_judge_model,
            allow_patterns=["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"],
        )
    )
    config_path = src / "tokenizer_config.json"
    if not config_path.exists():
        return None

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("tokenizer_class") != "TokenizersBackend":
        return None

    dst = ROOT / "outputs" / "qwen_image_bench_tokenizer_patch"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "chat_template.jinja"):
        source = src / name
        if source.exists():
            shutil.copy2(source, dst / name)
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    (dst / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return dst


def load_qwen_vllm_judge(args: argparse.Namespace) -> tuple[Any, Any]:
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": args.qwen_judge_model,
        "trust_remote_code": True,
        "dtype": args.qwen_vllm_dtype,
        "tensor_parallel_size": args.qwen_vllm_tensor_parallel_size,
        "gpu_memory_utilization": args.qwen_vllm_gpu_memory_utilization,
        "limit_mm_per_prompt": {"image": 1},
        "mm_processor_cache_gb": args.qwen_vllm_mm_processor_cache_gb,
    }
    tokenizer_path = ensure_qwen_vllm_tokenizer_patch(args)
    if tokenizer_path is not None:
        print(f"[score-qwen-vllm] using tokenizer {tokenizer_path}")
        llm_kwargs["tokenizer"] = str(tokenizer_path)
    if args.qwen_vllm_quantization != "none":
        llm_kwargs["quantization"] = args.qwen_vllm_quantization
        if args.qwen_vllm_quantization == "bitsandbytes":
            llm_kwargs["load_format"] = "bitsandbytes"
    if args.qwen_vllm_max_model_len > 0:
        llm_kwargs["max_model_len"] = args.qwen_vllm_max_model_len
    if args.qwen_vllm_max_num_seqs > 0:
        llm_kwargs["max_num_seqs"] = args.qwen_vllm_max_num_seqs
    if args.qwen_vllm_max_num_batched_tokens > 0:
        llm_kwargs["max_num_batched_tokens"] = args.qwen_vllm_max_num_batched_tokens
    if args.qwen_vllm_enforce_eager:
        llm_kwargs["enforce_eager"] = True

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        max_tokens=args.qwen_max_new_tokens,
        temperature=0.0,
        repetition_penalty=1.05,
    )
    return llm, sampling_params


def qwen_vllm_chat_template_kwargs(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.qwen_vllm_disable_thinking:
        return {"enable_thinking": False}
    return None


def score_with_qwen(args: argparse.Namespace) -> None:
    set_hf_env()
    quiet_library_progress()
    out_dir = Path(args.out_dir)
    generation_rows = load_generation_rows(out_dir)
    raw_path = out_dir / "qwen_image_bench_raw.jsonl"
    scores_path = out_dir / "qwen_image_bench_scores.jsonl"
    if not args.resume:
        for path in (raw_path, scores_path):
            if path.exists():
                path.unlink()

    done_keys = set()
    if args.resume and scores_path.exists():
        for row in read_jsonl(scores_path):
            done_keys.add((row["model"], int(row["sample_idx"])))

    print(f"[score-qwen] loading {args.qwen_judge_model} ({'4-bit' if args.qwen_judge_4bit else 'bf16'})")
    load_start = time.perf_counter()
    processor, model = load_qwen_judge(args)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    from tqdm.auto import tqdm

    rows_to_score = [
        row for row in generation_rows if (row["model"], int(row["sample_idx"])) not in done_keys
    ]
    rows_to_score = limit_score_rows(rows_to_score, args)
    progress = tqdm(rows_to_score, desc="Qwen-Image-Bench", unit="image", dynamic_ncols=True)
    for gen in progress:
        image_path = Path(gen["output_path"])
        dim_raw_scores: dict[str, dict[str, Any] | None] = {}
        raw_outputs: dict[str, str] = {}
        parse_failures = 0
        start = time.perf_counter()
        for level1_dim in QWEN_L1_DIMS:
            text = generate_qwen_text(processor, model, qwen_messages(gen["prompt"], image_path, level1_dim), args)
            raw_outputs[level1_dim] = text
            parsed = extract_json_from_response(text)
            fixed = fix_score_json(parsed, level1_dim) if parsed is not None else None
            if fixed is None:
                parse_failures += 1
            dim_raw_scores[level1_dim] = fixed
        sync_cuda()
        eval_seconds = time.perf_counter() - start
        aggregate = aggregate_qwen_image_score(dim_raw_scores)
        raw_row = {
            "model": gen["model"],
            "model_label": gen["model_label"],
            "sample_idx": gen["sample_idx"],
            "base_prompt_idx": gen.get("base_prompt_idx", gen["sample_idx"]),
            "sample_variant": gen.get("sample_variant", 0),
            "prompt": gen["prompt"],
            "image_path": gen["output_path"],
            "raw_outputs": raw_outputs,
            "parsed_scores": dim_raw_scores,
            "parse_failures": parse_failures,
            "eval_seconds": round(eval_seconds, 4),
            "model_load_seconds": round(load_seconds, 4),
        }
        score_row = {
            "model": gen["model"],
            "model_label": gen["model_label"],
            "sample_idx": gen["sample_idx"],
            "base_prompt_idx": gen.get("base_prompt_idx", gen["sample_idx"]),
            "sample_variant": gen.get("sample_variant", 0),
            "prompt": gen["prompt"],
            "image_path": gen["output_path"],
            "qwen_level1": aggregate["level1"],
            "qwen_level2": aggregate["level2"],
            "qwen_level3": aggregate["level3"],
            "qwen_total": aggregate["total"],
            "parse_failures": parse_failures,
            "eval_seconds": round(eval_seconds, 4),
            "model_load_seconds": round(load_seconds, 4),
        }
        append_jsonl(raw_path, raw_row)
        append_jsonl(scores_path, score_row)
    cleanup_cuda(model, processor)


def score_with_qwen_vllm(args: argparse.Namespace) -> None:
    set_hf_env()
    quiet_library_progress()
    out_dir = Path(args.out_dir)
    generation_rows = load_generation_rows(out_dir)
    raw_path = out_dir / "qwen_image_bench_vllm_raw.jsonl"
    scores_path = out_dir / "qwen_image_bench_vllm_scores.jsonl"
    if not args.resume:
        for path in (raw_path, scores_path):
            if path.exists():
                path.unlink()

    done_keys = set()
    if args.resume and scores_path.exists():
        for row in read_jsonl(scores_path):
            done_keys.add((row["model"], int(row["sample_idx"])))

    rows_to_score = [
        row for row in generation_rows if (row["model"], int(row["sample_idx"])) not in done_keys
    ]
    rows_to_score = limit_score_rows(rows_to_score, args)
    if not rows_to_score:
        print("[score-qwen-vllm] no images to score")
        return

    print(
        "[score-qwen-vllm] loading {model} ({quant}, batch={batch})".format(
            model=args.qwen_judge_model,
            quant=args.qwen_vllm_quantization,
            batch=args.qwen_vllm_batch_size,
        )
    )
    load_start = time.perf_counter()
    llm, sampling_params = load_qwen_vllm_judge(args)
    sync_cuda()
    load_seconds = time.perf_counter() - load_start

    from tqdm.auto import tqdm

    batch_size = max(1, int(args.qwen_vllm_batch_size))
    chat_template_kwargs = qwen_vllm_chat_template_kwargs(args)
    progress = tqdm(
        range(0, len(rows_to_score), batch_size),
        desc="Qwen-Image-Bench-vLLM",
        unit="batch",
        dynamic_ncols=True,
    )
    for batch_start in progress:
        batch = rows_to_score[batch_start : batch_start + batch_size]
        if not batch:
            continue

        images_by_key = {
            (gen["model"], int(gen["sample_idx"])): load_qwen_vllm_image(
                Path(gen["output_path"]),
                max_side=args.qwen_vllm_max_image_side,
            )
            for gen in batch
        }
        raw_outputs_by_key: dict[tuple[str, int], dict[str, str]] = {
            (gen["model"], int(gen["sample_idx"])): {} for gen in batch
        }
        parsed_by_key: dict[tuple[str, int], dict[str, dict[str, Any] | None]] = {
            (gen["model"], int(gen["sample_idx"])): {} for gen in batch
        }
        parse_failures_by_key: dict[tuple[str, int], int] = defaultdict(int)
        eval_seconds_by_key: dict[tuple[str, int], float] = defaultdict(float)

        for level1_dim in QWEN_L1_DIMS:
            messages_batch = [
                qwen_vllm_messages(
                    gen["prompt"],
                    images_by_key[(gen["model"], int(gen["sample_idx"]))],
                    level1_dim,
                )
                for gen in batch
            ]
            start = time.perf_counter()
            outputs = llm.chat(
                messages_batch,
                sampling_params=sampling_params,
                use_tqdm=False,
                chat_template_content_format="openai",
                chat_template_kwargs=chat_template_kwargs,
            )
            sync_cuda()
            dim_seconds = time.perf_counter() - start
            per_image_seconds = dim_seconds / len(batch)

            for gen, output in zip(batch, outputs, strict=True):
                key = (gen["model"], int(gen["sample_idx"]))
                text = output.outputs[0].text if output.outputs else ""
                raw_outputs_by_key[key][level1_dim] = text
                parsed = extract_json_from_response(text)
                fixed = fix_score_json(parsed, level1_dim) if parsed is not None else None
                if fixed is None:
                    parse_failures_by_key[key] += 1
                parsed_by_key[key][level1_dim] = fixed
                eval_seconds_by_key[key] += per_image_seconds

        for gen in batch:
            key = (gen["model"], int(gen["sample_idx"]))
            dim_raw_scores = parsed_by_key[key]
            aggregate = aggregate_qwen_image_score(dim_raw_scores)
            raw_row = {
                "model": gen["model"],
                "model_label": gen["model_label"],
                "sample_idx": gen["sample_idx"],
                "base_prompt_idx": gen.get("base_prompt_idx", gen["sample_idx"]),
                "sample_variant": gen.get("sample_variant", 0),
                "prompt": gen["prompt"],
                "image_path": gen["output_path"],
                "raw_outputs": raw_outputs_by_key[key],
                "parsed_scores": dim_raw_scores,
                "parse_failures": parse_failures_by_key[key],
                "eval_seconds": round(eval_seconds_by_key[key], 4),
                "model_load_seconds": round(load_seconds, 4),
                "engine": "vllm",
                "vllm_batch_size": batch_size,
                "vllm_quantization": args.qwen_vllm_quantization,
            }
            score_row = {
                "model": gen["model"],
                "model_label": gen["model_label"],
                "sample_idx": gen["sample_idx"],
                "base_prompt_idx": gen.get("base_prompt_idx", gen["sample_idx"]),
                "sample_variant": gen.get("sample_variant", 0),
                "prompt": gen["prompt"],
                "image_path": gen["output_path"],
                "qwen_level1": aggregate["level1"],
                "qwen_level2": aggregate["level2"],
                "qwen_level3": aggregate["level3"],
                "qwen_total": aggregate["total"],
                "parse_failures": parse_failures_by_key[key],
                "eval_seconds": round(eval_seconds_by_key[key], 4),
                "model_load_seconds": round(load_seconds, 4),
                "engine": "vllm",
                "vllm_batch_size": batch_size,
                "vllm_quantization": args.qwen_vllm_quantization,
            }
            append_jsonl(raw_path, raw_row)
            append_jsonl(scores_path, score_row)

    cleanup_cuda(llm)


def extract_hps_mu(reward: Any) -> float:
    if isinstance(reward, (list, tuple)):
        reward = reward[0]
    if hasattr(reward, "detach"):
        reward = reward.detach().float().cpu()
    if hasattr(reward, "numel"):
        if reward.numel() == 1:
            return float(reward.item())
        return float(reward.flatten()[0].item())
    return float(reward)


def score_with_hps(args: argparse.Namespace) -> None:
    set_hf_env()
    out_dir = Path(args.out_dir)
    generation_rows = load_generation_rows(out_dir)
    scores_path = out_dir / "hpsv3_scores.jsonl"
    if not args.resume and scores_path.exists():
        scores_path.unlink()

    done_keys = set()
    if args.resume and scores_path.exists():
        for row in read_jsonl(scores_path):
            done_keys.add((row["model"], int(row["sample_idx"])))

    try:
        from hpsv3 import HPSv3RewardInferencer
    except ImportError as exc:
        raise SystemExit(
            "Missing hpsv3 package in this environment. Install it with:\n"
            "  /home/smahmud/anaconda3/bin/conda run -n nlp pip install git+https://github.com/MizzenAI/HPSv3.git\n"
            "Then rerun score-hps."
        ) from exc

    print("[score-hps] loading HPSv3")
    load_start = time.perf_counter()
    inferencer = HPSv3RewardInferencer(device=args.hps_device)
    load_seconds = time.perf_counter() - load_start

    rows_to_score = [
        row for row in generation_rows if (row["model"], int(row["sample_idx"])) not in done_keys
    ]
    from tqdm.auto import tqdm

    for batch_start in tqdm(range(0, len(rows_to_score), args.hps_batch_size), desc="HPSv3", unit="batch"):
        batch = rows_to_score[batch_start : batch_start + args.hps_batch_size]
        image_paths = [str(Path(row["output_path"]).resolve()) for row in batch]
        prompts = [row["prompt"] for row in batch]
        start = time.perf_counter()
        rewards = inferencer.reward(prompts, image_paths)
        eval_seconds = time.perf_counter() - start
        per_image_seconds = eval_seconds / len(batch)
        for gen, reward in zip(batch, rewards, strict=True):
            row = {
                "model": gen["model"],
                "model_label": gen["model_label"],
                "sample_idx": gen["sample_idx"],
                "base_prompt_idx": gen.get("base_prompt_idx", gen["sample_idx"]),
                "sample_variant": gen.get("sample_variant", 0),
                "prompt": gen["prompt"],
                "image_path": gen["output_path"],
                "hpsv3_mu": extract_hps_mu(reward),
                "eval_seconds": round(per_image_seconds, 4),
                "model_load_seconds": round(load_seconds, 4),
            }
            append_jsonl(scores_path, row)
    gc.collect()


def finite_scores(rows: list[dict[str, Any]], field: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        value = float(value)
        if math.isfinite(value):
            values.append(value)
    return values


def pearson(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"r": None, "p": None}
    from scipy.stats import pearsonr

    result = pearsonr(xs, ys)
    return {"r": float(result.statistic), "p": float(result.pvalue)}


def spearman(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"rho": None, "p": None}
    from scipy.stats import spearmanr

    result = spearmanr(xs, ys)
    return {"rho": float(result.statistic), "p": float(result.pvalue)}


def kendall(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"tau": None, "p": None}
    from scipy.stats import kendalltau

    result = kendalltau(xs, ys)
    return {"tau": float(result.statistic), "p": float(result.pvalue)}


def sign_delta(value: float, eps: float) -> int:
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": float(sum(values) / len(values)), "std": float(std)}


def empty_preference_stats() -> dict[str, Any]:
    return {
        "comparisons": 0,
        "wins": 0,
        "losses": 0,
        "ties": 0,
        "preference_score": None,
        "non_tie_win_rate": None,
        "rank": None,
    }


def correlation_output_suffix(qwen_scores_file: str) -> str:
    if qwen_scores_file == "qwen_image_bench_scores.jsonl":
        return ""
    stem = Path(qwen_scores_file).stem
    if stem.startswith("qwen_image_bench_") and stem.endswith("_scores"):
        stem = stem[len("qwen_image_bench_") : -len("_scores")]
    safe_stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return f"_{safe_stem}" if safe_stem else "_custom"


def suffixed_artifact_name(base_name: str, suffix: str) -> str:
    path = Path(base_name)
    return f"{path.stem}{suffix}{path.suffix}"


def compute_model_preference_rankings(pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
    judges = {
        "qwen": {"label": "Qwen-Image-Bench pairwise preference", "field": "qwen_pref"},
        "hpsv3": {"label": "HPSv3 pairwise preference", "field": "hps_pref"},
    }
    rankings: dict[str, Any] = {}
    for judge_name, judge in judges.items():
        model_stats = {model: empty_preference_stats() for model in MODEL_ORDER}
        pref_field = judge["field"]
        for row in pair_rows:
            left_model = row.get("left_model")
            right_model = row.get("right_model")
            if left_model == right_model or left_model not in model_stats or right_model not in model_stats:
                continue
            try:
                pref = int(row[pref_field])
            except (KeyError, TypeError, ValueError):
                continue
            if pref not in {-1, 0, 1}:
                continue

            left_stats = model_stats[left_model]
            right_stats = model_stats[right_model]
            left_stats["comparisons"] += 1
            right_stats["comparisons"] += 1
            if pref > 0:
                left_stats["wins"] += 1
                right_stats["losses"] += 1
            elif pref < 0:
                right_stats["wins"] += 1
                left_stats["losses"] += 1
            else:
                left_stats["ties"] += 1
                right_stats["ties"] += 1

        for stats in model_stats.values():
            comparisons = stats["comparisons"]
            non_tie = stats["wins"] + stats["losses"]
            if comparisons:
                stats["preference_score"] = float((stats["wins"] + 0.5 * stats["ties"]) / comparisons)
            if non_tie:
                stats["non_tie_win_rate"] = float(stats["wins"] / non_tie)

        ranked = [
            (model, stats)
            for model, stats in model_stats.items()
            if stats["preference_score"] is not None
        ]
        ranked.sort(
            key=lambda item: (
                -float(item[1]["preference_score"]),
                -float(item[1]["non_tie_win_rate"] if item[1]["non_tie_win_rate"] is not None else -1.0),
                -int(item[1]["wins"]),
                item[0],
            )
        )
        for rank, (_, stats) in enumerate(ranked, start=1):
            stats["rank"] = rank

        rankings[judge_name] = {"label": judge["label"], "models": model_stats}
    return rankings


def attach_preference_rankings(summary: dict[str, Any], pair_rows: list[dict[str, Any]]) -> None:
    rankings = compute_model_preference_rankings(pair_rows)
    summary["preference_rankings"] = rankings
    for model_slug in MODEL_ORDER:
        model_summary = summary.setdefault("models", {}).setdefault(
            model_slug,
            {"label": MODEL_LABELS[model_slug], "images": 0},
        )
        model_summary["qwen_preference"] = rankings["qwen"]["models"][model_slug]
        model_summary["hpsv3_preference"] = rankings["hpsv3"]["models"][model_slug]


def correlate(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    generation_rows = load_generation_rows(out_dir)
    qwen_scores_file = getattr(args, "qwen_scores_file", "qwen_image_bench_scores.jsonl")
    output_suffix = correlation_output_suffix(qwen_scores_file)
    image_scores_name = suffixed_artifact_name("judge_image_scores.jsonl", output_suffix)
    pairwise_name = suffixed_artifact_name("pairwise_preferences.jsonl", output_suffix)
    summary_json_name = suffixed_artifact_name("correlation_summary.json", output_suffix)
    summary_md_name = suffixed_artifact_name("correlation_summary.md", output_suffix)
    qwen_rows = read_jsonl(out_dir / qwen_scores_file)
    hps_rows = read_jsonl(out_dir / "hpsv3_scores.jsonl")

    qwen_by_key = {(row["model"], int(row["sample_idx"])): row for row in qwen_rows}
    hps_by_key = {(row["model"], int(row["sample_idx"])): row for row in hps_rows}

    image_rows = []
    for gen in generation_rows:
        key = (gen["model"], int(gen["sample_idx"]))
        qwen = qwen_by_key.get(key)
        hps = hps_by_key.get(key)
        if not qwen or not hps or qwen.get("qwen_total") is None:
            continue
        image_rows.append(
            {
                "model": gen["model"],
                "model_label": gen["model_label"],
                "sample_idx": int(gen["sample_idx"]),
                "base_prompt_idx": int(gen.get("base_prompt_idx", gen["sample_idx"])),
                "prompt": gen["prompt"],
                "image_path": gen["output_path"],
                "qwen_total": float(qwen["qwen_total"]),
                "hpsv3_mu": float(hps["hpsv3_mu"]),
            }
        )
    write_jsonl(out_dir / image_scores_name, image_rows)

    xs = [row["qwen_total"] for row in image_rows]
    ys = [row["hpsv3_mu"] for row in image_rows]

    by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in image_rows:
        by_prompt[row["base_prompt_idx"]].append(row)
        by_model[row["model"]].append(row)

    pair_rows = []
    prompt_spearman = []
    prompt_kendall = []
    for prompt_idx, rows in sorted(by_prompt.items()):
        if len(rows) >= 2:
            p_x = [row["qwen_total"] for row in rows]
            p_y = [row["hpsv3_mu"] for row in rows]
            sp = spearman(p_x, p_y)
            kd = kendall(p_x, p_y)
            if sp["rho"] is not None:
                prompt_spearman.append(sp["rho"])
            if kd["tau"] is not None:
                prompt_kendall.append(kd["tau"])

        for left, right in combinations(sorted(rows, key=lambda row: row["model"]), 2):
            qwen_delta = left["qwen_total"] - right["qwen_total"]
            hps_delta = left["hpsv3_mu"] - right["hpsv3_mu"]
            qwen_pref = sign_delta(qwen_delta, args.qwen_tie_eps)
            hps_pref = sign_delta(hps_delta, args.hps_tie_eps)
            pair_rows.append(
                {
                    "base_prompt_idx": prompt_idx,
                    "prompt": left["prompt"],
                    "left_model": left["model"],
                    "right_model": right["model"],
                    "left_image_path": left["image_path"],
                    "right_image_path": right["image_path"],
                    "left_qwen_total": left["qwen_total"],
                    "right_qwen_total": right["qwen_total"],
                    "left_hpsv3_mu": left["hpsv3_mu"],
                    "right_hpsv3_mu": right["hpsv3_mu"],
                    "qwen_delta": qwen_delta,
                    "hps_delta": hps_delta,
                    "qwen_pref": qwen_pref,
                    "hps_pref": hps_pref,
                    "agreement": qwen_pref == hps_pref,
                    "non_tie_agreement": qwen_pref != 0 and hps_pref != 0 and qwen_pref == hps_pref,
                    "has_tie": qwen_pref == 0 or hps_pref == 0,
                }
            )
    write_jsonl(out_dir / pairwise_name, pair_rows)

    non_tie_pairs = [row for row in pair_rows if row["qwen_pref"] != 0 and row["hps_pref"] != 0]
    summary = {
        "qwen_scores_file": qwen_scores_file,
        "output_suffix": output_suffix,
        "image_scores_file": image_scores_name,
        "pairwise_preferences_file": pairwise_name,
        "num_images": len(image_rows),
        "num_pairs": len(pair_rows),
        "image_level": {
            "pearson": pearson(xs, ys),
            "spearman": spearman(xs, ys),
        },
        "pairwise": {
            "agreement_rate_all": (
                sum(1 for row in pair_rows if row["agreement"]) / len(pair_rows) if pair_rows else None
            ),
            "agreement_rate_non_tie": (
                sum(1 for row in non_tie_pairs if row["non_tie_agreement"]) / len(non_tie_pairs)
                if non_tie_pairs
                else None
            ),
            "non_tie_pairs": len(non_tie_pairs),
            "qwen_ties": sum(1 for row in pair_rows if row["qwen_pref"] == 0),
            "hps_ties": sum(1 for row in pair_rows if row["hps_pref"] == 0),
            "any_tie": sum(1 for row in pair_rows if row["has_tie"]),
        },
        "prompt_level": {
            "mean_spearman": sum(prompt_spearman) / len(prompt_spearman) if prompt_spearman else None,
            "mean_kendall": sum(prompt_kendall) / len(prompt_kendall) if prompt_kendall else None,
            "valid_spearman_prompts": len(prompt_spearman),
            "valid_kendall_prompts": len(prompt_kendall),
        },
        "models": {},
    }

    for model_slug in MODEL_ORDER:
        rows = by_model.get(model_slug, [])
        summary["models"][model_slug] = {
            "label": MODEL_LABELS[model_slug],
            "images": len(rows),
            "qwen_total": mean_std([row["qwen_total"] for row in rows]),
            "hpsv3_mu": mean_std([row["hpsv3_mu"] for row in rows]),
        }

    attach_preference_rankings(summary, pair_rows)
    (out_dir / summary_json_name).write_text(jdump(summary) + "\n", encoding="utf-8")
    write_correlation_markdown(out_dir / summary_md_name, summary)
    print(jdump(summary))
    return summary


def fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def fmt_rank(value: Any) -> str:
    if value is None:
        return "N/A"
    return str(int(value))


def fmt_wlt(stats: dict[str, Any]) -> str:
    return f"{stats.get('wins', 0)}/{stats.get('losses', 0)}/{stats.get('ties', 0)}"


def write_correlation_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# MONET Judge Correlation Summary",
        "",
        f"- Qwen score file: `{summary.get('qwen_scores_file', 'qwen_image_bench_scores.jsonl')}`",
        f"- Images scored: `{summary['num_images']}`",
        f"- Same-prompt pairs: `{summary['num_pairs']}`",
        f"- Image-level Pearson r: `{fmt_metric(summary['image_level']['pearson']['r'])}`",
        f"- Image-level Spearman rho: `{fmt_metric(summary['image_level']['spearman']['rho'])}`",
        f"- Pairwise agreement, all pairs: `{fmt_metric(summary['pairwise']['agreement_rate_all'])}`",
        f"- Pairwise agreement, non-tie pairs: `{fmt_metric(summary['pairwise']['agreement_rate_non_tie'])}`",
        f"- Mean prompt Spearman: `{fmt_metric(summary['prompt_level']['mean_spearman'])}`",
        f"- Mean prompt Kendall: `{fmt_metric(summary['prompt_level']['mean_kendall'])}`",
        "",
        "## Model Judge Scores",
        "",
        "| Model | Images | Qwen judge mean | Qwen judge std | HPSv3 mean | HPSv3 std |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model_slug in MODEL_ORDER:
        model = summary["models"].get(model_slug)
        if not model:
            continue
        lines.append(
            "| {label} | {images} | {qmean} | {qstd} | {hmean} | {hstd} |".format(
                label=model["label"],
                images=model["images"],
                qmean=fmt_metric(model["qwen_total"]["mean"]),
                qstd=fmt_metric(model["qwen_total"]["std"]),
                hmean=fmt_metric(model["hpsv3_mu"]["mean"]),
                hstd=fmt_metric(model["hpsv3_mu"]["std"]),
            )
        )

    lines.extend(
        [
            "",
            "## Model Preference Rankings",
            "",
            "Preference score is `(wins + 0.5 * ties) / comparisons` over same-prompt cross-model pairs.",
            "",
            "| Model | Qwen rank | Qwen pref score | Qwen W/L/T | HPSv3 rank | HPSv3 pref score | HPSv3 W/L/T | Cross-model comps |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model_slug in MODEL_ORDER:
        model = summary["models"].get(model_slug)
        if not model:
            continue
        qpref = model.get("qwen_preference") or empty_preference_stats()
        hpref = model.get("hpsv3_preference") or empty_preference_stats()
        comparisons = max(int(qpref.get("comparisons", 0)), int(hpref.get("comparisons", 0)))
        lines.append(
            "| {label} | {qrank} | {qscore} | {qwlt} | {hrank} | {hscore} | {hwlt} | {comparisons} |".format(
                label=model["label"],
                qrank=fmt_rank(qpref.get("rank")),
                qscore=fmt_metric(qpref.get("preference_score")),
                qwlt=fmt_wlt(qpref),
                hrank=fmt_rank(hpref.get("rank")),
                hscore=fmt_metric(hpref.get("preference_score")),
                hwlt=fmt_wlt(hpref),
                comparisons=comparisons,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def judge_runtime_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "images": 0,
            "eval_seconds_total": None,
            "eval_seconds_mean": None,
            "eval_seconds_std": None,
            "model_load_seconds": None,
        }
    rows = read_jsonl(path)
    eval_seconds = [
        float(row["eval_seconds"])
        for row in rows
        if row.get("eval_seconds") is not None
    ]
    load_seconds = next(
        (float(row["model_load_seconds"]) for row in rows if row.get("model_load_seconds") is not None),
        None,
    )
    stats = mean_std(eval_seconds)
    return {
        "images": len(rows),
        "eval_seconds_total": round(sum(eval_seconds), 4) if eval_seconds else None,
        "eval_seconds_mean": round(stats["mean"], 4) if stats["mean"] is not None else None,
        "eval_seconds_std": round(stats["std"], 4) if stats["std"] is not None else None,
        "model_load_seconds": round(load_seconds, 4) if load_seconds is not None else None,
    }


def verify(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    counts = {
        "prompts": count_jsonl(out_dir / "prompts.jsonl"),
        "generation_rows": count_jsonl(out_dir / "generation_times.jsonl"),
        "png_files": len(list((out_dir / "generations").glob("*/*.png"))) if (out_dir / "generations").exists() else 0,
        "qwen_scores": count_jsonl(out_dir / "qwen_image_bench_scores.jsonl"),
        "qwen_vllm_scores": count_jsonl(out_dir / "qwen_image_bench_vllm_scores.jsonl"),
        "hps_scores": count_jsonl(out_dir / "hpsv3_scores.jsonl"),
        "judge_image_scores": count_jsonl(out_dir / "judge_image_scores.jsonl"),
        "judge_image_scores_vllm": count_jsonl(out_dir / "judge_image_scores_vllm.jsonl"),
        "pairwise_preferences": count_jsonl(out_dir / "pairwise_preferences.jsonl"),
        "pairwise_preferences_vllm": count_jsonl(out_dir / "pairwise_preferences_vllm.jsonl"),
    }
    print("# Artifact Counts")
    print(jdump(counts))
    runtime = {
        "qwen_transformers": judge_runtime_summary(out_dir / "qwen_image_bench_scores.jsonl"),
        "qwen_vllm": judge_runtime_summary(out_dir / "qwen_image_bench_vllm_scores.jsonl"),
        "hpsv3": judge_runtime_summary(out_dir / "hpsv3_scores.jsonl"),
    }
    print("# Judge Runtime")
    print(jdump(runtime))

    summary_json_paths = sorted(out_dir.glob("correlation_summary*.json"))
    if summary_json_paths:
        for summary_json_path in summary_json_paths:
            summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
            output_suffix = summary.get("output_suffix", "")
            pairwise_name = summary.get(
                "pairwise_preferences_file",
                suffixed_artifact_name("pairwise_preferences.jsonl", output_suffix),
            )
            pairwise_path = out_dir / pairwise_name
            if "preference_rankings" not in summary and pairwise_path.exists():
                attach_preference_rankings(summary, read_jsonl(pairwise_path))
                summary_json_path.write_text(jdump(summary) + "\n", encoding="utf-8")
            summary_path = out_dir / suffixed_artifact_name("correlation_summary.md", output_suffix)
            write_correlation_markdown(summary_path, summary)
            print(summary_path.read_text(encoding="utf-8"))
    elif (counts["qwen_scores"] or counts["qwen_vllm_scores"]) and counts["hps_scores"]:
        print("[verify] correlation summary is missing. Run correlate or correlate-vllm before verify.")


def run_all(args: argparse.Namespace) -> None:
    sample_monet_prompts(args)
    run_generate(args)
    score_with_qwen(args)
    score_with_hps(args)
    correlate(args)
    verify(args)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--qwen-batch-size", type=int, default=2)
    parser.add_argument("--hidream-batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="step", required=True)

    prepare = subparsers.add_parser("prepare")
    add_common_args(prepare)
    prepare.add_argument("--min-scan-rows", type=int, default=20000)
    prepare.add_argument("--max-scan-rows", type=int, default=200000)
    prepare.add_argument("--per-stratum-reservoir", type=int, default=8)
    prepare.add_argument("--min-least-dimension", type=int, default=512)
    prepare.add_argument("--min-aesthetic", type=float, default=5.0)
    prepare.add_argument("--max-nsfw", type=float, default=0.2)
    prepare.add_argument("--max-watermark", type=float, default=0.5)

    generate = subparsers.add_parser("generate")
    add_common_args(generate)

    generate_model = subparsers.add_parser("generate-model")
    add_common_args(generate_model)
    generate_model.add_argument("model", choices=MODEL_ORDER)

    qwen = subparsers.add_parser("score-qwen")
    add_common_args(qwen)
    qwen.add_argument("--qwen-judge-model", default=QWEN_JUDGE_MODEL)
    qwen.add_argument("--qwen-max-new-tokens", type=int, default=4096)
    qwen.add_argument("--qwen-judge-4bit", dest="qwen_judge_4bit", action="store_true", default=True)
    qwen.add_argument("--qwen-judge-bf16", dest="qwen_judge_4bit", action="store_false")
    qwen.add_argument("--qwen-disable-thinking", action="store_true")
    qwen.add_argument("--limit-images", type=int, default=0)

    qwen_vllm = subparsers.add_parser("score-qwen-vllm")
    add_common_args(qwen_vllm)
    qwen_vllm.add_argument("--qwen-judge-model", default=QWEN_JUDGE_MODEL)
    qwen_vllm.add_argument("--qwen-max-new-tokens", type=int, default=4096)
    qwen_vllm.add_argument("--limit-images", type=int, default=0)
    qwen_vllm.add_argument("--qwen-vllm-batch-size", type=int, default=4)
    qwen_vllm.add_argument("--qwen-vllm-quantization", choices=["bitsandbytes", "none"], default="bitsandbytes")
    qwen_vllm.add_argument("--qwen-vllm-dtype", choices=["auto", "bfloat16", "float16", "half"], default="bfloat16")
    qwen_vllm.add_argument("--qwen-vllm-tensor-parallel-size", type=int, default=1)
    qwen_vllm.add_argument("--qwen-vllm-gpu-memory-utilization", type=float, default=0.9)
    qwen_vllm.add_argument("--qwen-vllm-max-model-len", type=int, default=0)
    qwen_vllm.add_argument("--qwen-vllm-max-num-seqs", type=int, default=0)
    qwen_vllm.add_argument("--qwen-vllm-max-num-batched-tokens", type=int, default=0)
    qwen_vllm.add_argument("--qwen-vllm-mm-processor-cache-gb", type=float, default=2.0)
    qwen_vllm.add_argument("--qwen-vllm-max-image-side", type=int, default=0)
    qwen_vllm.add_argument("--qwen-vllm-enforce-eager", action="store_true")
    qwen_vllm.add_argument("--qwen-vllm-disable-thinking", action="store_true")
    qwen_vllm.add_argument("--qwen-vllm-tokenizer", default="")

    hps = subparsers.add_parser("score-hps")
    add_common_args(hps)
    hps.add_argument("--hps-device", default="cuda")
    hps.add_argument("--hps-batch-size", type=int, default=8)

    corr = subparsers.add_parser("correlate")
    add_common_args(corr)
    corr.add_argument("--qwen-scores-file", default="qwen_image_bench_scores.jsonl")
    corr.add_argument("--qwen-tie-eps", type=float, default=1e-6)
    corr.add_argument("--hps-tie-eps", type=float, default=1e-6)

    verify_parser = subparsers.add_parser("verify")
    add_common_args(verify_parser)

    all_parser = subparsers.add_parser("all")
    add_common_args(all_parser)
    all_parser.add_argument("--min-scan-rows", type=int, default=20000)
    all_parser.add_argument("--max-scan-rows", type=int, default=200000)
    all_parser.add_argument("--per-stratum-reservoir", type=int, default=8)
    all_parser.add_argument("--min-least-dimension", type=int, default=512)
    all_parser.add_argument("--min-aesthetic", type=float, default=5.0)
    all_parser.add_argument("--max-nsfw", type=float, default=0.2)
    all_parser.add_argument("--max-watermark", type=float, default=0.5)
    all_parser.add_argument("--qwen-judge-model", default=QWEN_JUDGE_MODEL)
    all_parser.add_argument("--qwen-max-new-tokens", type=int, default=4096)
    all_parser.add_argument("--qwen-judge-4bit", dest="qwen_judge_4bit", action="store_true", default=True)
    all_parser.add_argument("--qwen-judge-bf16", dest="qwen_judge_4bit", action="store_false")
    all_parser.add_argument("--qwen-disable-thinking", action="store_true")
    all_parser.add_argument("--limit-images", type=int, default=0)
    all_parser.add_argument("--qwen-scores-file", default="qwen_image_bench_scores.jsonl")
    all_parser.add_argument("--hps-device", default="cuda")
    all_parser.add_argument("--hps-batch-size", type=int, default=8)
    all_parser.add_argument("--qwen-tie-eps", type=float, default=1e-6)
    all_parser.add_argument("--hps-tie-eps", type=float, default=1e-6)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_hf_env()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.step == "prepare":
        sample_monet_prompts(args)
    elif args.step == "generate":
        run_generate(args)
    elif args.step == "generate-model":
        run_generate(args, one_model=args.model)
    elif args.step == "score-qwen":
        score_with_qwen(args)
    elif args.step == "score-qwen-vllm":
        score_with_qwen_vllm(args)
    elif args.step == "score-hps":
        score_with_hps(args)
    elif args.step == "correlate":
        correlate(args)
    elif args.step == "verify":
        verify(args)
    elif args.step == "all":
        run_all(args)
    else:
        raise SystemExit(f"Unknown step: {args.step}")


if __name__ == "__main__":
    main()
