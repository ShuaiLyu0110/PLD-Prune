"""Standalone VQA loader for InternVL3.5 with VE-stage pruning.

Mirrors ``qwen/eval/model_vqa_loader_qwen3.py`` in structure but uses the
InternVL chat API. Reads ``llava_*.jsonl``-style question files (one JSON
object per line with ``question_id``, ``image``, ``text``) and writes
``answers.jsonl`` in LLaVA's conventional format.

VE-stage pruning is configured via CLI flags and applied inside
``.chat()`` -> ``.generate()`` by :func:`internvl3_5.model.install_pruning`.
When ``--image-token-ratio 1.0`` (default) the model runs identically to
stock InternVL3.5.
"""
import argparse
import json
import math
import os
from typing import List, Set, Tuple

# 0) Pin the visible GPU before importing torch (matches Qwen3-VL loader).
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--gpu", type=int, default=None, help="Physical GPU id, e.g. 4")
_pre_args, _ = _pre_parser.parse_known_args()
if _pre_args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_pre_args.gpu)

import shortuuid
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm

from internvl3_5.model.internvl3_5_custom import load_internvl35_x
from llava.eval.efficiency_utils import EfficiencyMeter

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --- dynamic tiling preprocessing (matches lmms-eval internvl3.py) -----------

def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: Set[Tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> Tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio: Tuple[int, int] = (1, 1)
    area = width * height
    for ratio in target_ratios:
        tgt = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - tgt)
        if diff < best_ratio_diff:
            best_ratio_diff = diff
            best_ratio = ratio
        elif diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> List[Image.Image]:
    orig_w, orig_h = image.size
    aspect = orig_w / orig_h
    ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    }
    target_ratio = _find_closest_aspect_ratio(aspect, ratios, orig_w, orig_h, image_size)
    tgt_w = image_size * target_ratio[0]
    tgt_h = image_size * target_ratio[1]
    blocks = target_ratio[0] * target_ratio[1]

    resized = image.resize((tgt_w, tgt_h))
    tiles: List[Image.Image] = []
    cols = tgt_w // image_size
    for i in range(blocks):
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        tiles.append(resized.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def _build_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_image(image_path: str, input_size: int = 448, max_num: int = 12) -> torch.Tensor:
    transform = _build_transform(input_size)
    image = Image.open(image_path).convert("RGB")
    tiles = _dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(t) for t in tiles])


# --- chunking helpers (LLaVA convention) ------------------------------------

def _split_list(lst, n):
    size = math.ceil(len(lst) / n)
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def _get_chunk(lst, n, k):
    return _split_list(lst, n)[k]


def _model_name(model_path: str) -> str:
    model_path = model_path.strip("/")
    parts = model_path.split("/")
    if parts[-1].startswith("checkpoint-"):
        return parts[-2] + "_" + parts[-1]
    return parts[-1]


# --- main --------------------------------------------------------------------

def eval_model(args):
    if torch.cuda.is_available():
        print(f"[INFO] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        print(f"[INFO] torch sees {torch.cuda.device_count()} GPU(s)")
        print(f"[INFO] cuda:0 => {torch.cuda.get_device_name(0)}")
        torch.cuda.set_device(0)

    model_path = os.path.expanduser(args.model_path)
    model_name = _model_name(model_path)

    if args.datasets:
        datasets = []
        for spec in args.datasets:
            parts = spec.split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"--datasets spec must be name:qfile:imgfolder, got: {spec!r}")
            datasets.append(tuple(parts))
    else:
        datasets = [("default", args.question_file, args.image_folder)]

    base_answers_file = os.path.expanduser(args.answers_file)

    saliency_layer_global = None if args.saliency_layer_global < 0 else args.saliency_layer_global
    model, tokenizer = load_internvl35_x(
        model_path,
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        use_flash_attn=args.use_flash_attn,
        local_files_only=args.local_files_only,
        image_token_ratio=args.image_token_ratio,
        global_scoring=args.global_scoring,
        global_only=args.global_only,
        window_size=args.window_size,
        saliency_layer_local=args.saliency_layer_local,
        saliency_layer_global=saliency_layer_global,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # In-LLM Stage-2 (layer_list / image_token_ratio_list) and Stage-1
    # (stage1_layer_x/y/K/n_merge). Values are Python literals parsed from
    # the CLI (e.g. "[15]" -> [15]).
    layer_list = eval(args.layer_list) if args.layer_list else None
    ratio_list = eval(args.image_token_ratio_list) if args.image_token_ratio_list else None
    model.set_llm_pruning(
        layer_list=layer_list,
        image_token_ratio_list=ratio_list,
        stage1_layer_x=args.stage1_layer_x,
        stage1_layer_y=args.stage1_layer_y,
        stage1_K=args.stage1_K,
        stage1_n_merge=args.stage1_n_merge,
    )

    gen_config = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature if args.temperature > 0 else None,
        top_p=args.top_p,
        num_beams=args.num_beams,
    )
    gen_config = {k: v for k, v in gen_config.items() if v is not None}

    combined_meter = EfficiencyMeter() if (args.measure_efficiency and len(datasets) > 1) else None

    for ds_name, ds_qfile, ds_imgfolder in datasets:
        questions = [json.loads(q) for q in open(os.path.expanduser(ds_qfile), "r")]
        questions = _get_chunk(questions, args.num_chunks, args.chunk_idx)

        if len(datasets) > 1:
            stem, ext = os.path.splitext(base_answers_file)
            ds_answers_file = f"{stem}.{ds_name}{ext or '.jsonl'}"
        else:
            ds_answers_file = base_answers_file
        os.makedirs(os.path.dirname(ds_answers_file) or ".", exist_ok=True)
        ans_file = open(ds_answers_file, "w", encoding="utf-8")

        meter = EfficiencyMeter() if args.measure_efficiency else None

        for line in tqdm(questions, desc=ds_name):
            cur_prompt = line["text"]
            image_path = os.path.join(ds_imgfolder, line["image"])
            idx = line["question_id"]

            pixel_values = load_image(image_path, input_size=448, max_num=args.max_num).to(
                torch.bfloat16
            ).to(device)

            # InternVL chat API expects "<image>\n<question>"; num_patches_list
            # tells it how many <IMG_CONTEXT> tokens per <image> tag.
            question = "<image>\n" + cur_prompt
            num_patches_list = [pixel_values.shape[0]]

            if meter is not None:
                def _prefill():
                    return None  # generate() handles both prefill+decode; skip separate measure

                def _gen():
                    return model.chat(
                        tokenizer,
                        pixel_values,
                        question,
                        gen_config,
                        num_patches_list=num_patches_list,
                        history=None,
                        return_history=False,
                    )
                rec = meter.measure_one(_prefill, _gen, input_tokens=None)
                response = rec.generated_text if hasattr(rec, "generated_text") else _gen()
            else:
                response = model.chat(
                    tokenizer,
                    pixel_values,
                    question,
                    gen_config,
                    num_patches_list=num_patches_list,
                    history=None,
                    return_history=False,
                )

            output_text = response.strip() if isinstance(response, str) else str(response).strip()

            ans_id = shortuuid.uuid()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": idx,
                        "prompt": cur_prompt,
                        "text": output_text,
                        "answer_id": ans_id,
                        "model_id": model_name,
                        "metadata": {},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            ans_file.flush()

        ans_file.close()

        if meter is not None:
            print(f"\n[efficiency] === Dataset: {ds_name} ===")
            meter.pretty_print(drop_warmup=1)
            if combined_meter is not None:
                combined_meter.records.extend(
                    meter.records[1:] if len(meter.records) > 1 else meter.records
                )

    if combined_meter is not None:
        print(f"\n[efficiency] === Combined across {len(datasets)} datasets ===")
        combined_meter.pretty_print(drop_warmup=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=None, help="Physical GPU id, e.g. 4")
    parser.add_argument("--model-path", type=str, default="/mnt/hpfs-new/ls/InternVL3_5-8B")
    parser.add_argument("--image-folder", type=str, default="./playground/data/eval/textvqa/train_images")
    parser.add_argument("--question-file", type=str,
                        default="./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl")
    parser.add_argument("--answers-file", type=str,
                        default="./playground/data/eval/textvqa/answers/InternVL3_5-8B.jsonl")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max-num", type=int, default=12,
                        help="max_dynamic_patch for InternVL dynamic tiling (thumbnail adds +1)")
    parser.add_argument("--use_flash_attn", action="store_true", default=True)
    parser.add_argument("--no-flash-attn", dest="use_flash_attn", action="store_false")
    parser.add_argument("--local_files_only", action="store_true", default=True)

    # ---- VE-stage pruning ----
    parser.add_argument("--image-token-ratio", type=float, default=1.0,
                        help="Fraction of post-PS visual tokens to keep (1.0 = no pruning)")
    parser.add_argument("--global_scoring", type=str, default="feat",
                        choices=["spatial", "feat"],
                        help="VE-stage global scoring: 'feat' (D(F) coverage gap) or 'spatial'")
    parser.add_argument("--global_only", action="store_true",
                        help="Skip the local window scan; give the full budget to global scoring")
    parser.add_argument("--window_size", type=int, default=4)
    parser.add_argument("--saliency_layer_local", type=int, default=8,
                        help="InternViT layer for local (shallow) saliency (0-based)")
    parser.add_argument("--saliency_layer_global", type=int, default=-1,
                        help="InternViT layer for global (deep) saliency; -1 = last layer")

    # ---- in-LLM Stage-2 (layer_list / ratio_list) ----
    parser.add_argument("--layer-list", type=str, default=None,
                        help="1-based decoder layers for in-LLM Stage-2 pruning, e.g. '[15]' "
                             "(InternVL3.5-8B has 36 Qwen3 layers, so range is 1..36)")
    parser.add_argument("--image-token-ratio-list", type=str, default=None,
                        help="Per-layer keep ratio aligned with --layer-list, e.g. '[0.5]'")

    # ---- in-LLM Stage-1 (anchor + bypass-merge) ----
    parser.add_argument("--stage1_layer_x", type=int, default=None,
                        help="Stage-1 compress layer x (1-based); requires --stage1_layer_y")
    parser.add_argument("--stage1_layer_y", type=int, default=None,
                        help="Stage-1 restore layer y; restored at end of layer y-1")
    parser.add_argument("--stage1_K", type=int, default=None, help="Stage-1 anchor count K")
    parser.add_argument("--stage1_n_merge", type=int, default=None,
                        help="Stage-1 merged-token count for the bypass set")

    parser.add_argument("--measure_efficiency", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Optional multi-dataset list: 'name:question_file:image_folder'")

    args = parser.parse_args()
    eval_model(args)
