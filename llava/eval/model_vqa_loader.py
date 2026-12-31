import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from llava.eval.efficiency_utils import EfficiencyMeter
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
from PIL import Image
import math

import os.path
from torch.nn import functional as F
import numpy as np
import sys
import ast

def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image_pil = Image.open(os.path.join(self.image_folder, image_file))
        image_tensor, images_pil = process_images([image_pil.convert('RGB')], self.image_processor, self.model_config)
        image_tensor = image_tensor[0]
        images_pil = images_pil[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, image_pil.size, images_pil
    def __len__(self):
        return len(self.questions)

# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    return data_loader

def collate_fn(batch):
    input_ids, image_tensors, image_sizes, image_pil = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    image_tensors = torch.stack(image_tensors, dim=0)
    return input_ids, image_tensors, image_sizes, image_pil


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    if args.layer_list is not None and eval(args.layer_list) is not None:
        llm_pruning = True  # whether to use middle layer pruning at LLM stage
    else:
        llm_pruning = False

    selected_indices = []

    # Build the dataset list. Either explicit --datasets (one or more
    # "name:question_file:image_folder" specs) or the legacy single-dataset
    # path (--question-file / --image-folder, name = "default").
    if args.datasets:
        datasets = []
        for spec in args.datasets:
            parts = spec.split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"--datasets spec must be name:qfile:imgfolder, got: {spec!r}")
            datasets.append(tuple(parts))
    else:
        datasets = [("default", args.question_file, args.image_folder)]

    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path,
                                                                           args.model_base,
                                                                           model_name,
                                                                           llm_pruning,
                                                                           use_flash_attn=False,
                                                                           visual_token_num=args.visual_token_num,
                                                                           selected_indices=selected_indices,
                                                                           use_spatial_anchor=args.use_spatial_anchor,
                                                                           locality_radius=args.locality_radius,
                                                                           use_prompt_aware=args.use_prompt_aware,
                                                                           prompt_aware_core_ratio=args.prompt_aware_core_ratio,
                                                                           global_scoring=args.global_scoring,
                                                                           global_only=args.global_only,
                                                                           use_siglip_relevance=args.use_siglip_relevance,
                                                                           siglip_model_path=args.siglip_model,
                                                                           siglip_weight=args.siglip_weight,
                                                                           )

    model_class_name = type(model).__name__
    if model_class_name == "LlavaLlamaForCausalLM_X":
        model.model.layer_list = eval(args.layer_list)
        model.model.image_token_list = eval(args.image_token_list)
        model.model.image_token_list.insert(0, args.visual_token_num)
        # model.model.set_profile(True, path="logs/llava_next_pope.jsonl", backward_gamma=2.0)

        # Stage 1 (Anchor + Bypass-Merge, in-LLM compression).
        if args.stage1_layer_x is not None and args.stage1_layer_y is not None:
            assert args.stage1_K is not None and args.stage1_n_merge is not None, \
                "--stage1_K and --stage1_n_merge are required when stage1 is enabled"
            model.model.stage1_layer_x = int(args.stage1_layer_x)
            model.model.stage1_layer_y = int(args.stage1_layer_y)
            model.model.stage1_K = int(args.stage1_K)
            model.model.stage1_n_merge = int(args.stage1_n_merge)
            assert args.stage1_restore_order in ("zero", "first"), \
                "--stage1_restore_order must be 'zero' or 'first'"
            model.model.stage1_restore_order = args.stage1_restore_order
            assert model.model.stage1_layer_y > model.model.stage1_layer_x + 1, \
                "stage1_layer_y must be greater than stage1_layer_x + 1"
            assert all(l >= model.model.stage1_layer_y for l in model.model.layer_list), \
                "All --layer_list entries (Stage 2) must be >= --stage1_layer_y"


    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    base_answers_file = os.path.expanduser(args.answers_file)
    combined_meter = EfficiencyMeter() if (args.measure_efficiency and len(datasets) > 1) else None

    for ds_name, ds_qfile, ds_imgfolder in datasets:
        questions = [json.loads(q) for q in open(os.path.expanduser(ds_qfile), "r")]
        questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

        # One answers file per dataset when multi; otherwise keep the original path.
        if len(datasets) > 1:
            stem, ext = os.path.splitext(base_answers_file)
            ds_answers_file = f"{stem}.{ds_name}{ext or '.jsonl'}"
        else:
            ds_answers_file = base_answers_file
        os.makedirs(os.path.dirname(ds_answers_file) or ".", exist_ok=True)
        ans_file = open(ds_answers_file, "w")

        data_loader = create_data_loader(questions, ds_imgfolder, tokenizer, image_processor, model.config)
        meter = EfficiencyMeter() if args.measure_efficiency else None

        for (input_ids, image_tensor, image_sizes, images_pil), line in tqdm(zip(data_loader, questions), total=len(questions), desc=ds_name):
            cur_prompt = line["text"]
            idx = line["question_id"]
            input_ids = input_ids.to(device='cuda', non_blocking=True)
            image_tensor_cuda = image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True)

            if meter is not None:
                # Pure prefill via direct forward; total via generate. The prefill
                # KV is freed before generate so generate's peak-mem window is
                # clean. Both invocations re-run the vision encoder once (matches
                # generate's first-step behavior).
                def _prefill():
                    return model(
                        input_ids=input_ids,
                        images=image_tensor_cuda,
                        image_sizes=image_sizes,
                        use_cache=True,
                        return_dict=True,
                    )

                def _gen():
                    return model.generate(
                        input_ids,
                        images=image_tensor_cuda,
                        image_sizes=image_sizes,
                        do_sample=True if args.temperature > 0 else False,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_beams=args.num_beams,
                        max_new_tokens=args.max_new_tokens,
                        use_cache=True,
                    )

                rec = meter.measure_one(_prefill, _gen, input_tokens=int(input_ids.shape[-1]))
                output_ids = rec.generated_ids
            else:
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor_cuda,
                    image_sizes=image_sizes,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True)

            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

            ans_id = shortuuid.uuid()
            ans_file.write(json.dumps({"question_id": idx,
                                       "prompt": cur_prompt,
                                       "text": outputs,
                                       "answer_id": ans_id,
                                       "model_id": model_name,
                                       "metadata": {}}) + "\n")
            ans_file.flush()
        ans_file.close()

        if meter is not None:
            print(f"\n[efficiency] === Dataset: {ds_name} ===")
            meter.pretty_print(drop_warmup=1)
            if combined_meter is not None:
                # Drop the warmup sample once per dataset before pooling, so
                # the combined stats match the per-dataset prints.
                combined_meter.records.extend(meter.records[1:] if len(meter.records) > 1 else meter.records)

    if combined_meter is not None:
        print(f"\n[efficiency] === Combined across {len(datasets)} datasets ===")
        combined_meter.pretty_print(drop_warmup=0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--layer_list", type=str, default=None)
    parser.add_argument("--image_token_list", type=str, default=None)
    parser.add_argument("--llm_pruning", action='store_true')
    parser.add_argument("--visual_token_num", type=int, default=576)
    parser.add_argument("--use_spatial_anchor", action='store_true',
                        help="Use the VE-stage spatial-anchor + local-evidence-closure module")
    parser.add_argument("--locality_radius", type=float, default=None,
                        help="Locality kernel radius r in `relu(1 - d/r)` (default: sqrt(280) ≈ 16.733)")
    parser.add_argument("--use_prompt_aware", action='store_true',
                        help="Use the VE-stage Prompt-aware Conservative Visual Selection module "
                             "(text relevance + MaxMin diversity; independent of --use_spatial_anchor)")
    parser.add_argument("--prompt_aware_core_ratio", type=float, default=0.6,
                        help="Fraction of the budget (--visual_token_num) kept by text-relevance "
                             "top-k; the remainder is filled by MaxMin diversity")
    parser.add_argument("--global_scoring", type=str, default="spatial",
                        choices=["spatial", "feat", "siglip", "siglip_cov"],
                        help="Global step scoring: 'spatial' = saliency × min L2 dist to local set; "
                             "'feat' = saliency × feature coverage gap D(F); "
                             "'siglip' = pure SigLIP question-relevance (discards saliency)")
    parser.add_argument("--global_only", action='store_true',
                        help="Skip local scan; use full budget for global scoring only")
    parser.add_argument("--use_siglip_relevance", action='store_true',
                        help="Bolt on an external SigLIP to reweight the global scan by "
                             "question-patch relevance")
    parser.add_argument("--siglip_model", type=str,
                        default="google/siglip-so400m-patch14-384",
                        help="SigLIP model path/id used for question-relevance scoring")
    parser.add_argument("--siglip_weight", type=float, default=1.0,
                        help="Strength w of the relevance reweight (1 + w*rel) on the global score")
    parser.add_argument("--stage1_layer_x", type=int, default=None,
                        help="Stage 1 prune layer x (1-indexed); requires --stage1_layer_y to enable")
    parser.add_argument("--stage1_layer_y", type=int, default=None,
                        help="Stage 1 restore layer y; bypass tokens are restored at end of layer (y-1)")
    parser.add_argument("--stage1_K", type=int, default=None,
                        help="Number of anchors kept by Stage 1")
    parser.add_argument("--stage1_n_merge", type=int, default=None,
                        help="Number of merged tokens for the bypass set in Stage 1")
    parser.add_argument("--stage1_restore_order", type=str, default="zero",
                        choices=["zero", "first"],
                        help="Bypass-restore order: 'zero' = SwiftVLM baseline "
                             "(m_g^{(r-1)} + ε_i^{(p)}); 'first' = scaled in-group "
                             "deviation correction (m_g^{(r-1)} + (1 + s_g) · ε_i^{(p)})")
    parser.add_argument("--measure_efficiency", action="store_true",
                        help="Per-sample timing of prefill / total / KV cache / peak GPU mem; "
                             "prints a summary table at the end (first sample dropped as warmup).")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Optional multi-dataset list. Each entry is "
                             "'name:question_file:image_folder'. Overrides "
                             "--question-file / --image-folder. With --measure_efficiency, "
                             "prints per-dataset stats and a combined summary at the end.")
    args = parser.parse_args()

    eval_model(args)
