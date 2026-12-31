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

from PIL import Image
import math


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    if eval(args.layer_list) is not None:
        llm_pruning = True  # whether to use middle layer pruning at LLM stage
    else:
        llm_pruning = False

    selected_indices = []

    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path,
                                                                           args.model_base,
                                                                           model_name,
                                                                           llm_pruning,
                                                                           use_flash_attn=args.use_flash_attn,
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
        # model.model.set_profile(True, path="logs/llava_1.5_textvqa_sqa.jsonl", backward_gamma=2.0)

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

    questions = json.load(open(os.path.expanduser(args.question_file), "r"))
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    for i, line in enumerate(tqdm(questions)):
        idx = line["id"]
        question = line['conversations'][0]
        qs = question['value'].replace('<image>', '').strip()
        cur_prompt = qs

        if 'image' in line:
            image_file = line["image"]
            image = Image.open(os.path.join(args.image_folder, image_file))
            image_tensor = process_images([image], image_processor, model.config)[0]
            images = image_tensor.half().cuda() # .unsqueeze(0)
            image_sizes = [image.size]
            if getattr(model.config, 'mm_use_im_start_end', False):
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
            cur_prompt = '<image>' + '\n' + cur_prompt
        else:
            images = None
            image_sizes = None

        if args.single_pred_prompt:
            qs = qs + '\n' + "Answer with the option's letter from the given choices directly."
            cur_prompt = cur_prompt + '\n' + "Answer with the option's letter from the given choices directly."

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        #with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=images,
            image_sizes=image_sizes,
            do_sample=True if args.temperature > 0 else False,
            temperature=args.temperature,
            max_new_tokens=1024,
            use_cache=True,
        )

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.json")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v0")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--answer-prompter", action="store_true")
    parser.add_argument("--single-pred-prompt", action="store_true")
    parser.add_argument("--layer_list", type=str, default= None)
    parser.add_argument("--image_token_list", type=str, default= None)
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
                        help="Global step scoring: 'spatial' = saliency × min L2 dist; 'feat' = D(F) feature coverage gap; "
                             "'siglip' = pure SigLIP question-relevance")
    parser.add_argument("--global_only", action='store_true',
                        help="Skip local scan; use full budget for global scoring only")
    parser.add_argument("--use_siglip_relevance", action='store_true',
                        help="Reweight global scan by external SigLIP question-patch relevance")
    parser.add_argument("--siglip_model", type=str,
                        default="google/siglip-so400m-patch14-384",
                        help="SigLIP model path/id for question-relevance scoring")
    parser.add_argument("--siglip_weight", type=float, default=1.0,
                        help="Strength w of the relevance reweight (1 + w*rel)")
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
    parser.add_argument("--use_flash_attn", action="store_true",
                        help="Use FlashAttention-2 in the LLM forward (VE-stage pruning runs "
                             "before the LLM, so this does not affect token selection).")
    args = parser.parse_args()

    eval_model(args)
