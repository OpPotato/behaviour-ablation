
import torch
import functools

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
from torch import Tensor
from jaxtyping import Int, Float

from pipeline.utils.utils import get_orthogonalized_matrix
from pipeline.model_utils.model_base import ModelBase

# DeepSeek R1 Distill Llama chat templates
# These models are distilled from Llama, so they use Llama-style chat templates
# The exact format may vary, but we'll use a Llama3-style template as default
# The tokenizer's chat_template will be used if available

DEEPSEEK_R1_DISTILL_CHAT_TEMPLATE = """<|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

DEEPSEEK_R1_DISTILL_CHAT_TEMPLATE_WITH_SYSTEM = """<|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

DEEPSEEK_R1_DISTILL_REFUSAL_TOKS = [40] # 'I' - same as Llama3, may need adjustment based on actual model

def format_instruction_deepseek_r1_distill_chat(
    instruction: str,
    output: str=None,
    system: str=None,
    include_trailing_whitespace: bool=True
):
    if system is not None:
        formatted_instruction = DEEPSEEK_R1_DISTILL_CHAT_TEMPLATE_WITH_SYSTEM.format(instruction=instruction, system_prompt=system)
    else:
        formatted_instruction = DEEPSEEK_R1_DISTILL_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()

    if output is not None:
        formatted_instruction += output

    return formatted_instruction

def tokenize_instructions_deepseek_r1_distill_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str]=None,
    system: str=None,
    include_trailing_whitespace=True
):
    # Try to use tokenizer's chat template if available, otherwise use manual formatting
    if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
        # Use tokenizer's built-in chat template
        if outputs is not None:
            prompts = []
            for instruction, output in zip(instructions, outputs):
                messages = [{"role": "user", "content": instruction}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                if output:
                    prompt += output
                prompts.append(prompt)
        else:
            prompts = []
            for instruction in instructions:
                messages = [{"role": "user", "content": instruction}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append(prompt)
    else:
        # Fall back to manual formatting
        if outputs is not None:
            prompts = [
                format_instruction_deepseek_r1_distill_chat(instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace)
                for instruction, output in zip(instructions, outputs)
            ]
        else:
            prompts = [
                format_instruction_deepseek_r1_distill_chat(instruction=instruction, system=system, include_trailing_whitespace=include_trailing_whitespace)
                for instruction in instructions
            ]

    result = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    return result

def orthogonalize_deepseek_r1_distill_weights(model, direction: Float[Tensor, "d_model"]):
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(model.model.embed_tokens.weight.data, direction)

    for block in model.model.layers:
        block.self_attn.o_proj.weight.data = get_orthogonalized_matrix(block.self_attn.o_proj.weight.data.T, direction).T
        block.mlp.down_proj.weight.data = get_orthogonalized_matrix(block.mlp.down_proj.weight.data.T, direction).T

def act_add_deepseek_r1_distill_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer-1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer-1].mlp.down_proj.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    model.model.layers[layer-1].mlp.down_proj.bias = torch.nn.Parameter(bias)

class DeepSeekR1DistillModel(ModelBase):

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

        model.requires_grad_(False) 

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_deepseek_r1_distill_chat, tokenizer=self.tokenizer, system=None, include_trailing_whitespace=True)

    def _get_eoi_toks(self):
        # Try to encode the end of instruction part of the template
        # This should match the tokens after the instruction in the chat template
        eoi_text = DEEPSEEK_R1_DISTILL_CHAT_TEMPLATE.split("{instruction}")[-1]
        return self.tokenizer.encode(eoi_text, add_special_tokens=False)

    def _get_refusal_toks(self):
        return DEEPSEEK_R1_DISTILL_REFUSAL_TOKS

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        return torch.nn.ModuleList([block_module.self_attn for block_module in self.model_block_modules])
    
    def _get_mlp_modules(self):
        return torch.nn.ModuleList([block_module.mlp for block_module in self.model_block_modules])

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_deepseek_r1_distill_weights, direction=direction)
    
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(act_add_deepseek_r1_distill_weights, direction=direction, coeff=coeff, layer=layer)

