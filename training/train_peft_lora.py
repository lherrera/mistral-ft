#!/usr/bin/env python3
"""LoRA SFT fine-tuning script for Groq FAQ instruction data on Apple Silicon."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer


@dataclass
class ScriptArgs:
    model_name_or_path: str
    train_file: str
    output_dir: str
    max_seq_length: int = 2048
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    num_train_epochs: float = 3.0
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    logging_steps: int = 10
    save_steps: int = 200
    gradient_checkpointing: bool = True
    use_4bit: bool = False
    seed: int = 42


PROMPT_TEMPLATE = """### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}\n"""


def format_sample(sample: dict) -> str:
    instruction = sample.get("instruction", "").strip()
    input_text = sample.get("input", "").strip()
    output_text = sample.get("output", "").strip()
    return PROMPT_TEMPLATE.format(
        instruction=instruction,
        input=input_text or "(none)",
        output=output_text,
    )


def parse_args() -> ScriptArgs:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--train_file", default="data/train.jsonl")
    parser.add_argument("--output_dir", default="outputs/lora")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gradient_checkpointing = True
    if args.no_gradient_checkpointing:
        gradient_checkpointing = False
    elif args.gradient_checkpointing:
        gradient_checkpointing = True

    return ScriptArgs(
        model_name_or_path=args.model_name_or_path,
        train_file=args.train_file,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        gradient_checkpointing=gradient_checkpointing,
        use_4bit=args.use_4bit,
        seed=args.seed,
    )


def main():
    script_args = parse_args()
    torch.manual_seed(script_args.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if script_args.use_4bit:
        quant_config: Optional[BitsAndBytesConfig] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        quant_config = None

    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto" if torch.backends.mps.is_available() else None,
        attn_implementation="sdpa",
        quantization_config=quant_config,
    )

    if script_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    )

    model = get_peft_model(model, lora_config)

    dataset = load_dataset("json", data_files=script_args.train_file)["train"]

    def tokenize_function(example):
        text = format_sample(example)
        tokens = tokenizer(
            text,
            max_length=script_args.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        tokens["labels"] = tokens["input_ids"].clone()
        return tokens

    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        per_device_train_batch_size=script_args.micro_batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        learning_rate=script_args.learning_rate,
        num_train_epochs=script_args.num_train_epochs,
        warmup_ratio=script_args.warmup_ratio,
        weight_decay=script_args.weight_decay,
        logging_steps=script_args.logging_steps,
        save_steps=script_args.save_steps,
        bf16=False,
        fp16=torch.backends.mps.is_available(),
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to=[],
        seed=script_args.seed,
        gradient_checkpointing=script_args.gradient_checkpointing,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        formatting_func=lambda samples: [format_sample(s) for s in samples],
        max_seq_length=script_args.max_seq_length,
        args=training_args,
    )

    trainer.train()
    trainer.save_state()
    trainer.save_model()
    tokenizer.save_pretrained(script_args.output_dir)


if __name__ == "__main__":
    main()
