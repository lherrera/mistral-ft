#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a full Hugging Face model."""

import argparse
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft_model_path", required=True, help="Path to the trained LoRA adapter directory.")
    parser.add_argument("--output_dir", required=True, help="Directory to write the merged model.")
    parser.add_argument("--safe_serialization", action="store_true", help="Save weights using safetensors format.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = AutoPeftModelForCausalLM.from_pretrained(
        args.peft_model_path,
        torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
    )
    base_model = model.merge_and_unload()
    base_model.save_pretrained(output_dir, safe_serialization=args.safe_serialization)

    tokenizer = AutoTokenizer.from_pretrained(args.peft_model_path)
    tokenizer.save_pretrained(output_dir)

    print(f"Merged model saved to {output_dir}")


if __name__ == "__main__":
    main()
