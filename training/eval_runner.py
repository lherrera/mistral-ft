#!/usr/bin/env python3
"""Mini evaluation script to measure exact-match accuracy and latency."""

import argparse
import json
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_prompts(path: str):
    dataset = load_dataset("json", data_files=path)["train"]
    return dataset


def run_eval(model, tokenizer, dataset, max_new_tokens: int = 256):
    correct = 0
    latencies = []
    for record in dataset:
        prompt = f"### Instruction:\n{record['instruction']}\n\n### Input:\n{record.get('input', '') or '(none)'}\n\n### Response:\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        start = time.time()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.1,
            )
        latency = time.time() - start
        latencies.append(latency)
        text = tokenizer.decode(generated[0], skip_special_tokens=True)
        answer = text.split("### Response:\n", 1)[-1].strip()
        if answer.startswith(record["output"]):
            correct += 1
    accuracy = correct / len(dataset)
    avg_latency = sum(latencies) / len(latencies)
    return accuracy, avg_latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--eval_file", default="data/eval.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto" if torch.backends.mps.is_available() else None,
    )
    dataset = load_prompts(args.eval_file)
    accuracy, avg_latency = run_eval(model, tokenizer, dataset, args.max_new_tokens)
    print(json.dumps({"accuracy": accuracy, "avg_latency_seconds": avg_latency}, indent=2))


if __name__ == "__main__":
    main()
