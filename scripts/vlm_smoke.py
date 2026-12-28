"""Run on Colab/Kaggle (GPU). Loads LLaVA-1.5-7B in 4-bit, answers one
VQA-RAD example, and prints next-token probabilities to prove we can read
the model's own logits (needed for Responder confidence)."""
import argparse
import json

import torch
from datasets import load_dataset
from transformers import (AutoProcessor, BitsAndBytesConfig,
                          LlavaForConditionalGeneration)

ap = argparse.ArgumentParser()
ap.add_argument("--model_id", default="llava-hf/llava-1.5-7b-hf")
ap.add_argument("--no_4bit", action="store_true")
args = ap.parse_args()

assert torch.cuda.is_available(), "Switch the runtime to a GPU first."
print("GPU:", torch.cuda.get_device_name(0))

kw = dict(device_map="auto", torch_dtype=torch.float16)
if not args.no_4bit:
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4")
model = LlavaForConditionalGeneration.from_pretrained(args.model_id, **kw)
processor = AutoProcessor.from_pretrained(args.model_id)

# Use a TRAIN-REST example (not dev, not test) so the smoke test touches
# no evaluation data.
splits = json.load(open("splits/vqa_rad.json"))
idx = splits["train_rest"][0]
ds = load_dataset("flaviagiammarino/vqa-rad", split="train")
ex = ds[idx]
print("example index:", idx, "| question:", ex["question"],
      "| gold:", ex["answer"])

prompt = f"USER: <image>\n{ex['question']} ASSISTANT:"
inputs = processor(images=ex["image"].convert("RGB"), text=prompt,
                   return_tensors="pt").to(model.device, torch.float16)

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
new = out[0][inputs["input_ids"].shape[1]:]
print("greedy answer:", repr(processor.decode(new, skip_special_tokens=True)))

with torch.no_grad():
    logits = model(**inputs).logits[0, -1].float()
probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, 5)
print("top-5 next-token probabilities:")
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {processor.tokenizer.decode([i])!r}: {p:.4f}")
print("peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
