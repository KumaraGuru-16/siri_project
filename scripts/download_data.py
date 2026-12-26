from datasets import load_dataset

# Dataset names are from memory. If one fails or differs, report it.
print("=== VQA-RAD ===")
rad = load_dataset("flaviagiammarino/vqa-rad")
print(rad)
print("fields:", rad["train"].features)
print("example:", {k: (v if k != "image" else "<image>")
                   for k, v in rad["train"][0].items()})
rad.save_to_disk("data/vqa_rad")

print("=== Winoground ===")
try:
    wino = load_dataset("facebook/winoground")
except Exception as e:
    print("First attempt failed:", repr(e))
    wino = load_dataset("facebook/winoground", trust_remote_code=True)
print(wino)
split = list(wino.keys())[0]
print("split used:", split)
print("fields:", wino[split].features)
ex = wino[split][0]
print("example:", {k: (v if "image" not in k else "<image>")
                   for k, v in ex.items()})
wino.save_to_disk("data/winoground")
