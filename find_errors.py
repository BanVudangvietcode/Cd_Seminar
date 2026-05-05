import json
from pathlib import Path

import torch

from model import TransformerClassifier


processed_dir = Path("data/processed")
model_path = Path("results/model_Transformer_d32_ff64.pt")

with open(processed_dir / "meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

test_data = torch.load(processed_dir / "test.pt")

model = TransformerClassifier(
    vocab_size=meta["vocab_size"],
    d_model=32,
    d_ff=64,
    max_len=meta["max_len"],
    num_classes=meta["num_classes"],
)

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

input_ids = test_data["input_ids"]
labels = test_data["labels"]
texts = test_data["texts"]

wrong = []

with torch.no_grad():
    logits = model(input_ids)
    preds = logits.argmax(dim=-1)

for text, true_label, pred_label in zip(texts, labels, preds):
    true_label = true_label.item()
    pred_label = pred_label.item()

    if true_label != pred_label:
        wrong.append({
            "text": text,
            "true": meta["label_names"][true_label],
            "pred": meta["label_names"][pred_label],
        })

print(f"So cau sai: {len(wrong)}")
print()

for i, item in enumerate(wrong[:10], start=1):
    print(f"{i}. {item['text']}")
    print(f"   Nhan dung: {item['true']}")
    print(f"   Nhan du doan: {item['pred']}")
    print()