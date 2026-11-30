"""Generate the report's retrieval evidence from the existing checkpoints."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from PIL import Image, ImageOps


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent / "phase2"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
EPOCHS = (5, 8, 10, 12, 15)
BASE = "Base CLIP"
FOCUS = "LoRA epoch 8"
CATEGORIES = {
    "earbuds": "Earbuds",
    "jacket": "Jacket",
    "key": "Keys",
    "sleeve": "Laptop Sleeve",
    "umbrella": "Umbrella",
    "wallet": "Wallet",
}


def category(filename):
    lower = filename.lower()
    for prefix, label in CATEGORIES.items():
        if lower.startswith(prefix):
            return label
    if lower[1:2].isdigit():
        return {"p": "Power Bank", "w": "Water Bottle"}.get(lower[0], "Other")
    return "Other"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dataset(split):
    path = SOURCE / f"{split}_data.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    image_dir = SOURCE / "images" / split
    names = [row["image_file"] for row in rows]
    images = {path.name for path in image_dir.iterdir()
              if path.is_file() and not path.name.startswith(".")}
    if set(names) != images or len(set(names)) != len(names):
        raise ValueError(f"CSV and image files do not match one-to-one in {split}")
    if any(not row["caption"].strip() for row in rows):
        raise ValueError(f"Empty caption in {split}")
    return rows


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(model, gallery, rows):
    ranks = [row["target_rank"] for row in rows]
    result = {"model": model, "gallery": gallery, "queries": len(rows)}
    for k in (1, 3, 5):
        hits = sum(rank <= k for rank in ranks)
        result[f"hits_at_{k}"] = hits
        result[f"recall_at_{k}_pct"] = round(100 * hits / len(rows), 6)
    result["mrr"] = round(mean(1 / rank for rank in ranks), 9)
    return result


def rank_queries(model, scores, rows, gallery):
    results = []
    for i, (query, score_row) in enumerate(zip(rows, scores, strict=True)):
        target = query["image_file"]
        label = category(target)
        eligible = [j for j, item in enumerate(rows)
                    if gallery == "full" or category(item["image_file"]) == label]
        ranked = sorted(eligible, key=lambda j: (-score_row[j], j))
        result = {
            "model": model, "gallery": gallery, "query_id": i + 1,
            "category": label, "query": query["caption"], "target_image": target,
            "candidate_count": len(ranked), "target_rank": ranked.index(i) + 1,
            "target_cosine": score_row[i],
        }
        for k, j in enumerate(ranked[:3], 1):
            result[f"top_{k}_image"] = rows[j]["image_file"]
            result[f"top_{k}_cosine"] = score_row[j]
        results.append(result)
    return results


def compare_cases(base, tuned):
    return [
        {
            "gallery": before["gallery"], "query_id": before["query_id"],
            "category": before["category"], "query": before["query"],
            "target_image": before["target_image"], "base_rank": before["target_rank"],
            "lora_epoch_8_rank": after["target_rank"],
            "positions_gained": before["target_rank"] - after["target_rank"],
            "base_first_image": before["top_1_image"],
            "lora_epoch_8_first_image": after["top_1_image"],
        }
        for before, after in zip(base, tuned, strict=True)
    ]


def select_cases(cases):
    return {
        name: min(
            (row for row in cases if row["gallery"] == "same category"
             and row["positions_gained"] * sign > 0),
            key=lambda row: (-abs(row["positions_gained"]), row["query_id"]),
            default=None,
        )
        for name, sign in (("Improved", 1), ("Worsened", -1))
    }


def make_figure(selected, focus_summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap

    fig, axes = plt.subplots(2, 3, figsize=(10, 8))
    fig.patch.set_facecolor("#f5f7fb")
    fig.suptitle("Same-category retrieval | Base CLIP vs LoRA epoch 8",
                 fontsize=17, color="#16263e", y=.97, fontweight="bold")
    row = next(row for row in focus_summary if row["gallery"] == "same category")
    fig.text(.5, .924, f"{row['improved']} improved  ·  {row['worsened']} worsened  ·  "
             f"{row['unchanged']} unchanged  |  47 queries", ha="center", color="#435570")
    fig.subplots_adjust(top=.79, bottom=.07, hspace=.8, wspace=.23)
    for (name, case), panels in zip(selected.items(), axes, strict=True):
        for axis in panels:
            axis.set_axis_off()
        bounds = panels[0].get_position(original=True)
        if case is None:
            fig.text(.079, bounds.y1 + .09, f"{name} · 0 cases", weight="bold")
            continue
        result = (f"{name} · Q{case['query_id']:02d} · {case['category']} · "
                  f"rank {case['base_rank']} → {case['lora_epoch_8_rank']}")
        fig.text(.079, bounds.y1 + .085, result, weight="bold", color="#16263e")
        fig.text(.079, bounds.y1 + .025, textwrap.fill(case["query"], 105),
                 fontsize=9, color="#435570")
        for axis, key, label in zip(
            panels,
            ("target_image", "base_first_image", "lora_epoch_8_first_image"),
            ("Target", "Base CLIP #1", "LoRA epoch 8 #1"),
            strict=True,
        ):
            filename = case[key]
            with Image.open(SOURCE / "images" / "test" / filename) as photo:
                image = ImageOps.contain(photo.convert("RGB"), (360, 280))
            canvas = Image.new("RGB", (360, 280), "#e8edf5")
            canvas.paste(image, ((360 - image.width) // 2, (280 - image.height) // 2))
            axis.imshow(canvas)
            axis.text(.5, -.075, f"{label} · {filename}", transform=axis.transAxes,
                      ha="center", va="top", fontsize=9, color="#16263e")
    fig.savefig(OUTPUT / "same_category_cases.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate(model_dir, device):
    import torch
    from peft import PeftModel
    from transformers import CLIPModel, CLIPProcessor

    train = dataset("train")
    test = dataset("test")
    assert (len(train), len(test)) == (309, 47)
    counts = [Counter(category(row["image_file"]) for row in rows) for rows in (train, test)]
    assert set(counts[0]) == set(counts[1]) and "Other" not in counts[0]
    distribution = [{"category": label, "train_images": counts[0][label],
                     "test_images": counts[1][label]} for label in sorted(counts[0])]
    write_csv("dataset_distribution.csv", distribution + [
        {"category": "Total", "train_images": len(train), "test_images": len(test)}
    ])

    processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True)
    images = []
    for row in test:
        with Image.open(SOURCE / "images" / "test" / row["image_file"]) as image:
            images.append(image.convert("RGB"))
    image_inputs = processor(images=images, return_tensors="pt", padding=True)
    text_inputs = processor(text=[row["caption"] for row in test], return_tensors="pt",
                            padding=True, truncation=True, max_length=77)
    scores_by_model = {}
    adapter_hashes = {}
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for epoch in (None, *EPOCHS):
        label = BASE if epoch is None else f"LoRA epoch {epoch}"
        model = CLIPModel.from_pretrained(model_dir, local_files_only=True)
        if epoch is not None:
            adapter = SOURCE / f"clip-lora-campus-items-ep{epoch}"
            adapter_hashes[label] = digest(adapter / "adapter_model.safetensors")
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        model = model.to(device).eval()
        with torch.inference_mode():
            image_features = model.get_image_features(**image_inputs.to(device))
            text_features = model.get_text_features(**text_inputs.to(device))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            scores = text_features @ image_features.T
            if not torch.isfinite(scores).all():
                raise ValueError(f"Non-finite similarities for {label}")
            scores_by_model[label] = scores.cpu().tolist()
        del model
        print(f"Evaluated {label}", flush=True)

    full = {model: rank_queries(model, scores, test, "full")
            for model, scores in scores_by_model.items()}
    same = {model: rank_queries(model, scores_by_model[model], test, "same category")
            for model in (BASE, FOCUS)}
    write_csv("query_rankings.csv", [row for group in (full, same)
                                    for rows in group.values() for row in rows])
    write_csv("full_gallery_results.csv", [summarize(model, "full", rows)
                                          for model, rows in full.items()])
    cases = compare_cases(full[BASE], full[FOCUS]) + compare_cases(same[BASE], same[FOCUS])
    write_csv("epoch8_rank_changes.csv", cases)
    focus_summary = []
    for gallery, group in (("full", full), ("same category", same)):
        changes = [case["positions_gained"] for case in cases if case["gallery"] == gallery]
        summary = {"gallery": gallery, "queries": len(changes),
                   "improved": sum(x > 0 for x in changes),
                   "worsened": sum(x < 0 for x in changes),
                   "unchanged": changes.count(0)}
        for prefix, label in (("base", BASE), ("epoch8", FOCUS)):
            metrics = summarize(label, gallery, group[label])
            for key in ("hits_at_1", "recall_at_1_pct", "mrr"):
                summary[f"{prefix}_{key}"] = metrics[key]
        focus_summary.append(summary)
    write_csv("epoch8_comparison.csv", focus_summary)
    selected = select_cases(cases)
    make_figure(selected, focus_summary)
    metadata = {
        "base_model": "openai/clip-vit-base-patch32", "revision": REVISION,
        "base_weights_sha256": digest(model_dir / "pytorch_model.bin"),
        "adapter_sha256": adapter_hashes,
        "source_sha256": {name: digest(SOURCE / name) for name in
                          ("train_data.csv", "test_data.csv", "train_clip.py",
                           "evaluate_clip.py", "run3seeds.py")},
        "device": device, "python": __import__("platform").python_version(),
        "packages": {name: version(name) for name in
                     ("torch", "transformers", "peft", "accelerate", "huggingface-hub",
                      "numpy", "Pillow", "matplotlib")},
        "tie_break": "CSV order for exactly equal cosine similarities",
        "selected_cases": selected,
    }
    (OUTPUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help=f"Local model snapshot at {REVISION}")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    evaluate(args.model_dir, args.device)
