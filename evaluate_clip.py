import os
from collections import defaultdict
import pandas as pd
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from peft import PeftModel

# ================= 設定區 =================
MODEL_NAME = "openai/clip-vit-base-patch32"
BASE_LORA_DIR = "./clip-lora-campus-items"
CHECKPOINT_EPOCHS = [5, 8, 10, 12, 15]
TEST_CSV = "test_data.csv"
TEST_IMG_DIR = "images/test"

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def infer_category(filename: str) -> str:
    fname = filename.lower()
    if fname.startswith("earbuds"):
        return "Earbuds"
    elif fname.startswith("w") and fname[1:2].isdigit():
        return "Water Bottle"
    elif fname.startswith("p") and fname[1:2].isdigit():
        return "Power Bank"
    elif fname.startswith("key"):
        return "Keys"
    elif fname.startswith("sleeve"):
        return "Laptop Sleeve"
    elif fname.startswith("umbrella"):
        return "Umbrella"
    elif fname.startswith("wallet"):
        return "Wallet"
    elif fname.startswith("jacket"):
        return "Jacket"
    return "Other"

@torch.no_grad()
def evaluate_model(model, processor, df, img_dir, device):
    model.eval()
    image_files = df["image_file"].tolist()
    captions = df["caption"].tolist()

    images = [Image.open(os.path.join(img_dir, f)).convert("RGB") for f in image_files]
    img_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
    img_embeds = model.get_image_features(**img_inputs)
    img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

    txt_inputs = processor(text=captions, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
    txt_embeds = model.get_text_features(**txt_inputs)
    txt_embeds = txt_embeds / txt_embeds.norm(dim=-1, keepdim=True)

    sim_matrix = torch.matmul(txt_embeds, img_embeds.T).cpu()

    r1, r3, r5, mrr = 0, 0, 0, 0.0
    per_query_results = []

    for i in range(len(captions)):
        scores = sim_matrix[i]
        ranked_indices = torch.argsort(scores, descending=True).tolist()
        rank = ranked_indices.index(i) + 1

        if rank == 1:
            r1 += 1
        if rank <= 3:
            r3 += 1
        if rank <= 5:
            r5 += 1
        mrr += 1.0 / rank

        top3 = [(image_files[idx], scores[idx].item()) for idx in ranked_indices[:3]]
        per_query_results.append((captions[i], image_files[i], rank, top3))

    n = len(captions)
    metrics = {
        "R@1": (r1 / n) * 100,
        "R@3": (r3 / n) * 100,
        "R@5": (r5 / n) * 100,
        "MRR": mrr / n
    }
    return metrics, per_query_results

def main():
    device = get_device()
    print(f"Using device for evaluation: {device}\n")

    df = pd.read_csv(TEST_CSV)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    print("--- Loading Base CLIP Model ---")
    base_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    base_metrics, base_details = evaluate_model(base_model, processor, df, TEST_IMG_DIR, device)

    # 1. 一次評估所有不同 Epoch 的 LoRA 資料夾
    all_runs = []
    for ep in CHECKPOINT_EPOCHS:
        ep_dir = f"{BASE_LORA_DIR}-ep{ep}"
        if os.path.exists(ep_dir):
            print(f"--- Evaluating Epoch {ep} ({ep_dir}) ---")
            lora_base = CLIPModel.from_pretrained(MODEL_NAME)
            lora_model = PeftModel.from_pretrained(lora_base, ep_dir).merge_and_unload().to(device)
            metrics, details = evaluate_model(lora_model, processor, df, TEST_IMG_DIR, device)
            all_runs.append((f"LoRA (Epoch {ep})", metrics, details))

    # 2. 印出不同 Epoch 橫向對比總表
    print(f"\n=== MULTI-EPOCH RETRIEVAL COMPARISON ({len(df)} items) ===")
    print(f"{'Model':<16} | {'R@1':<8} | {'R@3':<8} | {'R@5':<8} | {'MRR':<8} | {'R@1 Gain':<9}")
    print("-" * 72)
    print(f"{'Base CLIP':<16} | {base_metrics['R@1']:>6.2f}% | {base_metrics['R@3']:>6.2f}% | {base_metrics['R@5']:>6.2f}% | {base_metrics['MRR']:>7.4f} | {'Baseline':>9}")

    for label, m, _ in all_runs:
        gain = m["R@1"] - base_metrics["R@1"]
        print(f"{label:<16} | {m['R@1']:>6.2f}% | {m['R@3']:>6.2f}% | {m['R@5']:>6.2f}% | {m['MRR']:>7.4f} | {gain:>+8.2f}%")
    print()

    if not all_runs:
        print("找不到任何 epoch 資料夾，請先執行 train_clip_2.py！")
        return

    # 3. 自動選出 R@1（同分則比 MRR）最佳的 Epoch 印出詳細分析
    best_label, best_metrics, lora_details = max(all_runs, key=lambda x: (x[1]["R@1"], x[1]["MRR"]))
    print(f"=== DETAILED BREAKDOWN FOR BEST CHECKPOINT: {best_label} ===\n")

    cat_stats = defaultdict(lambda: {"count": 0, "b_r1": 0, "l_r1": 0, "b_mrr": 0.0, "l_mrr": 0.0})
    for (_, target, b_rank, _), (_, _, l_rank, _) in zip(base_details, lora_details):
        cat = infer_category(target)
        cat_stats[cat]["count"] += 1
        if b_rank == 1:
            cat_stats[cat]["b_r1"] += 1
        if l_rank == 1:
            cat_stats[cat]["l_r1"] += 1
        cat_stats[cat]["b_mrr"] += 1.0 / b_rank
        cat_stats[cat]["l_mrr"] += 1.0 / l_rank

    print("=== PER-CATEGORY BREAKDOWN (R@1 & MRR) ===")
    print(f"{'Category':<15} | {'N':<2} | {'Base R@1':<9} | {'LoRA R@1':<9} | {'Base MRR':<8} | {'LoRA MRR':<8}")
    print("-" * 65)
    for cat, st in sorted(cat_stats.items()):
        n = st["count"]
        print(f"{cat:<15} | {n:<2} | {st['b_r1']/n*100:>7.1f}% | {st['l_r1']/n*100:>7.1f}% | {st['b_mrr']/n:>8.3f} | {st['l_mrr']/n:>8.3f}")
    print()

    print("=== RANK CHANGES (WHERE LORA IMPROVED OR DROPPED) ===")
    for i, ((cap, target, b_rank, _), (_, _, l_rank, l_top3)) in enumerate(zip(base_details, lora_details), 1):
        if b_rank != l_rank:
            diff = b_rank - l_rank
            tag = f"⬆️ 進步 {diff} 名" if diff > 0 else f"⬇️ 退步 {-diff} 名"
            top3_str = ", ".join([f"{f}({s:.2f})" for f, s in l_top3])
            print(f"[Q{i:02d}] {target} | Base #{b_rank} -> LoRA #{l_rank} ({tag})")
            print(f"      Query: \"{cap}\"")
            print(f"      LoRA Top-3: {top3_str}\n")

if __name__ == "__main__":
    main()
