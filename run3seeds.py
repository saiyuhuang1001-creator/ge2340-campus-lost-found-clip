import os
import random
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel

# ================= 設定區 =================
MODEL_NAME = "openai/clip-vit-base-patch32"
TRAIN_CSV = "train_data.csv"
TRAIN_IMG_DIR = "images/train"
TEST_CSV = "test_data.csv"
TEST_IMG_DIR = "images/test"

SEEDS = [42, 123, 2026]
BATCH_SIZE = 8
EPOCHS = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
HARD_NEG_PROB = 0.6

def infer_category(filename: str) -> str:
    fname = filename.lower()
    if fname.startswith("earbuds"): return "earbuds"
    elif fname.startswith("w") and fname[1:2].isdigit(): return "water_bottle"
    elif fname.startswith("p") and fname[1:2].isdigit(): return "power_bank"
    elif fname.startswith("key"): return "keys"
    elif fname.startswith("sleeve"): return "laptop_sleeve"
    elif fname.startswith("umbrella"): return "umbrella"
    elif fname.startswith("wallet"): return "wallet"
    elif fname.startswith("jacket"): return "jacket"
    return "other"

class HardNegativeBatchSampler(Sampler):
    def __init__(self, categories, batch_size, hard_neg_prob=0.6):
        self.categories = categories
        self.batch_size = batch_size
        self.hard_neg_prob = hard_neg_prob
        self.cat_to_indices = defaultdict(list)
        for idx, cat in enumerate(categories):
            self.cat_to_indices[cat].append(idx)
        self.valid_cats = [c for c, idxs in self.cat_to_indices.items() if len(idxs) >= batch_size]
        self.num_batches = len(categories) // batch_size

    def __iter__(self):
        all_indices = list(range(len(self.categories)))
        for _ in range(self.num_batches):
            if self.valid_cats and random.random() < self.hard_neg_prob:
                chosen_cat = random.choice(self.valid_cats)
                batch = random.sample(self.cat_to_indices[chosen_cat], self.batch_size)
            else:
                batch = random.sample(all_indices, self.batch_size)
            yield batch

    def __len__(self):
        return self.num_batches

class CampusLostFoundDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.categories = [infer_category(f) for f in self.df["image_file"]]
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.3),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(os.path.join(self.img_dir, row["image_file"])).convert("RGB")
        return self.augment(image), str(row["caption"]).strip()

def collate_fn(batch, processor):
    images, captions = zip(*batch)
    return processor(text=list(captions), images=list(images), return_tensors="pt", padding=True, truncation=True, max_length=77)

@torch.no_grad()
def evaluate(model, processor, test_df, device):
    model.eval()
    image_files = test_df["image_file"].tolist()
    captions = test_df["caption"].tolist()

    images = [Image.open(os.path.join(TEST_IMG_DIR, f)).convert("RGB") for f in image_files]
    img_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
    img_embeds = model.get_image_features(**img_inputs)
    img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

    txt_inputs = processor(text=captions, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
    txt_embeds = model.get_text_features(**txt_inputs)
    txt_embeds = txt_embeds / txt_embeds.norm(dim=-1, keepdim=True)

    sim_matrix = torch.matmul(txt_embeds, img_embeds.T).cpu()
    r1, r3, r5, mrr = 0, 0, 0, 0.0
    n = len(captions)
    for i in range(n):
        rank = torch.argsort(sim_matrix[i], descending=True).tolist().index(i) + 1
        if rank == 1: r1 += 1
        if rank <= 3: r3 += 1
        if rank <= 5: r5 += 1
        mrr += 1.0 / rank
    return {"R@1": r1 / n * 100, "R@3": r3 / n * 100, "R@5": r5 / n * 100, "MRR": mrr / n}

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    test_df = pd.read_csv(TEST_CSV)

    base_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    base_res = evaluate(base_model, processor, test_df, device)
    print(f"Base CLIP | R@1: {base_res['R@1']:.2f}% | R@3: {base_res['R@3']:.2f}% | R@5: {base_res['R@5']:.2f}% | MRR: {base_res['MRR']:.4f}\n")

    all_seed_results = []
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = get_peft_model(
            CLIPModel.from_pretrained(MODEL_NAME),
            LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=["q_proj", "v_proj", "k_proj", "out_proj"], lora_dropout=LORA_DROPOUT, bias="none")
        ).to(device)

        dataset = CampusLostFoundDataset(TRAIN_CSV, TRAIN_IMG_DIR)
        dataloader = DataLoader(dataset, batch_sampler=HardNegativeBatchSampler(dataset.categories, BATCH_SIZE, HARD_NEG_PROB), collate_fn=lambda b: collate_fn(b, processor))

        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_steps = len(dataloader) * EPOCHS
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

        for _ in range(EPOCHS):
            model.train()
            for batch in dataloader:
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch, return_loss=True).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

        merged_model = model.merge_and_unload().to(device)
        res = evaluate(merged_model, processor, test_df, device)
        all_seed_results.append(res)
        print(f"Seed {seed:<4} | R@1: {res['R@1']:.2f}% | R@3: {res['R@3']:.2f}% | R@5: {res['R@5']:.2f}% | MRR: {res['MRR']:.4f}")

    print("\n=== FINAL 3-SEED SUMMARY (MEAN ± STD) ===")
    for k in ["R@1", "R@3", "R@5", "MRR"]:
        vals = [r[k] for r in all_seed_results]
        mean, std = np.mean(vals), np.std(vals, ddof=1)
        unit = "%" if k != "MRR" else ""
        fmt = ".2f" if k != "MRR" else ".4f"
        gain = mean - base_res[k]
        print(f"{k:<4} | LoRA: {mean:{fmt}}{unit} ± {std:{fmt}}{unit} (vs Base {base_res[k]:{fmt}}{unit}, Gain: {gain:+{fmt}}{unit})")

if __name__ == "__main__":
    main()
