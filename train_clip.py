import os
import random
from collections import defaultdict
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

# ================= 1. 核心超參數設定 =================
MODEL_NAME = "openai/clip-vit-base-patch32"
TRAIN_CSV = "train_data.csv"
TRAIN_IMG_DIR = "images/train"
OUTPUT_DIR = "./clip-lora-campus-items"

BATCH_SIZE = 8
EPOCHS = 15
SAVE_EPOCHS = [5, 8, 10, 12, 15]  # 指定要各自存成獨立資料夾的 Epoch
LEARNING_RATE = 1e-4              # 提高學習率讓 LoRA 真正學進細微特徵
WEIGHT_DECAY = 0.01
LORA_R = 8
LORA_ALPHA = 16                   # 提高 alpha 增強適應力道 (alpha/r = 2)
LORA_DROPOUT = 0.1
HARD_NEG_PROB = 0.6               # 60% 的 Batch 強制同類別採樣（專治同色同款近似物）

# ================= 2. 類別識別與困難負樣本採樣器 =================
def infer_category(filename: str) -> str:
    fname = filename.lower()
    if fname.startswith("earbuds"):
        return "earbuds"
    elif fname.startswith("w") and fname[1:2].isdigit():
        return "water_bottle"
    elif fname.startswith("p") and fname[1:2].isdigit():
        return "power_bank"
    elif fname.startswith("key"):
        return "keys"
    elif fname.startswith("sleeve"):
        return "laptop_sleeve"
    elif fname.startswith("umbrella"):
        return "umbrella"
    elif fname.startswith("wallet"):
        return "wallet"
    elif fname.startswith("jacket"):
        return "jacket"
    return "other"

class HardNegativeBatchSampler(Sampler):
    """
    混合採樣器：
    - 以 HARD_NEG_PROB 機率生成「單一類別 Batch」（強迫模型區分同類近似物）
    - 其餘機率生成「全局隨機 Batch」（維持跨類別區分能力）
    """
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

# ================= 3. 資料集定義 =================
class CampusLostFoundDataset(Dataset):
    def __init__(self, csv_file, img_dir, processor, is_train=True):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.processor = processor
        self.is_train = is_train
        self.categories = [infer_category(f) for f in self.df["image_file"]]

        # 輕量資料增強：防止 309 張圖過擬合，同時保留顏色與文字特徵
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.3),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_file"])
        image = Image.open(img_path).convert("RGB")
        if self.is_train:
            image = self.augment(image)
        caption = str(row["caption"]).strip()
        return image, caption

def collate_fn(batch, processor):
    images, captions = zip(*batch)
    inputs = processor(
        text=list(captions),
        images=list(images),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    )
    return inputs

# ================= 4. 主訓練流程 =================
def train():
    # 設定隨機種子確保實驗可重現
    random.seed(42)
    torch.manual_seed(42)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device for training: {device}")

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    base_model = CLIPModel.from_pretrained(MODEL_NAME)

    # 同時對 Vision Encoder 與 Text Encoder 的 Attention 層加入 LoRA
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none"
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    model.to(device)

    dataset = CampusLostFoundDataset(TRAIN_CSV, TRAIN_IMG_DIR, processor, is_train=True)
    batch_sampler = HardNegativeBatchSampler(
        dataset.categories, batch_size=BATCH_SIZE, hard_neg_prob=HARD_NEG_PROB
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=lambda b: collate_fn(b, processor)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(dataloader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in dataloader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch, return_loss=True)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Avg Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")

        # 儲存最佳 Loss 模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save_pretrained(OUTPUT_DIR)
            processor.save_pretrained(OUTPUT_DIR)

        # 同時在指定的 Epoch 各自存成獨立資料夾（例如 ./clip-lora-campus-items-ep8）
        if epoch in SAVE_EPOCHS:
            ep_dir = f"{OUTPUT_DIR}-ep{epoch}"
            model.save_pretrained(ep_dir)
            processor.save_pretrained(ep_dir)
            print(f"   --> Saved checkpoint to {ep_dir}")

    print(f"\nTraining complete! Best Loss: {best_loss:.4f} | Saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    train()
