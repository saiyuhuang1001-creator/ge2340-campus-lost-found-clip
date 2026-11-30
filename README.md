# GE2340 Phase 2 Campus Lost and Found Retrieval

This project uses CLIP ViT-B/32 to rank photos of campus lost items from English descriptions. It compares zero-shot CLIP with LoRA checkpoints trained on 309 photo–caption pairs and evaluated on 47 queries.

## Contents

- `train_clip.py` trains the LoRA adapters.
- `evaluate_clip.py` evaluates zero-shot CLIP and the available adapters on the full test gallery.
- `run3seeds.py` runs the separate three-seed experiment.
- `dataset_distribution.csv`, `full_gallery_results.csv` and `epoch8_comparison.csv` contain the report's aggregate results. The final file includes the same-category comparison.

## Running the scripts

From the repository root, create a Python environment and install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The scripts also need the group's data files. Place `train_data.csv` and `test_data.csv` in the repository root and their corresponding photos in `images/train/` and `images/test/`. Both CSVs use the columns `image_file` and `caption`. The scripts load the base model from Hugging Face on the first run.

```sh
python train_clip.py
python evaluate_clip.py
```

To evaluate saved weights without retraining, place the adapter folders at the repository root using their original names, such as `clip-lora-campus-items-ep8/`, and run the evaluation command. The full-gallery comparison uses checkpoints from epochs 5, 8, 10, 12 and 15.

This repository contains source code and aggregate results. The photo dataset, per-image captions and adapter weights are required separately to rerun the experiments.
