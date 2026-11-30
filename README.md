# GE2340 Phase 2 Campus Lost and Found Retrieval

This project uses CLIP ViT-B/32 to rank photos of campus lost items from English descriptions. It compares zero-shot CLIP with LoRA checkpoints trained on 309 photo–caption pairs and evaluated on 47 queries.

## Contents

- `train_clip.py` trains the LoRA adapters.
- `evaluate_clip.py` evaluates zero-shot CLIP and the available adapters on the full test gallery.
- `run3seeds.py` runs the separate three-seed experiment.
- [Report evaluation script](report_materials/evaluate_report.py) generates the full-gallery and known-category rankings used in the report. It uses the group's original `phase2/` data and checkpoint folder and a local copy of the base CLIP model. The published rankings in `report_evidence/` can be inspected without downloading the photos or model weights.
- [Dataset distribution](dataset_distribution.csv) gives the training and test counts by category.

## Report results and evidence

- [Table 2](full_gallery_results.csv) gives the full-gallery retrieval metrics for base CLIP and the five LoRA checkpoints.
- [Table 3](epoch8_comparison.csv) compares base CLIP and LoRA epoch 8 in the full and known-category galleries.
- [Per-query rankings](report_evidence/query_rankings.csv) give the target rank, cosine scores and top three candidates for each evaluation. The target ranks can be used to recalculate recall at each cutoff and mean reciprocal rank in Table 2.
- [Paired rank changes](report_evidence/epoch8_rank_changes.csv) give the base and epoch-8 ranks for each query. Comparing these ranks reproduces the improved, worsened and unchanged counts in Table 3.
- [Run metadata](report_evidence/run_metadata.json) records the base model revision, checkpoint hashes, dependency versions and evaluation device.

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

The CSVs provide the results needed to recalculate the report tables. To run model inference again, obtain the photo dataset, the photo–caption CSVs and the adapter weights separately.
