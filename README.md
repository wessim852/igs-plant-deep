# Tunisia Plant Dataset Training

This repository builds and evaluates an EfficientNet-B3 whole-plant classifier from the checked-in split manifests. The current training target is `efficientnet_b3_40class_v1`.

## Dataset

Training uses `splits/train.csv`, `splits/val.csv`, and `splits/test.csv`. Each row must include `local_path`, `train_label`, `source`, and either `source_record_id`, `observation_id`, or `local_path` for split-overlap checks.

The 40 training labels are defined in `src/data/labels.py`:

`aloe_vera`, `apricot`, `areca_palm`, `basil`, `bay_laurel`, `bougainvillea`, `cactus`, `camellia_japonica`, `chamomile`, `citrus`, `damask_rose`, `fig`, `grapevine`, `hibiscus`, `lavender`, `lemon_balm`, `mint`, `monstera`, `mulberry`, `oleander`, `olive`, `orchid`, `peace_lily`, `peperomia`, `pepper`, `plum`, `pomegranate`, `potato`, `rose`, `rosemary`, `rubber_plant`, `scented_geranium`, `snake_plant`, `spider_plant`, `strawberry`, `thyme`, `tomato`, `tulip`, `wheat`, and `zz_plant`.

Source labels are normalized through `SOURCE_TO_TRAIN_LABEL`; `grape` maps to `grapevine`, and lemon/orange/mandarin-clementine map to `citrus`.

## Plantique Import

`src/data/import_plantique.py` imports a local Plantique directory into `dataset/<label>/plantique/` and merges Plantique rows into:

- `metadata/combined_manifest.csv`
- `metadata/metadata_manifest.csv`
- `metadata/cleaned_manifest.csv`

Run it with:

```bash
PYTHONPATH=src/data python src/data/import_plantique.py --source /path/to/plantique_plants_dataset
```

The import records SHA-256, dimensions, average hash, local attribution, and unknown licenses. Download helper scripts are intentionally ignored by `.gitignore`, including `src/data/download_*.py`; the old tracked `src/download-allsources.py` helper was removed.

## Training

Install the Python dependencies listed in `requirements.txt`, then run:

```bash
PYTHONPATH=src/training python src/training/train.py
```

Defaults:

- model: ImageNet-pretrained EfficientNet-B3
- output directory: `outputs/efficientnet_b3_40class_v1`
- batch size: `4`
- stage 1: 5 frozen-backbone epochs at `1e-3`
- stage 2: 15 fine-tuning epochs at `1e-4`
- augmentations: longest-side resize, pad, horizontal flip, rotation, brightness/contrast, normalization

Training writes `label_encoder.json`, `metrics.json`, `metrics_curves.png`, class-distribution plots, `val_classification_report.*`, `test_classification_report.*`, and the best checkpoint at `checkpoints/best_model.pt`. The final reports are generated after reloading the best checkpoint.

Use `--max-batches N` for a short smoke run.

## Evaluation

Evaluate a saved checkpoint with:

```bash
PYTHONPATH=src/training python src/training/evaluate.py
```

Evaluation defaults to `outputs/efficientnet_b3_40class_v1/checkpoints/best_model.pt` and writes per-split classification reports, confusion matrices, source metrics, `evaluation_report.json`, and `RESULTS.md`. Reported metrics include Top-1 accuracy, Top-3 accuracy, macro F1, weighted F1, per-source metrics, and phenology-stratified accuracy for tomato, potato, and pepper.
