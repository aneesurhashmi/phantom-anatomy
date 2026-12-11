# Segmentation

Run from the repository root after downloading the CT-RATE validation volumes. Use a GPU and have Python 3.10 available for the model environments.

```bash
python -m src.segmentation.reproduce
```

The runner installs SAT, TotalSegmentator, and CADS, runs the three models, and combines their labels by voxel-wise union into masks for the study's 15 anatomical structures and their first-level sub-anatomies. Set `--torch-index-url` for a specific PyTorch wheel index. Use `--source-revision MODEL=GIT_REF` to pin each upstream checkout. Setup records revisions in `$SEGMENTATION_MODEL_ROOT/manifest.json`.

Use `--skip-setup` to reuse installed environments. Completed model outputs and existing combined masks are reused. Pass `--overwrite-masks` to rebuild the combined masks. For a different CT tree, pass `--input-dir` and use a separate `--segmentation-root`.

The default output root is `$DATA_ROOT/data/ctrate_segmentations`. It contains the per-model outputs under `SAT/`, `TS/`, and `CADS/`, the combined masks under `final_masks/<case>/<series>/<scan>/<organ>/`, and `final_mask_voxel_sums.csv`. The [organ mapping](../../assets/sat_ts_cads_masks_main_organ.json) uses the [SAT vocabulary](../../assets/sat_ct_labels.json) and [TS and CADS label maps](../../assets/segmentation_combined_label_maps.json) to define the voxel-wise unions.

To install separately, run `python -m src.segmentation.setup_models`. For individual model runs, use `python -m src.segmentation.run_seg_models --help` and select `--cads-output-format parts` for CADS.
