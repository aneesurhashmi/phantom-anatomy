# Phantom Anatomy VQA: sample

`vqa_sample.jsonl` is a preview of the Phantom Anatomy chest CT VQA benchmark. It holds 60 VQA pairs, 10 from each of the six tasks, drawn at random (seed 0) from the 3,568-pair evaluation cohort. The rows use the same format as the full dataset.

**The full dataset will be released soon.**

The CT volumes are not included. Download them from [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) and match them by `volume_name`.

## Tasks

| Task (`task`) | Pairs in sample | Pairs in full cohort |
| --- | ---: | ---: |
| `anatomy_identification-present` | 10 | 1,000 |
| `anatomy_identification-missing` | 10 | 1,000 |
| `anatomy_status` | 10 | 630 |
| `laterality` | 10 | 375 |
| `sub_anatomy_localization` | 10 | 318 |
| `findings_grounding` | 10 | 245 |
| **Total** | **60** | **3,568** |

## Fields

One row per VQA pair.

| Field | Description |
| --- | --- |
| `id` | Unique pair ID, `<volume>__<qa_id>` |
| `volume_name` | CT-RATE volume file, such as `valid_1_a_1.nii.gz`; also the key of its report in CT-RATE |
| `qa_id` | Pair ID within the volume |
| `image_path` | Input CT, relative to the CT-RATE validation root (`dataset/valid/`) |
| `task` | One of the six tasks above |
| `subtype` | Laterality subtype (`side_identification`, `involvement_pattern`, `side_comparison`); otherwise null |
| `question`, `answer` | Question and reference answer (free text) |
| `anatomies` | Anatomies the pair refers to |
| `mask_paths` | One mask per anatomy, relative to the mask root; their union is the PROBE target region |
| `fact_ids`, `facts` | Report facts the pair was generated from: `fact_id`, `anatomical_object`, `sub_anatomy`, `fact`, and `report_evidence` (the supporting report sentences, verbatim) |

Join `image_path` with your CT-RATE validation folder and `mask_paths` with the folder written by `python -m src.segmentation.reproduce` (`$DATA_ROOT/data/ctrate_segmentations/final_masks` by default).

## License

The VQA pairs were generated from CT-RATE reports and are released under the same CC BY-NC-SA 4.0 license. Use of the CT volumes is governed by the CT-RATE terms.
