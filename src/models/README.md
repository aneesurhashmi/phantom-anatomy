# Inference models

Use Conda to install the local model environments.

```bash
python -m scripts.mllms.setup_benchmarking
```

Environments go under `ENV_ROOT`. Use `--source-revision SOURCE=GIT_REF` to pin upstream code. Resolved revisions go to `MODEL_ROOT/source_revisions.json`. See the [model registry](../bench/masked_vqa_models.py) for checkpoint and decoding defaults.

| Runner | Paper name | Conda environment | Input |
| --- | --- | --- | --- |
| `ctchat` | CT-Chat | `ctchat_vlm` | Volume |
| `m3d` | M3D | `m3d_vlm` | Volume |
| `med3dvlm` | Med3DVLM | `med3dvlm` | Volume |
| `merlin` | Merlin | `merlin_vlm` | Volume |
| `radfm` | RadFM | `radfm_vlm` | Volume |
| `nv_reason_ct` | NV-Reason-CT | `nv_reason_ct` | Volume |
| `vila_m3` | VILA-M3 | `vila_m3` | Axial slice and VISTA3D |
| `medgemma` | MedGemma | `medgemma_vlm` | Up to 85 axial slices |
| `lingshu` | Lingshu | `medevalkit_vlm` | Up to 32 axial slices |
| `gpt6.1sol` | GPT-6.1 Sol | Core Python | Up to eight axial slices |

Use gated checkpoint access where required. CT-CHAT needs the adapter, Llama 3.1 70B base, and CT-CLIP v2 encoder under `MODEL_ROOT/CT-CHAT`. Download the adapter with `python -m src.data.ct_rate.download_ctchat_model`. RadFM needs its weights and `Language_files/` under `MODEL_ROOT/radfm`. VILA-M3 needs [VISTA3D assets](model_specs/vila-m3/README.md).

Set `OPENAI_API_KEY` for GPT. GPT text and CT-image inference use the OpenAI [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create). The runner accepts `--model-path` for a checkpoint or supported model ID. Fact2VQA accepts `--model` for text generation.

```bash
"${ENV_ROOT:-${DATA_ROOT:-$PWD/workspace}/envs}/m3d_vlm/bin/python" -m src.bench.run_masked_vqa \
  --model m3d --input "${DATA_ROOT:-$PWD/workspace}/outputs/agentic_v3/qa_facts.jsonl" \
  --perturbations no_mask --limit 1
```
