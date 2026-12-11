# Fact2VQA

An agentic pipeline with two verified stages. An extractor agent proposes facts from the report and a verifier agent accepts them. A generator agent then writes VQA pairs from the accepted facts, and a judge agent keeps or rejects each pair. See the [pipeline diagram](SCHEMATICS.md) and [prompts](../../../prompts/agentic_v3/).

## Generate

From the repository root:

```bash
python -m src.vqa.fact2vqa --reports-file reports.csv --output-dir outputs
```

The CSV requires `VolumeName`, `Findings_EN`, and `Impressions_EN`. Identical report text is processed once and mapped back to each volume.

Set `OPENAI_API_KEY` for hosted models. The extractor and generator use Responses. The fact verifier and VQA judge default to Decisions. All four agents default to `gpt-6-luna`. Use `--model` or the agent flags (`--extract-model`, `--fact-judge-model`, `--generate-model`, `--qa-judge-model`) to override them. Use `--judge-api responses` for Responses-based verification.

Use `--N` for a trial, `--workers` for report concurrency, and `--save-every` for checkpoint frequency. Rerun with the same input to resume. Use `--output-file FILE.jsonl` for a custom export path or `--overwrite` to start over.

| Output | Contents |
| --- | --- |
| `qa_facts.jsonl` | One record per report with `report_id`, `report`, accepted `facts`, and accepted `vqa_pairs` |
| `generation_pipeline/facts.json` | Fact candidates, verdicts, and model responses |
| `generation_pipeline/qa.json` | QA candidates, verdicts, and model responses |

VQA records reference facts by `fact_ids`. The VQA judge checks answer support, task validity, and question quality. In code and prompts the VQA judge is called `audit` and the fact verifier `verify_facts`.

Pass `--models-module MODULE` for a custom provider with `create_models() -> fact2vqa.Models`. Install `langgraph` to use `--engine langgraph`.
