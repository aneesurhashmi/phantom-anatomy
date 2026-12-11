# Evaluation

```bash
python -m src.evaluation.llm_judge --input predictions.jsonl
python -m src.evaluation.metrics --input predictions_llm.jsonl
python -m src.evaluation.analyze_experiments --input predictions_llm.jsonl
```

The LLM judge labels semantic agreement with the reference answer as `correct`, `incorrect`, or `abstention`. It defaults to OpenAI Decisions, `gpt-6-luna`, batch size 50, and the [judge prompt](../../prompts/benchmarking/judge.txt). The alternative is `--provider openai-responses`. Use a fresh output path when changing the prompt.

## Metrics

- **Accuracy (Acc)** = correct / all judged responses
- **Abstention rate (Abst)** = abstentions / all judged responses
- **Coverage** = answered / all judged responses
- **Accuracy among answered** = correct / answered

Inference errors are counted separately. Empty denominators are undefined. Anatomy identification balanced accuracy averages present- and missing-anatomy recall.

`metrics` writes `evaluation_metrics.json` and CSV summaries. It uses the no-mask setting (`no_mask`) as the default paired reference. The analysis command writes condition rates, paired masking and perturbation effects, slice shuffling effects, label transitions, and `analysis_summary.json`.

Analysis pairs use model, task, report, VQA pair, anatomy, and run ID. Question text substitutes for a missing QA ID. Duplicate or incompatible pairs are excluded. Changes use percentage points. The default is 1,000 paired report-bootstrap samples. Use `--bootstrap-samples 0` to disable intervals.

Reference agreement and evidence sufficiency are separate measurements. Evidence-removal metrics require audited `evidence_sufficiency` labels of `insufficient` or `unanswerable`.
