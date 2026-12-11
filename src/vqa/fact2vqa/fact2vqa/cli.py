"""Run the agentic pipeline over the repository's reports CSV format."""

import argparse
import importlib
import os
from pathlib import Path
import sys
from threading import local

from dotenv import load_dotenv

from .exports import run_reports
from .pipeline import PROMPT_VERSION, Models, VQAPipeline

DEFAULT_GENERATION_MODEL = "gpt-6-luna"
DEFAULT_DECISION_MODEL = "gpt-6-luna"


def parse_args(argv=None):
    load_dotenv(Path.cwd() / ".env", override=False)
    parser = argparse.ArgumentParser(prog="fact2vqa",
                                     description="Fact2VQA: extract and verify facts, then generate and judge CT VQA pairs from a reports CSV.")
    parser.add_argument("--reports-file", type=Path, default=Path("validation_reports.csv"))
    parser.add_argument("--output-dir", type=Path,
                        help="Output directory (default: DATA_ROOT/outputs/agentic_v3)")
    parser.add_argument("--output-file", type=Path,
                        help="Final .jsonl export path; without --output-dir, audit checkpoints "
                             "use a sibling <file_stem>.checkpoint directory")
    parser.add_argument("--N", type=int, help="Process the first N CSV rows; default: all reports")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of reports processed concurrently (default: 1)")
    parser.add_argument("--save-every", type=int, default=25,
                        help="Checkpoint all three output files after this many new reports")
    parser.add_argument("--overwrite", action="store_true", help="Start fresh instead of resuming saved reports")
    parser.add_argument("--engine", choices=("python", "langgraph"), default="python")
    parser.add_argument("--models-module", help="Import a module exposing create_models() -> Models")
    parser.add_argument("--judge-api", choices=("decisions", "responses"),
                        help="Judge backend (default: decisions)")
    parser.add_argument("--model", help=f"GPTAPI generation model (default: {DEFAULT_GENERATION_MODEL})")
    agent_names = {"extract": "extractor", "fact-judge": "fact verifier",
                   "generate": "generator", "qa-judge": "VQA judge"}
    for role, agent in agent_names.items():
        parser.add_argument(f"--{role}-model", help=f"Override the {agent} agent's model")
    args = parser.parse_args(argv)
    if args.output_file is not None and args.output_file.suffix != ".jsonl":
        parser.error("--output-file must have a .jsonl extension")
    if args.output_dir is None and args.output_file is not None:
        args.output_dir = args.output_file.with_suffix(".checkpoint")
    if args.output_dir is None:
        data_root = Path(os.getenv("DATA_ROOT") or Path.cwd() / "workspace").expanduser()
        args.output_dir = data_root / "outputs" / f"agentic_{PROMPT_VERSION}"
    role_models = [args.extract_model, args.fact_judge_model, args.generate_model, args.qa_judge_model]
    if args.models_module:
        if args.model or any(role_models) or args.judge_api:
            parser.error("--models-module cannot be combined with model-name options")
    else:
        args.judge_api = args.judge_api or "decisions"
        if args.judge_api == "decisions" and any(
            name is not None and name != DEFAULT_DECISION_MODEL
            for name in (args.fact_judge_model, args.qa_judge_model)
        ):
            parser.error(f"The Decisions API currently supports {DEFAULT_DECISION_MODEL}; "
                         "use --judge-api responses for other judge models")
    if args.N is not None and args.N < 1:
        parser.error("--N must be at least 1")
    if args.save_every < 1:
        parser.error("--save-every must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def create_models(args):
    if args.models_module:
        models = importlib.import_module(args.models_module).create_models()
        if not isinstance(models, Models):
            raise TypeError("create_models() must return fact2vqa.Models")
        return models
    load_dotenv(Path.cwd() / ".env", override=False)
    # Reuse the repository's configured provider rather than introduce another SDK wrapper.
    repository = Path(__file__).resolve().parents[4]
    if (repository / "src" / "models" / "gpt.py").is_file():
        sys.path.insert(0, str(repository))
    from src.models.gpt import GPTAPI

    generation_default = args.model or DEFAULT_GENERATION_MODEL
    extract_name = args.extract_model or generation_default
    generate_name = args.generate_model or generation_default
    names = [extract_name, generate_name]
    if args.judge_api == "responses":
        names += [args.fact_judge_model or generation_default, args.qa_judge_model or generation_default]
    clients = {name: GPTAPI(name, max_retries=0) for name in dict.fromkeys(names)}
    def response_call(name):
        return lambda prompt: clients[name].inference(prompt)["response"]

    if args.judge_api == "decisions":
        from src.models.decisions import DecisionsAPI
        from .decision_judges import DecisionsJudge

        judge_names = [args.fact_judge_model or DEFAULT_DECISION_MODEL,
                       args.qa_judge_model or DEFAULT_DECISION_MODEL]
        judges = {name: DecisionsAPI(name, max_retries=0) for name in dict.fromkeys(judge_names)}
        fact_judge = DecisionsJudge(judges[judge_names[0]], "verify_facts")
        qa_judge = DecisionsJudge(judges[judge_names[1]], "audit")
    else:
        fact_judge = response_call(args.fact_judge_model or generation_default)
        qa_judge = response_call(args.qa_judge_model or generation_default)
    return Models(response_call(extract_name), fact_judge, response_call(generate_name), qa_judge)


class _ConfiguredPipeline:
    """Lazily reuse a separate pipeline and model clients in each worker thread."""

    def __init__(self, args):
        self.args = args
        self.prompt_version = PROMPT_VERSION
        self._local = local()

    def run(self, report, report_id):
        if not hasattr(self._local, "pipeline"):
            self._local.pipeline = VQAPipeline(create_models(self.args), engine=self.args.engine)
        return self._local.pipeline.run(report, report_id=report_id)


def main(argv=None):
    args = parse_args(argv)
    pipeline = _ConfiguredPipeline(args)
    run_reports(pipeline, args.reports_file, args.output_dir, n=args.N,
                save_every=args.save_every, overwrite=args.overwrite, workers=args.workers,
                output_file=args.output_file)


if __name__ == "__main__":
    main()
"""Command-line setup for the agentic CT VQA pipeline."""

import sys
from pathlib import Path

# Support both direct script execution and package execution from any cwd.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

