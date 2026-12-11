"""Five forward-only steps. No repair edges, retries, tools, or provider coupling."""

import copy
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypedDict

from pydantic import ValidationError

from .schemas import QA, Fact, FactReview, QABatchReview

ModelCall = Callable[[str], str]
PROMPT_VERSION = "v3"
PROMPTS = Path(__file__).resolve().parents[4] / "prompts" / f"agentic_{PROMPT_VERSION}"
STAGE_PROMPT_FILES = {
    "extract": ("extract.txt", "fact_rules.txt"),
    "verify_facts": ("verify_facts.txt",),
    "generate": ("generate.txt", "task_rules.txt"),
    "audit": ("audit.txt", "audit_rules.txt"),
}


@dataclass(frozen=True)
class Models:
    extract: ModelCall
    verify_facts: ModelCall
    generate: ModelCall
    audit: ModelCall


class State(TypedDict, total=False):
    report: str
    report_id: str
    facts: list[dict]
    vqa_pairs: list[dict]
    errors: list[dict]
    model_calls: list[dict]
    result: dict


def _prompt(stage: str, schema: dict, payload: dict, prompt_dir: Path = PROMPTS) -> str:
    """Load only this role's rules; serialize candidate text as data."""
    parts = [prompt_dir.joinpath(name).read_text(encoding="utf-8")
             for name in STAGE_PROMPT_FILES[stage]]
    return (
        f"STAGE: {stage}\n" + "\n".join(parts)
        + "\nOUTPUT_SCHEMA_JSON:\n" + json.dumps(schema, ensure_ascii=False)
        + "\nINPUT_DATA_JSON:\n" + json.dumps(payload, ensure_ascii=False)
    )


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _no_constants(value):
    raise ValueError(f"non-JSON constant: {value}")


def _ask(model, prompt, stage, state):
    """One call only. Keep raw responses even when parsing/validation fails."""
    trace = {"stage": stage, "raw_response": None}
    state["model_calls"].append(trace)
    try:
        raw = model(prompt)
        if not isinstance(raw, str):
            raise TypeError("model function must return a string")
        trace["raw_response"] = raw
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if lines[0].strip() in {"```", "```json"}:
                text = "\n".join(lines[1:-1])
        return json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_no_constants)
    except Exception as exc:
        trace["error"] = type(exc).__name__
        state["errors"].append({"stage": stage, "reason": f"model/JSON error: {type(exc).__name__}"})
        return None
    finally:
        metadata = getattr(model, "last_call_metadata", None)
        if metadata is not None:
            trace["provider_metadata"] = copy.deepcopy(metadata)


def _records(payload, key, prefix, schema, state, stage):
    if not isinstance(payload, dict) or set(payload) != {key} or not isinstance(payload[key], list):
        if payload is not None:
            state["errors"].append({"stage": stage, "reason": f"expected only an array key: {key}"})
        return []
    records = []
    for index, candidate in enumerate(payload[key], 1):
        record = {
            f"{prefix}_id": f"{'f' if prefix == 'fact' else 'q'}{index:03d}",
            "candidate": candidate, "accepted": False, "reasons": [], "judge": None,
        }
        try:
            schema.model_validate(candidate)
        except ValidationError as exc:
            record["reasons"].extend(
                f"schema: {'.'.join(map(str, e['loc'])) or 'item'}: {e['msg']}"
                for e in exc.errors(include_input=False, include_url=False)
            )
        records.append(record)
    return records


def _data(record, kind):
    return {f"{kind}_id": record[f"{kind}_id"], **record["candidate"]}


def _collection_schema(key, model):
    return {"type": "object", "additionalProperties": False, "required": [key],
            "properties": {key: {"type": "array", "items": model.model_json_schema()}}}


def _qa_checks(candidate, accepted_facts):
    """Apply anatomy compatibility and paired-lung eligibility rules."""
    references = [accepted_facts.get(fid) for fid in candidate["fact_ids"]]
    if any(fact is None for fact in references):
        return ["references a missing or rejected fact"]
    groups = {fact["anatomical_object"] for fact in references}
    # Paired lungs are as distinct groups. Tasks may need both
    # groups (for example, bilateral status or involvement pattern), but
    # unrelated anatomical groups must never be combined.
    if len(groups) != 1 and not groups <= {"Left lung", "Right lung"}:
        return ["referenced facts do not share a compatible anatomical group"]
    if candidate["question_type"] == "laterality" and not groups <= {
        "Left lung", "Right lung", "Kidneys", "Adrenal glands", "Bones", "Lower airways",
    }:
        return ["group is ineligible for laterality"]
    return []


class VQAPipeline:
    def __init__(self, models: Models, engine: str = "python"):
        self.models = models
        self.engine = engine
        self.prompt_version = PROMPT_VERSION
        self.prompt_dir = PROMPTS
        self.fact_schema = Fact
        self.qa_schema = QA
        self.qa_checks = _qa_checks
        self.graph = None
        if engine == "python":
            return
        if engine != "langgraph":
            raise ValueError("engine must be 'python' or 'langgraph'")
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(State)
        for name, node in [
            ("extract", self._extract), ("verify_facts", self._verify),
            ("generate", self._generate), ("audit", self._audit),
            ("validate", self._validate),
        ]:
            builder.add_node(name, node)
        chain = [START, "extract", "verify_facts", "generate", "audit", "validate", END]
        for source, target in zip(chain, chain[1:]):
            builder.add_edge(source, target)
        self.graph = builder.compile()

    def run(self, report: str, report_id: str = "") -> dict:
        if not isinstance(report, str) or not isinstance(report_id, str):
            raise TypeError("report and report_id must be strings")
        state = {
            "report": report, "report_id": report_id, "facts": [], "vqa_pairs": [],
            "errors": [], "model_calls": [],
        }
        if self.graph is not None:
            state = self.graph.invoke(state)
        else:
            for node in (self._extract, self._verify, self._generate, self._audit, self._validate):
                state = node(state)
        return state["result"]

    def _extract(self, input_state):
        state = copy.deepcopy(input_state)
        prompt = _prompt("extract", _collection_schema("facts", self.fact_schema),
                         {"report": state["report"]}, self.prompt_dir)
        payload = _ask(self.models.extract, prompt, "extract", state)
        state["facts"] = _records(payload, "facts", "fact", self.fact_schema, state, "extract")
        for record in state["facts"]:
            if record["reasons"]:
                continue
            if any(evidence not in state["report"] for evidence in record["candidate"]["report_evidence"]):
                record["reasons"].append("evidence is not an exact report substring")
        return state

    def _verify(self, input_state):
        state = copy.deepcopy(input_state)
        candidates = [f for f in state["facts"] if not f["reasons"]]
        prompt = _prompt("verify_facts", FactReview.model_json_schema(), {
            "report": state["report"], "facts": [_data(f, "fact") for f in candidates],
        }, self.prompt_dir)
        payload = _ask(self.models.verify_facts, prompt, "verify_facts", state)
        try:
            review = FactReview.model_validate(payload)
            expected = {f["fact_id"] for f in candidates}
            actual = [d.fact_id for d in review.decisions]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("fact decisions must cover each supplied ID exactly once")
        except (ValidationError, ValueError) as exc:
            for record in candidates:
                record["reasons"].append("fact judge response invalid or incomplete")
            state["errors"].append({"stage": "verify_facts", "reason": f"invalid judge response: {type(exc).__name__}"})
            return state
        decisions = {d.fact_id: d for d in review.decisions}
        for record in candidates:
            decision = decisions[record["fact_id"]]
            record["judge"] = decision.model_dump()
            record["accepted"] = decision.accepted
            if not decision.accepted:
                record["reasons"].append(decision.reason)
        return state

    def _generate(self, input_state):
        state = copy.deepcopy(input_state)
        facts = [f for f in state["facts"] if f["accepted"]]
        if not facts:
            return state
        # Deliberately never serialize state['report'] or rejected candidates here.
        prompt = _prompt("generate", _collection_schema("vqa_pairs", self.qa_schema), {
            "accepted_facts": [_data(f, "fact") for f in facts],
        }, self.prompt_dir)
        payload = _ask(self.models.generate, prompt, "generate", state)
        state["vqa_pairs"] = _records(payload, "vqa_pairs", "qa", self.qa_schema, state, "generate")
        by_id = {f["fact_id"]: f["candidate"] for f in facts}
        for record in state["vqa_pairs"]:
            if not record["reasons"]:
                record["reasons"].extend(self.qa_checks(record["candidate"], by_id))
        return state

    def _audit(self, input_state):
        state = copy.deepcopy(input_state)
        candidates = [q for q in state["vqa_pairs"] if not q["reasons"]]
        if not candidates:
            return state
        facts = [_data(f, "fact") for f in state["facts"] if f["accepted"]]
        cited_ids = {fid for q in candidates for fid in q["candidate"]["fact_ids"]}
        # Send the rules once and each cited fact once for the entire report batch.
        prompt = _prompt("audit", QABatchReview.model_json_schema(), {
            "vqa_pairs": [_data(q, "qa") for q in candidates],
            "supporting_facts": [f for f in facts if f["fact_id"] in cited_ids],
        }, self.prompt_dir)
        payload = _ask(self.models.audit, prompt, "audit", state)
        try:
            batch = QABatchReview.model_validate(payload)
            expected = {q["qa_id"] for q in candidates}
            actual = [d.qa_id for d in batch.decisions]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("QA decisions must cover each supplied ID exactly once")
        except (ValidationError, ValueError) as exc:
            for record in candidates:
                record["reasons"].append("QA judge response invalid or incomplete")
            state["errors"].append({"stage": "audit",
                                    "reason": f"invalid batch judge response: {type(exc).__name__}"})
            return state
        reviews = {d.qa_id: d for d in batch.decisions}
        for record in candidates:
            review = reviews[record["qa_id"]]
            record["judge"] = review.model_dump(exclude_none=True)
            record["accepted"] = review.accepted
            if not review.accepted:
                record["reasons"].append(review.reason)
        return state

    def _validate(self, input_state):
        state = copy.deepcopy(input_state)
        facts = {f["fact_id"]: f["candidate"] for f in state["facts"] if f["accepted"]}
        seen = set()
        seen_tasks = set()
        for record in state["vqa_pairs"]:
            if not record["accepted"]:
                continue
            candidate = record["candidate"]
            failures = self.qa_checks(candidate, facts)
            signature = tuple(" ".join(candidate[key].lower().split()) for key in ("question", "answer"))
            task_signature = (
                candidate["question_type"], candidate["subtype"],
                tuple(sorted(candidate["fact_ids"])), signature[1],
            )
            if signature in seen:
                failures.append("duplicate canonical question and answer")
            elif task_signature in seen_tasks:
                failures.append("duplicate task: same type, subtype, facts, and answer")
            if failures:
                record["accepted"] = False
                record["reasons"].extend(failures)
            else:
                seen.add(signature)
                seen_tasks.add(task_signature)
        used = Counter(fid for q in state["vqa_pairs"] if q["accepted"] for fid in q["candidate"]["fact_ids"])
        for record in state["facts"]:
            record["used_by_accepted_qa"] = bool(used[record["fact_id"]])
        state["result"] = {
            "prompt_version": self.prompt_version,
            "report_id": state["report_id"], "report": state["report"],
            "facts": state["facts"], "vqa_pairs": state["vqa_pairs"],
            "errors": state["errors"],
            "model_calls": state["model_calls"],
            "summary": {
                "facts_total": len(state["facts"]),
                "facts_accepted": sum(f["accepted"] for f in state["facts"]),
                "qas_total": len(state["vqa_pairs"]),
                "qas_accepted": sum(q["accepted"] for q in state["vqa_pairs"]),
            },
        }
        return state


def accepted_dataset(result: dict, *, include_unused_facts: bool = False) -> dict:
    """Accepted training data; optionally keep accepted facts without retained QAs."""
    # Ignore the retired field when projecting an older saved result.
    qas = [{key: value for key, value in _data(q, "qa").items() if key != "paraphrases"}
           for q in result["vqa_pairs"] if q["accepted"]]
    used = {fid for q in qas for fid in q["fact_ids"]}
    return {"facts": [_data(f, "fact") for f in result["facts"]
                      if f["accepted"] and (include_unused_facts or f["fact_id"] in used)], "vqa_pairs": qas}
