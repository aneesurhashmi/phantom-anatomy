"""Model contracts; IDs are assigned in code."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Texts = Annotated[list[Text], Field(min_length=1)]
Anatomy = Literal[
    "Left lung", "Right lung", "Lower airways", "Heart",
    "Pericardium", "Great vessels", "Mediastinal lymph nodes",
    "Thoracic esophagus", "Bones", "Liver", "Spleen", "Stomach",
    "Adrenal glands", "Kidneys", "Pancreas",
]

class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Fact(StrictModel):
    anatomical_object: Anatomy
    sub_anatomy: list[Text]
    fact: Text
    report_evidence: Texts


class QA(StrictModel):
    fact_ids: Texts
    question_type: Literal[
        "findings_grounding", "anatomy_status", "laterality", "sub_anatomy_localization"
    ]
    subtype: Literal["", "side_identification", "involvement_pattern", "side_comparison"]
    question: Text
    answer: Text

    @model_validator(mode="after")
    def check_type_contract(self):
        if len(self.fact_ids) != len(set(self.fact_ids)):
            raise ValueError("fact_ids must be unique")
        if self.question_type == "laterality":
            if not self.subtype:
                raise ValueError("laterality requires a named subtype")
        elif self.subtype != "":
            raise ValueError("non-laterality subtype must be empty")
        return self


class FactDecision(StrictModel):
    fact_id: Text
    accepted: bool
    reason: Text


class FactReview(StrictModel):
    decisions: list[FactDecision]


class QACheck(StrictModel):
    accepted: bool
    reason: Text


class QAReview(StrictModel):
    qa_id: Text
    accepted: bool
    reason: Text
    checks: dict[Literal["answer_support", "task_validity", "question_quality"], QACheck] | None = None

    @model_validator(mode="after")
    def check_verdicts(self):
        if self.checks is not None:
            if set(self.checks) != {"answer_support", "task_validity", "question_quality"}:
                raise ValueError("QA checks must cover each canonical criterion exactly once")
            if self.accepted != all(check.accepted for check in self.checks.values()):
                raise ValueError("QA acceptance must agree with all canonical check verdicts")
        return self


class QABatchReview(StrictModel):
    decisions: list[QAReview]
