"""Plain-text classification through the standard OpenAI Responses API."""

from openai import OpenAI

from ._openai import OPENAI_API_URL
from .decisions import DEFAULT_OPENAI_DECISION_MODEL


class ResponsesJudgeAPI:
    def __init__(self, model_name=None, *, client=None, **kwargs):
        self.model_name = model_name or DEFAULT_OPENAI_DECISION_MODEL
        kwargs.setdefault("max_retries", 0)
        self.model = client if client is not None else OpenAI(base_url=OPENAI_API_URL, **kwargs)

    def inference(self, input_data, questions):
        # Each record receives the same system and record instructions as Decisions.
        # There is no extra classification rubric or JSON-format instruction.
        answers = []
        for question in questions:
            response = self.model.responses.create(
                model=self.model_name,
                input=[*input_data, {"role": "user", "content": question["instructions"]}],
            )
            if getattr(response, "status", "completed") != "completed":
                raise ValueError("Responses API did not complete the judgment")
            label = response.output_text.strip()
            allowed = {choice["value"] for choice in question["choices"]}
            if label not in allowed:
                raise ValueError(f"Responses API returned an invalid judge label: {label!r}")
            answers.append({"type": "choice", "name": question["name"], "choice": label})
        return {"response": {"answers": answers}}
