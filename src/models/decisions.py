"""Typed classification through the OpenAI Decisions API."""

from openai import OpenAI

from ._openai import OPENAI_API_URL

DEFAULT_OPENAI_DECISION_MODEL = "gpt-6-luna"


class DecisionsAPI:
    def __init__(self, model_name=None, *, client=None, **kwargs):
        self.model_name = model_name or DEFAULT_OPENAI_DECISION_MODEL
        kwargs.setdefault("max_retries", 0)
        self.model = client if client is not None else OpenAI(base_url=OPENAI_API_URL, **kwargs)
        if not hasattr(self.model, "decisions"):
            raise RuntimeError(
                "The Decisions API requires openai>=3.26.0; upgrade the OpenAI SDK."
            )

    def inference(self, input_data, questions):
        """Return the complete typed answer distribution and usage for auditing."""
        response = self.model.decisions.create(
            model=self.model_name, input=input_data, questions=questions,
        )
        return {"response": response.model_dump(mode="json")}
