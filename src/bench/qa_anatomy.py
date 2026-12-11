"""Canonical QA anatomy sets, shared by inference, judging, and analysis.

``anatomies`` is authoritative. ``anatomy`` is a legacy singleton alias only;
multi-anatomy QAs never receive an invented aggregate organ label.
"""

import json


def anatomy_names(value):
    if isinstance(value, dict):
        value = value.get("anatomies") if "anatomies" in value else value.get("anatomy")
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    return tuple(sorted({str(name).strip() for name in value if name and str(name).strip()}))


def anatomy_fields(value):
    names = anatomy_names(value)
    return {"anatomies": list(names), "anatomy_count": len(names),
            "anatomy": names[0] if len(names) == 1 else None}


def anatomy_identity(value):
    names = anatomy_names(value)
    return names[0] if len(names) == 1 else json.dumps(names, ensure_ascii=False)


def anatomy_groups(row, fields):
    """Expand only anatomy summaries; overall/task summaries retain one QA row."""
    if "anatomy" not in fields:
        return [row]
    return [dict(row, anatomy=name) for name in anatomy_names(row) or ("unknown",)]
