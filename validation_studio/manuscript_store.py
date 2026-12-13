"""Run-bound editorial decisions, separate from frozen scientific evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
import threading

from .runtime import now, read_json, write_json


class ReviewConflict(ValueError):
    """Evidence or the saved decision revision changed after the browser read it."""


_locks: dict[str, threading.RLock] = {}
_lock_guard = threading.Lock()


def _lock(directory: Path):
    with _lock_guard:
        return _locks.setdefault(str(directory.resolve()), threading.RLock())


def _fingerprint(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("A valid manuscript source fingerprint is required.")
    return value


def _selection(value=None):
    value = value or {}
    if not isinstance(value, dict):
        raise ValueError("The manuscript selection must be an object.")
    primary = value.get("primary_scenario_id")
    scenarios = value.get("scenario_ids")
    if primary is not None and not isinstance(primary, str):
        raise ValueError("The primary scenario must be an identifier.")
    if scenarios is not None and (not isinstance(scenarios, list) or not all(isinstance(x, str) for x in scenarios)):
        raise ValueError("Scenario identifiers must be a list of strings.")
    return {"primary_scenario_id": primary, "scenario_ids": scenarios}


def _edits(review):
    result = {}
    for item in [*review.get("edits", []), *review.get("run_paragraphs", [])]:
        identifier = item.get("id")
        if not identifier or identifier in result:
            raise ValueError("Manuscript paragraphs need distinct, stable identifiers.")
        result[identifier] = item
    return result


def _defaults(review):
    return {key: {"status": "pending", "text": str(item.get("after", "")), "notes": ""}
            for key, item in _edits(review).items()}


def _state_path(directory, fingerprint):
    return Path(directory) / "manuscript_decisions" / (_fingerprint(fingerprint) + ".json")


def _history(directory):
    entries = []
    for path in (Path(directory) / "manuscript_decisions").glob("*.json"):
        value = read_json(path, {})
        if value.get("source_fingerprint") != path.stem:
            continue
        counts = {key: sum(d.get("status") == key for d in value.get("decisions", {}).values())
                  for key in ("pending", "accepted", "rejected")}
        entries.append({key: value.get(key) for key in ("source_fingerprint", "revision", "saved_at", "selection")} | {"counts": counts})
    return sorted(entries, key=lambda item: item.get("saved_at") or "", reverse=True)


def _packet(directory, selection=None):
    from .manuscript import build_manuscript_review
    chosen = _selection(selection)
    return build_manuscript_review(Path(directory), **chosen)


def _wrap(directory, review):
    fingerprint = _fingerprint(review.get("source_fingerprint"))
    state = read_json(_state_path(directory, fingerprint), {})
    decisions = _defaults(review)
    decisions.update({key: value for key, value in state.get("decisions", {}).items() if key in decisions})
    return {"review": review, "source_fingerprint": fingerprint, "decisions": decisions,
            "revision": int(state.get("revision", 0)), "saved_at": state.get("saved_at"),
            "selection": review.get("selection", {}), "history": _history(directory)}


def get_manuscript(directory, selection=None):
    directory = Path(directory)
    with _lock(directory):
        return _wrap(directory, _packet(directory, selection))


def _validate_decisions(review, supplied):
    if not isinstance(supplied, dict):
        raise ValueError("Decisions must be keyed by manuscript paragraph identifier.")
    items = _edits(review)
    unknown = set(supplied) - set(items)
    if unknown:
        raise ValueError("Unknown manuscript paragraph identifiers: " + ", ".join(sorted(unknown)[:5]))
    decisions = _defaults(review)
    for key, value in supplied.items():
        if not isinstance(value, dict) or value.get("status") not in {"pending", "accepted", "rejected"}:
            raise ValueError("Each paragraph needs a pending, accepted or rejected decision.")
        text, notes = value.get("text", decisions[key]["text"]), value.get("notes", "")
        if not isinstance(text, str) or not isinstance(notes, str) or len(text) > 200000 or len(notes) > 50000:
            raise ValueError("Paragraph text and notes must be text within the supported document size.")
        if value["status"] == "accepted" and not text.strip():
            raise ValueError("An accepted paragraph cannot be empty.")
        decisions[key] = {"status": value["status"], "text": text, "notes": notes}
    accepted = {key for key, value in decisions.items() if value["status"] == "accepted"}
    for key in sorted(accepted):
        conflict = accepted.intersection(items[key].get("conflicts_with", [])) - {key}
        if conflict:
            raise ReviewConflict(f"{key} and {sorted(conflict)[0]} replace overlapping source text. Keep one accepted replacement and merge any desired wording into it.")
    return decisions


def _snapshot_text(review, decisions):
    from .manuscript import render_html, render_markdown
    return {"draft.md": render_markdown(review, decisions),
            "review.html": render_html(review, decisions, artifact_prefix="../")}


def _write_snapshot(directory, wrapper, rendered=None):
    """Keep the bundle's editable overview synchronized with the last save."""
    rendered = rendered if rendered is not None else _snapshot_text(wrapper["review"], wrapper["decisions"])
    out = Path(directory) / "artifacts" / "manuscript"
    write_json(out / "review.json", wrapper)
    for filename, text in rendered.items():
        descriptor, temporary = tempfile.mkstemp(prefix=".pending-", dir=out)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
            os.replace(temporary, out / filename)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def save_manuscript(directory, payload):
    directory = Path(directory)
    if not isinstance(payload, dict):
        raise ValueError("A manuscript decision object is required.")
    with _lock(directory):
        expected = _fingerprint(payload.get("source_fingerprint"))
        review = _packet(directory, payload.get("selection"))
        if review["source_fingerprint"] != expected:
            raise ReviewConflict("The run evidence or selected scenarios changed. Reload the manuscript step; previous decisions remain in its history.")
        previous = read_json(_state_path(directory, expected), {})
        revision = payload.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision != int(previous.get("revision", 0)):
            raise ReviewConflict("These decisions were updated in another view. Reload before saving so that newer work is preserved.")
        decisions = _validate_decisions(review, payload.get("decisions"))
        rendered = _snapshot_text(review, decisions)
        state = {"schema_version": 1, "run_id": directory.name, "source_fingerprint": expected,
            "selection": deepcopy(review.get("selection", {})), "revision": revision + 1,
            "saved_at": now(), "decisions": decisions,
            "note": "Acceptance is an editorial decision and does not resolve missing analyses, author facts or reviewer requests."}
        write_json(_state_path(directory, expected), state)
        # Keep each source-bound decision history in the downloadable evidence
        # package without making it an input to model or comparison checksums.
        write_json(directory / "artifacts" / "manuscript" / "decisions" / (expected + ".json"), state)
        wrapper = _wrap(directory, review)
        _write_snapshot(directory, wrapper, rendered)
        return wrapper


def historical_decisions(directory, fingerprint):
    state = read_json(_state_path(directory, fingerprint))
    if state is None:
        raise FileNotFoundError("No decisions were saved for this evidence fingerprint.")
    return state


def export_manuscript(directory, file_format, selection=None):
    from .manuscript import render_html, render_markdown
    if file_format not in {"json", "md", "html"}:
        raise ValueError("Choose JSON, Markdown or HTML for the manuscript export.")
    wrapper = get_manuscript(directory, selection)
    review, decisions = wrapper["review"], wrapper["decisions"]
    if file_format == "json":
        content = json.dumps(wrapper, ensure_ascii=False, indent=2, allow_nan=False)
    elif file_format == "md":
        content = render_markdown(review, decisions)
    else:
        content = render_html(review, decisions)
    return content, wrapper


def write_manuscript_artifacts(directory, *, _publication_finalizing=False):
    """Generate initial manuscript material after verified publication."""
    from .manuscript import build_manuscript_review
    directory = Path(directory)
    if _publication_finalizing:
        wrapper = _wrap(directory, build_manuscript_review(directory, _publication_finalizing=True))
    else:
        wrapper = get_manuscript(directory)
    review, decisions = wrapper["review"], wrapper["decisions"]
    _write_snapshot(directory, wrapper)
    return {"status": "available", "source_fingerprint": review["source_fingerprint"],
        "reviewer_comments": len(review.get("comments", [])), "paragraph_drafts": len(_edits(review)),
        "files": {"json": "manuscript/review.json", "markdown": "manuscript/draft.md", "html": "manuscript/review.html"},
        "note": "Review the final manuscript step; no paragraph is automatically accepted."}
