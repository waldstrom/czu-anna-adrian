"""Sequential, persistent file-by-file inference for the local desktop service."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import logging
import threading
import uuid

from fastapi import HTTPException
import psutil

from .field_jobs import ID, MAX_BATCH_RANGES, MAX_RANGES
from .runtime import now, read_json, write_json


POLL_SECONDS = .2
ACTIVE = {"running", "pausing", "paused", "cancelling"}


def _live_worker(job):
    # A crashed server can leave a real subprocess behind, even before it
    # has written its PID. Match the full worker invocation, never a PID alone.
    for process in psutil.process_iter(["cmdline"]):
        command = process.info["cmdline"] or []
        if command[-3:] == ["-m", "validation_studio.field_jobs", str(job)]:
            return process
    return None


class BatchQueue:
    """One owner and one worker slot, shared with direct Desktop.launch calls.

    Each batch has one atomic document. Save the next job ID *before* launching
    it, so a restart can reconcile the worker's own commit with the file list.
    The scheduler is owned by the ASGI lifespan, independent of open tabs.
    """

    def __init__(self, desktop, analysis):
        self.desktop = desktop
        self.analysis = analysis
        self.folder = desktop.jobs.parent / "batches"
        self.active = None
        self.paused = False
        self.reader = False
        self.inherited = None

    @contextmanager
    def service(self):
        from .engine import _validation_output_lock
        with ExitStack() as resources:
            try:
                resources.enter_context(_validation_output_lock(self.folder))
            except ValueError:
                # Another Studio in this workspace still owns the queue.
                self.reader = True
                yield
                return
            self.reader = False
            for batch in self._all():
                if batch["status"] in ACTIVE:
                    self._interrupt(batch, startup=True)
            closing = threading.Event()
            thread = threading.Thread(target=self._schedule, args=(closing,), name="field-queue", daemon=True)
            thread.start()
            try:
                yield
            finally:
                closing.set()
                thread.join()
                with self.desktop.lock:
                    self.desktop.stop()
                    if self.active and not self.paused:
                        self._interrupt(self._load(self.active))

    def _all(self):
        for path in self.folder.glob("*.json"):
            batch = read_json(path)
            if batch and ID.fullmatch(path.stem) and batch.get("id") == path.stem:
                yield batch

    def _load(self, key):
        batch = read_json(self.folder / f"{key}.json") if ID.fullmatch(key) else None
        if not batch or batch.get("id") != key:
            raise HTTPException(404, "Unknown inference batch.")
        return batch

    def _save(self, batch):
        batch["updated"] = now()
        write_json(self.folder / (batch["id"] + ".json"), batch)
        self.active = batch["id"] if batch["status"] in ACTIVE else None
        self.paused = batch["status"] == "paused"

    def _job(self, item):
        if item["job"] and ID.fullmatch(item["job"]):
            return read_json(self.desktop.jobs / item["job"] / "status.json")

    def _view(self, batch, *, runs=True):
        view = {k: v for k, v in batch.items() if k != "options"}
        view["items"] = []
        for item in batch["items"]:
            entry = {k: v for k, v in item.items() if k != "ranges"}
            if runs:
                entry["run"] = self._job(item)
            view["items"].append(entry)
        return view

    def history(self):
        return sorted((self._view(b, runs=False) for b in self._all()), key=lambda b: b["created"], reverse=True)

    def get(self, key):
        with self.desktop.lock:
            return self._view(self._load(key))

    def require_owner(self, batch_id=None):
        if self.reader:
            raise HTTPException(409, "Another Studio manages this workspace. Use that window for analyses.")
        if batch_id and self.active != batch_id:
            raise HTTPException(409, "This batch is no longer active. Check its status in Run history.")
        if self.active != batch_id:
            raise HTTPException(409, "A batch owns the analysis queue. Finish or cancel it in Run history.")

    def protect_source(self, key):
        self.require_owner(self.active)
        if self.active:
            for item in self._load(self.active)["items"]:
                if any(entry["source"] == key for entry in item["ranges"]):
                    raise HTTPException(409, "This recording belongs to an open batch. Finish or cancel it first.")

    def _idle(self):
        self.require_owner()
        if self.desktop.check():
            raise HTTPException(409, "Wait for the current analysis before starting a batch.")

    def create(self, spec):
        with self.desktop.lock:
            self._idle()
            if spec.mode != "inference" or not 1 <= len(spec.ranges) <= MAX_BATCH_RANGES:
                raise HTTPException(422, f"Choose inference and 1–{MAX_BATCH_RANGES:,} recording ranges per batch.")
            if spec.interval and spec.interval.stop - spec.interval.start < 1000:
                raise HTTPException(422, "Select at least one complete second of recording time.")
            model, _, labels = self.desktop.references(spec)
            groups = {}
            by_source, order = {}, {}
            for entry in spec.ranges:
                key = entry.source
                if not ID.fullmatch(key):
                    raise HTTPException(422, "Invalid recording reference.")
                if key not in by_source:
                    info = read_json(self.desktop.sources / key / "source.json", {})
                    group = info.get("group_id") or key
                    order[key] = info.get("part_index", 1)
                    by_source[key] = groups.setdefault(group, dict(group_id=group, name=info.get("name", key),
                        status="queued", job=None, attempts=0, error=None, ranges=[]))
                by_source[key]["ranges"].append(entry.model_dump())
            for item in groups.values():
                item["ranges"].sort(key=lambda r: (order[r["source"]], r["first"]))
            batch = dict(id=uuid.uuid4().hex, created=now(), status="running", model=model, device=spec.device,
                         labels=labels["name"] if labels else None, threshold=spec.threshold,
                         vedba_source=spec.vedba_source, interval=spec.interval.model_dump() if spec.interval else None,
                         options=spec.model_dump(exclude={"ranges"}), items=list(groups.values()))
            self._save(batch)
            return self._view(batch)

    def change(self, key, action, index=None):
        with self.desktop.lock:
            batch = self._load(key)
            state = batch["status"]
            if index is not None:
                if action != "retry" or not 0 <= index < len(batch["items"]):
                    raise HTTPException(422, "Choose a file in this batch for retry.")
                if batch["items"][index]["status"] != "failed":
                    raise HTTPException(409, "Only failed files can be retried.")
            if action == "retry" and state == "failed":
                self._idle()
                targets = batch["items"] if index is None else [batch["items"][index]]
                for item in targets:
                    if item["status"] == "failed":
                        item.update(status="queued", job=None, error=None)
                batch["status"] = "running"
            else:
                self.require_owner(key)
                if action == "pause" and state == "running":
                    batch["status"] = "pausing" if self._item(batch, "running") else "paused"
                elif action == "resume" and state == "paused":
                    batch["status"] = "running"
                elif action == "cancel" and state in {"running", "paused", "pausing"}:
                    for item in batch["items"]:
                        if item["status"] == "queued":
                            item["status"] = "cancelled"
                    batch["status"] = "cancelling" if self._item(batch, "running") else "cancelled"
                else:
                    raise HTTPException(409, "This batch changed. Refresh its status and try again.")
            self._save(batch)
            return self._view(batch)

    @staticmethod
    def _item(batch, state):
        return next((i for i in batch["items"] if i["status"] == state), None)

    def _finish(self, batch):
        if batch["status"] == "cancelling":
            batch["status"] = "cancelled"
        elif not self._item(batch, "queued"):
            batch["status"] = "failed" if self._item(batch, "failed") else "completed"
        elif batch["status"] == "pausing":
            batch["status"] = "paused"
        self._save(batch)

    @staticmethod
    def _record(item, result):
        if result.get("status") == "completed":
            item.update(status="completed", error=None)
        else:
            item.update(status="failed", error=result.get("error") or "Analysis stopped before completion.")

    def _interrupt(self, batch, *, startup=False):
        if batch["status"] == "paused":
            self.active, self.paused = batch["id"], True
            return
        if batch["status"] != "cancelling":
            batch["status"] = "pausing"
        item = self._item(batch, "running")
        if item:
            job = self.desktop.jobs / item["job"]
            if startup:
                self.inherited = _live_worker(job)
            if self.inherited:
                self.desktop.current = job
                self._save(batch)
                return
            # Read after checking for a live worker. Its last action before
            # exit can be committing a successful result.
            result = self._job(item) or {}
            if result.get("status") in {"completed", "failed"}:
                self._record(item, result)
            else:
                pending = "cancelled" if batch["status"] == "cancelling" else "queued"
                item.update(status=pending, job=None)
        self._finish(batch)

    def _schedule(self, closing):
        while not closing.wait(POLL_SECONDS):
            try:
                with self.desktop.lock:
                    if self.active and not self.paused and not closing.is_set() and not self.desktop.check():
                        self._advance()
            except Exception:
                # Never start the next file if its checkpoint could not be
                # written. Re-read the last atomic state after storage recovers.
                logging.exception("Could not update the inference queue")
                closing.wait(2)

    def _advance(self):
        if self.inherited:
            try:
                if self.inherited.is_running() and self.inherited.status() != psutil.STATUS_ZOMBIE:
                    return
            except psutil.NoSuchProcess:
                pass
            self.inherited = None
            self.desktop.current = None
            self._interrupt(self._load(self.active))
            return
        batch = self._load(self.active)
        item = self._item(batch, "running")
        if item:
            self._record(item, self._job(item) or {})
            self._finish(batch)
        if batch["status"] != "running":
            return
        item = self._item(batch, "queued")
        item.update(status="running", job=uuid.uuid4().hex, attempts=item["attempts"] + 1)
        self._save(batch)
        try:
            if len(item["ranges"]) > MAX_RANGES:
                raise ValueError(f"{item['name']} has {len(item['ranges']):,} ranges. "
                                 f"Select at most {MAX_RANGES:,} ranges per file in a new batch.")
            spec = self.analysis.model_validate({**batch["options"], "ranges": item["ranges"]})
            self.desktop.launch(spec, batch_id=batch["id"], job_id=item["job"])
        except Exception as exc:
            # Preflight, missing input and spawn errors are local to this file.
            if not self._job(item):
                item["job"] = None
            message = exc.detail if isinstance(exc, HTTPException) else str(exc)
            item.update(status="failed", error=message or type(exc).__name__)
            self._finish(batch)
