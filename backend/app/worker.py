from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

from .models import ActiveStage, JobManifest, JobParams, JobStatus
from .storage import load_manifest, save_manifest, update_geometry


@dataclass
class QueuedTask:
    job_id: str
    label: str
    action: Callable[[JobManifest], JobManifest]
    params: JobParams | None = None


class SingleWorkerQueue:
    def __init__(self) -> None:
        self._queue: queue.Queue[QueuedTask | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._thread = threading.Thread(target=self._run, name="lenticular-worker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._queue.put(None)
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2)
            self._started = False
            self._thread = None

    def enqueue(self, task: QueuedTask) -> JobManifest:
        manifest = load_manifest(task.job_id)
        if task.params is not None:
            manifest.params = task.params
            update_geometry(manifest)
        manifest.activeStage = ActiveStage.QUEUED
        manifest.activeStep = task.label
        manifest.error = None
        manifest.record_progress("Queued", 0, f"Waiting to start {task.label}.")
        save_manifest(manifest)
        self._queue.put(task)
        return manifest

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                return
            try:
                manifest = load_manifest(task.job_id)
                if task.params is not None:
                    manifest.params = task.params
                    update_geometry(manifest)
                manifest.activeStage = ActiveStage.RUNNING
                manifest.activeStep = task.label
                manifest.error = None
                manifest.record_progress("Starting", 1, f"Started {task.label}.")
                save_manifest(manifest)
                manifest = task.action(manifest)
                manifest.activeStage = ActiveStage.IDLE
                manifest.activeStep = None
                manifest.record_progress("Complete", 100, "Job finished.")
                save_manifest(manifest)
            except Exception as exc:
                try:
                    manifest = load_manifest(task.job_id)
                    manifest.status = JobStatus.FAILED
                    manifest.activeStage = ActiveStage.IDLE
                    manifest.activeStep = None
                    manifest.error = str(exc)
                    manifest.record_progress("Failed", manifest.progress, str(exc))
                    save_manifest(manifest)
                finally:
                    self._queue.task_done()
            else:
                self._queue.task_done()


worker_queue = SingleWorkerQueue()
