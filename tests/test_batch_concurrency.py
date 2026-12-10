"""Exercise CLI batching and authenticated client selection with synthetic credentials."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace

import pytest


PROJECT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def classifier(tmp_path, monkeypatch):
    # Copy only Python config so the repository's actual .env is never loaded.
    cfg_path = tmp_path / "config.py"
    shutil.copyfile(PROJECT / "config.py", cfg_path)
    monkeypatch.setenv("LLM_API_KEY", "mock-primary")
    monkeypatch.setenv("LLM_API_KEY_LIST", "mock-secondary, mock-third")
    monkeypatch.delenv("LLM_CONCURRENCY", raising=False)
    cfg = load_module("test_batch_config", cfg_path)
    assert cfg.API_KEYS == [cfg.API_KEY] == ["mock-primary"]
    monkeypatch.setitem(sys.modules, "config", cfg)
    monkeypatch.syspath_prepend(str(PROJECT))
    return load_module("test_batch_classify", PROJECT / "classify.py")


def test_legacy_list_fallback(classifier, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_CONCURRENCY", "3")
    cfg = load_module("test_batch_list_fallback", classifier.config.__file__)
    assert cfg.API_KEYS == [cfg.API_KEY] == ["mock-secondary"]
    assert cfg.LLM_CONCURRENCY == 3


def test_cli_batch_processes_each_source_with_15_workers(classifier, monkeypatch):
    source_ids = [f"source-{i}" for i in range(37)]
    index = {sid: {"label": "unknown"} for sid in source_ids}
    index["known"] = {"label": "SN"}
    monkeypatch.setattr(classifier, "promt_load_index", lambda: index)
    lock = threading.Lock()
    gate = threading.Event()
    calls = Counter()
    running = peak = 0

    def classify(sid, **kwargs):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
            calls[sid] += 1
            if peak == 15:
                gate.set()
        assert gate.wait(3)
        with lock:
            running -= 1
        return {"id": sid}

    monkeypatch.setattr(classifier, "classify_one", classify)
    monkeypatch.setattr(sys, "argv", ["classify.py", "--all-unlabeled"])
    classifier.main()
    assert peak == 15 and calls == Counter(source_ids)


def test_callers_share_limit_and_close_clients(classifier, monkeypatch):
    lock = threading.Lock()
    gate = threading.Event()
    running = peak = closed = 0

    def complete(**kwargs):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
            if peak == 15:
                gate.set()
        assert gate.wait(3)
        time.sleep(0.03)
        with lock:
            running -= 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                               usage=None)

    @contextmanager
    def client():
        nonlocal closed
        try:
            yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        finally:
            with lock:
                closed += 1

    monkeypatch.setattr(classifier, "_get_client", client)
    with ThreadPoolExecutor(max_workers=36) as executor:
        results = list(executor.map(classifier.call_api, [[]] * 45))
    assert results == [("ok", None)] * 45
    assert peak == 15 and closed == len(results)


def test_failed_json_write_keeps_previous_result(classifier):
    path = classifier.config.RESULTS_DIR / "target.json"
    path.write_text('{"previous":true}')
    with pytest.raises(TypeError):
        classifier.save_result("target", {"quality": {"invalid": object()}},
                               "{}", None, "text", "mock", [])
    assert path.read_text() == '{"previous":true}'
    assert list(classifier.config.RESULTS_DIR.iterdir()) == [path]
