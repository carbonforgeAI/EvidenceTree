from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest

import evidence_tree.events as events_module
from evidence_tree.events import EventWriter, read_events, recover_incomplete_tail


def _hold_writer(run_dir: str, ready: multiprocessing.synchronize.Event) -> None:
    writer = EventWriter(Path(run_dir), "run")
    ready.set()
    multiprocessing.Event().wait()
    writer.close()


def test_append_flushes_to_disk_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real_fsync = events_module.os.fsync

    def recording_fsync(file_descriptor: int) -> None:
        calls.append(file_descriptor)
        real_fsync(file_descriptor)

    monkeypatch.setattr(events_module.os, "fsync", recording_fsync)

    with EventWriter(tmp_path, "run") as writer:
        calls.clear()
        event = writer.append("run_started", {})
        assert calls == [writer._handle.fileno()]
        assert read_events(tmp_path, strict=True) == [event]


def test_manifest_replace_and_segment_creation_sync_their_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    monkeypatch.setattr(
        events_module, "_fsync_directory", lambda path: calls.append(Path(path))
    )

    events_module.write_json_atomic(tmp_path / "manifest.json", {"ok": True})
    assert calls == [tmp_path]

    calls.clear()
    EventWriter(tmp_path, "run").close()
    assert calls == [tmp_path]


def test_append_failure_poison_closes_and_releases_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = EventWriter(tmp_path, "run")

    def fail_fsync(file_descriptor: int) -> None:
        del file_descriptor
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(events_module.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failure"):
        writer.append("run_started", {})

    assert writer.failed
    assert writer._handle.closed
    with pytest.raises(RuntimeError, match="recover and resume"):
        writer.append("run_started", {})

    # The failed writer released the run lease. The complete, newline-terminated
    # record is retained conservatively when recovery later inspects it.
    monkeypatch.undo()
    recover_incomplete_tail(tmp_path)
    assert len(read_events(tmp_path, strict=True)) == 1
    EventWriter(tmp_path, "run", next_sequence=2).close()


def test_only_one_writer_can_hold_a_run(tmp_path: Path) -> None:
    first = EventWriter(tmp_path, "run")

    with pytest.raises(RuntimeError, match="^run has an active writer$"):
        EventWriter(tmp_path, "run", next_sequence=2)

    first.close()
    assert (tmp_path / ".event-writer.lock").exists()

    with EventWriter(tmp_path, "run", next_sequence=2) as resumed:
        assert resumed.append("run_finished", {}).sequence == 2


def test_context_manager_releases_lock_after_error(tmp_path: Path) -> None:
    with pytest.raises(LookupError), EventWriter(tmp_path, "run"):
        raise LookupError("stop")

    EventWriter(tmp_path, "run").close()


def test_process_death_releases_lock(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(target=_hold_writer, args=(str(tmp_path), ready))
    process.start()
    try:
        assert ready.wait(timeout=10)
        with pytest.raises(RuntimeError, match="^run has an active writer$"):
            EventWriter(tmp_path, "run")
    finally:
        process.terminate()
        process.join(timeout=10)

    assert process.exitcode is not None
    EventWriter(tmp_path, "run").close()


def test_recovery_keeps_a_complete_final_event_without_newline(tmp_path: Path) -> None:
    with EventWriter(tmp_path, "run") as writer:
        event = writer.append("run_started", {})
        path = writer.path
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))

    recover_incomplete_tail(tmp_path)

    assert path.read_bytes().endswith(b"\n")
    assert read_events(tmp_path, strict=True) == [event]


def test_recovery_discards_only_an_invalid_final_fragment(tmp_path: Path) -> None:
    with EventWriter(tmp_path, "run") as writer:
        event = writer.append("run_started", {})
        path = writer.path
    with path.open("ab") as handle:
        handle.write(b'{"schema_version":')

    recover_incomplete_tail(tmp_path)

    assert read_events(tmp_path, strict=True) == [event]


def test_recovery_finds_tail_without_using_wall_clock_filename(tmp_path: Path) -> None:
    with EventWriter(tmp_path, "run") as writer:
        first = writer.append("run_started", {})
        first_path = writer.path
    with EventWriter(tmp_path, "run", next_sequence=2) as writer:
        second = writer.append("run_finished", {})
        second_path = writer.path

    old_segment = tmp_path / "events-99991231T235959.999999Z-old.jsonl"
    new_segment = tmp_path / "events-00000101T000000.000000Z-new.jsonl"
    first_path.rename(old_segment)
    second_path.rename(new_segment)
    old_segment.write_bytes(old_segment.read_bytes().removesuffix(b"\n"))
    new_segment.write_bytes(new_segment.read_bytes().removesuffix(b"\n"))

    recover_incomplete_tail(tmp_path)

    assert new_segment.read_bytes().endswith(b"\n")
    assert not old_segment.read_bytes().endswith(b"\n")
    assert read_events(tmp_path, strict=True) == [first, second]
