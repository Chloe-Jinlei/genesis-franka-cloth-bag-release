#!/usr/bin/env python3
"""Replay the appended strap grasp/lift from the published stage-20 release.

The tracked command record drives a new native simulation. It does not replay
video frames or alter soft vertices. Unexpected guard stops halt the replay.
A recorded guard stop may be resumed only by an explicit following resume
packet and an exact match to its expected_error annotation. Original failure
events remain saved; no guard thresholds are relaxed.

Example command-record fragment (inside the top-level commands array):
  {"type":"close_strap", "name":"pinch_hanging_strap", "duration":0.6,
   "expected_error":"Individual right finger IPC force exceeded engineering trial limit"},
  {"type":"resume"},
  {"type":"hold", "name":"settle_strap_contact", "duration":0.15}
Only physics commands may have expected_error; resume must immediately follow
one, and finish_strap_lift must remain the final command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "teddy_bag_flat_start"
RUNS = SCENE / "runs"
COMMANDS = ROOT / "workflow/strap-lift-commands.json"
SOURCE = RUNS / "flat_full_17"
CHECKPOINT = RUNS / "final_stage_20"
PHYSICS_COMMANDS = {"move", "hold", "close_strap", "open_strap"}
ALLOWED = PHYSICS_COMMANDS | {"observe_strap", "finish_strap_lift", "resume"}


def validate_commands(commands):
    if not isinstance(commands, list) or not commands:
        raise ValueError("Command record must contain a nonempty commands array")
    for index, packet in enumerate(commands):
        if not isinstance(packet, dict) or packet.get("type") not in ALLOWED:
            raise ValueError(f"Unsupported recorded command at index {index}")
        kind = packet["type"]
        if kind != "resume" and (not isinstance(packet.get("name"), str) or not packet["name"]):
            raise ValueError(f"Recorded command {index} needs a name")
        if "expected_error" in packet:
            if (kind not in PHYSICS_COMMANDS or not isinstance(packet["expected_error"], str)
                    or not packet["expected_error"].strip()):
                raise ValueError("expected_error must be a nonempty exact error on a physics command")
            if (index + 1 >= len(commands) or not isinstance(commands[index + 1], dict)
                    or commands[index + 1].get("type") != "resume"):
                raise ValueError("Each expected_error must be followed immediately by explicit resume")
        if kind == "resume" and (index == 0 or "expected_error" not in commands[index - 1]):
            raise ValueError("Resume requires an immediately preceding expected_error command")
        if kind == "finish_strap_lift" and index != len(commands) - 1:
            raise ValueError("finish_strap_lift must appear only as the final command")
    if commands[-1]["type"] != "finish_strap_lift":
        raise ValueError("Command record must end with finish_strap_lift")


def execute_recorded_commands(live, commands, output):
    """Execute recorded guard/resume events; never resume an unexpected failure."""
    trace = []
    live.report["recorded_command_reproduction"]["command_trace"] = trace
    limits = dict(live.guard.limits)
    pending_expected = None

    def write_trace():
        (output / "reproduction_command_trace.json").write_text(
            json.dumps(trace, indent=2, allow_nan=False) + "\n")

    for index, recorded in enumerate(commands):
        expected = recorded.get("expected_error")
        packet = {key: value for key, value in recorded.items() if key != "expected_error"}
        entry = {"index": index, "command": packet, "expected_error": expected,
                 "start_time_s": live.time}
        trace.append(entry)
        if dict(live.guard.limits) != limits:
            raise RuntimeError("Guard thresholds changed during recorded replay")
        if packet["type"] == "resume":
            if (pending_expected is None or not live.paused
                    or live.report.get("error") != pending_expected):
                raise RuntimeError("Explicit resume does not match the immediately preceding recorded guard stop")
            entry.update(prior_error=pending_expected, outcome="explicit_resume_after_exact_expected_guard",
                         end_time_s=live.time, guard_thresholds_unchanged=True)
            live.paused = False
            pending_expected = None
            live.save("ready")
            write_trace()
            continue
        if live.paused:
            raise RuntimeError("Refusing to execute a motion while a guard stop remains active")
        try:
            live.execute(packet)
        except Exception as exc:
            entry.update(outcome="exception_not_resumable", error=f"{type(exc).__name__}: {exc}",
                         end_time_s=live.time)
            write_trace()
            raise
        actual = live.report.get("error")
        entry.update(actual_error=actual, paused=bool(live.paused), end_time_s=live.time,
                     guard_thresholds_unchanged=dict(live.guard.limits) == limits)
        if dict(live.guard.limits) != limits:
            write_trace()
            raise RuntimeError("Guard thresholds changed during recorded replay")
        if expected is not None:
            if live.paused and actual == expected:
                entry["outcome"] = "expected_guard_observed_and_preserved"
                pending_expected = expected
            else:
                entry["outcome"] = "expected_guard_mismatch_replay_stopped"
                live.report["recorded_command_reproduction"]["expected_guard_mismatch"] = {
                    "command_index": index, "expected_error": expected, "actual_error": actual,
                    "was_paused": bool(live.paused)}
                live.paused = True
                # Preserve a different physical error verbatim; if there was no
                # guard stop, state that replay diverged rather than inventing one.
                error = actual or f"Expected recorded guard stop did not occur: {expected}"
                live.save("paused_after_error", error)
                write_trace()
                break
        elif live.paused:
            entry["outcome"] = "unexpected_guard_replay_stopped"
            write_trace()
            break
        else:
            entry["outcome"] = "completed"
        write_trace()
    live.report["recorded_command_reproduction"]["guard_thresholds_unchanged"] = dict(live.guard.limits) == limits
    live.save(live.report["status"], live.report.get("error"))
    return trace


def read_inputs():
    required = [COMMANDS, SOURCE / "config.json"]
    required += [CHECKPOINT / name for name in
                 ("status.json", "config.json", "rest.npz", "live_control_state.npz", "native_workspace/dump")]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing recorded inputs: " + ", ".join(missing) + ". "
            "Use the repository version containing workflow/strap-lift-commands.json; "
            "restore published evidence with scripts/fetch_release.py --group evidence "
            "and scripts/restore_runtime.py --group evidence."
        )
    raw = COMMANDS.read_bytes()
    record = json.loads(raw)
    commands = record.get("commands") if isinstance(record, dict) else None
    validate_commands(commands)
    status = json.loads((CHECKPOINT / "status.json").read_text())
    if (status.get("status") != "release_completed" or not status.get("released")
            or not status.get("release_action_completed")):
        raise ValueError("Published stage-20 checkpoint does not record completed teddy release")
    return raw, commands, status


def preserve_exception(live, output, exc):
    message = f"{type(exc).__name__}: {exc}"
    live.paused = True
    if hasattr(live, "report"):
        try:
            live.save("paused_after_error", message)
            return
        except Exception as save_error:
            message += f"; checkpoint save also failed: {save_error}"
    # Constructor failures can happen before native checkpointing becomes usable.
    # Keep any existing report fields and state the failure without claiming a dump.
    if output.is_dir():
        path = output / "status.json"
        report = json.loads(path.read_text()) if path.exists() else {}
        report.update(status="paused_after_error", error=message,
                      strap_lift_completed=False, reproduction_checkpoint_save_failed=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run_new(output, raw, commands, source_status):
    output.parent.mkdir(parents=True, exist_ok=True)
    for key, value in {
        "PYOPENGL_PLATFORM": "egl", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "GS_CACHE_FILE_PATH": str(SCENE / ".cache/genesis"),
        "XDG_CACHE_HOME": str(SCENE / ".cache"),
    }.items():
        os.environ.setdefault(key, value)
    sys.path.insert(0, str(SCENE / "runtime_ipc"))
    sys.path.insert(0, str(SCENE))
    from strap_lift_live import StrapLiftStage

    options = SimpleNamespace(source=str(SOURCE), native_checkpoint_source=str(CHECKPOINT),
        output=str(output), time=46.815, strap_row=24, torque_limit=.30)
    # Keep access to a partially initialized writer if scene construction raises.
    live = StrapLiftStage.__new__(StrapLiftStage)
    try:
        live.__init__(options)
        (output / "recorded_commands.json").write_bytes(raw)
        live.report["recorded_command_reproduction"] = {
            "source_commands": str(COMMANDS.relative_to(ROOT)),
            "source_commands_sha256": hashlib.sha256(raw).hexdigest(),
            "checkpoint_source": str(CHECKPOINT.relative_to(ROOT)),
            "checkpoint_status": source_status["status"],
            "checkpoint_native_frame": source_status.get("native_dump", {}).get("native_frame"),
            "free_strap_row": 24, "torque_limit_nm": .30,
            "uses_published_source_snapshot": True,
            "new_simulation_not_reuse_of_recorded_results": True,
            "whole_scene_exact_continuation": False,
            "teddy_containment_used_to_authorize_action": False,
        }
        execute_recorded_commands(live, commands, output)
        if not live.paused and not (live.finished and live.report.get("strap_lift_completed")):
            raise RuntimeError("Commands ended without completing the physical strap lift")
        result = {"output": str(output), "status": live.report["status"],
                  "error": live.report.get("error"),
                  "strap_lift_completed": bool(live.report.get("strap_lift_completed")),
                  "selected_material_rise_m": live.report.get("selected_material_rise_m"),
                  "whole_scene_exact_continuation": False,
                  "teddy_placement_success_assessed": False}
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 2 if live.paused else 0
    except Exception as exc:
        preserve_exception(live, output, exc)
        raise
    finally:
        writer = getattr(live, "writer", None)
        if writer is not None:
            writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True,
                    help="New run directory; existing output is never replaced")
    ap.add_argument("--dry-run", action="store_true",
                    help="Read and validate recorded inputs without importing the simulator")
    args = ap.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; preserving existing {output}")
    raw, commands, status = read_inputs()
    if args.dry_run:
        print(json.dumps({"scene_source": str(SOURCE), "checkpoint_source": str(CHECKPOINT),
            "checkpoint_status": status["status"], "output": str(output),
            "command_record": str(COMMANDS), "command_record_sha256": hashlib.sha256(raw).hexdigest(),
            "strap_row": 24, "torque_limit_nm": .30, "commands": commands,
            "whole_scene_exact_continuation": False, "physics_steps_executed": 0}, indent=2))
        return 0
    return run_new(output, raw, commands, status)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Strap-lift reproduction stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
