#!/usr/bin/env python3
"""Append the completed native strap-lift recording without changing its frames.

Requires ffmpeg/ffprobe and Linux /proc to reject a recording still being written.
The original movies are preserved. A new MP4 and adjacent JSON manifest are
created only after frame order, frame count, timing, and source stability pass.
This joins recorded segments; it does not certify exact whole-scene continuation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LIMITATION = (
    "Native IPC soft solver history is recovered from the saved checkpoint. "
    "Genesis rigid solver warmstart, prior coupling aim/force buffers, and "
    "nonsaved sensor buffers are rebuilt; exact whole-scene continuation is "
    "not certified. The existing prefix already contains recorded recovery boundaries."
)


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr[-3000:]}")
    return result.stdout


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def label(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def verify_recorder_exit(pid):
    if pid is None:
        return False
    if pid <= 1 or pid in (os.getpid(), os.getppid()):
        raise ValueError("Completed recorder PID must identify the exited recording process")
    try:
        (Path("/proc") / str(pid)).stat()
    except FileNotFoundError:
        return True
    raise RuntimeError(f"Recorder PID {pid} is still present; wait for it to exit")


def require_closed(path, completed_recorder_pid=None):
    """Reject accessible writable FDs; report any limits on process inspection.

    An explicitly identified, exited recorder permits unrelated nondumpable
    processes to be reported rather than mistaken for an unfinished recording.
    Such a scan never claims to have inspected all processes.
    """
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("Linux /proc is required to verify the recorder is closed")
    recorder_exited = verify_recorder_exit(completed_recorder_pid)
    target = path.stat()
    writers = []
    inaccessible = set()

    def limited_access(pid, exc):
        if not recorder_exited or pid == completed_recorder_pid:
            raise RuntimeError("Cannot verify recording closure for a current-user process") from exc
        inaccessible.add(pid)

    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        pid = int(process.name)
        try:
            if process.stat().st_uid != os.getuid():
                continue
            for fd in (process / "fd").iterdir():
                try:
                    info = fd.stat()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except PermissionError as exc:
                    limited_access(pid, exc)
                    continue
                if (info.st_dev, info.st_ino) != (target.st_dev, target.st_ino):
                    continue
                try:
                    fields = dict(line.split(":", 1) for line in
                                  (process / "fdinfo" / fd.name).read_text().splitlines()
                                  if ":" in line)
                    if int(fields["flags"].strip(), 8) & os.O_ACCMODE:
                        writers.append(pid)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except PermissionError as exc:
                    # This descriptor is known to refer to the source video,
                    # so its inaccessible write flags cannot be dismissed.
                    raise RuntimeError(f"Cannot inspect write flags for source-video FD in PID {pid}") from exc
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            limited_access(pid, exc)
    if writers:
        raise RuntimeError(f"Recording is still open for writing by PIDs {sorted(set(writers))}: {path}")
    if completed_recorder_pid is not None:
        verify_recorder_exit(completed_recorder_pid)
    return {"file": label(path),
            "method": "explicit_recorder_exit_plus_accessible_fd_scan" if recorder_exited else "current_user_fd_scan",
            "completed_recorder_pid": completed_recorder_pid, "recorder_pid_absent": recorder_exited,
            "accessible_writable_source_fds": 0, "uninspectable_current_user_pids": sorted(inaccessible),
            "all_current_user_process_fds_inspected": not inaccessible,
            "limitation": "Other inaccessible processes were not certified writer-free; source finalization, hashes and all decoded frames are verified separately." if inaccessible else None}


def probe(path):
    result = json.loads(run([
        "ffprobe", "-v", "error", "-show_streams", "-show_frames",
        "-show_entries",
        "stream=codec_type,codec_name,codec_tag_string,profile,level,width,height,pix_fmt,"
        "r_frame_rate,avg_frame_rate,time_base,start_time,duration,nb_frames:"
        "frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]))
    streams = result["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError(f"Expected exactly one video stream and no audio: {path}")
    video = streams[0]
    if (video["width"], video["height"]) != (960, 720):
        raise ValueError(f"Recording must be 960x720: {path}")
    if Fraction(video["r_frame_rate"]) != 20 or Fraction(video["avg_frame_rate"]) != 20:
        raise ValueError(f"Recording must retain its original 20 fps: {path}")
    frames = result.get("frames", [])
    if not frames:
        raise ValueError(f"No complete decoded frames: {path}")
    for index, frame in enumerate(frames):
        if abs(float(frame["best_effort_timestamp_time"]) - index / 20) > 1e-5:
            raise ValueError(f"Unexpected presentation timing at frame {index}: {path}")
    if abs(float(video["duration"]) - len(frames) / 20) > 1e-5:
        raise ValueError(f"Duration and decoded frame count disagree: {path}")
    return {"file": label(path), "sha256": digest(path), "bytes": path.stat().st_size,
            "frames": len(frames), "duration_s": len(frames) / 20,
            "fps": 20, "size_px": [960, 720], "stream": video}


def frame_hashes(path):
    output = run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
                  "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
                  "-f", "framemd5", "-"])
    return [line.rsplit(",", 1)[-1].strip() for line in output.splitlines()
            if line.strip() and not line.startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", type=Path, default=ROOT / "media/full-process.mp4")
    ap.add_argument("--stage", type=Path, default=ROOT / "teddy_bag_flat_start/runs/final_stage_21")
    ap.add_argument("--output", type=Path, default=ROOT / "media/full-process-with-strap-lift.mp4")
    ap.add_argument("--manifest", type=Path, help="Defaults to output filename with .json suffix")
    ap.add_argument("--completed-recorder-pid", type=int,
                    help="Known exited recorder PID; permits documented limits inspecting unrelated processes")
    args = ap.parse_args()
    prefix, stage, output = args.prefix.resolve(), args.stage.resolve(), args.output.resolve()
    manifest_path = args.manifest.resolve() if args.manifest else output.with_suffix(".json")
    if output == manifest_path or output.suffix.lower() != ".mp4":
        raise ValueError("Choose distinct MP4 output and JSON manifest paths")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Output or manifest already exists; choose new paths to preserve it")
    status_path, tail = stage / "status.json", stage / "final_stage.mp4"
    status_bytes = status_path.read_bytes()
    status = json.loads(status_bytes)
    if status.get("status") != "strap_lift_completed" or status.get("strap_lift_completed") is not True:
        raise ValueError("Stage has not completed its physical strap lift")
    if status.get("error"):
        raise ValueError("Completed stage still reports an error")
    closure_before = [require_closed(source, args.completed_recorder_pid) for source in (prefix, tail)]
    sources = [probe(source) for source in (prefix, tail)]
    required_equal = ("codec_name", "codec_tag_string", "profile", "level", "pix_fmt", "time_base")
    if any(sources[0]["stream"][key] != sources[1]["stream"][key] for key in required_equal):
        raise ValueError("Source encodings differ; refusing to re-encode or alter recorded frames")
    source_hashes = [frame_hashes(source) for source in (prefix, tail)]
    if any(len(hashes) != info["frames"] for hashes, info in zip(source_hashes, sources)):
        raise RuntimeError("Decoded source frame counts changed")
    expected_hashes = source_hashes[0] + source_hashes[1]
    boundary = {"first_appended_frame_zero_based": sources[0]["frames"],
                "video_time_s": sources[0]["duration_s"], "run": label(stage),
                "native_checkpoint_source_frame": status.get("restart", {}).get("native_dump_frame"),
                "whole_scene_exact_continuation": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".strap-video-", dir=output.parent) as folder:
        temporary = Path(folder)
        (temporary / "prefix.mp4").symlink_to(prefix)
        (temporary / "stage.mp4").symlink_to(tail)
        concat = temporary / "sources.ffconcat"
        concat.write_text("ffconcat version 1.0\nfile 'prefix.mp4'\nfile 'stage.mp4'\n")
        movie = temporary / "combined.mp4"
        metadata = json.dumps({"recorded_segment_boundary": boundary, "limitation": LIMITATION}, separators=(",", ":"))
        run(["ffmpeg", "-v", "error", "-xerror", "-f", "concat", "-safe", "0",
             "-i", str(concat), "-map", "0:v:0", "-an", "-c:v", "copy",
             "-movflags", "+faststart", "-metadata", "comment=" + metadata, str(movie)])
        combined = probe(movie)
        if frame_hashes(movie) != expected_hashes or combined["frames"] != len(expected_hashes):
            raise RuntimeError("Concatenation changed, dropped, reordered, or added decoded frames")
        closure_after = []
        for source, info in zip((prefix, tail), sources):
            closure_after.append(require_closed(source, args.completed_recorder_pid))
            if digest(source) != info["sha256"]:
                raise RuntimeError(f"Source changed during assembly: {source}")
        if status_path.read_bytes() != status_bytes:
            raise RuntimeError("Stage status changed during assembly")
        combined["file"] = label(output)
        manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Original recorded full process followed by the completed native strap-lift segment",
            "output": combined, "source_videos": sources, "boundary": boundary,
            "processing": {"video_stream_copy": True, "reencoded": False, "speed_change": False,
                "synthetic_frames_added": 0, "source_frames_dropped": 0,
                "decoded_frame_order_and_hashes_verified": True,
                "duplicate_boundary_frames_removed": False,
                "source_hashes_stable": True,
                "source_videos_finalized_and_fully_decoded": True},
            "recording_closure_checks": {"before_assembly": closure_before, "after_assembly": closure_after},
            "source_stage_status": {"file": label(status_path),
                "sha256": hashlib.sha256(status_bytes).hexdigest(),
                "status": status["status"], "strap_lift_completed": True,
                "selected_material_rise_m": status.get("selected_material_rise_m"),
                "local_simulation_duration_s": status.get("time_s"),
                "right_strap_contact_retained": status.get("right_strap_contact_retained"),
                "left_arm_command_unchanged": status.get("left_arm_command_unchanged"),
                "native_recovery": status.get("restart", {}).get("mode")},
            "native_recovery_limitations": LIMITATION,
            "whole_scene_exact_continuation": False,
            "teddy_placement_success_assessed": False,
            "timing_note": "Source 20 fps presentation timing is unchanged, including original restart/phase-end captures; video duration can differ from simulated elapsed time."}
        workflow = ROOT / "workflow.json"
        if workflow.exists():
            manifest["original_prefix_provenance"] = {"file": label(workflow), "sha256": digest(workflow)}
        # Exclusive creation prevents a concurrent invocation replacing a result.
        with manifest_path.open("x") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write("\n")
        try:
            os.link(movie, output)
        except Exception:
            manifest_path.unlink()
            raise
    print(json.dumps({"video": str(output), "manifest": str(manifest_path),
                      "frames": combined["frames"], "duration_s": combined["duration_s"],
                      "sha256": combined["sha256"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Video append stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
