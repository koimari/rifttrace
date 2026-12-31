from __future__ import annotations

import json
import queue
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MINIMAP_SIZE = 260
_SENTINEL = object()


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    profile: str
    pix_fmt: str
    width: int
    height: int
    src_fps: float
    duration_s: float


def probe_video(vod_path: str | Path) -> VideoInfo:
    """Return video stream codec, dimensions, fps, and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(vod_path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    info = json.loads(raw)
    stream = info["streams"][0]
    fps_str = str(stream.get("r_frame_rate", "30/1"))
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        src_fps = float(num) / max(1.0, float(den))
    else:
        src_fps = float(fps_str)
    return VideoInfo(
        codec=str(stream.get("codec_name", "unknown")).lower(),
        profile=str(stream.get("profile", "")),
        pix_fmt=str(stream.get("pix_fmt", "")),
        width=int(stream["width"]),
        height=int(stream["height"]),
        src_fps=src_fps,
        duration_s=float(info["format"]["duration"]),
    )


def _even_crop_params(roi: dict[str, int]) -> tuple[int, int, int, int, int, int, int, int]:
    """Compute even-aligned yuv420p crop box plus exact BGR sub-slice offsets.

    Returns ``(ex, ey, ew, eh, dx, dy, rw, rh)``.
    """
    rx, ry, rw, rh = int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"])
    ex = (rx // 2) * 2
    ey = (ry // 2) * 2
    dx = rx - ex
    dy = ry - ey
    ew = ((rw + dx + 1) // 2) * 2
    eh = ((rh + dy + 1) // 2) * 2
    return ex, ey, ew, eh, dx, dy, rw, rh


def select_decode_backend(codec: str, preference: str = "auto") -> str:
    """Select the fastest reliable ffmpeg decode backend for the given codec.

    Empirically on RTX 3050 6GB + 20-core CPU:
      - H.264 1080p60: ``cpu`` (-threads 0) is ~1.8x faster than cuda/cuvid/d3d11va.
      - HEVC/VP9/AV1: try ``cuda`` if available when ``preference='auto'``, with
        automatic CPU fallback if initialization fails.
    """
    pref = preference.lower().strip()
    if pref in ("cpu", "cuda", "cuvid", "d3d11va"):
        return pref
    if codec in ("h264", "avc1"):
        return "cpu"
    if codec in ("hevc", "h265", "vp9", "av1"):
        return "cuda"
    return "cpu"


def _build_ffmpeg_cmd(
    vod_path: Path,
    roi: dict[str, int],
    target_fps: float,
    start_s: float,
    end_s: float | None,
    out_size: int,
    backend: str,
    codec: str,
    threads: int = 0,
) -> tuple[list[str], int, int, int, int, int, int, bool]:
    """Build ffmpeg command and return ``(cmd, pipe_w, pipe_h, dx, dy, rw, rh, needs_py_crop)``."""
    ex, ey, ew, eh, dx, dy, rw, rh = _even_crop_params(roi)
    needs_py_crop = (dx != 0) or (dy != 0) or (ew != rw) or (eh != rh)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if backend == "cpu":
        cmd += ["-threads", str(threads)]
    elif backend == "cuda":
        cmd += ["-hwaccel", "cuda"]
    elif backend == "d3d11va":
        cmd += ["-hwaccel", "d3d11va"]
    elif backend == "cuvid":
        cuvid_map = {
            "h264": "h264_cuvid",
            "hevc": "hevc_cuvid",
            "vp9": "vp9_cuvid",
            "av1": "av1_cuvid",
        }
        if codec in cuvid_map:
            cmd += ["-c:v", cuvid_map[codec]]
        else:
            cmd += ["-hwaccel", "cuda"]

    if start_s > 0.0:
        cmd += ["-ss", f"{float(start_s):.3f}"]
    if end_s is not None:
        dur = max(0.1, float(end_s) - max(0.0, float(start_s)))
        cmd += ["-t", f"{dur:.3f}"]

    if needs_py_crop:
        # Exact BGR sub-slice + cv2.INTER_AREA avoids yuv420p odd-offset truncation bug
        vf = f"fps={target_fps:.6f},crop={ew}:{eh}:{ex}:{ey}"
        pipe_w, pipe_h = ew, eh
    else:
        vf = f"fps={target_fps:.6f},crop={rw}:{rh}:{rx_eq(ex)}:{ry_eq(ey)},scale={out_size}:{out_size}:flags=area"
        pipe_w, pipe_h = out_size, out_size

    cmd += [
        "-i",
        str(vod_path),
        "-an",
        "-sn",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    return cmd, pipe_w, pipe_h, dx, dy, rw, rh, needs_py_crop


def rx_eq(v: int) -> int:
    return v


def ry_eq(v: int) -> int:
    return v


def iter_minimap_batches(
    vod_path: str | Path,
    roi: dict[str, int],
    target_fps: float,
    batch_size: int = 64,
    start_s: float = 0.0,
    end_s: float | None = None,
    *,
    out_size: int = MINIMAP_SIZE,
    backend: str = "auto",
    queue_size: int = 4,
    threads: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Stream cropped minimap batches on a background producer thread.

    Yields (frame_indices, vod_times_s, batch_bgr_uint8) using ``start_s + frame_idx / target_fps``.
    """
    path = Path(vod_path)
    info = probe_video(path)
    chosen_backend = select_decode_backend(info.codec, backend)
    actual_end = float(end_s) if end_s is not None else info.duration_s
    start_s = max(0.0, float(start_s))

    q: queue.Queue[object] = queue.Queue(maxsize=max(1, int(queue_size)))
    stop_event = threading.Event()
    producer_error: list[BaseException] = []

    def _put(item: object) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    emitted = 0

    def _decode_with_backend(bk: str) -> int:
        nonlocal emitted
        cmd, pw, ph, dx, dy, rw, rh, needs_py_crop = _build_ffmpeg_cmd(
            path,
            roi,
            float(target_fps),
            start_s,
            actual_end,
            int(out_size),
            bk,
            info.codec,
            threads=threads,
        )
        frame_bytes = pw * ph * 3
        target_read = frame_bytes * max(1, int(batch_size))
        stderr = tempfile.TemporaryFile()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr,
            bufsize=max(frame_bytes * 8, 1 << 22),
        )
        assert proc.stdout is not None
        buf = bytearray()
        try:
            while not stop_event.is_set():
                need = target_read - len(buf)
                raw = proc.stdout.read(need)
                if not raw:
                    break
                buf.extend(raw)
                n_full = len(buf) // frame_bytes
                if n_full >= batch_size:
                    take = n_full * frame_bytes
                    arr = np.frombuffer(buf[:take], dtype=np.uint8).reshape((n_full, ph, pw, 3))
                    if needs_py_crop:
                        batch = np.empty((n_full, out_size, out_size, 3), dtype=np.uint8)
                        for i in range(n_full):
                            batch[i] = cv2.resize(
                                arr[i, dy : dy + rh, dx : dx + rw],
                                (out_size, out_size),
                                interpolation=cv2.INTER_AREA,
                            )
                    else:
                        batch = arr.copy()
                    del buf[:take]
                    fis = np.arange(emitted, emitted + n_full, dtype=np.int64)
                    ts = start_s + fis.astype(np.float64) / float(target_fps)
                    emitted += n_full
                    if not _put((fis, ts, batch)):
                        break

            # Flush remaining frames
            if not stop_event.is_set():
                n_full = len(buf) // frame_bytes
                if n_full > 0:
                    take = n_full * frame_bytes
                    arr = np.frombuffer(buf[:take], dtype=np.uint8).reshape((n_full, ph, pw, 3))
                    if needs_py_crop:
                        batch = np.empty((n_full, out_size, out_size, 3), dtype=np.uint8)
                        for i in range(n_full):
                            batch[i] = cv2.resize(
                                arr[i, dy : dy + rh, dx : dx + rw],
                                (out_size, out_size),
                                interpolation=cv2.INTER_AREA,
                            )
                    else:
                        batch = arr.copy()
                    fis = np.arange(emitted, emitted + n_full, dtype=np.int64)
                    ts = start_s + fis.astype(np.float64) / float(target_fps)
                    emitted += n_full
                    _put((fis, ts, batch))
        finally:
            if stop_event.is_set() and proc.poll() is None:
                proc.terminate()
            proc.stdout.close()
            rc = proc.wait()
            stderr.seek(0)
            error = stderr.read(600).decode("utf8", errors="replace")
            stderr.close()
            if not stop_event.is_set() and rc:
                raise RuntimeError(f"ffmpeg ({bk}) failed with status {rc}: {error}")
        return emitted

    def _producer() -> None:
        try:
            n_out = _decode_with_backend(chosen_backend)
            if n_out == 0 and chosen_backend != "cpu" and not stop_event.is_set():
                _decode_with_backend("cpu")
        except Exception as exc:
            if emitted == 0 and chosen_backend != "cpu" and not stop_event.is_set():
                try:
                    _decode_with_backend("cpu")
                except Exception as exc2:
                    producer_error.append(exc2)
            else:
                producer_error.append(exc)
        finally:
            _put(_SENTINEL)

    thread = threading.Thread(target=_producer, name="fast_decode_producer", daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if item is _SENTINEL:
                break
            yield item  # type: ignore[misc]
        if producer_error:
            raise producer_error[0]
    finally:
        stop_event.set()
        # Drain queue quickly so producer cannot stay blocked on put()
        while True:
            try:
                item = q.get_nowait()
                if item is _SENTINEL:
                    break
            except queue.Empty:
                break
        thread.join(timeout=2.0)
