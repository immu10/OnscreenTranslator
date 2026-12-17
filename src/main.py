import ctypes
import os
import re
import threading
import queue
import collections
import logging
import time
import cv2
import torch
from ui.logs import install_tap
from paths import app_dir
from ui.splash import run_with_splash
install_tap()

from text import ocr as ocr_backend
from text.translate import translate, warmup
from ui import settings
from screen import Stream
# ui (PyQt6) is imported lazily inside main() AFTER model warmup to avoid
# Qt's graphics plugin grabbing GPU context before bitsandbytes finishes
# loading Qwen — that conflict silently crashes bnb on Windows.


def _t():
    return time.perf_counter()


def _ms(t0, t1):
    return (t1 - t0) * 1000


class DropOldestQueue:
    """Bounded queue that drops the OLDEST item when full instead of blocking
    or rejecting the newest. Keeps the worker working on fresh data."""

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self._dq = collections.deque()
        self._cond = threading.Condition()
        self.dropped_total = 0

    def put(self, item):
        with self._cond:
            if len(self._dq) >= self.maxsize:
                self._dq.popleft()
                self.dropped_total += 1
            self._dq.append(item)
            self._cond.notify()

    def get(self, timeout=None):
        with self._cond:
            if not self._dq:
                self._cond.wait(timeout)
            if not self._dq:
                raise queue.Empty
            return self._dq.popleft()

    def qsize(self):
        with self._cond:
            return len(self._dq)


TARGET_FPS = 60
OCR_HEIGHT = 720
X_GAP_RATIO = 0.8
Y_GAP_RATIO = 0.4
IOU_CARRY_THRESHOLD = 0.5
MIN_BOX_W = 16
MIN_BOX_H = 10
# OCR_UPSCALE / MONITOR_INDEX / crop ratios are now in settings.SETTINGS.

# Matches the source language (Korean). Text with no characters in this range
# is already in the target language (English) — translating it just produces
# a near-duplicate or hallucinated label, so we skip it entirely.
_SOURCE_LANG_RE = re.compile(r'[\uac00-\ud7a3]')


def _needs_translation(text):
    return bool(_SOURCE_LANG_RE.search(text))


def group_boxes(boxes):
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b

    pads = []
    for (_, y1), (_, y2) in boxes:
        h = max(1, y2 - y1)
        pads.append((h * X_GAP_RATIO, h * Y_GAP_RATIO))

    for i in range(n):
        (ax1, ay1), (ax2, ay2) = boxes[i]
        pxi, pyi = pads[i]
        for j in range(i + 1, n):
            (bx1, by1), (bx2, by2) = boxes[j]
            pxj, pyj = pads[j]
            px = max(pxi, pxj)
            py = max(pyi, pyj)
            if (ax1 - px <= bx2 and bx1 - px <= ax2
                    and ay1 - py <= by2 and by1 - py <= ay2):
                union(i, j)

    groups = {}
    for i, box in enumerate(boxes):
        groups.setdefault(find(i), []).append(box)

    merged = []
    for group in groups.values():
        xs1 = [b[0][0] for b in group]
        ys1 = [b[0][1] for b in group]
        xs2 = [b[1][0] for b in group]
        ys2 = [b[1][1] for b in group]
        merged.append(((min(xs1), min(ys1)), (max(xs2), max(ys2))))
    return merged


def iou(a, b):
    (ax1, ay1), (ax2, ay2) = a
    (bx1, by1), (bx2, by2) = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (ax2 - ax1) * (ay2 - ay1)
    bb = (bx2 - bx1) * (by2 - by1)
    return inter / (aa + bb - inter)


SELF_RECT_OVERLAP_RATIO = 0.3  # fraction of a detected box that must fall
                                # inside our own overlay drawing to be treated
                                # as "that's our own translation, not source text"


def _overlaps_self_rect(box, self_rects):
    """True if most of `box` sits inside one of the overlay's own drawn
    rects. Used so that once the overlay is visible to screen capture (the
    'show overlay in recordings' setting), the detector doesn't mistake its
    own rendered labels/outlines for new source text to re-OCR/translate."""
    (x1, y1), (x2, y2) = box
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    if box_area <= 0:
        return False
    for sx1, sy1, sx2, sy2 in self_rects:
        ix1, iy1 = max(x1, sx1), max(y1, sy1)
        ix2, iy2 = min(x2, sx2), min(y2, sy2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter / box_area >= SELF_RECT_OVERLAP_RATIO:
            return True
    return False


# Shared state — populated by main(), read by the worker threads.
latest_frame = None
latest_frame_lock = threading.Lock()
stop_event = threading.Event()
paused_event = threading.Event()      # user-triggered, via the handle/tray menu
capture_lost_event = threading.Event()  # auto-set when the screen capture
                                         # backend is failing (locked session,
                                         # no display, etc); auto-cleared on
                                         # recovery. Kept separate from
                                         # paused_event so a manual pause isn't
                                         # silently undone by auto-recovery,
                                         # and so recovery doesn't silently
                                         # resume a user-requested pause.


def _effectively_paused():
    return paused_event.is_set() or capture_lost_event.is_set()


def is_paused():
    return _effectively_paused()


def toggle_pause():
    if paused_event.is_set():
        paused_event.clear()
        print("[main] resumed", flush=True)
    else:
        paused_event.set()
        # Clear current results so the overlay goes blank immediately.
        # Detector is blocked while paused, so nothing will repopulate them.
        with results_lock:
            results.clear()
        print("[main] paused (detector + ocr idle; overlay cleared)",
              flush=True)

results = []
results_lock = threading.Lock()

translation_cache = {}
translation_cache_lock = threading.Lock()

ocr_queue = DropOldestQueue(maxsize=4)

box_log = None  # initialized in main()


def detector_worker():
    import ui  # already imported + initialized by main() before this thread starts
    prev_thumb = None
    was_paused = False
    while not stop_event.is_set():
        if _effectively_paused():
            was_paused = True
            stop_event.wait(0.1)
            continue
        if was_paused:
            # Resuming: drop the cached thumbnail so the same-frame check
            # doesn't skip the first post-resume detection (the screen looks
            # identical to before pause but `results` is now empty).
            prev_thumb = None
            was_paused = False
        with latest_frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            stop_event.wait(0.01)
            continue

        fh, fw = frame.shape[:2]

        # Same-frame check: if the screen hasn't meaningfully changed since the
        # last iteration, skip detection entirely and leave results untouched.
        # Cheap thumbnail diff (32x32 grayscale, max-pixel-diff threshold).
        thumb = cv2.cvtColor(cv2.resize(frame, (32, 32)), cv2.COLOR_BGR2GRAY)
        if prev_thumb is not None:
            if int(cv2.absdiff(thumb, prev_thumb).max()) < 5:
                stop_event.wait(0.05)  # static frame, don't burn the GPU
                continue
        prev_thumb = thumb

        scale = OCR_HEIGHT / fh
        small = cv2.resize(frame, (int(fw * scale), OCR_HEIGHT))

        small_boxes = ocr_backend.detect(small)

        inv = 1.0 / scale
        raw = []
        for (x1, y1), (x2, y2) in small_boxes:
            raw.append((
                (int(x1 * inv), int(y1 * inv)),
                (int(x2 * inv), int(y2 * inv)),
            ))
        grouped = group_boxes(raw)

        self_rects = ui.get_self_rects()
        if self_rects:
            grouped = [b for b in grouped if not _overlaps_self_rect(b, self_rects)]

        with results_lock:
            prev = list(results)

        new_results = []
        for box in grouped:
            (x1, y1), (x2, y2) = box
            if x2 - x1 < MIN_BOX_W or y2 - y1 < MIN_BOX_H:
                continue

            text, trans = "", ""
            best = 0.0
            for (pb, pt, ptr) in prev:
                io = iou(box, pb)
                if io > best:
                    best = io
                    if io >= IOU_CARRY_THRESHOLD and pt:
                        text, trans = pt, ptr

            if not text:
                x1c = max(0, x1)
                y1c = max(0, y1)
                x2c = min(fw, x2)
                y2c = min(fh, y2)
                if x2c - x1c >= 4 and y2c - y1c >= 4:
                    crop = frame[y1c:y2c, x1c:x2c].copy()
                    ocr_queue.put((box, crop, _t()))

            new_results.append((box, text, trans))

        with results_lock:
            # If paused (by the user, or auto-paused on capture loss) mid-
            # detection, drop this pass's results so the overlay actually
            # goes blank instead of getting re-populated.
            if _effectively_paused():
                results.clear()
            else:
                results[:] = new_results

        for box, text, trans in new_results:
            (x1, y1), (x2, y2) = box
            box_log.info("det box=(%d,%d,%d,%d) text=%r", x1, y1, x2, y2, text)


def ocr_worker():
    while not stop_event.is_set():
        try:
            box, crop, queued_at = ocr_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        t_pop = _t()
        try:
            try:
                upscale = settings.SETTINGS.get("ocr_upscale", 1.0)
                if upscale and upscale != 1.0:
                    crop = cv2.resize(crop, None, fx=upscale, fy=upscale,
                                      interpolation=cv2.INTER_CUBIC)
                text = ocr_backend.recognize(crop)
            except Exception:
                box_log.exception("ocr recognize failed")
                text = ""
            t_recog = _t()
            if not text:
                print(f"[ocr] wait={_ms(queued_at,t_pop):6.1f}ms "
                      f"recog={_ms(t_pop,t_recog):6.1f}ms text='' (skipped)",
                      flush=True)
                continue

            cached = False
            already_target = not _needs_translation(text)
            if already_target:
                # Source already reads as the target language (e.g. OCR picked
                # up English UI chrome) — no translation needed, and no label
                # should be drawn repeating the same text.
                trans = None
            else:
                with translation_cache_lock:
                    trans = translation_cache.get(text)
                    if trans is not None:
                        cached = True
                if not cached:
                    try:
                        trans = translate(text)
                    except Exception:
                        box_log.exception("translate failed for text=%r", text)
                        trans = ""
                    with translation_cache_lock:
                        translation_cache[text] = trans
            t_trans = _t()

            with results_lock:
                best = 0.0
                best_i = -1
                for i, (pb, _, _) in enumerate(results):
                    io = iou(box, pb)
                    if io > best:
                        best = io
                        best_i = i
                if best_i >= 0 and best >= IOU_CARRY_THRESHOLD:
                    results[best_i] = (results[best_i][0], text, trans)
                    matched = True
                else:
                    matched = False
            t_end = _t()

            tag = "(already-target)" if already_target else ("(cache)" if cached else "        ")
            print(f"[ocr] wait={_ms(queued_at,t_pop):6.1f}ms "
                  f"recog={_ms(t_pop,t_recog):6.1f}ms "
                  f"trans={_ms(t_recog,t_trans):7.1f}ms"
                  f" {tag} "
                  f"update={_ms(t_trans,t_end):5.1f}ms "
                  f"e2e={_ms(queued_at,t_end):7.1f}ms "
                  f"matched={matched} text={text!r} trans={trans!r}",
                  flush=True)

            box_log.info("ocr %s text=%r trans=%r",
                         "already-target" if already_target else
                         ("cache" if cached else "new"), text, trans)
        except Exception:
            box_log.exception("ocr_worker loop error")


def setup_logging():
    global box_log
    logging.basicConfig(
        filename=os.path.join(app_dir(), "boxID.log"),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
    )
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub",
                  "transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    box_log = logging.getLogger("boxID")


CAPTURE_LOST_THRESHOLD_S = 1.0   # how long get_frame() must fail continuously
                                  # before we treat it as a real outage, not a blip
CAPTURE_RETRY_INTERVAL_S = 5.0   # how often to try recreating the camera while lost


def capture_worker(stream):
    """Continuously pulls frames from the screen stream and publishes the
    latest one to `latest_frame` for the detector to consume.

    If the capture backend starts failing (e.g. the session got locked, or
    there's briefly no display — dxcam/DXGI raises 'Access is denied' in that
    case), this auto-pauses the pipeline instead of crashing the app, and
    retries recreating the camera every CAPTURE_RETRY_INTERVAL_S seconds
    until it succeeds, then auto-resumes."""
    global latest_frame
    while not stop_event.is_set():
        frame = stream.get_frame()

        if frame is not None:
            # A good frame is the real proof capture is healthy again — only
            # clear capture_lost_event here, not just because a recreate call
            # didn't raise (DXGI can accept a new duplicator while the
            # session is still locked, then fail again on the next frame).
            if capture_lost_event.is_set():
                capture_lost_event.clear()
                print("[capture] screen access restored — resuming", flush=True)
            with latest_frame_lock:
                latest_frame = frame
            continue

        if stream.error_duration() <= CAPTURE_LOST_THRESHOLD_S:
            # Just a normal "no new frame yet" moment, or a brief blip.
            stop_event.wait(0.005)
            continue

        # Persistent real failure — auto-pause (distinct from a user pause)
        # and retry recreating the camera on a slow, steady cadence instead
        # of hammering a backend that's still locked/unavailable.
        if not capture_lost_event.is_set():
            capture_lost_event.set()
            with results_lock:
                results.clear()
            print("[capture] screen access lost (locked session / no "
                  "display?) — auto-paused, retrying every "
                  f"{CAPTURE_RETRY_INTERVAL_S:.0f}s", flush=True)
        try:
            stream.stop()
            stream.start()
        except Exception as e:
            print(f"[capture] recovery attempt failed: {type(e).__name__}: {e}",
                  flush=True)
        stop_event.wait(CAPTURE_RETRY_INTERVAL_S)


def get_results_snapshot():
    """Thread-safe accessor for the UI's QTimer to pull current results."""
    with results_lock:
        return list(results)


def _fatal(msg):
    """Show a native MessageBox and exit. Used before any UI is alive."""
    print(f"[main] FATAL: {msg}", flush=True)
    try:
        ctypes.windll.user32.MessageBoxW(
            0, msg, "Korean OCR Translator", 0x10,  # MB_ICONERROR
        )
    except Exception:
        pass
    raise SystemExit(1)


def check_gpu():
    if not torch.cuda.is_available():
        _fatal(
            "No CUDA-capable GPU detected.\n\n"
            "This app needs an NVIDIA GPU with a recent driver (R535+).\n"
            "AMD/Intel GPUs are not supported in this build."
        )
    name = torch.cuda.get_device_name(0)
    try:
        free, total = torch.cuda.mem_get_info()
        gb = total / 1e9
    except Exception:
        gb = 0
    print(f"CUDA available: True ({name}, {gb:.1f}GB)", flush=True)
    if gb and gb < 7.0:
        _fatal(
            f"Detected GPU '{name}' has only {gb:.1f} GB VRAM.\n\n"
            "Qwen 7B 4-bit needs ~7 GB. Free up VRAM (close other apps) "
            "or try a smaller model."
        )


def main():
    setup_logging()
    settings.load()
    check_gpu()

    def _do_warmup(set_status):
        from ui.logs import latest_line
        set_status("Loading translation model... (first run downloads ~5 GB, "
                   "may take 10+ minutes)")

        # Pump the most recent stdout line into the splash label at 4 Hz so
        # the user sees HF download progress / model load steps live.
        pump_stop = threading.Event()

        def pump():
            last = None
            while not pump_stop.is_set():
                line = latest_line()
                if line and line != last:
                    set_status(line)
                    last = line
                pump_stop.wait(0.25)

        pump_thread = threading.Thread(target=pump, daemon=True)
        pump_thread.start()

        warm_t0 = _t()
        try:
            warmup()
        finally:
            pump_stop.set()
            pump_thread.join(timeout=0.5)
        elapsed = _ms(warm_t0, _t()) / 1000
        set_status(f"Ready (warmup {elapsed:.1f}s). Opening overlay...")
        return elapsed

    print("[main] pre-warming translation model ...", flush=True)
    _, exc = run_with_splash(
        _do_warmup,
        title="Korean OCR Translator",
        initial="Starting up...",
    )
    if exc is not None:
        _fatal(f"Model load failed: {type(exc).__name__}: {exc}")

    # Import PyQt6 only AFTER the LLM is fully loaded in VRAM, otherwise
    # Qt's graphics plugin init can crash bitsandbytes silently on Windows.
    import ui

    monitor_index = settings.SETTINGS["monitor_index"]
    stream = Stream(
        monitor=monitor_index,
        target_fps=TARGET_FPS,
        crop_top_ratio=settings.SETTINGS["crop_top_ratio"],
        crop_bottom_ratio=settings.SETTINGS["crop_bottom_ratio"],
        custom_region=settings.SETTINGS.get("custom_region"),
    )
    while True:
        try:
            stream.start()
            break
        except Exception as e:
            print(f"[main] capture unavailable at startup "
                  f"({type(e).__name__}: {e}) — is the session locked / no "
                  f"display? retrying in {CAPTURE_RETRY_INTERVAL_S:.0f}s",
                  flush=True)
            time.sleep(CAPTURE_RETRY_INTERVAL_S)

    capture_thread = threading.Thread(
        target=capture_worker, args=(stream,), daemon=True
    )
    capture_thread.start()
    detector_thread = threading.Thread(target=detector_worker, daemon=True)
    detector_thread.start()
    ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
    ocr_thread.start()

    try:
        # Qt event loop runs on the main thread; blocks until window closes
        # or stop_event is set by another thread.
        def restart_capture(new_monitor, new_top, new_bot,
                            new_custom_region=...):
            """Called from the Qt thread when settings change capture params.
            Stops the current dxcam stream and starts a new one in place.
            Workers keep running; capture_worker sees None briefly during the
            swap and resumes once the new stream produces frames.

            Pass new_custom_region=... (Ellipsis) to leave custom_region as-is;
            pass None explicitly to clear it; pass a 4-tuple to set it."""
            try:
                print(f"[main] reconfiguring capture: monitor={new_monitor} "
                      f"top={new_top} bottom={new_bot} "
                      f"region={new_custom_region}", flush=True)
                new_region = stream.reconfigure(
                    monitor=new_monitor,
                    crop_top_ratio=new_top,
                    crop_bottom_ratio=new_bot,
                    custom_region=new_custom_region,
                )
                return new_region
            except Exception as e:
                print(f"[main] restart_capture failed: {e}", flush=True)
                return None

        ui.run(
            monitor_index=monitor_index,
            region=stream.region,
            results_getter=get_results_snapshot,
            stop_event=stop_event,
            restart_capture=restart_capture,
            on_pause_toggle=toggle_pause,
            is_paused=is_paused,
        )
    finally:
        stop_event.set()
        stream.stop()
        capture_thread.join(timeout=1.0)
        detector_thread.join(timeout=1.0)
        ocr_thread.join(timeout=1.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[main] interrupted by user (Ctrl+C)", flush=True)
        stop_event.set()
    except SystemExit:
        raise
    except Exception as e:
        print(f"[main] fatal: {type(e).__name__}: {e}", flush=True)
        raise
