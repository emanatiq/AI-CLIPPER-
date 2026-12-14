"""9:16 reframing. Face-centered static crop per clip (median of sampled faces), center-crop fallback."""
from __future__ import annotations
import json
import statistics
import subprocess


def probe(path: str) -> tuple[int, int, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
         "-of", "json", path], check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return int(s["width"]), int(s["height"]), float(d["format"]["duration"])


def crop_box(iw: int, ih: int, cx: float | None = None) -> tuple[int, int, int, int]:
    """Return (w, h, x, y) of a 9:16 crop, all even numbers. cx = desired horizontal center in pixels."""
    target = 9 / 16
    if iw / ih > target:
        ow, oh = int(ih * target) // 2 * 2, ih // 2 * 2
    else:
        ow, oh = iw // 2 * 2, int(iw / target) // 2 * 2
    cx = iw / 2 if cx is None else cx
    x = int(min(max(cx - ow / 2, 0), iw - ow)) // 2 * 2
    y = max((ih - oh) // 2, 0) // 2 * 2
    return ow, oh, x, y


def _make_detector():
    import cv2
    try:
        import mediapipe as mp
        fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

        def detect(frame):
            res = fd.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not res.detections:
                return None
            b = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width).location_data.relative_bounding_box
            return b.xmin + b.width / 2
        return detect
    except Exception:
        try:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except Exception:
            cascade = None
        if cascade is None or cascade.empty():
            return lambda frame: None   # no detector available -> caller falls back to center crop

        def detect(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
            if len(faces) == 0:
                return None
            x, _, w, _ = max(faces, key=lambda f: f[2])
            return (x + w / 2) / frame.shape[1]
        return detect


def face_center_x(path: str, start: float, end: float, iw: int, every: float = 0.5) -> float | None:
    """Median horizontal face center (pixels) over the clip, sampled every `every` seconds."""
    import cv2
    cap = cv2.VideoCapture(path)
    detect = _make_detector()
    xs, total, t = [], 0, start
    while t < end:
        total += 1
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            try:
                c = detect(frame)
            except Exception:
                c = None
            if c is not None:
                xs.append(c)
        t += every
    cap.release()
    if len(xs) >= max(3, int(0.2 * total)):
        return statistics.median(xs) * iw
    return None
