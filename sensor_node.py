"""
sensor_node.py  —  Switch Sensor v4
────────────────────────────────────
All audit issues fixed:

CRASH fixes:
  [C1] save_game_config uses atomic os.replace() — no more corrupt JSON on concurrent write
  [C2] Whole-frame crop guarded against zero-size frames
  [C3] MediaPipe .process() wrapped per-call — segfault-safe, disables on first failure
  [C4] AI run() loop wrapped in try/except — thread never dies silently

LOGIC fixes:
  [L1] history deque cleared when detection source changes (YOLO vs whole-frame)
  [L2] send_to_tui() only fires when title/platform actually changes — no UDP spam
  [L3] _pending_raw read inside lock in learn_correction/learn_false_positive
  [L4] Whole-frame fallback runs classifier — PS5/Xbox detected without YOLO
  [L5] best_ocr scores by confidence×chars not raw char count — noise suppressed

PERFORMANCE fixes:
  [P1] Config cached in memory, reloaded only after feedback — no disk I/O per frame
  [P2] best_ocr early-exits after first variant with enough confident chars
  [P3] CLAHE object created once at module level, reused every call

QUALITY fixes:
  [Q1] Heartbeat PING sent every 2 s so TUI can distinguish offline vs scanning
"""

import cv2
import torch
import easyocr
import numpy as np
import json
import os
import re
import socket
import threading
import time
import uuid
from collections import Counter, deque
from PIL import Image
from torchvision import transforms, models
import torch.nn.functional as F
from ultralytics import YOLO
from thefuzz import fuzz, process

# ── UDP bridge ────────────────────────────────────────────────────────────────
UDP_IP       = "127.0.0.1"
UDP_OUT_PORT = 5005
UDP_IN_PORT  = 5006
sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_in  = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    sock_in.bind((UDP_IP, UDP_IN_PORT))
    sock_in.setblocking(False)
except Exception as e:
    print(f"[ERROR] Could not bind UDP port {UDP_IN_PORT}: {e}")

def send_to_tui(data: dict):
    try:
        sock_out.sendto(json.dumps(data).encode(), (UDP_IP, UDP_OUT_PORT))
    except Exception:
        pass

# ── Platform constants ────────────────────────────────────────────────────────
PLATFORM_SWITCH  = "switch"
PLATFORM_SWITCH2 = "switch2"
PLATFORM_PS5     = "ps5"
PLATFORM_XBOX    = "xbox"
PLATFORM_UNKNOWN = "unknown"
GAME_PLATFORMS   = {PLATFORM_SWITCH, PLATFORM_SWITCH2}

PLATFORM_CLASS_MAP = {
    "switch_box":     PLATFORM_SWITCH,
    "switch2_box":    PLATFORM_SWITCH2,
    "ps5_box":        PLATFORM_PS5,
    "xbox_box":       PLATFORM_XBOX,
    "not_switch_box": PLATFORM_UNKNOWN,
}

# ── [P3] CLAHE created once at module level ───────────────────────────────────
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

# ── MediaPipe masking ─────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    _mp_face  = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
    _mp_hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=4,
                                          min_detection_confidence=0.5)
    MEDIAPIPE_OK = True
    print("[MASK] MediaPipe face & hand masking enabled.")
except Exception as e:
    _mp_face = _mp_hands = None
    MEDIAPIPE_OK = False
    print(f"[MASK] MediaPipe unavailable — masking disabled. ({e})")

# [C3] Track per-component failures so one bad call doesn't keep retrying forever
_mp_face_ok  = MEDIAPIPE_OK
_mp_hands_ok = MEDIAPIPE_OK


def mask_faces_and_hands(frame: np.ndarray) -> np.ndarray:
    """Black-out faces and hands. Disables each component on first failure."""
    global _mp_face_ok, _mp_hands_ok
    if not MEDIAPIPE_OK:
        return frame

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    masked = frame.copy()
    h, w   = frame.shape[:2]

    # [C3] Face detection — wrapped individually
    if _mp_face_ok:
        try:
            face_res = _mp_face.process(rgb)
            if face_res.detections:
                for det in face_res.detections:
                    bb = det.location_data.relative_bounding_box
                    # Clamp each coord independently — bb.xmin/ymin can be negative
                    x1 = max(0, int(bb.xmin * w) - 15)
                    y1 = max(0, int(bb.ymin * h) - 15)
                    x2 = min(w, int((bb.xmin + bb.width)  * w) + 15)
                    y2 = min(h, int((bb.ymin + bb.height) * h) + 15)
                    if x2 > x1 and y2 > y1:
                        masked[y1:y2, x1:x2] = 0
        except Exception as e:
            print(f"[MASK] Face detection failed, disabling: {e}")
            _mp_face_ok = False

    # [C3] Hand detection — wrapped individually
    if _mp_hands_ok:
        try:
            hand_res = _mp_hands.process(rgb)
            if hand_res.multi_hand_landmarks:
                for lm_set in hand_res.multi_hand_landmarks:
                    xs  = [int(lm.x * w) for lm in lm_set.landmark]
                    ys  = [int(lm.y * h) for lm in lm_set.landmark]
                    pad = 30
                    masked[max(0, min(ys)-pad):min(h, max(ys)+pad),
                           max(0, min(xs)-pad):min(w, max(xs)+pad)] = 0
        except Exception as e:
            print(f"[MASK] Hand detection failed, disabling: {e}")
            _mp_hands_ok = False

    return masked


# ── Image helpers ─────────────────────────────────────────────────────────────
def save_training_image(image_bgr: np.ndarray, label: str):
    if image_bgr is None or image_bgr.size == 0:
        return None
    folder = f"data/{label}"
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"tui_{uuid.uuid4().hex[:8]}.jpg")
    cv2.imwrite(path, image_bgr)
    return path


def preprocess_variants(crop_bgr: np.ndarray) -> list:
    """Return preprocessed image variants ordered best-first for early exit."""
    h, w = crop_bgr.shape[:2]
    scale = max(1.0, 800 / max(h, w, 1))
    big   = cv2.resize(crop_bgr, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC) if scale > 1.05 else crop_bgr.copy()

    gray    = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray_c  = _CLAHE.apply(gray)                              # [P3] reuse module-level CLAHE
    gray_dn = cv2.fastNlMeansDenoising(gray_c, h=10)

    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
    sharp  = cv2.filter2D(gray_dn, -1, kernel)

    thresh = cv2.adaptiveThreshold(gray_dn, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 4)
    # Best-first order: CLAHE grey, denoised, sharp, colour, threshold (noisiest last)
    return [gray_c, gray_dn, sharp, big, thresh]


def best_ocr(reader: easyocr.Reader, crop_bgr: np.ndarray, debug: bool = False) -> list:
    """
    Run OCR on preprocessed variants.
    [P2] Early-exits after the first variant that returns ≥ 8 chars of confident text.
    [L5] Scores by confidence × char count, not raw char count.
    """
    best_result, best_score = [], 0.0
    EARLY_EXIT_CHARS = 8      # enough chars from a confident read → stop
    EARLY_EXIT_CONF  = 0.55   # minimum mean confidence for early exit

    for i, img in enumerate(preprocess_variants(crop_bgr)):
        try:
            res = reader.readtext(img, detail=1, paragraph=False)
        except Exception:
            continue

        if not res:
            continue

        # [L5] Score = sum(confidence × char_count) per fragment
        score     = sum(r[2] * len(r[1]) for r in res)
        chars     = sum(len(r[1]) for r in res)
        mean_conf = sum(r[2] for r in res) / len(res)

        if debug:
            print(f"    variant {i}: chars={chars} conf={mean_conf:.2f} "
                  f"score={score:.1f}  texts={[r[1] for r in res]}")

        if score > best_score:
            best_score, best_result = score, res

        # [P2] Early exit: confident enough and enough text
        if chars >= EARLY_EXIT_CHARS and mean_conf >= EARLY_EXIT_CONF:
            if debug:
                print(f"    early exit at variant {i}")
            break

    return best_result


# ── Config — with atomic write and in-memory cache ────────────────────────────
_CONFIG_LOCK  = threading.Lock()
_config_cache = None   # populated at startup, refreshed after feedback

def load_game_config() -> dict:
    """Load from disk (used at startup and after feedback). Thread-safe."""
    p = "config/game_correction.json"
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {"game_corrections": {}, "fuzzy_matching": {"threshold": 70},
            "false_positives": []}


def save_game_config(config: dict):
    """[C1] Atomic write via temp file + os.replace() — safe under concurrent access."""
    p     = "config/game_correction.json"
    p_tmp = p + ".tmp"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p_tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(p_tmp, p)   # atomic on POSIX; near-atomic on Windows


def get_cached_config() -> dict:
    """[P1] Return in-memory config. Callers in the hot path use this."""
    global _config_cache
    with _CONFIG_LOCK:
        if _config_cache is None:
            _config_cache = load_game_config()
        return _config_cache


def invalidate_config_cache():
    """Call after any save so the next get_cached_config() re-reads disk."""
    global _config_cache
    with _CONFIG_LOCK:
        _config_cache = None


# ── Title matching ────────────────────────────────────────────────────────────
def clean_ocr(ocr_results: list) -> str:
    full = " ".join(r[1] for r in ocr_results).strip()
    return re.sub(r'[^a-z0-9\s]', '', full.lower()).strip()


def pro_match_title(ocr_results: list, corrections: dict,
                    false_positives: list, threshold: int):
    """
    Returns (matched_title_or_None, raw_clean_string).
    Returns (None, raw) when nothing matches so TUI can prompt the operator.
    """
    if not ocr_results:
        return None, ""

    raw = clean_ocr(ocr_results)
    if len(raw) < 3:
        return None, raw

    if raw in false_positives:
        return None, raw

    if raw in corrections:
        return corrections[raw], raw

    full_names = list(set(corrections.values()))
    if full_names:
        best_name, score = process.extractOne(raw, full_names, scorer=fuzz.WRatio)
        print(f"  [FUZZY titles] '{raw}' -> '{best_name}' score={score}")
        if score >= threshold:
            return best_name, raw

    if corrections:
        best_key, k_score = process.extractOne(raw, list(corrections.keys()),
                                                scorer=fuzz.partial_ratio)
        print(f"  [FUZZY keys]   '{raw}' -> '{best_key}' score={k_score}")
        if k_score >= threshold + 10:
            return corrections[best_key], raw

    print(f"  [NO MATCH] raw='{raw}'")
    return None, raw


# ── Platform classifier ───────────────────────────────────────────────────────
class PlatformClassifier:
    """
    Auto-detects 2-class or 5-class weight files.
    Falls back to PLATFORM_SWITCH for everything if no model loads.
    """
    _CANDIDATES = [
        (2, ["not_switch_box", "switch_box"]),
        (5, ["not_switch_box", "switch_box", "switch2_box", "ps5_box", "xbox_box"]),
    ]

    def __init__(self, model_path: str, device):
        self.device      = device
        self.model       = None
        self.class_names = []

        if not os.path.exists(model_path):
            print(f"[MODEL] No classifier at {model_path} — treating all as Switch.")
            return

        for num_classes, names in self._CANDIDATES:
            try:
                net = models.resnet18(weights=None)
                net.fc = torch.nn.Linear(net.fc.in_features, num_classes)
                net.load_state_dict(torch.load(model_path, map_location="cpu"))
                self.model       = net.to(device).eval()
                self.class_names = names
                print(f"[MODEL] Loaded OK — {num_classes} classes: {names}")
                break
            except Exception as e:
                print(f"[MODEL] {num_classes}-class load failed: {e}")

        if self.model is None:
            print("[MODEL] All load attempts failed — treating all as Switch.")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict(self, crop_bgr: np.ndarray):
        if self.model is None:
            # No model loaded — return a neutral result with low confidence
            # so YOLO crops don't auto-pass, but whole-frame fallback still runs
            return PLATFORM_SWITCH, 0.5
        try:
            pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            t   = self.transform(pil).unsqueeze(0).to(self.device)
            with torch.no_grad():
                prob = F.softmax(self.model(t), dim=1)
                conf, idx = torch.max(prob, 1)
            raw_class = self.class_names[idx.item()]
            platform  = PLATFORM_CLASS_MAP.get(raw_class, PLATFORM_UNKNOWN)
            if platform == PLATFORM_SWITCH2:
                platform = PLATFORM_SWITCH
            print(f"  [CLASSIFY] '{raw_class}' -> '{platform}' conf={conf.item():.2f}")
            return platform, conf.item()
        except Exception as e:
            print(f"  [CLASSIFY] Error: {e} — defaulting to Switch")
            return PLATFORM_SWITCH, 0.5


# ── AI engine ─────────────────────────────────────────────────────────────────
class AIAnalyzer:

    FRAME_MARGIN = 20

    def __init__(self, reader, yolo, classifier, device):
        self.reader       = reader
        self.yolo         = yolo
        self.classifier   = classifier
        self.device       = device
        self.latest_frame = None
        self.latest_crop  = None
        self.result       = {"box": None, "title": None, "raw": "", "platform": None}
        self.lock         = threading.Lock()
        self.running      = True
        self.history      = deque(maxlen=7)
        self._pending_raw = ""
        self._frame_count = 0
        self._last_masked = None   # MediaPipe-masked frame for display

        # [L2] Track last broadcast to suppress duplicate UDP messages
        self._last_sent_title    = None
        self._last_sent_platform = None

        # [L1] Track detection source to know when to clear history
        self._last_source = None   # "yolo" | "whole_frame"

    def update_frame(self, frame: np.ndarray):
        with self.lock:
            self.latest_frame = frame.copy()
            # Store the last masked frame so main() can display it
            self._last_masked = None   # reset — will be set inside run()

    def get_result(self) -> dict:
        with self.lock:
            return self.result

    def get_masked_frame(self):
        """Return the most recent MediaPipe-masked frame for display (or None)."""
        with self.lock:
            return self._last_masked.copy() if self._last_masked is not None else None

    def save_current_crop(self, label: str):
        with self.lock:
            if self.latest_crop is not None:
                return save_training_image(self.latest_crop, label)
        return None

    def learn_correction(self, correct_name: str) -> str:
        # [L3] Read _pending_raw under lock
        with self.lock:
            raw = self._pending_raw
        config = load_game_config()
        if raw:
            config["game_corrections"][raw] = correct_name
            save_game_config(config)
            invalidate_config_cache()
        self.save_current_crop("switch_box")
        return raw

    def learn_false_positive(self) -> str:
        # [L3] Read _pending_raw under lock
        with self.lock:
            raw = self._pending_raw
        config = load_game_config()
        fps    = config.setdefault("false_positives", [])
        if raw and raw not in fps:
            fps.append(raw)
            save_game_config(config)
            invalidate_config_cache()
        self.save_current_crop("not_switch_box")
        return raw

    def _ocr_region(self, crop_bgr, corrections, false_positives, threshold, label=""):
        debug   = (self._frame_count % 30 == 0)
        if debug:
            print(f"\n[OCR {label}]")
        ocr_res = best_ocr(self.reader, crop_bgr, debug=debug)
        if debug and ocr_res:
            print(f"  [OCR {label}] best texts: {[r[1] for r in ocr_res]}")
        return pro_match_title(ocr_res, corrections, false_positives, threshold)

    def run(self):
        print("[AI] Engine started.")
        last_ping = time.time()

        while self.running:
            # [C4] Outer try/except — AI thread never dies on unexpected errors
            try:
                frame = None
                with self.lock:
                    if self.latest_frame is not None:
                        frame             = self.latest_frame
                        self.latest_frame = None
                if frame is None:
                    # [Q1] Send periodic heartbeat ping so TUI can detect offline state
                    if time.time() - last_ping >= 2.0:
                        send_to_tui({"type": "PING"})
                        last_ping = time.time()
                    time.sleep(0.01)
                    continue

                self._frame_count += 1
                frame = mask_faces_and_hands(frame)

                # Expose masked frame for the display window
                with self.lock:
                    self._last_masked = frame.copy()

                # [P1] Use cached config — no disk I/O per frame
                config          = get_cached_config()
                corrections     = config.get("game_corrections", {})
                false_positives = config.get("false_positives", [])
                threshold       = config.get("fuzzy_matching", {}).get("threshold", 70)

                fh, fw = frame.shape[:2]

                # ── YOLO candidates ───────────────────────────────────────────
                # COCO class IDs that are never game boxes — skip them immediately
                # 0=person, 1=bicycle, 2=car, 3=motorbike, 4=aeroplane, 5=bus
                PERSON_AND_VEHICLES = {0, 1, 2, 3, 4, 5, 6, 7}

                candidates = []
                for r in self.yolo.track(frame, persist=True, stream=True, verbose=False):
                    if not r.boxes:
                        continue
                    for box in r.boxes:
                        if box.conf[0].item() < 0.25:
                            continue
                        # Skip person and vehicle detections — never a game box
                        cls_id = int(box.cls[0].item()) if box.cls is not None else -1
                        if cls_id in PERSON_AND_VEHICLES:
                            continue
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        if (x2 - x1) < 60 or (y2 - y1) < 60:
                            continue
                        crop = frame[max(0, y1-10):min(fh, y2+10),
                                     max(0, x1-10):min(fw, x2+10)]
                        if crop.size > 0:
                            candidates.append((x1, y1, x2, y2, crop, "yolo"))
                # ── [C2] Whole-frame fallback — guarded against empty slices ──
                m  = self.FRAME_MARGIN
                wf = frame[m:fh-m, m:fw-m] if (fh > 2*m and fw > 2*m) else frame.copy()
                candidates.append((m, m, fw-m, fh-m, wf, "whole_frame"))

                # ── Process candidates ────────────────────────────────────────
                new_res      = {"box": None, "title": None, "raw": "", "platform": None}
                found_target = False

                for (x1, y1, x2, y2, crop, source) in candidates:
                    with self.lock:
                        self.latest_crop = crop.copy()

                    # [L4] Run classifier on every crop including whole-frame
                    platform, p_conf = self.classifier.predict(crop)

                    # For whole-frame: always try OCR regardless of classifier
                    if source == "whole_frame":
                        if platform == PLATFORM_UNKNOWN:
                            platform = PLATFORM_SWITCH  # uncertain → assume Switch, try OCR
                        # Never skip whole-frame — it's our last resort
                    else:
                        # YOLO crop: skip if classifier not confident enough
                        # If model is None, p_conf=0.5 so threshold 0.6 rejects all YOLO crops
                        # — whole-frame fallback will still run
                        if platform == PLATFORM_UNKNOWN or p_conf < 0.60:
                            continue

                    # [L1] Clear history if detection source changed
                    if source != self._last_source:
                        self.history.clear()
                        self._last_source = source

                    # Non-Switch platform
                    if platform not in GAME_PLATFORMS:
                        # [L2] Only broadcast if platform changed
                        if platform != self._last_sent_platform:
                            send_to_tui({"type": "PLATFORM",
                                         "platform": platform.upper(),
                                         "title": None, "raw": ""})
                            self._last_sent_platform = platform
                            self._last_sent_title    = None
                        new_res = {"box": (x1,y1,x2,y2), "title": None,
                                   "raw": "", "platform": platform}
                        found_target = True
                        break

                    # Switch → OCR
                    label_str = "WHOLE_FRAME" if source == "whole_frame" else f"CROP({x1},{y1})"
                    game, raw = self._ocr_region(crop, corrections, false_positives,
                                                  threshold, label_str)

                    if raw:
                        with self.lock:
                            self._pending_raw = raw

                    # Quality gate: whole-frame unmatched OCR must have ≥2 real words
                    # to filter out noise from faces, clothing, and background text
                    if game is None and source == "whole_frame":
                        words = [w for w in raw.split() if len(w) >= 2]
                        if len(words) < 2 or len(raw) < 6:
                            continue  # too noisy — skip this frame

                    display_title = game if game else (raw.title() if raw else None)

                    if display_title:
                        self.history.append(display_title)
                        top_title, top_count = Counter(self.history).most_common(1)[0]

                        if top_count >= 1:
                            # [L2] Only send if something changed
                            if (top_title != self._last_sent_title or
                                    platform != self._last_sent_platform):
                                send_to_tui({
                                    "type":     "DETECT",
                                    "title":    top_title,
                                    "raw":      raw,
                                    "platform": platform,
                                    "matched":  game is not None,
                                })
                                self._last_sent_title    = top_title
                                self._last_sent_platform = platform

                            new_res = {"box": (x1,y1,x2,y2), "title": top_title,
                                       "raw": raw, "platform": platform}
                            found_target = True
                            if source == "yolo":
                                break   # prefer YOLO crop result over whole-frame

                if not found_target:
                    # [L2] Only broadcast SCANNING if we weren't already scanning
                    if self._last_sent_title is not None or self._last_sent_platform is not None:
                        send_to_tui({"type": "SCANNING"})
                        self._last_sent_title    = None
                        self._last_sent_platform = None
                    self.history.clear()

                # [Q1] Heartbeat
                if time.time() - last_ping >= 2.0:
                    send_to_tui({"type": "PING"})
                    last_ping = time.time()

                with self.lock:
                    self.result = new_res

                time.sleep(0.05)

            # [C4] Catch-all: log the error, pause briefly, keep running
            except Exception as e:
                print(f"[AI] Unexpected error (continuing): {type(e).__name__}: {e}")
                time.sleep(0.5)


# ── Command listener ──────────────────────────────────────────────────────────
def command_listener(analyzer: AIAnalyzer):
    print(f"[BRIDGE] Listening for TUI commands on UDP {UDP_IN_PORT}")
    while analyzer.running:
        try:
            data, _ = sock_in.recvfrom(1024)
            cmd = data.decode()
            if cmd == "MARK_WRONG":
                raw = analyzer.learn_false_positive()
                # Cache already invalidated inside learn_false_positive
                print(f"[FEEDBACK] False positive saved (raw='{raw}')")
            elif cmd.startswith("MARK_CORRECT:"):
                label = cmd.split(":", 1)[1]
                raw   = analyzer.learn_correction(label)
                print(f"[FEEDBACK] Learned '{raw}' -> '{label}'")
        except BlockingIOError:
            time.sleep(0.1)
        except Exception as e:
            print(f"[BRIDGE] Error: {e}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    device = torch.device(
        "mps"  if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available()         else
        "cpu"
    )
    print(f"\n{'='*55}")
    print(f"  Switch Sensor v4  |  device: {device}")
    print(f"{'='*55}\n")

    # Pre-warm config cache
    get_cached_config()

    yolo       = YOLO("yolo11n.pt")
    classifier = PlatformClassifier("model/switch_box_classifier.pt", device)

    use_gpu = device.type in ("mps", "cuda")
    print(f"[OCR] Loading EasyOCR (gpu={use_gpu}) ...")
    reader = easyocr.Reader(["en"], gpu=use_gpu)
    print("[OCR] Ready.\n")

    analyzer = AIAnalyzer(reader, yolo, classifier, device)
    threading.Thread(target=analyzer.run,
                     daemon=True, name="ai-engine").start()
    threading.Thread(target=command_listener,
                     args=(analyzer,),
                     daemon=True, name="cmd-listener").start()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    if not cap.isOpened():
        print("[ERROR] Could not open camera. Exiting.")
        return

    print("Camera active. Hold a game box in view.")
    print("Press ESC in the camera window to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Camera read failed — retrying...")
            time.sleep(0.1)
            continue

        analyzer.update_frame(frame)
        res = analyzer.get_result()

        # Prefer the masked frame for display so the operator sees
        # exactly what the AI sees — hands and faces are blacked out.
        masked = analyzer.get_masked_frame()
        disp = masked if masked is not None else frame.copy()
        if res["box"]:
            x1, y1, x2, y2 = res["box"]
            plt   = res.get("platform", "")
            title = res.get("title") or plt.upper()
            col   = (0, 255, 127) if plt in GAME_PLATFORMS else (255, 165, 0)
            cv2.rectangle(disp, (x1, y1), (x2, y2), col, 2)
            cv2.putText(disp, title, (x1, max(y1-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
        else:
            cv2.putText(disp, "SCANNING...", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("SWITCH SENSOR", disp)
        if cv2.waitKey(1) == 27:
            break

    analyzer.running = False
    cap.release()
    cv2.destroyAllWindows()
    print("\n[SHUTDOWN] Sensor stopped.")


if __name__ == "__main__":
    main()
