# 🎮 Switch Detection

> A real-time game cartridge detection and identification system for Nintendo Switch, PS5 and Xbox — with a terminal dashboard, AI-powered OCR, and hand/face masking via MediaPipe.

---

## 📖 What it does

You hold a game box in front of your webcam. The system:

1. **Detects** the box using YOLO11
2. **Classifies** the platform (Switch, PS5, Xbox) with a ResNet-18 classifier
3. **Masks your hands and face** using MediaPipe so they don't interfere with OCR
4. **Reads the game title** using EasyOCR with multi-variant preprocessing
5. **Fuzzy-matches** the OCR result against a learned correction database
6. **Sends the result** via UDP to a Textual TUI dashboard in real time
7. **Learns from your feedback** — confirm, reject, or teach a correct name

---

## 🏗️ Architecture

```
┌─────────────────────────────────┐      UDP 5005      ┌──────────────────────┐
│         sensor_node.py          │ ─────────────────> │      app_tui.py       │
│                                 │                     │                      │
│  Camera → MediaPipe masking     │                     │  Textual TUI         │
│  → YOLO11 detection             │ <───────────────── │  Detection log       │
│  → ResNet-18 classifier         │      UDP 5006       │  Y/N feedback        │
│  → EasyOCR + fuzzy match        │                     │  set: correction     │
│  → UDP broadcast                │                     │  Heartbeat monitor   │
└─────────────────────────────────┘                     └──────────────────────┘
```

**Two processes, one pipeline:**

- `sensor_node.py` — the AI engine. Runs camera, AI, OCR, sends detections
- `app_tui.py` — the operator dashboard. Receives detections, handles feedback

---

## 🗂️ Project Structure

```
Switch-Detection/
├── sensor_node.py              # AI engine — camera, YOLO, classifier, OCR, UDP
├── app_tui.py                  # Textual TUI — operator dashboard
├── requirements.txt            # Python dependencies
├── yolo11n.pt                  # YOLO11 nano weights (object detection)
├── model/
│   └── switch_box_classifier.pt  # ResNet-18 weights (platform classification)
├── config/
│   └── game_correction.json    # Learned OCR corrections + false positives
└── data/                       # Training images saved from operator feedback
    ├── switch_box/
    └── not_switch_box/
```

---

## 🧠 AI Pipeline Detail

### 1. Hand & Face Masking (MediaPipe)
Before any AI runs, faces and hands are **blacked out** in the frame. This prevents OCR from reading text from clothing, faces, or fingers holding the box. The masked frame is also shown in the display window so the operator sees exactly what the AI sees.

### 2. Object Detection (YOLO11n)
YOLOv11 nano detects rectangular objects in the frame. Person and vehicle classes are filtered out. Boxes smaller than 60×60px are skipped.

### 3. Platform Classification (ResNet-18)
Each YOLO crop is passed through a custom-trained ResNet-18 classifier that predicts:
- `switch_box` / `switch2_box` → run OCR
- `ps5_box` / `xbox_box` → report platform, skip OCR
- `not_switch_box` → discard

Supports 2-class and 5-class weight files — auto-detected at load time.

### 4. OCR (EasyOCR + preprocessing)
5 image variants are generated per crop (CLAHE, denoised, sharpened, colour, adaptive threshold). EasyOCR runs on each, scored by `confidence × char_count`. Early exit once a confident read is found.

### 5. Fuzzy Title Matching (thefuzz)
The raw OCR string is matched against known corrections using `WRatio` + `partial_ratio`. Threshold: 70 (configurable). Unmatched reads are sent as raw OCR for operator review.

### 6. Heartbeat
Sensor sends `PING` every 2s. TUI shows **OFFLINE** in red after 5s of silence.

---

## 🖥️ TUI Dashboard

```
┌─ SENSOR TELEMETRY ──────────────┐  ┌─ SYSTEM LOG ────────────────────────┐
│  PLATFORM: SWITCH               │  │  [SYSTEM] Dashboard online           │
│                                 │  │  [MATCH] [SWITCH] Mario Kart 8       │
│  IDENTIFIED: Mario Kart 8       │  │  [RAW  ] [SWITCH] maruo kat 8 dlx    │
│  Raw OCR: 'maruo kat 8 dlx'     │  │  [LEARN] 'maruo kat 8 dlx' -> ...    │
│                                 │  └─────────────────────────────────────┘
│  Was this correct?  [YES] [NO]  │  ┌─ COMMANDS ──────────────────────────┐
│                                 │  │  Y/N — confirm or reject             │
├─ DETECTION LOG ─────────────────┤  │  set: Mario Kart 8 Deluxe           │
│  Time  Platform  Title  Status  │  │  R — reload config | C — clear log  │
└─────────────────────────────────┘  └─────────────────────────────────────┘
```

**Keyboard shortcuts:**

| Key | Action |
|-----|--------|
| `Y` | Confirm detection as correct |
| `N` | Reject — mark as false positive |
| `set: <Name>` | Teach correct name for last OCR read |
| `R` | Reload config from disk |
| `C` | Clear log and table |
| `Q` | Quit |

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- Webcam
- Tesseract OCR (for pytesseract fallback)

### Install

```bash
git clone https://github.com/IgorLuna10/Switch-Detection.git
cd Switch-Detection

pip install -r requirements.txt
```

### Run

Open **two terminals**:

```bash
# Terminal 1 — TUI dashboard (start first)
python app_tui.py

# Terminal 2 — AI sensor node
python sensor_node.py
```

Hold a game box in front of your webcam. The TUI will show detections in real time.

---

## ⚙️ Configuration

`config/game_correction.json` is created automatically. You can edit it manually:

```json
{
  "game_corrections": {
    "maruo kat 8 dlx": "Mario Kart 8 Deluxe",
    "zelda breth wild": "The Legend of Zelda: Breath of the Wild"
  },
  "fuzzy_matching": {
    "threshold": 70
  },
  "false_positives": [
    "lorem ipsum"
  ]
}
```

---

## 🔧 Hardware Tested

- MacBook Pro (Apple Silicon) — MPS acceleration
- External USB webcam at 1280×720

GPU acceleration: MPS (Apple) → CUDA → CPU (auto-detected)

---

## 🗺️ Roadmap

- [ ] Add Switch 2 cartridge support
- [ ] Web dashboard alternative to TUI
- [ ] Export detection history to CSV
- [ ] Improve hand masking with landmark-based convex hull (more precise than bounding box)

---

## 👨‍💻 Author

**Igor Luna de Oliveira** — [github.com/IgorLuna10](https://github.com/IgorLuna10)
