# Game Box Vision Scanner & TUI Dashboard 🎮

> **TL;DR (FR)** : Pipeline complet de Computer Vision et Deep Learning temps réel conçu pour identifier et classifier les boîtes de jeux vidéo (Nintendo Switch, PS5, Xbox). Combine **YOLO11** (détection d'objets), **ResNet-18** (classification de console), **MediaPipe** (masquage dynamique des mains et visages pour isoler la jaquette), **EasyOCR** avec distance de Levenshtein pour l'extraction de titres, et un **dashboard terminal interactif (TUI)** développé avec Textual communiquant en UDP.

An end-to-end computer vision pipeline and operator dashboard that detects, classifies, and reads physical video game boxes from a live webcam feed in real time.

---

## 📸 System Architecture

```text
┌─────────────────┐       ┌────────────────────────┐       ┌──────────────────────┐
│  Webcam Stream  │ ───►  │   MediaPipe Masking    │ ───►  │   YOLO11 Detection   │
│  (Live Frames)  │       │ (Blocks hands & faces) │       │ (Localizes game box) │
└─────────────────┘       └────────────────────────┘       └──────────┬───────────┘
                                                                      │
┌─────────────────┐       ┌────────────────────────┐       ┌──────────▼───────────┐
│   Textual TUI   │ ◄───  │ Fuzzy Title Matcher    │ ◄───  │ ResNet-18 Classifier │
│ (Dashboard/UDP) │       │ (EasyOCR + Levenshtein)│       │  (Switch / PS5 / XB) │
└─────────────────┘       └────────────────────────┘       └──────────────────────┘
```

---

## ⚡ Key Highlights & Pipeline Stages

- **Dynamic Body Masking (MediaPipe)**: Automatically masks hands and face regions in the webcam frame to prevent OCR engines from hallucinating text on fingernails, skin, or clothing.
- **Object Detection (Ultralytics YOLO11)**: Detects physical game box bounding boxes in real time.
- **Platform Classification (ResNet-18)**: Classifies whether the detected case belongs to Nintendo Switch, PlayStation 5, or Xbox Series.
- **Text Recognition & Fuzzy Matching (EasyOCR + Levenshtein)**: Applies CLAHE contrast enhancement, extracts title text from game spines/covers, and fuzzy-matches against a local game title database (`thefuzz`).
- **Distributed Architecture over UDP**: The AI vision engine (`sensor_node.py`) runs independently and broadcasts detection telemetry over UDP sockets with automatic heartbeat monitoring (`PING/PONG`).
- **Interactive Terminal UI (`Textual`)**: Keyboard-driven operator dashboard displaying real-time FPS, platform badges, confidence scores, and an active human-in-the-loop correction mechanism.

---

## 🛠 Tech Stack

| Component | Technology |
| :--- | :--- |
| **Core Language** | Python 3.10+ |
| **Deep Learning & Vision** | PyTorch, Torchvision, Ultralytics YOLO11, MediaPipe |
| **OCR & Preprocessing** | EasyOCR, OpenCV (`cv2`), CLAHE, Scikit-Image, PIL |
| **String & Fuzzy Matching** | `thefuzz`, `python-Levenshtein` |
| **Terminal Dashboard (TUI)** | `Textual` |
| **Networking & IPC** | Python standard `socket` (UDP telemetry & heartbeats) |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- A connected USB webcam or built-in camera

### Installation & Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/IgorLuna10/Switch-Detection.git
   cd Switch-Detection
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the system (in two terminals):**
   - **Terminal 1 (Operator TUI Dashboard):**
     ```bash
     python app_tui.py
     ```
   - **Terminal 2 (AI Vision Sensor Node):**
     ```bash
     python sensor_node.py
     ```

---

## 💡 What I Learned

- **Multi-Model Pipeline Optimization**: Chaining MediaPipe &rarr; YOLO11 &rarr; ResNet-18 &rarr; EasyOCR required strict latency budgets, thread separation, and early-exit heuristics to sustain smooth interactive frame rates.
- **Noise Reduction for OCR**: Background hands holding game cases frequently corrupted OCR readings. Implementing pre-emptive landmark segmentation with MediaPipe drastically improved title recognition accuracy.
- **Resilient IPC**: Built a fault-tolerant UDP communication bridge with atomic state updates, heartbeat timeouts, and automated reconnection between the vision node and the terminal interface.
