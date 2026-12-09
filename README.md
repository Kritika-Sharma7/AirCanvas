# AirCanvas X

<div align="center">
<img src="docs/aircanvas-banner.svg" width="100%" alt="AirCanvas X — gesture-controlled drawing" />
</div>

`Python` · `OpenCV` · `MediaPipe Hands` · `NumPy` · `ReportLab`

AirCanvas X is a **gesture-controlled virtual whiteboard** that allows users to draw, erase, select tools, auto-correct shapes, undo/redo actions, and export their drawings — all **without touching the screen**.

The system uses **Computer Vision and hand gesture recognition** to create a natural, touchless drawing interface.

---

## 🚀 Features

**Drawing & Tools**
- Draw using **index finger tracking**
- **Color palette** with gesture hover selection
- Shape tools:
  - Line
  - Rectangle
  - Circle
  - Triangle
- **Free draw mode**

**Smart Shape Correction**
- Sketches are converted into geometric shapes when a shape tool is selected; free drawing remains uncorrected.

**Full Hand Eraser**
- Open palm activates **ERASE mode**
- Entire hand region erases drawings using convex hull detection.

**Gesture-Based Undo / Redo**
- ✌️ Swipe left → Undo  
- ✌️ Swipe right → Redo

**Dwell-Based Save Button**
- Hover over **SAVE button for 3 seconds**
- Canvas automatically exported as **PDF**

---

## 🧠 System Design

The gesture classifier and persistence-based FSM start in `IDLE`. Recognized intents include `DRAW`, `SELECT`, `PAUSE` and `COMMAND`. An open-palm override activates `ERASE` in the main loop.

```mermaid
flowchart TD
 A[Webcam frame] --> B[MediaPipe hand landmarks]
 B --> C[Gesture classifier]
 C --> D[Gesture FSM]
 D --> E[Draw / select / pause]
 B --> F[Open-palm eraser and swipe detection]
 E --> G[Canvas and shape tools]
 F --> G
 G --> H[Display]
 G --> I[PDF export]
```

The diagram follows the inspected main loop and gesture modules.

---

## 🛠 Tech Stack

- Python  
- OpenCV  
- MediaPipe Hands  
- NumPy  
- ReportLab (PDF export)

Custom modules:
- Gesture FSM
- Swipe Detector
- Stroke Engine
- Shape Corrector
- Canvas Manager

---

## 📁 Project Structure

```
AirCanvas/
│
├── main.py                 # Main application entry point
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
│
├── vision/                 # Hand tracking & gesture recognition
│   ├── hand_tracking.py
│   └── gesture_classifier.py
│
├── state/                  # Gesture state management
│   ├── gesture_fsm.py
│   └── swipe_detector.py
│
├── drawing/                # Drawing logic & shape correction
│   ├── canvas.py
│   ├── stroke_engine.py
│   └── shape_corrector.py
│
└── utils/                  # Utility modules
    └── pdf_saver.py        # Export canvas as PDF
```


---

## How to run

A working webcam and Python environment compatible with the legacy MediaPipe Hands API are required. Python 3.11 is a suggested starting point, not a tested configuration.

```bash
git clone https://github.com/Kritika-Sharma7/AirCanvas.git
cd AirCanvas
python -m venv .venv
```

Activate the environment (`.venv\\Scripts\\activate` on Windows or `source .venv/bin/activate` on macOS/Linux).

```bash
python -m pip install opencv-python "mediapipe==0.10.21" numpy reportlab pillow
python main.py
```

The existing `requirements.txt` is empty. These explicit dependencies are based on inspected imports; installation and webcam operation have not been tested.

## 🖐 Gesture Controls

| Gesture | Action |
|------|------|
| Index Finger | Draw |
| Open Palm | Erase |
| Closed fist | Pause |
| Index + middle fingers | Select |
| Two Finger Swipe Left | Undo |
| Two Finger Swipe Right | Redo |
| Hover on Tool | Select Tool |
| Hover on SAVE (3s) | Export PDF |

---

## Limitations

The tracker is configured for one hand. Gesture recognition uses landmark-position rules and may be affected by lighting, occlusion and hand orientation. Actual webcam performance has not been independently tested.

<div align="center"><sub>KS / DIGITAL LAB · DESIGNED TO LEARN. BUILT TO CREATE.</sub></div>
