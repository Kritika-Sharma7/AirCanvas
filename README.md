# ✋ AirCanvas X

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
- Rough sketches automatically convert into clean shapes.

**Full Hand Eraser**
- Open palm activates **ERASE mode**
- Entire hand region erases drawings using convex hull detection.

**Gesture-Based Undo / Redo**
- ✌️ Swipe left → Undo  
- ✌️ Swipe right → Redo

**Dwell-Based Save Button**
- Hover over **SAVE button for 5 seconds**
- Canvas automatically exported as **PDF**

---

## 🧠 System Design

The system operates using a **gesture-driven Finite State Machine (FSM)**:

- `DRAW`
- `SELECT`
- `PAUSE`
- `ERASE`

This ensures stable gesture interaction and prevents command conflicts.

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

## ▶️ How to Run

1. Clone the repository
git clone https://github.com/yourusername/AirCanvas-X.git
cd AirCanvas-X


2. Install dependencies
pip install -r requirements.txt


3. Run the project
python main.py


---

## 🖐 Gesture Controls

| Gesture | Action |
|------|------|
| Index Finger | Draw |
| Open Palm | Erase |
| Two Finger Swipe Left | Undo |
| Two Finger Swipe Right | Redo |
| Hover on Tool | Select Tool |
| Hover on SAVE (5s) | Export PDF |

---
