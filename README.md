# Sign Language Interpreter

Two real-time ASL (American Sign Language) interpreters that use your webcam and MediaPipe landmarks to recognize signs.

---

## Requirements

- macOS (tested on macOS with Python 3.12)
- A working webcam
- Python 3.12 (from Anaconda or system install)

---

## Setup (do this once)

```bash
# Create the virtual environment using Python 3.12
/opt/anaconda3/bin/python3.12 -m venv .venv

# Activate it
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install ai-edge-litert
```

> **Note:** Always activate the venv before running either script:
>
> ```bash
> source .venv/bin/activate
> ```

---

## Script 1 — `interpreter.py` (ASL Alphabet, A–Z)

### What it does

Recognizes **individual ASL letters** (A through Z) from your webcam in real time.

- Model: `huzaifanasirrr/realtime-sign-language-translator` (ResNet18, ~99.6% accuracy)
- Detects your hand using MediaPipe HandLandmarker
- Crops the hand region and classifies it into one of 26 letters
- Lets you **build words** letter by letter using keyboard controls

### How to run

```bash
source .venv/bin/activate
python interpreter.py
```

### Controls

| Key         | Action                       |
| ----------- | ---------------------------- |
| `SPACE`     | Add current letter to word   |
| `BACKSPACE` | Delete last letter from word |
| `C`         | Clear the current word       |
| `Q`         | Quit                         |

### What to expect

- Show one hand to the camera and hold an ASL letter shape
- The predicted letter appears on screen with a confidence score
- Press `SPACE` to lock it into the word being built

---

## Script 2 — `word_interpreter.py` (250 ASL Words/Signs)

### What it does

Recognizes **full ASL word signs** (250 common words/phrases) from your webcam.

- Model: `sign/kaggle-asl-signs-1st-place` (1D CNN + Transformer, TFLite, ~89% accuracy)
- Uses MediaPipe HolisticLandmarker to track face, pose, and both hands (543 landmarks total)
- Records a sequence of frames while you sign, then runs inference when your hands drop
- Builds up a **sentence** word by word at the bottom of the screen

### How to run

```bash
source .venv/bin/activate
python word_interpreter.py
```

> On the first run, the script will automatically download:
>
> - `model.tflite` from HuggingFace (~5 MB)
> - `sign_to_prediction_index_map.json` from HuggingFace
> - `holistic_landmarker.task` from Google's MediaPipe CDN (~30 MB)
>
> These are cached at `~/.cache/asl_word_interpreter/` and won't be re-downloaded.

### Controls

| Key         | Action                         |
| ----------- | ------------------------------ |
| `C`         | Clear the current sentence     |
| `BACKSPACE` | Delete the last predicted word |
| `Q`         | Quit                           |

### How to use

1. Face the camera and make sure both hands are visible
2. Perform a single ASL sign (one word at a time)
3. Lower/rest your hands when done with the sign
4. The predicted word appears on screen and is added to the sentence
5. Repeat for the next word

---

## File Overview

| File                  | Purpose                                           |
| --------------------- | ------------------------------------------------- |
| `interpreter.py`      | Real-time ASL letter recognizer (A–Z, ResNet18)   |
| `word_interpreter.py` | Real-time ASL word recognizer (250 signs, TFLite) |
| `requirements.txt`    | Python package dependencies                       |
| `.venv/`              | Isolated Python 3.12 virtual environment          |

---

## Troubleshooting

**Camera window closes immediately when signing**

- Make sure you're using the virtual environment (`source .venv/bin/activate`)
- Ensure `ai-edge-litert` is installed: `pip install ai-edge-litert`

**`AttributeError: module 'mediapipe' has no attribute 'solutions'`**

- MediaPipe 0.10+ removed the old `mp.solutions` API. The scripts already use the new Tasks API — make sure you have the latest version from this repo.

**Slow inference / laggy camera**

- Both scripts run on CPU. Close other heavy applications.
- `word_interpreter.py` is heavier (543 landmarks + TFLite). Expect ~10–20 fps on most Macs.

**Model downloads failing**

- Check your internet connection. The downloads happen from HuggingFace and Google's CDN.
- If HuggingFace is slow, set: `export HF_HUB_DISABLE_PROGRESS_BARS=0` to see progress.
