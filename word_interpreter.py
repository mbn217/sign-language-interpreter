"""
Real-Time ASL Word Interpreter
Uses sign/kaggle-asl-signs-1st-place (TFLite, 250 ASL words, ~89% accuracy)

Architecture: 1D CNN + Transformer on MediaPipe Holistic landmarks
Input:  variable-length sequence of [543, 3] landmark frames
Output: one of 250 isolated ASL signs (words/phrases)

How to use:
  1. Face the camera and keep hands visible
  2. Perform a single sign, then rest your hands
  3. The prediction appears on screen after your hand lowers
  4. Signs accumulate into a sentence at the bottom
  Controls: Q=quit  C=clear sentence  BACKSPACE=delete last word
"""

import json
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ID = "sign/kaggle-asl-signs-1st-place"

# MediaPipe Holistic landmark counts (must match dataset ordering)
FACE_N       = 468
LEFT_HAND_N  = 21
POSE_N       = 33
RIGHT_HAND_N = 21
TOTAL_LM     = FACE_N + LEFT_HAND_N + POSE_N + RIGHT_HAND_N  # 543

# Landmark index slices in output array (competition dataset ordering):
#   0–467   face
#  468–488  left_hand
#  489–521  pose
#  522–542  right_hand
FACE_START       = 0
LEFT_HAND_START  = FACE_N
POSE_START       = FACE_N + LEFT_HAND_N
RIGHT_HAND_START = FACE_N + LEFT_HAND_N + POSE_N

MAX_FRAMES         = 64    # model was trained with max_len=64
MIN_FRAMES         = 6     # ignore very short noise bursts
EMPTY_FRAMES_STOP  = 10    # frames with no hands → trigger inference
CONFIDENCE_MIN     = 0.20  # below this don't show prediction

# Official MediaPipe model hub URL (documented at developers.google.com/mediapipe)
HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
)

# ---------------------------------------------------------------------------
# Font / colours
# ---------------------------------------------------------------------------

FONT   = cv2.FONT_HERSHEY_SIMPLEX
GREEN  = (0, 210, 60)
YELLOW = (0, 200, 220)
RED    = (40, 40, 220)
WHITE  = (255, 255, 255)
DARK   = (20, 20, 20)

# ---------------------------------------------------------------------------
# Download assets
# ---------------------------------------------------------------------------

def _cache_path(filename: str) -> str:
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "asl_word_interpreter")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, filename)


def download_assets() -> tuple[str, str, str]:
    # TFLite word classifier from HuggingFace
    print("Downloading TFLite model …")
    model_path = hf_hub_download(repo_id=REPO_ID, filename="model.tflite")
    print("Downloading sign vocabulary …")
    vocab_path  = hf_hub_download(repo_id=REPO_ID, filename="sign_to_prediction_index_map.json")

    # HolisticLandmarker model from MediaPipe CDN
    holistic_path = _cache_path("holistic_landmarker.task")
    if not os.path.exists(holistic_path):
        print("Downloading holistic_landmarker.task from MediaPipe CDN …")
        urllib.request.urlretrieve(HOLISTIC_MODEL_URL, holistic_path)
        print("Done.")
    else:
        print("holistic_landmarker.task already cached.")

    return model_path, vocab_path, holistic_path


# ---------------------------------------------------------------------------
# Vocabulary (sign_name → index, inverted to index → sign_name)
# ---------------------------------------------------------------------------

def load_vocab(vocab_path: str) -> dict[int, str]:
    with open(vocab_path) as f:
        sign_to_idx: dict[str, int] = json.load(f)
    return {v: k for k, v in sign_to_idx.items()}


# ---------------------------------------------------------------------------
# TFLite interpreter
# ---------------------------------------------------------------------------

def load_tflite(model_path: str):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise ImportError("Install ai-edge-litert:  pip install ai-edge-litert")
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def run_inference(interp, frames: np.ndarray, idx_to_sign: dict[int, str]) -> tuple[str, float]:
    """
    frames: np.ndarray shape [T, 543, 3] float32
    Returns (sign_name, confidence 0-1)
    """
    inp_details = interp.get_input_details()
    out_details = interp.get_output_details()

    # Replace NaN with 0 (model expects float32 with no NaNs)
    clean = np.nan_to_num(frames.astype(np.float32), nan=0.0)

    # ai_edge_litert uses resize_tensor_input (not resize_input_tensor)
    interp.resize_tensor_input(inp_details[0]["index"], clean.shape)
    interp.allocate_tensors()
    interp.set_tensor(inp_details[0]["index"], clean)
    interp.invoke()

    logits = interp.get_tensor(out_details[0]["index"])   # [250]
    logits = logits - logits.max()
    probs  = np.exp(logits) / np.exp(logits).sum()
    idx    = int(np.argmax(probs))
    return idx_to_sign.get(idx, f"sign_{idx}"), float(probs[idx])


# ---------------------------------------------------------------------------
# Build HolisticLandmarker (Tasks API — works with mediapipe >= 0.10.14)
# ---------------------------------------------------------------------------

def build_holistic(holistic_path: str) -> mp_vision.HolisticLandmarker:
    options = mp_vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=holistic_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    return mp_vision.HolisticLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Landmark extraction from HolisticLandmarkerResult
# ---------------------------------------------------------------------------

def extract_landmarks(result: mp_vision.HolisticLandmarkerResult) -> np.ndarray:
    """
    Returns float32 array of shape [543, 3] with NaN where not detected.
    Ordering: face (468) | left_hand (21) | pose (33) | right_hand (21)
    """
    row = np.full((TOTAL_LM, 3), np.nan, dtype=np.float32)

    def fill(lm_list, start: int, n: int) -> None:
        if lm_list:
            for i, lm in enumerate(lm_list[:n]):
                row[start + i] = [lm.x, lm.y, lm.z]

    # HolisticLandmarkerResult fields are flat lists (not lists-of-lists)
    fill(result.face_landmarks,       FACE_START,       FACE_N)
    fill(result.left_hand_landmarks,  LEFT_HAND_START,  LEFT_HAND_N)
    fill(result.pose_landmarks,       POSE_START,       POSE_N)
    fill(result.right_hand_landmarks, RIGHT_HAND_START, RIGHT_HAND_N)
    return row


def hands_visible(result: mp_vision.HolisticLandmarkerResult) -> bool:
    return bool(result.left_hand_landmarks or result.right_hand_landmarks)


# ---------------------------------------------------------------------------
# Draw hand skeleton directly from landmark lists
# ---------------------------------------------------------------------------

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_hand(frame: np.ndarray, lm_list, color) -> None:
    if not lm_list:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 2, color, -1)


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------

def draw_state(frame: np.ndarray, state: str, buf_len: int,
               last_sign: str, last_conf: float,
               sentence: list[str], fps: float) -> None:
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (w, 38), DARK, -1)
    state_color = GREEN if state == "SIGNING" else YELLOW
    cv2.putText(frame, f"State: {state}  |  Buffered: {buf_len} frames",
                (10, 26), FONT, 0.6, state_color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.1f}", (w - 80, 26),
                FONT, 0.5, WHITE, 1, cv2.LINE_AA)

    if last_sign:
        conf_pct = last_conf * 100
        color = GREEN if last_conf >= 0.5 else YELLOW if last_conf >= 0.3 else RED
        label = f"{last_sign.upper()}  {conf_pct:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, FONT, 1.4, 2)
        bx, by = (w - tw) // 2, h // 2 - th - 10
        cv2.rectangle(frame, (bx - 10, by - th - 10),
                      (bx + tw + 10, by + 10), DARK, -1)
        cv2.putText(frame, label, (bx, by), FONT, 1.4, color, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, h - 54), (w, h), DARK, -1)
    sentence_text = " ".join(sentence) if sentence else "(no words yet)"
    cv2.putText(frame, sentence_text, (10, h - 28),
                FONT, 0.65, WHITE, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q=quit  C=clear  BKSP=delete last",
                (10, h - 8), FONT, 0.42, YELLOW, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    model_path, vocab_path, holistic_path = download_assets()
    idx_to_sign = load_vocab(vocab_path)
    print(f"Vocabulary size: {len(idx_to_sign)} signs")

    interp  = load_tflite(model_path)
    print("TFLite model loaded.")

    holistic = build_holistic(holistic_path)
    print("HolisticLandmarker ready.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera 0.")

    print("\nCamera open. Perform a single ASL sign, then lower your hands.")
    print("  Q          – quit")
    print("  C          – clear sentence")
    print("  BACKSPACE  – delete last word\n")

    STATE_IDLE    = "IDLE"
    STATE_SIGNING = "SIGNING"

    state              = STATE_IDLE
    frame_buffer: list[np.ndarray] = []
    empty_frame_count  = 0
    last_sign          = ""
    last_conf          = 0.0
    sentence: list[str] = []
    timestamp_ms        = 0
    prev_time           = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now  = time.time()
        fps  = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = holistic.detect_for_video(mp_image, timestamp_ms)
        timestamp_ms += 33

        lm_row  = extract_landmarks(result)
        visible = hands_visible(result)

        # ---- State machine ----
        if state == STATE_IDLE:
            if visible:
                state = STATE_SIGNING
                frame_buffer = [lm_row]
                empty_frame_count = 0

        elif state == STATE_SIGNING:
            if visible:
                frame_buffer.append(lm_row)
                empty_frame_count = 0
                if len(frame_buffer) >= MAX_FRAMES:
                    seq = np.stack(frame_buffer, axis=0)
                    try:
                        sign, conf = run_inference(interp, seq, idx_to_sign)
                        if conf >= CONFIDENCE_MIN:
                            last_sign = sign
                            last_conf = conf
                            sentence.append(sign)
                            print(f"  Predicted: {sign} ({conf*100:.0f}%)")
                    except Exception as e:
                        print(f"  Inference error: {e}")
                    frame_buffer = []
                    state = STATE_IDLE
            else:
                empty_frame_count += 1
                frame_buffer.append(lm_row)
                if empty_frame_count >= EMPTY_FRAMES_STOP:
                    if len(frame_buffer) >= MIN_FRAMES:
                        seq = np.stack(frame_buffer, axis=0)
                        try:
                            sign, conf = run_inference(interp, seq, idx_to_sign)
                            if conf >= CONFIDENCE_MIN:
                                last_sign = sign
                                last_conf = conf
                                sentence.append(sign)
                                print(f"  Predicted: {sign} ({conf*100:.0f}%)")
                        except Exception as e:
                            print(f"  Inference error: {e}")
                    frame_buffer = []
                    empty_frame_count = 0
                    state = STATE_IDLE

        # ---- Draw ----
        draw_state(frame, state, len(frame_buffer),
                   last_sign, last_conf, sentence, fps)
        draw_hand(frame, result.left_hand_landmarks,  GREEN)
        draw_hand(frame, result.right_hand_landmarks, YELLOW)

        cv2.imshow("ASL Word Interpreter  (Q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence.clear()
            last_sign = ""
            print("  Sentence cleared.")
        elif key == 8:  # BACKSPACE
            if sentence:
                removed = sentence.pop()
                print(f"  Removed '{removed}'")
            last_sign = ""

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print(f"\nFinal sentence: {' '.join(sentence)}")


if __name__ == "__main__":
    main()

