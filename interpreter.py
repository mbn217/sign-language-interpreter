"""
Real-Time ASL Sign Language Interpreter
Uses huzaifanasirrr/realtime-sign-language-translator (ResNet18 + MediaPipe)
Recognizes static ASL alphabet letters A-Z from webcam feed.

Controls:
  Q          - Quit
  SPACE      - Add current letter to the word being built
  BACKSPACE  - Delete last letter from word
  C          - Clear the current word
"""

import time
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# Model definition (must match the architecture used during training)
# ---------------------------------------------------------------------------

class SignLanguageModel(nn.Module):
    def __init__(self, num_classes: int = 26) -> None:
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ID = "huzaifanasirrr/realtime-sign-language-translator"
IDX_TO_CLASS = {i: chr(65 + i) for i in range(26)}  # 0→'A' … 25→'Z'

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def download_assets() -> tuple[str, str]:
    """Download model weights and MediaPipe hand-landmarker from HuggingFace Hub."""
    print("Downloading model weights …")
    model_path = hf_hub_download(repo_id=REPO_ID, filename="best_model.pth")
    print("Downloading MediaPipe hand-landmarker …")
    mp_path = hf_hub_download(repo_id=REPO_ID, filename="hand_landmarker.task")
    return model_path, mp_path


def load_model(model_path: str, device: torch.device) -> SignLanguageModel:
    checkpoint = torch.load(model_path, map_location=device)
    model = SignLanguageModel(num_classes=26)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    val_acc = checkpoint.get("val_acc", "N/A")
    print(f"Model loaded  |  Reported val-accuracy: {val_acc}")
    return model


def build_hand_detector(mp_path: str) -> vision.HandLandmarker:
    base_options = python.BaseOptions(model_asset_path=mp_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_hand_crop(frame: np.ndarray,
                      landmarks,
                      padding: int = 40) -> np.ndarray | None:
    """Return a tightly-cropped BGR image of the detected hand."""
    h, w = frame.shape[:2]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x_min = max(0, int(min(xs)) - padding)
    y_min = max(0, int(min(ys)) - padding)
    x_max = min(w, int(max(xs)) + padding)
    y_max = min(h, int(max(ys)) + padding)
    if x_max <= x_min or y_max <= y_min:
        return None
    return frame[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


def predict(model: SignLanguageModel,
            crop_bgr: np.ndarray,
            device: torch.device,
            top_k: int = 3) -> list[tuple[str, float]]:
    """Run the classifier and return the top-k (letter, confidence) pairs."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = PREPROCESS(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    top_probs, top_idxs = torch.topk(probs, k=top_k)
    return [(IDX_TO_CLASS[idx.item()], prob.item() * 100)
            for idx, prob in zip(top_idxs, top_probs)]


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 220, 80)
YELLOW = (0, 220, 220)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (30, 30, 30)


def draw_overlay(frame: np.ndarray,
                 predictions: list[tuple[str, float]],
                 bbox: tuple[int, int, int, int],
                 word: str,
                 fps: float) -> None:
    x_min, y_min, x_max, y_max = bbox

    # Bounding box around hand
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), GREEN, 2)

    # Top prediction above the bounding box
    letter, conf = predictions[0]
    label = f"{letter}  {conf:.1f}%"
    cv2.putText(frame, label, (x_min, max(y_min - 10, 20)),
                FONT, 1.1, GREEN, 2, cv2.LINE_AA)

    # Top-3 sidebar
    sidebar_x = 10
    cv2.rectangle(frame, (sidebar_x, 10), (sidebar_x + 170, 110), DARK, -1)
    cv2.putText(frame, "Top-3", (sidebar_x + 8, 32), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    for rank, (ltr, prob) in enumerate(predictions):
        color = GREEN if rank == 0 else YELLOW
        y_pos = 55 + rank * 22
        cv2.putText(frame, f"{rank+1}. {ltr}  {prob:.1f}%",
                    (sidebar_x + 8, y_pos), FONT, 0.55, color, 1, cv2.LINE_AA)

    # Word being built at the bottom
    h, w = frame.shape[:2]
    bar_y = h - 50
    cv2.rectangle(frame, (0, bar_y), (w, h), DARK, -1)
    word_display = "Word: " + (word if word else "_")
    cv2.putText(frame, word_display, (12, h - 18),
                FONT, 0.8, WHITE, 2, cv2.LINE_AA)
    hint = "SPACE=add  BKSP=del  C=clear  Q=quit"
    cv2.putText(frame, hint, (w - 370, h - 18),
                FONT, 0.45, YELLOW, 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS {fps:.1f}", (w - 90, 25),
                FONT, 0.55, WHITE, 1, cv2.LINE_AA)


def draw_no_hand(frame: np.ndarray, word: str, fps: float) -> None:
    h, w = frame.shape[:2]
    cv2.putText(frame, "No hand detected", (10, 30),
                FONT, 0.7, YELLOW, 2, cv2.LINE_AA)
    bar_y = h - 50
    cv2.rectangle(frame, (0, bar_y), (w, h), DARK, -1)
    word_display = "Word: " + (word if word else "_")
    cv2.putText(frame, word_display, (12, h - 18),
                FONT, 0.8, WHITE, 2, cv2.LINE_AA)
    hint = "SPACE=add  BKSP=del  C=clear  Q=quit"
    cv2.putText(frame, hint, (w - 370, h - 18),
                FONT, 0.45, YELLOW, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.1f}", (w - 90, 25),
                FONT, 0.55, WHITE, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_path, mp_path = download_assets()
    model = load_model(model_path, device)
    hands = build_hand_detector(mp_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check that camera index 0 is available.")

    print("\nCamera open. Show your hand to the camera.")
    print("  SPACE      – append current top prediction to the word")
    print("  BACKSPACE  – delete last letter")
    print("  C          – clear word")
    print("  Q          – quit\n")

    word = ""
    timestamp_ms = 0
    prev_time = time.time()
    current_predictions: list[tuple[str, float]] = []
    current_bbox: tuple[int, int, int, int] | None = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting.")
            break

        # FPS
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Run MediaPipe hand detection
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = hands.detect_for_video(mp_image, timestamp_ms)
        timestamp_ms += 33  # ~30 FPS pacing

        if results.hand_landmarks:
            ret_crop = extract_hand_crop(frame, results.hand_landmarks[0])
            if ret_crop is not None:
                crop, bbox = ret_crop
                current_bbox = bbox
                current_predictions = predict(model, crop, device, top_k=3)
                draw_overlay(frame, current_predictions, bbox, word, fps)
            else:
                draw_no_hand(frame, word, fps)
                current_bbox = None
        else:
            draw_no_hand(frame, word, fps)
            current_bbox = None

        cv2.imshow("ASL Sign Language Interpreter  (Q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" ") and current_predictions:
            word += current_predictions[0][0]
            print(f"  → Word so far: {word}")
        elif key == 8 and word:  # BACKSPACE
            word = word[:-1]
            print(f"  → Word so far: {word}")
        elif key == ord("c"):
            word = ""
            print("  → Word cleared")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal word: {word}")


if __name__ == "__main__":
    main()
