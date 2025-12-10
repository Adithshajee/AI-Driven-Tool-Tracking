from pydantic import BaseModel
from ultralytics import YOLO
from PIL import Image
from typing import List, Dict, Any, Optional, Tuple
import os
import torch

# --- Pydantic Models (Unchanged) ---
class DetectionResult(BaseModel):
    """Defines the structure of a single detection with verification status."""
    box: List[int] # [x1, y1, x2, y2]
    confidence: float
    class_name: str # e.g., 'trimmer_correct' or 'trimmer_misplaced'
    class_id: int

# --- Configuration & Setup (Unchanged) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best.pt') 
LABELS_FILE = os.path.join(BASE_DIR, 'labels_reference.txt')
REFERENCE_TXT = os.path.join(BASE_DIR, 'reference_all_correct.txt')

TOOL_COUNT: int = 6
SLOT_OFFSET: int = 6 
TOOL_CLASSES: List[int] = list(range(0, TOOL_COUNT)) 

# ⭐ FIXED: CUSTOM MAPPING FOR HORIZONTAL SLOT FLIP (Left <-> Right)
# This simulates turning the board 180 degrees horizontally.
CUSTOM_SLOT_MAP: Dict[int, int] = {
    # Top Row Swap (6 <-> 8)
    0: 8,   # Tool 0 (Left) checks Slot 8 (Right)
    1: 7,   # Tool 1 (Center) checks Slot 7 (Center)
    2: 6,   # Tool 2 (Right) checks Slot 6 (Left)
    
    # Bottom Row Swap (9 <-> 11)
    3: 11,  # Tool 3 (Left) checks Slot 11 (Right)
    4: 10,  # Tool 4 (Center) checks Slot 10 (Center)
    5: 9    # Tool 5 (Right) checks Slot 9 (Left)
}

# --- EXPLICIT DEVICE SELECTION (Unchanged) ---
TARGET_GPU_INDEX = 0
DEVICE = f'cuda:{TARGET_GPU_INDEX}' if torch.cuda.is_available() else 'cpu'
USE_HALF_PRECISION = DEVICE.startswith('cuda') and TARGET_GPU_INDEX < torch.cuda.device_count()

# --- Helper Class for Verification Logic ---
class ModelVerifier:
    def __init__(self, model_path: str, labels_file: str, reference_txt: str):
        self.class_names: List[str] = self._read_labels(labels_file)
        self.slot_boxes_norm: Dict[int, Tuple[float, float, float, float]] = self._read_reference_slots(reference_txt)
        self.model: Optional[YOLO] = self._load_model(model_path)

    @staticmethod
    def _read_labels(path: str) -> List[str]:
        names = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip().split(None, 1)
                    if s:
                        name = s[1] if len(s) > 1 and s[0].isdigit() else s[0]
                        names.append(name.strip())
        except FileNotFoundError:
            raise FileNotFoundError(f"Labels file not found at: {path}")
        return names

    @staticmethod
    def _read_reference_slots(path: str) -> Dict[int, Tuple[float, float, float, float]]:
        slots = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s: continue
                    parts = s.split()
                    if len(parts) < 5: continue
                    cid = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    # Horizontal Inversion (1.0 - x) is maintained from your base code.
                    x_inverted = 1.0 - x 
                    slots[cid] = (x_inverted, y, w, h)
        except FileNotFoundError:
            raise FileNotFoundError(f"Reference slots file not found at: {path}")
        return slots

    @staticmethod
    def _point_in_box_norm(cx_norm: float, cy_norm: float, slot_box_norm: Tuple[float, float, float, float]) -> bool:
        sx, sy, sw, sh = slot_box_norm
        x_min = sx - sw / 2
        x_max = sx + sw / 2
        y_min = sy - sh / 2
        y_max = sy + sh / 2
        return (cx_norm >= x_min) and (cx_norm <= x_max) and (cy_norm >= y_min) and (cy_norm <= y_max)

    def _load_model(self, model_path: str) -> Optional[YOLO]:
        if not os.path.exists(model_path):
            raise RuntimeError(f"Model file not found. Ensure best.pt is accessible: {model_path}")
        try:
            model = YOLO(model_path)
            if USE_HALF_PRECISION:
                model.to(DEVICE).half()
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model: {e}")

    def verify(self, image: Image.Image, conf_threshold: float) -> List[DetectionResult]:
        if self.model is None:
            raise RuntimeError("Model is not initialized.")
            
        results = self.model.predict(
            image,
            conf=conf_threshold,
            device=DEVICE,
            imgsz=640,
            verbose=False,
            max_det=len(TOOL_CLASSES) + 5,
            half=USE_HALF_PRECISION
        )
        boxes = results[0].boxes
        
        best_det: Dict[int, Tuple[float, int, int, int, int, float, float]] = {}
        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                cls = int(b.cls.item())
                if cls not in TOOL_CLASSES: continue
                conf = float(b.conf.item())
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                xc_norm, yc_norm, _, _ = b.xywhn[0].tolist()
                prev = best_det.get(cls)
                if (prev is None) or (conf > prev[0]):
                    best_det[cls] = (conf, int(x1), int(y1), int(x2), int(y2), xc_norm, yc_norm)
        
        final_detections: List[DetectionResult] = []
        occupied_slots: Dict[int, bool] = {}

        # 2. Evaluate Detected Tools using CUSTOM_SLOT_MAP (Horizontal Flip Logic)
        for tool_cls in TOOL_CLASSES:
            slot_cls = CUSTOM_SLOT_MAP.get(tool_cls) # Use custom map
            slot_box_norm = self.slot_boxes_norm.get(slot_cls)
            det = best_det.get(tool_cls)
            
            tool_name_raw = self.class_names[tool_cls] if tool_cls < len(self.class_names) else f"tool_{tool_cls}"
            tool_name = tool_name_raw.lower().replace(' ', '_').replace('&', '_')

            if det:
                conf, x1, y1, x2, y2 = det[0:5]
                xc_norm, yc_norm = det[5:]
                status_suffix = "_misplaced" 

                if slot_box_norm:
                    inside = self._point_in_box_norm(xc_norm, yc_norm, slot_box_norm)
                    if inside:
                        status_suffix = "_correct"
                        occupied_slots[slot_cls] = True 

                final_detections.append(DetectionResult(
                    box=[x1, y1, x2, y2],
                    confidence=conf,
                    class_name=tool_name + status_suffix,
                    class_id=tool_cls
                ))

        # 3. Check for Missing Tools (Empty Slots)
        for slot_cls, slot_box_norm in self.slot_boxes_norm.items():
            if not occupied_slots.get(slot_cls, False):
                # Reverse-lookup the expected tool ID for this slot using the custom map
                tool_cls = next((k for k, v in CUSTOM_SLOT_MAP.items() if v == slot_cls), None)
                
                if tool_cls is not None and tool_cls in TOOL_CLASSES:
                    tool_was_misplaced = any(d.class_id == tool_cls and d.class_name.endswith('_misplaced') for d in final_detections)
                    
                    if not tool_was_misplaced:
                        tool_name_raw = self.class_names[tool_cls] if tool_cls < len(self.class_names) else f"tool_{tool_cls}"
                        tool_name = tool_name_raw.lower().replace(' ', '_').replace('&', '_')
                        
                        final_detections.append(DetectionResult(
                            box=[0, 0, 0, 0], 
                            confidence=1.0,
                            class_name=tool_name + "_missing",
                            class_id=tool_cls
                        ))

        return final_detections