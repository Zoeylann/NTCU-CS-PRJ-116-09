"""每台攝影機各自管理武器暫存，避免跨鏡頭污染。"""
from collections import deque
import time
import cv2
from ultralytics import YOLO
import config

CLASS_MAPPING = {
    "Pistol": 0, "Knife": 0, "knife_coco": 0,
    "Bat": 1, "baseball bat": 1, "scissors": 1,
}
BOX_COLORS = {0: (0, 0, 255), 1: (0, 255, 255), 2: (0, 255, 0)}
PERSISTENCE_SECONDS = 0.45


class WeaponDetector:
    """單一攝影機的武器偵測狀態；不可跨攝影機共用 detections。"""

    def __init__(self, model_path=None, confidence=0.50):
        self.model = YOLO(model_path or config.WEAPON_MODEL_PATH)
        self.confidence = confidence
        self.recent_detections = deque(maxlen=80)

    def detect(self, frame):
        results = self.model.predict(source=frame, conf=self.confidence, imgsz=800, verbose=False)
        now = time.time()
        current = []
        for result in results:
            for box in result.boxes:
                item = {
                    "box": tuple(map(int, box.xyxy[0].tolist())),
                    "label": self.model.names[int(box.cls[0])],
                    "group_idx": CLASS_MAPPING.get(self.model.names[int(box.cls[0])], 2),
                    "conf": float(box.conf[0]),
                    "timestamp": now,
                }
                current.append(item)
                self.recent_detections.append(item)
        return self._persistent_boxes(now), current

    def _persistent_boxes(self, now=None):
        now = now or time.time()
        persistent = []
        for item in self.recent_detections:
            age = now - item["timestamp"]
            if age <= PERSISTENCE_SECONDS:
                confidence = item["conf"] * max(0.0, 1.0 - age / PERSISTENCE_SECONDS)
                if confidence >= 0.35:
                    persistent.append({**item, "conf": confidence})
        return persistent

    def draw(self, frame, boxes):
        annotated = frame.copy()
        for item in boxes:
            x1, y1, x2, y2 = item["box"]
            color = BOX_COLORS.get(item["group_idx"], BOX_COLORS[2])
            text = f"{item['label']} {item['conf']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 5, y1), color, -1)
            text_color = (255, 255, 255) if item["group_idx"] == 0 else (0, 0, 0)
            cv2.putText(annotated, text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        return annotated


# 舊介面保留給單鏡頭測試程式；雙鏡頭主程式必須建立兩個 WeaponDetector。
_legacy_detector = None

def _legacy():
    global _legacy_detector
    if _legacy_detector is None:
        _legacy_detector = WeaponDetector()
    return _legacy_detector

def get_vector_and_draw(frame):
    persistent, current = _legacy().detect(frame)
    vector = [0.0, 0.0, 0.0]
    for item in persistent:
        if item["group_idx"] < 2:
            vector[item["group_idx"]] = max(vector[item["group_idx"]], item["conf"])
        vector[2] = max(vector[2], item["conf"])
    return vector, _legacy().draw(frame, current)

def get_vector(frame):
    return get_vector_and_draw(frame)[0]

def get_last_boxes():
    return _legacy()._persistent_boxes()
