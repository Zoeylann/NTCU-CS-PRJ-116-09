import cv2
import joblib
import time
import numpy as np
from ultralytics import YOLO
import config

CLASSES = {0: "Normal", 1: "Violence", 2: "Help"}
CLASS_IDX = {name: idx for idx, name in CLASSES.items()}
COLOR_MAP = {"Violence": (0, 0, 255), "Help": (0, 255, 255), "Normal": (0, 255, 0)}


class PoseAnalyzer:
    """每台攝影機一個 YOLO tracker 與時序狀態，禁止跨鏡頭共用 track ID。"""

    def __init__(self, model_path=None, classifier_path=None):
        self.model = YOLO(model_path or config.POSE_MODEL_PATH)
        self.classifier = joblib.load(classifier_path or config.POSE_CLASSIFIER_PATH)
        self.prev_keypoints = {}
        self.action_trackers = {}

    @staticmethod
    def _hands_raised(k):
        return (k[18] > 0 and k[19] > 0 and k[20] > 0 and k[21] > 0
                and k[19] < k[11] - 0.02 and k[21] < k[13] - 0.02)

    def _motion(self, track_id, k, now):
        score = 0.0
        if track_id in self.prev_keypoints:
            old, old_ts = self.prev_keypoints[track_id]
            dt = now - old_ts
            if 0.005 < dt < 1.0:
                left = np.hypot(k[18] - old[18], k[19] - old[19]) / dt
                right = np.hypot(k[20] - old[20], k[21] - old[21]) / dt
                score = min(max(left, right) / 3.0, 1.0)
        self.prev_keypoints[track_id] = (k.copy(), now)
        return score

    def analyze(self, frame):
        result = self.model.track(frame, persist=True, verbose=False)[0]
        people, vector = [], [0.0, 0.0, 0.0]
        if result.keypoints is None or result.boxes.id is None:
            return vector, people
        kpts_all = result.keypoints.xyn.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        now = time.time()
        height, width = frame.shape[:2]
        for i, track_id in enumerate(ids):
            k = kpts_all[i].flatten()
            if len(k) != 34:
                continue
            probs = self.classifier.predict_proba([k])[0]
            motion = self._motion(track_id, k, now)
            predicted = CLASSES[int(np.argmax(probs))]
            violence_conf = float(probs[CLASS_IDX["Violence"]])
            help_conf = float(probs[CLASS_IDX["Help"]])
            raised = self._hands_raised(k)
            if predicted == "Violence" and violence_conf >= config.VIOLENCE_CONF_THRESHOLD and motion >= 0.45:
                label, confidence = "Violence", violence_conf
            elif raised and help_conf >= 0.5:
                label, confidence = "Help", help_conf
            else:
                label, confidence = "Normal", 0.0
            previous = self.action_trackers.get(track_id)
            if previous is None or previous["label"] != label:
                self.action_trackers[track_id] = {"label": label, "start_time": now}
            duration = now - self.action_trackers[track_id]["start_time"]
            if label == "Violence": vector[0] = max(vector[0], confidence); vector[2] = max(vector[2], confidence)
            if label == "Help": vector[1] = max(vector[1], confidence); vector[2] = max(vector[2], confidence)
            x1, y1, x2, y2 = map(int, boxes[i])
            people.append({"track_id": track_id, "box": (x1,y1,x2,y2), "pose_label": label,
                "pose_confidence": confidence, "duration": duration, "motion_score": motion,
                "l_wrist_px": (float(k[18]*width), float(k[19]*height)) if k[18] or k[19] else None,
                "r_wrist_px": (float(k[20]*width), float(k[21]*height)) if k[20] or k[21] else None})
        return vector, people

    def draw(self, frame, people):
        out = frame.copy()
        for p in people:
            x1,y1,x2,y2 = p["box"]; label = p["pose_label"]; color = COLOR_MAP[label]
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            cv2.putText(out, f"ID:{p['track_id']} {label} {p['pose_confidence']:.2f}", (x1, max(15,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        return out

# 相容舊單鏡頭呼叫。
_legacy = None
def _instance():
    global _legacy
    if _legacy is None: _legacy = PoseAnalyzer()
    return _legacy
def get_vector_and_draw(frame):
    vec, people = _instance().analyze(frame)
    return vec, _instance().draw(frame, people)
def get_vector(frame): return get_vector_and_draw(frame)[0]
def get_last_people():
    return []
def get_duration(track_id): return 0.0
def get_max_motion_among_violent(): return 0.0
