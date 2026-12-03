import os
import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
import config

EMOTION_LABELS = ['neutral','happy','surprise','sad','angry','disgust','fear','contempt']
EMOTION_MAPPING = {'angry': 0, 'fear': 0, 'sad': 1, 'disgust': 1}
_face_model = None
_ort_sess = None

def _models():
    global _face_model, _ort_sess
    if _face_model is None:
        if not os.path.exists(config.FACE_MODEL_PATH):
            raise FileNotFoundError(f'找不到臉部模型：{config.FACE_MODEL_PATH}')
        onnx_path = os.path.join(config.BASE_DIR, 'models', 'emotion_model.onnx')
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f'找不到情緒模型：{onnx_path}')
        _face_model, _ort_sess = YOLO(config.FACE_MODEL_PATH), ort.InferenceSession(onnx_path)
    return _face_model, _ort_sess

class EmotionAnalyzer:
    """每台攝影機各自保存最新臉部結果；模型權重可安全共用。"""
    def __init__(self): self.last_faces = []
    def analyze(self, frame):
        model, session = _models(); faces = []; vector = [0.0, 0.0, 0.0]
        for result in model(frame, verbose=False, conf=.55):
            for box in result.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0]); image = frame[y1:y2, x1:x2]
                if image.size == 0: continue
                try:
                    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64,64)).astype(np.float32)
                    output = session.run(None, {'Input3': gray.reshape(1,1,64,64)})[0][0]
                    probs = np.exp(output - np.max(output)); probs /= probs.sum()
                    label = EMOTION_LABELS[int(np.argmax(probs))]; intensity = float(np.max(probs)); category = EMOTION_MAPPING.get(label)
                    faces.append({'box': (x1,y1,x2,y2), 'dominant_emotion': label, 'class_idx': category, 'intensity': intensity})
                    if category is not None: vector[category] = max(vector[category], intensity); vector[2] = max(vector[2], intensity)
                except Exception: continue
        self.last_faces = faces
        return vector, faces

_legacy = EmotionAnalyzer()
def get_vector(frame): return _legacy.analyze(frame)[0]
def get_last_faces(): return _legacy.last_faces
