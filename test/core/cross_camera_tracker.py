"""Cross-camera tracking with optional deep person Re-ID and conservative fallback."""
import json
import os
import threading
import time
from collections import deque

import cv2
import numpy as np


class PersonIdentityExtractor:
    """Deep person Re-ID with an OSNet .pt model, with optional ONNX support."""
    APPEARANCE_FEATURE_VERSION = 2
    def __init__(self, model_path=""):
        self.session = None
        self.model = None
        self.device = None
        self.input_name = None
        self.input_height, self.input_width = 256, 128
        if not model_path or not os.path.isfile(model_path):
            print("[Re-ID] No local model found; cross-camera results stay at POSSIBLE MATCH.")
            return
        try:
            if model_path.lower().endswith(".pt"):
                import sys
                import torch
                project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                third_party_dir = os.path.join(project_dir, "third_party")
                if third_party_dir not in sys.path:
                    sys.path.insert(0, third_party_dir)
                import torchreid
                state = torch.load(model_path, map_location="cpu", weights_only=True)
                state = state.get("state_dict", state)
                class_count = int(state.get("classifier.weight").shape[0]) if "classifier.weight" in state else 1
                self.model = torchreid.models.build_model(
                    name="osnet_x0_25", num_classes=class_count,
                    loss="softmax", pretrained=False
                )
                self.model.load_state_dict(state, strict=False)
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device).eval()
                print(f"[Re-ID] Loaded OSNet embedding model on {self.device.type}: {model_path}")
            else:
                import onnxruntime as ort
                self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
                input_meta = self.session.get_inputs()[0]
                self.input_name = input_meta.name
                shape = input_meta.shape
                if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                    self.input_height, self.input_width = shape[2], shape[3]
                print(f"[Re-ID] Loaded ONNX model: {model_path}")
        except Exception as error:
            self.session = self.model = None
            print(f"[Re-ID] Model unavailable; using conservative appearance fallback: {error}")

    @property
    def enabled(self):
        return self.session is not None or self.model is not None

    @staticmethod
    def _normalize(vector):
        vector = np.asarray(vector, dtype=np.float32).flatten()
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-6 else None

    def _appearance_vector(self, crop):
        """Four-region colour/texture fallback, never sufficient for identity confirmation.

        Weight is deliberately shifted to trousers and footwear so a changed top has
        less influence. Each region is normalized before weighting so its image area
        cannot dominate the comparison by itself.
        """
        height, width = crop.shape[:2]
        regions = (
            # name, vertical start, vertical end, contribution weight
            ("shoulder_top", .18, .36, .15),
            ("upper_torso", .36, .54, .15),
            ("trousers", .54, .77, .45),
            ("lower_leg_shoes", .77, 1.00, .25),
        )
        values = []
        for _, start, end, weight in regions:
            part = crop[int(height * start):int(height * end)]
            if part.size == 0:
                feature = np.zeros(80, dtype=np.float32)
            else:
                hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
                color = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
                gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
                texture = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
                feature = self._normalize(np.concatenate((color, texture)))
                if feature is None:
                    feature = np.zeros(80, dtype=np.float32)
            # sqrt(weight) makes cosine contribution approximately match the weight.
            values.extend(feature * np.sqrt(weight))
        values.extend([float(width / max(height, 1)) * .5])
        return self._normalize(values)
    def _preprocess(self, crop):
        image = cv2.resize(crop, (self.input_width, self.input_height))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = (image - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
        return image.transpose(2, 0, 1)[None]

    def extract(self, crop):
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 48:
            return None, None
        appearance = self._appearance_vector(crop)
        if not self.enabled:
            return None, appearance
        try:
            batch = self._preprocess(crop)
            if self.model is not None:
                import torch
                with torch.no_grad():
                    output = self.model(torch.from_numpy(batch).to(self.device)).detach().cpu().numpy()
            else:
                output = self.session.run(None, {self.input_name: batch})[0]
            return self._normalize(output), appearance
        except Exception as error:
            print(f"[Re-ID] Embedding extraction failed: {error}")
            return None, appearance

class CrossCameraTracker:
    """Tracks high-risk event targets across cameras without treating clothing colour as identity."""
    def __init__(self, storage_path="watchlist_db.json", expire_seconds=1800,
                 reid_threshold=.72, reid_possible_threshold=.55, appearance_threshold=.88, confirm_frames=3,
                 reid_model_path="", transit_windows=None):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.storage_path = os.path.join(base, storage_path)
        self.expire_seconds = expire_seconds
        self.reid_threshold = reid_threshold
        self.reid_possible_threshold = reid_possible_threshold
        self.appearance_threshold = appearance_threshold
        self.confirm_frames = confirm_frames
        self.match_confirm_frames = 3
        self.extractor = PersonIdentityExtractor(reid_model_path)
        self.transit_windows = transit_windows or {}
        self.watchlist, self.pending_registration, self.match_votes, self.cooldown = [], {}, {}, {}
        self.lock = threading.Lock()
        self.load_from_disk()
        self._prune()

    @staticmethod
    def _similarity(left, right):
        if left is None or right is None or left.shape != right.shape:
            return 0.0
        return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-6))

    def _prune(self):
        if not self.expire_seconds:
            return
        now = time.time()
        self.watchlist = [item for item in self.watchlist if now - item.get("timestamp", now) <= self.expire_seconds]

    def _time_feasible(self, target, current_cam, now):
        previous_cam = target.get("last_seen_cam", target.get("source_cam"))
        previous_time = target.get("last_seen_time", target.get("timestamp", now))
        if previous_cam == current_cam:
            return True
        window = self.transit_windows.get((previous_cam, current_cam))
        if window is None:
            return True  # No map configured: retain candidate, but do not reject it blindly.
        elapsed = now - previous_time
        return window[0] <= elapsed <= window[1]

    def observe_armed_target(self, crop, source_cam, track_id):
        embedding, appearance = self.extractor.extract(crop)
        if appearance is None:
            return False
        now = time.time()
        key = (source_cam, track_id)
        samples = self.pending_registration.setdefault(key, deque(maxlen=self.confirm_frames))
        if samples and now - samples[-1][0] > .5:
            samples.clear()
        samples.append((now, embedding, appearance))
        if len(samples) < self.confirm_frames:
            return False

        self.pending_registration.pop(key, None)
        reid_features = [sample[1] for sample in samples if sample[1] is not None]
        appearance_features = [sample[2] for sample in samples]
        for target in self.watchlist:
            if reid_features and target.get("reid_features"):
                score = max(self._similarity(feature, known) for feature in reid_features for known in target["reid_features"])
                if score >= .90:
                    target.update(timestamp=now, last_seen_cam=source_cam, last_seen_time=now)
                    self.save_to_disk()
                    return False

        self.watchlist.append({
            "id": f"target-{int(now * 1000)}",
            "timestamp": now,
            "source_cam": source_cam,
            "source_track_id": track_id,
            "last_seen_cam": source_cam,
            "last_seen_time": now,
            "appearance_version": self.extractor.APPEARANCE_FEATURE_VERSION,
            "reid_features": reid_features[-12:],
            "appearance_features": appearance_features[-12:],
        })
        self.save_to_disk()
        return True

    def match_target(self, crop, current_cam=None, current_track_id=None):
        """Return (confirmed, score, target, status).

        status is 'confirmed', 'possible', or 'none'.  Only a deep Re-ID match can
        become confirmed; fallback appearance similarity is intentionally MEDIUM.
        """
        self._prune()
        embedding, appearance = self.extractor.extract(crop)
        if appearance is None or not self.watchlist:
            return False, 0.0, None, "none"

        now = time.time()
        best = (0.0, None, "none")
        for target in self.watchlist:
            if not self._time_feasible(target, current_cam, now):
                continue
            if embedding is not None and target.get("reid_features"):
                score = max(self._similarity(embedding, feature) for feature in target["reid_features"])
                if score >= self.reid_threshold:
                    mode, threshold = "reid", self.reid_threshold
                else:
                    mode, threshold = "reid_possible", self.reid_possible_threshold
            else:
                # Do not compare legacy 2-region vectors with the new 4-region layout.
                if target.get("appearance_version") != self.extractor.APPEARANCE_FEATURE_VERSION:
                    continue
                score = max((self._similarity(appearance, feature) for feature in target.get("appearance_features", [])), default=0.0)
                mode, threshold = "appearance", self.appearance_threshold
            if score >= threshold and score > best[0]:
                best = (score, target, mode)

        score, target, mode = best
        if target is None:
            return False, 0.0, None, "none"
        if mode in ("appearance", "reid_possible"):
            return False, score, target, "possible"

        vote_key = (target["id"], current_cam, current_track_id)
        votes = self.match_votes.setdefault(vote_key, deque(maxlen=self.match_confirm_frames))
        votes.append(now)
        confirmed = len(votes) >= self.match_confirm_frames and votes[-1] - votes[0] <= 1.5
        if confirmed:
            target.update(last_seen_cam=current_cam, last_seen_time=now, timestamp=now)
            self.save_to_disk()
            return True, score, target, "confirmed"
        return False, score, target, "possible"

    def save_to_disk(self):
        with self.lock:
            serial = []
            for target in self.watchlist:
                item = target.copy()
                item["reid_features"] = [feature.tolist() for feature in target.get("reid_features", [])]
                item["appearance_features"] = [feature.tolist() for feature in target.get("appearance_features", [])]
                serial.append(item)
            tmp_path = self.storage_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as file:
                json.dump(serial, file, ensure_ascii=False, indent=2)
            try:
                os.replace(tmp_path, self.storage_path)
            except PermissionError:
                with open(self.storage_path, "w", encoding="utf-8") as file:
                    json.dump(serial, file, ensure_ascii=False, indent=2)

    def load_from_disk(self):
        if not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, encoding="utf-8") as file:
                raw_targets = json.load(file)
            for item in raw_targets:
                # Ignore legacy HSV-only records: they cannot safely establish identity.
                if "appearance_features" not in item:
                    continue
                item["reid_features"] = [np.asarray(feature, dtype=np.float32) for feature in item.get("reid_features", [])]
                item["appearance_features"] = [np.asarray(feature, dtype=np.float32) for feature in item.get("appearance_features", [])]
                self.watchlist.append(item)
        except Exception as error:
            print(f"[Re-ID] Watchlist load failed: {error}")

    def should_trigger_alert(self, target_id, cooldown_sec=15):
        now = time.time()
        if now - self.cooldown.get(target_id, 0) > cooldown_sec:
            self.cooldown[target_id] = now
            return True
        return False







