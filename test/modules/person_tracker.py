"""
person_tracker.py — 把武器、姿態、情緒的偵測結果，依空間位置整合到「同一個人」身上。

設計原則：
  - 不重新呼叫任何模型，只是把各模組已經算好的框，用空間關係
    指派給對應的 track_id。
  - 武器歸屬改用「是否貼近手腕」判斷，而非「是否落在整個身體框內」，
    這樣才能區分「真的被手持」跟「恰好在身體框範圍內但其實在地上」。
"""
import math


class PersonProfile:
    """代表畫面中一個被追蹤到的人，整合該人物的武器/姿態/情緒狀態"""

    def __init__(self, track_id, box):
        self.track_id = track_id
        self.box = box

        self.pose_label = "Normal"
        self.pose_confidence = 0.0
        self.duration = 0.0
        self.motion_score = 0.0

        self.l_wrist_px = None
        self.r_wrist_px = None

        self.weapon_group_idx = None
        self.weapon_label = None
        self.weapon_confidence = 0.0
        self.weapon_held = False   # 是否貼近手腕(真的手持)，而非只是恰好在身體框範圍內

        self.emotion_class_idx = None
        self.emotion_confidence = 0.0

    @property
    def has_weapon(self):
        # A box merely inside a person region is not evidence of a carried weapon.
        return self.weapon_held and self.weapon_confidence >= 0.75

    def summary(self) -> str:
        parts = [f"ID:{self.track_id}"]
        if self.has_weapon:
            weapon_name = "致命武器" if self.weapon_group_idx == 0 else "危險工具"
            hold_status = "手持" if self.weapon_held else "附近偵測到(未確認手持)"
            parts.append(f"{weapon_name}{hold_status}({self.weapon_confidence:.2f})")
        if self.pose_label != "Normal":
            parts.append(f"{self.pose_label}({self.pose_confidence:.2f},{self.duration:.1f}s)")
        if self.emotion_class_idx is not None:
            emo_name = "激動" if self.emotion_class_idx == 0 else "抑鬱"
            parts.append(f"{emo_name}({self.emotion_confidence:.2f})")
        return " | ".join(parts)


def _center(box):
    # 計算邊界框的中心點座標 (cx, cy)
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2

def _distance(p1, p2):
    # 使用歐氏距離公式計算兩點間的像素直線距離
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def _point_in_box_with_margin(point, box, margin=30):
    # 判斷點是否落在矩形框內（支援邊界外推 margin 像素）
    px, py = point
    x1, y1, x2, y2 = box
    return (x1 - margin <= px <= x2 + margin) and (y1 - margin <= py <= y2 + margin)


# 武器中心點與手腕的距離在這個像素範圍內，才視為「真的被手持」
# 這個數字跟畫面解析度、鏡頭距離有關，需要實測校準
WRIST_HOLD_RADIUS = 100


def build_person_profiles(pose_people: list, weapon_boxes: list, face_list: list) -> list:
    """
    整合三個模組的結果，回傳這一幀所有人物的 PersonProfile 清單。
    """
    people = []
    for p in pose_people:
        person = PersonProfile(p["track_id"], p["box"])
        person.pose_label = p["pose_label"]
        person.pose_confidence = p["pose_confidence"]
        person.duration = p["duration"]
        person.motion_score = p.get("motion_score", 0.0)
        person.l_wrist_px = p.get("l_wrist_px")
        person.r_wrist_px = p.get("r_wrist_px")
        people.append(person)

    # ── 武器歸屬：優先判斷「是否貼近手腕」，這才代表真的手持 ──
    for w in weapon_boxes:
        weapon_center = _center(w["box"])

        best_person = None
        best_dist = None

        for person in people:
            for wrist in (person.l_wrist_px, person.r_wrist_px):
                if wrist is None:
                    continue
                dist = _distance(weapon_center, wrist)
                if dist <= WRIST_HOLD_RADIUS:
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_person = person

        if best_person is not None:
            # 真的貼近手腕 → 判定為手持
            if (best_person.weapon_group_idx is None or
                    w["group_idx"] < best_person.weapon_group_idx or
                    w["conf"] > best_person.weapon_confidence):
                best_person.weapon_group_idx = w["group_idx"]
                best_person.weapon_label = w["label"]
                best_person.weapon_confidence = max(best_person.weapon_confidence, w["conf"])
                best_person.weapon_held = True
        else:
            # 沒有貼近任何人的手腕 → 可能在地上、無人手持
            # 仍退而求其次，用身體框做寬鬆歸屬，但標記為「未確認手持」
            # 這樣至少知道「武器出現在誰附近」，同時保留「不是手持」這個關鍵資訊
            fallback_person = None
            for person in people:
                if _point_in_box_with_margin(weapon_center, person.box, margin=30):
                    fallback_person = person
                    break

            if fallback_person is not None:
                if (fallback_person.weapon_group_idx is None or
                        w["group_idx"] < fallback_person.weapon_group_idx):
                    fallback_person.weapon_group_idx = w["group_idx"]
                    fallback_person.weapon_label = w["label"]
                    fallback_person.weapon_confidence = max(fallback_person.weapon_confidence, w["conf"])
                    fallback_person.weapon_held = False   # 明確標記：未確認是手持

    # ── 情緒歸屬：人臉框中心點落在誰的人物框內 ──
    for f in face_list:
        if f["class_idx"] is None:
            continue

        center = _center(f["box"])
        best_person = None

        for person in people:
            if _point_in_box_with_margin(center, person.box, margin=15):
                best_person = person
                break

        if best_person is not None:
            if f["intensity"] > best_person.emotion_confidence:
                best_person.emotion_class_idx = f["class_idx"]
                best_person.emotion_confidence = f["intensity"]

    return people
