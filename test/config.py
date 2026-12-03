import os

# ── 場域設定 ──────────────────────────────
DEVICE_ID = "corridor_A"
LOCATION_NAME = "走廊A"
DEVICE_ID_VECTOR = [1, 0, 0]

# ── 模型路徑 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEAPON_MODEL_PATH = os.path.join(BASE_DIR, "models", "weapon_best.pt")
POSE_MODEL_PATH   = os.path.join(BASE_DIR, "models", "yolo11n-pose.pt")
POSE_CLASSIFIER_PATH = os.path.join(BASE_DIR, "models", "pose_classifier.pkl")
FACE_MODEL_PATH   = os.path.join(BASE_DIR, "models", "yolov8n-face.pt")
AUDIO_MODEL_PATH  = os.path.join(BASE_DIR, "models", "my_expert_test.h5")

# ── 攝影機與音訊設定 ────────────────────────
CAMERA_INDEX  = 0
# CAM-02：請設為筆電內建鏡頭的 Windows/OpenCV 裝置索引。
CAMERA_INDEX_B = 1
FRAME_WIDTH   = 640
FRAME_HEIGHT  = 480
AUDIO_SR      = 16000
AUDIO_DURATION = 1.0

# ── 各模組更新頻率設定 ──────────────────────
EMOTION_INTERVAL  = 1.0
DECISION_INTERVAL = 0.5

# ── 時序同步層與 RingBuffer 參數設定 ─────────
WEAPON_BUF_SIZE  = 100
POSE_BUF_SIZE    = 100
EMOTION_BUF_SIZE = 5
AUDIO_BUF_SIZE   = 5

# ── 風險閾值 ────────────────────────────────
RISK_HIGH   = 0.8
RISK_MEDIUM = 0.5
VIOLENCE_CONF_THRESHOLD = 0.55

# ── 決策權重（AI訓練相關）───────────────────
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "learned_weights.json")

# ── 輸出設定 (LINE Messaging API) ─────────────
LOG_PATH = os.path.join(BASE_DIR, "logs", "events.csv")
LINE_CHANNEL_ACCESS_TOKEN = "SatX7YMLricri4phcYYwcIwWz+1ax2gFez7SWqxirMLPxbps3S2CqskW66KhDLFJ0sYNNroxiilDsbLAcxKlA7s+PcCDEY4zOc9SEDw04/Ks5lKB3pQZyMvqmU+jnPPcSvO4txXOa68KAMDb20wDiAdB04t89/1O/w1cDnyilFU="
LINE_USER_ID = "Cfdc475a999ba3fd3346134201a41389d"

# ── 高風險截圖設定 ──────────────────────────
SCREENSHOT_DIR = os.path.join(BASE_DIR, "logs", "screenshots")

# ── 圖片公開託管設定（Messaging API的圖片訊息需要公開HTTPS網址）──
# 目前尚未設定，圖片訊息功能會被跳過，只送文字通報。
# 之後若決定用哪種方式託管截圖(雲端空間/自架網頁伺服器)，把對應網址前綴填入這裡。
SCREENSHOT_PUBLIC_URL_BASE = ""

# ── AI視覺描述設定 ──────────────────────────────
# 到 https://aistudio.google.com/apikey 免費申請 Gemini API Key 後填入下方
ENABLE_VLM_DESCRIPTION = True
VLM_API_KEY = "AQ.Ab8RN6LJbY7j01_uJj54Y1Wn3iniV0O-ES5ML3tamjPuH63EOg"   # ⚠️ 必填：沒有金鑰時會自動跳過VLM分析，只送文字通報
VLM_MODEL_NAME = "gemini-3.5-flash"  # 2026年9月現行穩定版；gemini-1.5-flash/2.0-flash系列已停用
# 預設不將校園截圖上傳公開圖床。
ENABLE_PUBLIC_IMAGE_UPLOAD = False


# ── 跨鏡人物重識別（Re-ID）設定 ─────────────────────
# 將相容的行人 Re-ID ONNX 模型放到 models/person_reid.onnx 後，系統才會把跨鏡結果升為「確認同一目標」。
# 未放模型時，系統僅用外觀紋理做「可能相似」提示，不會因衣服同色而自動升 HIGH。
REID_MODEL_PATH = os.path.join(BASE_DIR, "models", "person_reid.pt")
REID_MATCH_THRESHOLD = 0.72
REID_POSSIBLE_THRESHOLD = 0.55
APPEARANCE_MATCH_THRESHOLD = 0.88
# 依實際鏡頭位置校準：例如從 CAM-01 到 CAM-02 合理需 1 至 90 秒。
CAMERA_TRANSIT_WINDOWS = {("CAM-01", "CAM-02"): (1.0, 90.0), ("CAM-02", "CAM-01"): (1.0, 90.0)}




