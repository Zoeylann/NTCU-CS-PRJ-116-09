import time
import os
import cv2
import base64
import threading
import requests
import config

class OutputLayer:
    _COLORS = {
        "HIGH":   "\033[91m",  # 紅
        "MEDIUM": "\033[93m",  # 黃
        "LOW":    "\033[92m",  # 綠
        "RESET":  "\033[0m",
    }

    def __init__(self, location: str):
        self._location = location
        self._last_alert_time = 0.0
        self._last_alert_level = ""
        self._cooldown_sec = 8
        os.makedirs(getattr(config, "SCREENSHOT_DIR", "logs/screenshots"), exist_ok=True)

    def alert(self, X, P: float, level: str, frame=None, people: list = None, camera_name: str = "CAM-01", **kwargs):
        """非同步警報發送：接收即時畫面進行截圖與視覺分析"""
        if people is None and "people_details" in kwargs:
            people = kwargs["people_details"]

        if not self._should_send(level):
            return

        self._last_alert_time = time.time()
        self._last_alert_level = level
        timestamp = time.strftime("%H:%M:%S")

        frame_copy = frame.copy() if frame is not None else None

        threading.Thread(
            target=self._async_alert_worker,
            args=(list(X), P, level, timestamp, people or [], frame_copy, camera_name),
            daemon=True
        ).start()

    def _async_alert_worker(self, X, P: float, level: str, timestamp: str, people: list, frame, camera_name: str):
        try:
            image_url = None
            vlm_description = ""

            if frame is not None:
                filename = f"alert_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                local_path = os.path.join(getattr(config, "SCREENSHOT_DIR", "logs/screenshots"), filename)
                cv2.imwrite(local_path, frame)

                # 1. 呼叫免費 Google Gemini 視覺分析
                if getattr(config, "ENABLE_VLM_DESCRIPTION", False) and getattr(config, "VLM_API_KEY", ""):
                    vlm_description = self._call_gemini_vision(local_path)

                # 2. 免費免註冊圖床上傳 (Catbox)
                image_url = self._upload_to_catbox(local_path) if getattr(config, "ENABLE_PUBLIC_IMAGE_UPLOAD", False) else None

            # 3. 組合通報文字
            summary = self._generate_summary(X, P, level, timestamp, people, vlm_description, camera_name)
            self._print_alert(level, P, summary, timestamp)

            # 4. 發送 LINE 推播（含文字與公開圖片）
            self._send_line_message(summary, image_url=image_url)

        except Exception as e:
            print(f"❌ [OutputLayer 背景執行緒錯誤]：{e}")

    def _should_send(self, level: str) -> bool:
        now = time.time()
        elapsed = now - self._last_alert_time
        level_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
        if level_rank.get(level, 0) > level_rank.get(self._last_alert_level, 0):
            return True
        return elapsed >= self._cooldown_sec

    def _call_gemini_vision(self, image_path: str) -> str:
        """使用 Google Gemini 1.5 Flash 免費端點進行圖片內容分析"""
        try:
            with open(image_path, "rb") as f:
                img_base64 = base64.b64encode(f.read()).decode("utf-8")

            url = f"https://generativelanguage.googleapis.com/v1beta/models/{getattr(config, 'VLM_MODEL_NAME', 'gemini-3.5-flash')}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": config.VLM_API_KEY,
            }

            prompt_text = (
                "你是一位校園安全即時監控分析員。請觀察這張監控畫面，"
                "用極為精煉扼要的 1~2 句繁體中文口語描述："
                "1. 主要嫌疑人的外貌特徵（如衣著顏色樣式、性別、持握何種工具或武器）。"
                "2. 現場其他人員動態（如幾名人員正在逃跑、退縮或求救）。"
                "範例：『一名身穿黑色外套的男子手持刀械向前，旁邊兩名背書包的學生正快速往後逃離。』"
                "請直接給出描述，不要任何客套開場白。"
            )

            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt_text},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": img_base64
                                }
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "maxOutputTokens": 300,
                    "temperature": 0.2,
                    "thinkingConfig": {"thinkingBudget": 0}
                }
            }

            resp = requests.post(url, headers=headers, json=payload, timeout=6)
            if resp.status_code == 200:
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            else:
                print(f"⚠️ [Gemini Vision 異常]：{resp.status_code} {resp.text}")
        except Exception as e:
            print(f"⚠️ [Gemini API 逾時或連線失敗]：{e}")
        return ""

    def _upload_to_catbox(self, image_path: str) -> str:
        """使用 Catbox 免費公共 API 上傳圖片（完全免註冊、免金鑰）"""
        try:
            url = "https://catbox.moe/user/api.php"
            data = {"reqtype": "fileupload"}
            with open(image_path, "rb") as f:
                files = {"fileToUpload": f}
                resp = requests.post(url, data=data, files=files, timeout=6)
            if resp.status_code == 200 and resp.text.startswith("http"):
                return resp.text.strip()
            else:
                print(f"⚠️ [Catbox 上傳回應異常]：{resp.text}")
        except Exception as e:
            print(f"⚠️ [Catbox 上傳逾時]：{e}")
        return None

    def _generate_summary(self, X, P: float, level: str, timestamp: str, people: list, vlm_desc: str, camera_name: str) -> str:
        date_str = time.strftime("%Y-%m-%d")

        # ── 結構化快速資訊：永遠顯示，供第一時間掃描用 ──
        total_count = len(people)
        armed = [p.summary() for p in people if getattr(p, "has_weapon", False)]
        armed_info = "，".join(armed) if armed else "無人確認持械"
        target_status = f"👥 目標狀態：現場偵測到 {total_count} 人 ({armed_info})"

        # ── AI詳細口語描述：有取得時才附加，供有空或想確認細節時查看 ──
        scene_info = f"\n👁️ 現場情勢：{vlm_desc}" if vlm_desc else ""

        return (
            f"【🚨 校安緊急警報】\n"
            f"📍 發生地點：{self._location} ({camera_name})\n"
            f"⏰ 發生時間：{date_str} {timestamp}\n"
            f"⚠️ 風險等級：{level} (P={P:.2f})\n"
            f"{target_status}"
            f"{scene_info}\n"
            f"👉 處置建議：請值勤保全與教官立即攜帶裝備前往現場控制！"
        )

    def _print_alert(self, level: str, P: float, summary: str, timestamp: str):
        color = self._COLORS.get(level, "")
        reset = self._COLORS["RESET"]
        sep   = "=" * 55
        print(f"\n{color}{sep}")
        print(f"  🚨 {level} 警報觸發  {timestamp}")
        print(f"{summary}")
        print(f"{sep}{reset}\n")

    def _send_line_message(self, message_text: str, image_url: str = None):
        token = getattr(config, "LINE_CHANNEL_ACCESS_TOKEN", "")
        user_id = getattr(config, "LINE_USER_ID", "")
        if not token or not user_id:
            return

        url = "https://api.line.me/v2/bot/message/push"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }

        messages = [{"type": "text", "text": message_text}]

        if image_url:
            messages.append({
                "type": "image",
                "originalContentUrl": image_url,
                "previewImageUrl": image_url
            })

        payload = {"to": user_id, "messages": messages}

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=5)
            if resp.status_code == 200:
                print("✅ [LINE Bot] 現場截圖與口語警報已推播至群組！")
            else:
                print(f"❌ [LINE Bot] 發送失敗 ({resp.status_code}): {resp.text}")
        except requests.exceptions.RequestException as e:
            print(f"❌ [LINE Bot] 連線失敗：{e}")

