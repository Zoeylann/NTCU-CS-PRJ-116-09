import cv2
import time
import numpy as np

FRAME_W = 640
FRAME_H = 480

def get_external_cam():
    """自動尋找已連線的外接鏡頭 (搜尋 index 1 ~ 3)"""
    for idx in [1, 2, 3]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            # 嘗試讀取一幀確認硬體訊號穩定
            ret, frame = cap.read()
            if ret:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                return cap, idx
            cap.release()
    return None, None

def main():
    print("🚀 [1/3] 正在連接筆電內建鏡頭 (Index: 0)...")
    cap_builtin = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap_builtin.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap_builtin.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap_builtin.isOpened():
        print("❌ 無法開啟筆電內建鏡頭！請確認沒有其他應用程式（如相機App）佔用。")
        return

    print("🔌 [2/3] 正在偵測並連接外接 USB 鏡頭...")
    # 給予外接鏡頭一點點供電穩定的時間
    time.sleep(0.5)
    cap_usb, usb_idx = get_external_cam()

    if cap_usb is None:
        print("❌ 找不到外接 USB 鏡頭！")
        print("👉 請檢查：")
        print("  1. USB 接頭是否插緊（換插其他原生 USB 孔試試）")
        print("  2. 裝置管理員中的「相機」是否有跳出外接裝置")
        cap_builtin.release()
        return

    print(f"✅ [3/3] 雙鏡頭皆已成功連線！(內建: 0, 外接: {usb_idx})")
    print("🎬 畫面啟動中，按 'q' 結束...")

    fps_counter = 0
    fps_timer = time.time()
    current_fps = 0

    while True:
        ret_a, frame_a = cap_builtin.read()
        ret_b, frame_b = cap_usb.read()

        # 接觸不良斷線容錯檢查
        if not ret_a:
            print("⚠️ 內建鏡頭訊號中斷")
            break
        if not ret_b:
            print("⚠️ 外接 USB 鏡頭訊號中斷！請確認 USB 線未被晃動。")
            break

        # FPS 計算
        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_timer = time.time()

        # 確保解析度一致
        frame_a = cv2.resize(frame_a, (FRAME_W, FRAME_H))
        frame_b = cv2.resize(frame_b, (FRAME_W, FRAME_H))

        # 標註各鏡頭 HUD
        _draw_cam_hud(frame_a, "CAM-01 [筆電內建鏡頭]", (0, 255, 0))
        _draw_cam_hud(frame_b, f"CAM-02 [外接USB鏡頭 (Index {usb_idx})]", (0, 165, 255))

        # 水平合併為一個 1280x480 的完整雙監控螢幕
        dual_screen = np.hstack((frame_a, frame_b))
        
        # 中央分界線
        cv2.line(dual_screen, (FRAME_W, 0), (FRAME_W, FRAME_H), (40, 40, 40), 2)

        # 頂部全域狀態橫條
        status_text = f"DUAL CCTV SYSTEM | TOTAL FPS: {current_fps} | {time.strftime('%Y-%m-%d %H:%M:%S')}"
        cv2.putText(dual_screen, status_text, (FRAME_W - 270, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Campus Dual-Camera Monitor", dual_screen)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_builtin.release()
    cap_usb.release()
    cv2.destroyAllWindows()
    print("雙鏡頭已正常關閉。")


def _draw_cam_hud(frame, label: str, border_color: tuple):
    """繪製個別監控視窗的標籤與 REC 閃爍紅點"""
    # 標籤
    cv2.putText(frame, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # 綠色/橘色外框
    cv2.rectangle(frame, (0, 0), (FRAME_W - 1, FRAME_H - 1), border_color, 2)
    
    # REC 閃爍紅點
    if int(time.time() * 2) % 2 == 0:
        cv2.circle(frame, (FRAME_W - 75, 25), 5, (0, 0, 255), -1)
        cv2.putText(frame, "LIVE", (FRAME_W - 62, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


if __name__ == "__main__":
    main()