import time, threading, cv2, numpy as np, torch
import config
from modules import weapon_detection, pose_analysis, emotion_analysis, audio_detection, person_tracker
from core.synchronization import SynchronizationLayer
from core.decision_fusion import DecisionFusionLayer
from core.output_layer import OutputLayer
from core.cross_camera_tracker import CrossCameraTracker
from ultralytics import YOLO

LEVEL_COLOR={'HIGH':(0,0,255),'VICTIM':(0,140,255),'MEDIUM':(0,255,255),'LOW':(0,255,0)}
person_backup_model=YOLO('yolov8n.pt')

class ThreadedCamera:
    """Continuously capture the newest frame without blocking the UI loop."""
    def __init__(self, index):
        self.index = int(index)
        self.requested_index = None
        self.cap = None
        self.is_opened = False
        self.running = True
        self.lock = threading.Lock()
        self.ret = False
        self.frame = None
        self.failures = 0
        self._open()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        # DSHOW is low-latency for normal USB cameras; fall back for virtual cameras.
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(self.index)
        self.is_opened = self.cap.isOpened()
        if self.is_opened:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def set_index(self, index):
        """Safely switch camera source from the display loop."""
        index = max(0, int(index))
        if index != self.index:
            self.requested_index = index

    def _update(self):
        retry_at = 0.0
        while self.running:
            if self.requested_index is not None:
                self.index = self.requested_index
                self.requested_index = None
                self.is_opened = False
                self.failures = 0
                with self.lock:
                    self.ret, self.frame = False, None
            if not self.is_opened:
                if time.time() >= retry_at:
                    self._open()
                    retry_at = time.time() + 2.0
                time.sleep(.03)
                continue
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size:
                # Some unavailable virtual/driver camera sources return a valid-sized
                # all-black frame. Do not display it as a working camera feed.
                is_black_source = float(frame.mean()) < 3.0 and float(frame.std()) < 8.0
                if is_black_source:
                    self.dark_frames += 1
                    if self.dark_frames >= 30:
                        with self.lock:
                            self.ret, self.frame = False, None
                        self.is_opened = False
                        self.dark_frames = 0
                    time.sleep(.01)
                    continue
                self.dark_frames = 0
                self.failures = 0
                with self.lock:
                    self.ret, self.frame = True, frame
            else:
                # A single USB/driver frame drop is normal. Keep the last good frame
                # so the monitor does not blink; reconnect only after repeated failures.
                self.failures += 1
                if self.failures >= 20:
                    self.is_opened = False
                    self.failures = 0
                time.sleep(.01)

    def read(self):
        with self.lock:
            return self.ret, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
def waiting_frame(camera_name, device_index):
    """Visible status panel instead of an unexplained black output."""
    frame = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), 28, dtype=np.uint8)
    cv2.putText(frame, f'No usable video from device {device_index}', (22, 88), cv2.FONT_HERSHEY_SIMPLEX, .57, (0, 210, 255), 2)
    cv2.putText(frame, 'Use [ or ] to choose another camera source', (22, 122), cv2.FONT_HERSHEY_SIMPLEX, .43, (220, 220, 220), 1)
    return frame
class FallbackPerson:
    def __init__(self,box,track_id):
        self.box,self.track_id=box,track_id; self.keypoints=None; self.weapon_held=False; self.weapon_confidence=0; self.weapon_group_idx=None
        self.pose_label='Normal'; self.pose_confidence=0; self.duration=0; self.motion_score=0; self.emotion_class_idx=None; self.emotion_confidence=0
    @property
    def has_weapon(self): return False
    def summary(self): return f'ID:{self.track_id}'

class TemporalGate:
    def __init__(self,frames=3,max_gap=.45): self.frames,self.max_gap,self.hits=frames,max_gap,{}
    def observe(self,key,condition):
        now=time.time(); hit=self.hits.get(key,[])
        hit=hit+[now] if condition and (not hit or now-hit[-1]<=self.max_gap) else ([] if not condition else [now])
        self.hits[key]=hit[-self.frames:]; return len(self.hits[key])>=self.frames

def fallback_people(frame):
    result=person_backup_model(frame,classes=[0],conf=.45,verbose=False)[0]
    return [FallbackPerson(tuple(map(int,b)),i+1) for i,b in enumerate(result.boxes.xyxy.cpu().numpy())]

def process(frame,cam_name,sync,fusion,weapon,pose,faces,tracker,held_gate,audio_high):
    persistent,current=weapon.detect(frame); weapon_vec=[0.,0.,0.]
    for item in persistent:
        if item['group_idx']<2: weapon_vec[item['group_idx']]=max(weapon_vec[item['group_idx']],item['conf'])
        weapon_vec[2]=max(weapon_vec[2],item['conf'])
    pose_vec,pose_people=pose.analyze(frame); sync.update_weapon(weapon_vec); sync.update_pose(pose_vec)
    people=person_tracker.build_person_profiles(pose_people,persistent,faces) or fallback_people(frame)
    # 只畫最終決策，避免武器／姿態／人物三層文字互相重疊。
    display=frame.copy(); high_score,high_level=(.60,'MEDIUM') if audio_high else (.05,'LOW')
    for p in people:
        x1,y1,x2,y2=map(int,p.box); x1,y1=max(0,x1),max(0,y1); x2,y2=min(frame.shape[1],x2),min(frame.shape[0],y2); crop=frame[y1:y2,x1:x2]
        tid=getattr(p,'track_id',0)
        is_help_pose = getattr(p, 'pose_label', 'Normal') == 'Help' and getattr(p, 'pose_confidence', 0) >= .5
        help_visual_only = False
        held=(getattr(p,'weapon_held',False) and getattr(p,'weapon_confidence',0)>=.55)
        # 登記觀測與三幀手持確認同步，避免多等一輪三幀才可跨鏡追蹤。
        if held and crop.size:
            tracker.observe_armed_target(crop,cam_name,tid)
        held_confirmed=held_gate.observe((cam_name,tid),held)
        matched,sim,target,match_status=tracker.match_target(crop,cam_name,tid)
        if matched:
            setattr(p, 'blacklist_confirmed', True)
            setattr(p, 'blacklist_match_score', float(sim))
            setattr(p, 'blacklist_target_id', (target or {}).get('id', 'unknown'))
            risk,level,badge=.92,'HIGH',f'HIGH | ID confirmed {sim:.2f}'
        elif held_confirmed:
            risk,level,badge=.90,'HIGH',f'HELD WEAPON CONFIRMED {getattr(p,"weapon_confidence",0):.2f}'
            pass
        elif match_status == 'possible':
            # 沒有 Re-ID 模型或證據不足時，只保守提示外觀相似，絕不直接判成嫌疑人。
            risk,level,badge=.60,'MEDIUM',f'MEDIUM | Possible match {sim:.2f}'
        elif is_help_pose:
            # 舉手可能只是伸懶腰：人物框固定用黃框提示，但不單獨抬高整體場域風險。
            help_visual_only = True
            emotion_evidence = (
                getattr(p, 'emotion_class_idx', None) in (0, 1)
                and getattr(p, 'emotion_confidence', 0.0) >= .50
            )
            evidence_conf = max(
                getattr(p, 'pose_confidence', 0.0),
                getattr(p, 'emotion_confidence', 0.0) if emotion_evidence else 0.0,
            )
            risk,level,badge=.20,'MEDIUM',f'MEDIUM | Confidence={evidence_conf:.2f}'
        else:
            risk,level=fusion.fuse_person(p,audio_emergency=audio_high)
            if level=='HIGH': risk,level=.65,'MEDIUM'
            badge=f'{p.summary()} P={risk:.2f}'
        # 顯示給人物的黃框與右下角「整體場域」風險分開計算。
        scene_risk, scene_level = risk, level
        if help_visual_only:
            # Help 本身不升級場域；搭配情緒第 1／2 類或音訊第 1／2 類時才升為中風險。
            scene_risk, scene_level = (.60, 'MEDIUM') if (audio_high or emotion_evidence) else (.05, 'LOW')
        if scene_risk>high_score: high_score,high_level=scene_risk,scene_level
        col=LEVEL_COLOR.get(level,LEVEL_COLOR['LOW']); cv2.rectangle(display,(x1,y1),(x2,y2),col,3 if level=='HIGH' else 2)
        cv2.putText(display,badge,(x1,max(16,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,col,2)
    return display,people,high_level,high_score


def draw_hud(frame, camera_name, risk, level):
    h, w = frame.shape[:2]
    now = time.time()
    color = LEVEL_COLOR.get(level, LEVEL_COLOR['LOW'])
    cv2.putText(frame, camera_name, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
    if int(now * 2) % 2 == 0:
        cv2.circle(frame, (w-72, 25), 5, (0,0,255), -1)
        cv2.putText(frame, 'REC', (w-60, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 1)
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, stamp, (18, h-42), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
    cv2.rectangle(frame, (15,h-34), (250,h-8), (0,0,0), -1)
    cv2.putText(frame, f'Risk: {risk:.3f} ({level})', (22,h-15), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)
def main():
    cam_a = ThreadedCamera(getattr(config, 'CAMERA_INDEX', 0))
    cam_b = ThreadedCamera(getattr(config, 'CAMERA_INDEX_B', 1))
    if not cam_a.is_opened or not cam_b.is_opened:
        print('部分鏡頭暫時無法開啟；視窗會顯示等待狀態並每 2 秒自動重試。')
    # 每台鏡頭必須擁有自己的模型 tracker / detection history / face state。
    weapon_a,weapon_b=weapon_detection.WeaponDetector(),weapon_detection.WeaponDetector()
    pose_a,pose_b=pose_analysis.PoseAnalyzer(),pose_analysis.PoseAnalyzer()
    emotion_a,emotion_b=emotion_analysis.EmotionAnalyzer(),emotion_analysis.EmotionAnalyzer()
    sync_a,sync_b=SynchronizationLayer(),SynchronizationLayer(); fusion_a,fusion_b=DecisionFusionLayer(),DecisionFusionLayer()
    tracker=CrossCameraTracker(expire_seconds=1800, reid_threshold=config.REID_MATCH_THRESHOLD, reid_possible_threshold=config.REID_POSSIBLE_THRESHOLD, appearance_threshold=config.APPEARANCE_MATCH_THRESHOLD, confirm_frames=3, reid_model_path=config.REID_MODEL_PATH, transit_windows=config.CAMERA_TRANSIT_WINDOWS); output=OutputLayer(config.LOCATION_NAME); held_gate=TemporalGate(3)
    audio_detection.start_audio_thread(); last_emotion=0; faces_a=faces_b=[]; last_alert={'A':0,'B':0}
    while True:
        ok_a,frame_a=cam_a.read(); ok_b,frame_b=cam_b.read(); now=time.time()
        if ok_a: frame_a=cv2.resize(frame_a,(config.FRAME_WIDTH,config.FRAME_HEIGHT))
        if ok_b: frame_b=cv2.resize(frame_b,(config.FRAME_WIDTH,config.FRAME_HEIGHT))
        if now-last_emotion>=config.EMOTION_INTERVAL:
            if ok_a:
                ev_a,faces_a=emotion_a.analyze(frame_a); sync_a.update_emotion(ev_a)
            else: faces_a=[]
            if ok_b:
                ev_b,faces_b=emotion_b.analyze(frame_b); sync_b.update_emotion(ev_b)
            else: faces_b=[]
            last_emotion=now
        else: faces_a,faces_b=[],[] # 不將舊畫面的人臉套到新人物。
        audio=audio_detection.get_vector(); audio_high=bool(audio and len(audio) >= 2 and (audio[0]>=getattr(config, 'AUDIO_SCENE_THRESHOLD', .50) or audio[1]>=getattr(config, 'AUDIO_SCENE_THRESHOLD', .50))); sync_a.update_audio(audio); sync_b.update_audio(audio)
        if ok_a: da,pa,la,sa=process(frame_a,'CAM-01',sync_a,fusion_a,weapon_a,pose_a,faces_a,tracker,held_gate,audio_high)
        else: da,pa,la,sa=waiting_frame('CAM-01', cam_a.index),[],('MEDIUM' if audio_high else 'LOW'),(.60 if audio_high else .0)
        if ok_b: db,pb,lb,sb=process(frame_b,'CAM-02',sync_b,fusion_b,weapon_b,pose_b,faces_b,tracker,held_gate,audio_high)
        else: db,pb,lb,sb=waiting_frame('CAM-02', cam_b.index),[],('MEDIUM' if audio_high else 'LOW'),(.60 if audio_high else .0)
        for key,level,score,frame,people in [('A',la,sa,frame_a,pa),('B',lb,sb,frame_b,pb)]:
            if level=='HIGH' and now-last_alert[key]>15:
                output.alert([],score,level,frame=frame,people=people,camera_name='CAM-01' if key=='A' else 'CAM-02'); last_alert[key]=now
        draw_hud(da, f'CAM-01 | Device {cam_a.index}', sa, la)
        draw_hud(db, f'CAM-02 | Device {cam_b.index}', sb, lb)
        cv2.imshow('Campus Safety Monitor',np.hstack((da,db)))
        key = cv2.waitKey(1) & 255
        if key == ord('q'):
            break
        # Use [ and ] to try a different physical device for the right panel.
        # The selected index is printed so it can later be saved in config.py.
        if key == ord(']'):
            cam_b.set_index(cam_b.index + 1)
            print(f'CAM-02 switched to device index {cam_b.index + 1}')
        elif key == ord('['):
            cam_b.set_index(cam_b.index - 1)
            print(f'CAM-02 switched to device index {max(0, cam_b.index - 1)}')
    cam_a.release(); cam_b.release(); cv2.destroyAllWindows()
if __name__=='__main__': main()













