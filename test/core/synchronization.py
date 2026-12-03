import time, threading
from collections import deque
import numpy as np
import config

class RingBuffer:
    def __init__(self,max_size=30): self.buffer=deque(maxlen=max_size); self.lock=threading.Lock()
    def push(self,item):
        with self.lock: self.buffer.append((time.time(),item))
    def get_latest(self,max_age=None):
        with self.lock:
            if not self.buffer: return None
            ts,item=self.buffer[-1]
            return item if max_age is None or time.time()-ts<=max_age else None

class SynchronizationLayer:
    """只融合同一台攝影機、仍在有效時間窗內的資料。"""
    def __init__(self):
        self.weapon_buf=RingBuffer(config.WEAPON_BUF_SIZE); self.pose_buf=RingBuffer(config.POSE_BUF_SIZE)
        self.emotion_buf=RingBuffer(config.EMOTION_BUF_SIZE); self.audio_buf=RingBuffer(config.AUDIO_BUF_SIZE)
        self.latest_persons=[]; self.latest_weapons=[]; self.latest_faces=[]; self.spatial_lock=threading.Lock()
    def build_feature_vector(self):
        w=self.weapon_buf.get_latest(.8) or [0.]*3; p=self.pose_buf.get_latest(.8) or [0.]*3
        e=self.emotion_buf.get_latest(1.5) or [0.]*3; a=self.audio_buf.get_latest(2.0) or [0.]*3
        return np.asarray(w+p+e+a+list(config.DEVICE_ID_VECTOR),dtype=np.float32)
    def update_weapon(self,v):
        if v is not None: self.weapon_buf.push(v)
    def update_pose(self,v):
        if v is not None: self.pose_buf.push(v)
    def update_emotion(self,v):
        if v is not None: self.emotion_buf.push(v)
    def update_audio(self,v):
        if v is not None: self.audio_buf.push(v)
    def update_spatial_data(self,persons=None,weapons=None,faces=None):
        with self.spatial_lock:
            if persons is not None:self.latest_persons=list(persons)
            if weapons is not None:self.latest_weapons=list(weapons)
            if faces is not None:self.latest_faces=list(faces)
    def build_instance_graph(self):
        with self.spatial_lock: people=list(self.latest_persons)
        if not people:return None,None,[],[]
        audio=self.audio_buf.get_latest(2.0) or [0.]*5; nodes=[]; ids=[]; centers=[]
        for p in people:
            box=np.asarray(getattr(p,'box',p.get('box')),dtype=float) if not isinstance(p,dict) else np.asarray(p['box'],dtype=float)
            obj=p if not isinstance(p,dict) else None; ids.append(getattr(obj,'track_id',p.get('track_id')) if obj else p['track_id']); centers.append([(box[0]+box[2])/2,(box[1]+box[3])/2])
            held=getattr(obj,'weapon_held',False) if obj else p.get('weapon_held',False); group=getattr(obj,'weapon_group_idx',None) if obj else p.get('weapon_group_idx')
            conf=getattr(obj,'weapon_confidence',0.) if obj else p.get('weapon_confidence',0.)
            nodes.append([conf if held and group==0 else 0.,conf if held and group==1 else 0.,0.,0.,0.,0.,audio[0]*audio[4],audio[1]*audio[4]])
        c=np.asarray(centers); dist=np.linalg.norm(c[:,None]-c[None,:],axis=2); adj=np.exp(-(dist**2)/(2*180.**2)); np.fill_diagonal(adj,1.)
        return np.asarray(nodes,dtype=np.float32),adj,ids,centers
