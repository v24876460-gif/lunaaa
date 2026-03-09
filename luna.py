"""
LUNA v5.0 — AI Vehicle Safety System
Automatic Lane Change System + Object Detection + Live Camera

New in v5.0:
  ◈ AUTO LANE CHANGE ENGINE
    • AI monitors left / center / right lane zones from camera frame
    • Detects obstacles in current lane using bounding-box zone mapping
    • Automatically selects safest adjacent lane
    • Smooth animated lane-transition visualiser (top-down road view)
    • Lane-change history log with reason codes
    • Cooldown timer prevents thrashing
    • Manual override buttons per lane

  ◈ LANE ZONE DETECTION (camera-derived)
    • Frame divided into LEFT / CENTER / RIGHT thirds
    • Obstacle/pedestrian counts per zone fed to lane AI
    • Lane danger score = weighted sum of objects in zone
    • Real-time zone danger bars in dashboard

  ◈ All v4.0 features retained:
    • Auto camera activation
    • MOG2 obstacle detection
    • Haar face/body detection
    • Optical flow speed estimate
    • Radar, speedometer, event log

Install:  pip install opencv-python pillow numpy
Run:      python luna_v5.py
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import datetime
import random
import math
import time
import platform
import os

# ═══════════════════════════════════════════════════
#  BEEP
# ═══════════════════════════════════════════════════
def beep(freq=700, dur=300):
    try:
        if platform.system() == "Windows":
            import winsound; winsound.Beep(freq, dur)
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass

# ═══════════════════════════════════════════════════
#  THEME
# ═══════════════════════════════════════════════════
BG      = "#070d18"
CARD    = "#0d1526"
BORDER  = "#162033"
PANEL   = "#111d30"
ACCENT  = "#00f5d4"
BLUE    = "#3b82f6"
PURPLE  = "#8b5cf6"
DANGER  = "#ef4444"
WARN    = "#f59e0b"
SUCCESS = "#22c55e"
MUTED   = "#4b6080"
WHITE   = "#e8f0fe"
LANE_COLORS = {"Left": "#f59e0b", "Center": "#00f5d4", "Right": "#8b5cf6"}

SNAPSHOT_DIR = os.path.join(os.path.expanduser("~"), "luna_snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

LANES = ["Left", "Center", "Right"]

# ═══════════════════════════════════════════════════
#  DETECTION RESULT
# ═══════════════════════════════════════════════════
class DetectionResult:
    def __init__(self):
        self.faces: list      = []
        self.bodies: list     = []
        self.vehicles: list   = []
        self.obstacles: list  = []
        self.motion_pct: float = 0.0
        self.flow_speed: float = 0.0
        self.fps: float        = 0.0
        # per-zone object counts  {Left, Center, Right}
        self.zone_faces:     dict = {"Left":0,"Center":0,"Right":0}
        self.zone_bodies:    dict = {"Left":0,"Center":0,"Right":0}
        self.zone_vehicles:  dict = {"Left":0,"Center":0,"Right":0}
        self.zone_obstacles: dict = {"Left":0,"Center":0,"Right":0}
        self.frame_annotated = None
        self.raw_frame       = None

    @property
    def pedestrian_detected(self): return len(self.faces)>0 or len(self.bodies)>0
    @property
    def obstacle_detected(self):   return len(self.vehicles)>0 or len(self.obstacles)>0
    @property
    def total_objects(self):
        return len(self.faces)+len(self.bodies)+len(self.vehicles)+len(self.obstacles)

    def zone_danger(self, lane: str) -> float:
        """Weighted danger score for a lane zone (0–100)."""
        return (self.zone_vehicles.get(lane,0)  * 30 +
                self.zone_obstacles.get(lane,0) * 15 +
                self.zone_bodies.get(lane,0)    * 10 +
                self.zone_faces.get(lane,0)     *  5)

# ═══════════════════════════════════════════════════
#  AUTO LANE CHANGE AI
# ═══════════════════════════════════════════════════
class LaneChangeAI:
    """
    Decides when and where to change lane automatically.
    Rules (priority order):
      1. If current lane danger > THRESHOLD → find safest adjacent lane
      2. If speed too high in current lane → prefer centre
      3. Cooldown of COOLDOWN_SEC between lane changes
      4. Never change to a lane with higher danger than current
    """

    THRESHOLD    = 20.0   # danger score that triggers a change
    COOLDOWN_SEC = 4.0    # seconds between automatic changes
    ADJACENT     = {"Left":["Center"], "Center":["Left","Right"], "Right":["Center"]}

    def __init__(self):
        self.current_lane  = "Center"
        self.target_lane   = "Center"
        self.changing      = False      # animation in progress
        self.last_change   = 0.0
        self.reason        = "System start"
        self.history: list = []         # list of dicts

    def evaluate(self, result: DetectionResult, speed: int) -> str | None:
        """
        Call every tick. Returns new lane name if a change should happen,
        else None.
        """
        now = time.time()
        if self.changing:
            return None
        if now - self.last_change < self.COOLDOWN_SEC:
            return None

        current_danger = result.zone_danger(self.current_lane)

        # check if we need to move
        trigger = None
        if current_danger >= self.THRESHOLD:
            trigger = f"danger={current_danger:.0f}"
        elif speed > 105 and self.current_lane != "Center":
            trigger = f"speed={speed}km/h"

        if trigger is None:
            return None

        # pick the safest adjacent lane
        candidates = self.ADJACENT[self.current_lane]
        best_lane   = None
        best_danger = current_danger  # only move if it's better

        for lane in candidates:
            d = result.zone_danger(lane)
            if d < best_danger:
                best_danger = d
                best_lane   = lane

        if best_lane is None:
            return None  # nowhere safer

        self._record(self.current_lane, best_lane, trigger)
        return best_lane

    def begin_change(self, new_lane: str):
        self.target_lane = new_lane
        self.changing    = True

    def complete_change(self):
        self.current_lane = self.target_lane
        self.changing     = False
        self.last_change  = time.time()

    def manual_override(self, lane: str):
        if lane == self.current_lane:
            return
        self._record(self.current_lane, lane, "manual override")
        self.current_lane = lane
        self.target_lane  = lane
        self.last_change  = time.time()

    def _record(self, frm, to, reason):
        self.reason = reason
        self.history.append({
            "time":   datetime.datetime.now().strftime("%H:%M:%S"),
            "from":   frm,
            "to":     to,
            "reason": reason,
        })

# ═══════════════════════════════════════════════════
#  LANE ROAD VISUALISER (canvas widget)
# ═══════════════════════════════════════════════════
class LaneVisualiser(tk.Canvas):
    """
    Top-down animated road with 3 lanes.
    Shows car position, lane change animation, and per-lane danger.
    """
    W, H = 340, 180
    LANE_X = {"Left": 57, "Center": 170, "Right": 283}   # centre x of each lane
    CAR_Y  = 130

    def __init__(self, parent, **kw):
        super().__init__(parent, width=self.W, height=self.H,
                         bg="#0a0f1e", highlightthickness=0, **kw)
        self._car_x      = float(self.LANE_X["Center"])
        self._target_x   = float(self.LANE_X["Center"])
        self._cur_lane   = "Center"
        self._changing   = False
        self._danger     = {"Left":0.0,"Center":0.0,"Right":0.0}
        self._dashes     = [0, 40, 80, 120, 160]   # animated road markings
        self._speed      = 0
        self._draw()
        self._animate()

    def set_state(self, current_lane: str, target_lane: str,
                  changing: bool, danger: dict, speed: int):
        self._cur_lane  = current_lane
        self._target_x  = float(self.LANE_X[target_lane])
        self._changing  = changing
        self._danger    = danger
        self._speed     = speed

    def _animate(self):
        # smooth car movement
        dx = self._target_x - self._car_x
        if abs(dx) > 1:
            self._car_x += dx * 0.15
        else:
            self._car_x = self._target_x

        # scroll road markings
        scroll = max(1, self._speed // 20)
        self._dashes = [(d + scroll) % self.H for d in self._dashes]

        self._draw()
        self.after(30, self._animate)

    def _draw(self):
        self.delete("all")
        w, h = self.W, self.H

        # road background
        self.create_rectangle(0, 0, w, h, fill="#1a1a2a", outline="")

        # lane dividers (dashed)
        for lx in [113, 226]:
            for dy in self._dashes:
                self.create_line(lx, dy, lx, dy+22,
                                 fill="#3a3a5a", width=2, dash=(8,8))

        # lane edges
        self.create_line(0, 0, 0, h, fill="#555577", width=3)
        self.create_line(w-1, 0, w-1, h, fill="#555577", width=3)

        # per-lane danger colouring
        for lane, lx in [("Left",0), ("Center",113), ("Right",226)]:
            d = min(1.0, self._danger.get(lane, 0) / 60.0)
            if d > 0:
                r = int(239 * d); g = int(68 * d)
                colour = f"#{r:02x}{g:02x}18"
                self.create_rectangle(lx+2, 0, lx+111, h,
                                      fill=colour, outline="", stipple="gray25")

        # lane labels
        for lane, cx in self.LANE_X.items():
            col = LANE_COLORS[lane]
            danger_val = self._danger.get(lane, 0)
            lbl = f"{lane}\n⚠{danger_val:.0f}" if danger_val > 0 else lane
            self.create_text(cx, 12, text=lbl,
                             fill=col, font=("Courier New", 7, "bold"))

        # road lines perspective effect
        for i in range(0, h, 15):
            alpha = int(20 + i * 0.3)
            c = f"#{alpha:02x}{alpha:02x}{min(255,alpha+20):02x}"
            try:
                self.create_line(0, i, w, i, fill=c, width=1)
            except Exception:
                pass

        # car body
        cx = int(self._car_x)
        cy = self.CAR_Y

        # glow under car (lane change = ACCENT glow, else lane colour)
        if self._changing:
            glow_col = ACCENT
        else:
            glow_col = LANE_COLORS.get(self._cur_lane, ACCENT)
        self.create_oval(cx-18, cy-8, cx+18, cy+26,
                         fill="", outline=glow_col, width=2)

        # car shape
        self.create_rectangle(cx-12, cy, cx+12, cy+22,
                               fill="#00aaff", outline="#00eeff", width=1)
        # windshield
        self.create_rectangle(cx-9, cy+3, cx+9, cy+10,
                               fill="#001a33", outline="#00eeff", width=1)
        # wheels
        for wx, wy in [(cx-13, cy+4), (cx+13, cy+4),
                       (cx-13, cy+16), (cx+13, cy+16)]:
            self.create_oval(wx-3, wy-3, wx+3, wy+3,
                             fill="#222", outline="#555")

        # headlights
        self.create_oval(cx-11, cy-2, cx-7, cy+2, fill="#ffffaa", outline="")
        self.create_oval(cx+7,  cy-2, cx+11, cy+2, fill="#ffffaa", outline="")

        # lane change arrow
        if self._changing:
            tx = int(self._target_x)
            if tx != cx:
                d = 1 if tx > cx else -1
                ax, ay = cx + d*22, cy + 10
                self.create_line(cx + d*14, cy+10, ax, ay,
                                 fill=ACCENT, width=2, arrow=tk.LAST,
                                 arrowshape=(8,10,4))

        # speed indicator
        col_s = SUCCESS if self._speed < 80 else (WARN if self._speed < 100 else DANGER)
        self.create_text(w-8, h-8, anchor="se",
                         text=f"{self._speed} km/h",
                         fill=col_s, font=("Courier New", 8, "bold"))

# ═══════════════════════════════════════════════════
#  VISION ENGINE
# ═══════════════════════════════════════════════════
class VisionEngine:

    FACE_CASCADE = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    BODY_CASCADE = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_upperbody.xml")

    COL_FACE     = (0,   255, 255)
    COL_BODY     = (255, 200,   0)
    COL_VEHICLE  = (255,  80,  80)
    COL_OBSTACLE = (0,  165, 255)
    COL_HUD      = (0,  245, 212)
    # zone overlay colours (BGR)
    ZONE_COLS    = {"Left":(0,140,255),"Center":(0,245,212),"Right":(140,0,255)}

    def __init__(self, camera_index=0):
        self._cam_idx   = camera_index
        self._lock      = threading.Lock()
        self._result    = DetectionResult()
        self._bg_sub    = cv2.createBackgroundSubtractorMOG2(
                              history=300, varThreshold=40, detectShadows=False)
        self._prev_gray = None
        self._t0        = time.time()
        self._frames    = 0
        self.cap        = None
        self.active     = False
        self.camera_ok  = False

    def start(self) -> bool:
        self.cap = cv2.VideoCapture(self._cam_idx)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.active = self.camera_ok = True
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def stop(self):
        self.active = self.camera_ok = False
        if self.cap: self.cap.release()

    def latest(self) -> DetectionResult:
        with self._lock: return self._result

    def snapshot(self) -> str | None:
        with self._lock:
            frame = self._result.raw_frame
        if frame is None: return None
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SNAPSHOT_DIR, f"luna_{ts}.jpg")
        cv2.imwrite(path, frame)
        return path

    # ── helpers ──────────────────────────────────
    @staticmethod
    def _zone(x, w_frame):
        """Map pixel x to lane zone name."""
        third = w_frame // 3
        if x < third:           return "Left"
        elif x < 2 * third:     return "Center"
        else:                   return "Right"

    @staticmethod
    def _label(frame, text, x, y, colour, scale=0.45):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(y - 4, th + 4)
        cv2.rectangle(frame, (x, ty-th-4), (x+tw+6, ty+2), colour, -1)
        cv2.putText(frame, text, (x+3, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 1, cv2.LINE_AA)

    # ── main detection loop ───────────────────────
    def _loop(self):
        while self.active:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.03); continue

            self._frames += 1
            fps = self._frames / max(0.001, time.time() - self._t0)
            h, w = frame.shape[:2]
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (320, 240))
            scale = 2

            result = DetectionResult()
            result.raw_frame = frame.copy()
            result.fps       = fps

            # ── draw zone dividers on frame ──────
            for xd in [w//3, 2*w//3]:
                cv2.line(frame, (xd, 0), (xd, h), (80, 80, 120), 1)
            for lane, (x1, x2) in [("Left",(0,w//3)),
                                    ("Center",(w//3,2*w//3)),
                                    ("Right",(2*w//3,w))]:
                col = self.ZONE_COLS[lane]
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, h-18), (x2, h), col, -1)
                frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
                cv2.putText(frame, lane, (x1+4, h-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

            # ── MOG2 background subtraction ──────
            fg = self._bg_sub.apply(frame)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((4,4),np.uint8))
            fg = cv2.dilate(fg, np.ones((3,3),np.uint8), iterations=2)
            result.motion_pct = min(100.0,
                cv2.countNonZero(fg) / (h*w) * 1500)

            for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = cv2.contourArea(cnt)
                x, y, cw, ch = cv2.boundingRect(cnt)
                zone = self._zone(x + cw//2, w)
                if area > 8000:
                    result.vehicles.append((x,y,cw,ch))
                    result.zone_vehicles[zone] += 1
                    cv2.rectangle(frame,(x,y),(x+cw,y+ch),self.COL_VEHICLE,2)
                    self._label(frame,"VEHICLE",x,y,self.COL_VEHICLE)
                elif area > 2500:
                    result.obstacles.append((x,y,cw,ch))
                    result.zone_obstacles[zone] += 1
                    cv2.rectangle(frame,(x,y),(x+cw,y+ch),self.COL_OBSTACLE,2)
                    self._label(frame,"OBSTACLE",x,y,self.COL_OBSTACLE)

            # ── optical flow ─────────────────────
            if self._prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    self._prev_gray, gray, None, 0.5,3,15,3,5,1.2,0)
                mag,_ = cv2.cartToPolar(flow[...,0],flow[...,1])
                result.flow_speed = float(np.mean(mag)) * 45
            self._prev_gray = gray

            # ── face detection ───────────────────
            for (fx,fy,fw,fh) in self.FACE_CASCADE.detectMultiScale(
                    small, 1.1, 5, minSize=(20,20)):
                rx,ry,rw,rh = fx*scale,fy*scale,fw*scale,fh*scale
                zone = self._zone(rx+rw//2, w)
                result.faces.append((rx,ry,rw,rh))
                result.zone_faces[zone] += 1
                cv2.rectangle(frame,(rx,ry),(rx+rw,ry+rh),self.COL_FACE,2)
                self._label(frame,"FACE",rx,ry,self.COL_FACE)

            # ── body detection ───────────────────
            for (bx,by,bw,bh) in self.BODY_CASCADE.detectMultiScale(
                    small, 1.05, 3, minSize=(30,60)):
                rx,ry,rw,rh = bx*scale,by*scale,bw*scale,bh*scale
                zone = self._zone(rx+rw//2, w)
                result.bodies.append((rx,ry,rw,rh))
                result.zone_bodies[zone] += 1
                cv2.rectangle(frame,(rx,ry),(rx+rw,ry+rh),self.COL_BODY,2)
                self._label(frame,"PERSON",rx,ry,self.COL_BODY)

            # ── HUD ─────────────────────────────
            self._hud(frame, result)
            result.frame_annotated = frame

            with self._lock:
                self._result = result

    def _hud(self, frame, r: DetectionResult):
        h, w = frame.shape[:2]
        cv2.rectangle(frame,(0,0),(w,28),(0,0,0),-1)
        txt = (f"Objects:{r.total_objects}  "
               f"F:{len(r.faces)} B:{len(r.bodies)} "
               f"V:{len(r.vehicles)} O:{len(r.obstacles)}")
        cv2.putText(frame,txt,(6,19),cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,self.COL_HUD,1)
        fps_t = f"FPS:{r.fps:.1f}"
        fw2,_ = cv2.getTextSize(fps_t,cv2.FONT_HERSHEY_SIMPLEX,0.46,1)[0]
        cv2.putText(frame,fps_t,(w-fw2-6,19),
                    cv2.FONT_HERSHEY_SIMPLEX,0.46,(180,180,180),1)

# ═══════════════════════════════════════════════════
#  WIDGET HELPERS
# ═══════════════════════════════════════════════════
class Speedometer(tk.Canvas):
    def __init__(self, parent, size=145, **kw):
        super().__init__(parent, width=size, height=size,
                         bg=CARD, highlightthickness=0, **kw)
        self.cx=size//2; self.cy=size//2+8; self.r=size//2-13
        self._draw(0)
    def set_speed(self,v): self._draw(v)
    def _draw(self,v):
        self.delete("all")
        col = SUCCESS if v<80 else (WARN if v<100 else DANGER)
        f   = min(v/130,1.0)
        R   = self.r
        self.create_arc(self.cx-R,self.cy-R,self.cx+R,self.cy+R,
                        start=200,extent=140,style="arc",outline=BORDER,width=7)
        if f>0:
            self.create_arc(self.cx-R,self.cy-R,self.cx+R,self.cy+R,
                            start=200,extent=int(140*f),style="arc",outline=col,width=7)
        a  = 200+140*f
        nx = self.cx+(R-11)*math.cos(math.radians(180-a))
        ny = self.cy-(R-11)*math.sin(math.radians(180-a))
        self.create_line(self.cx,self.cy,nx,ny,fill=WHITE,width=2)
        self.create_oval(self.cx-4,self.cy-4,self.cx+4,self.cy+4,fill=ACCENT,outline="")
        self.create_text(self.cx,self.cy+20,text=str(v),fill=WHITE,
                         font=("Courier New",15,"bold"))
        self.create_text(self.cx,self.cy+35,text="km/h",fill=MUTED,
                         font=("Courier New",8))


class Radar(tk.Canvas):
    def __init__(self, parent, size=150, **kw):
        super().__init__(parent, width=size, height=size,
                         bg=CARD, highlightthickness=0, **kw)
        self.cx=size//2; self.cy=size//2; self.angle=0; self.blips=[]
        self._static(); self._spin()
    def _static(self):
        r=self.cx-10
        for i in range(1,4):
            ri=r*i//3
            self.create_oval(self.cx-ri,self.cy-ri,self.cx+ri,self.cy+ri,
                             outline=BORDER,width=1)
        self.create_line(self.cx,8,self.cx,self.cx*2-8,fill=BORDER)
        self.create_line(8,self.cy,self.cx*2-8,self.cy,fill=BORDER)
    def _spin(self):
        self.delete("dyn")
        r=self.cx-10
        for i in range(8,0,-1):
            a=math.radians(self.angle-i*6)
            x=self.cx+r*math.cos(a); y=self.cy-r*math.sin(a)
            alpha=max(0,245-i*28)
            try: self.create_line(self.cx,self.cy,x,y,
                                  fill=f"#00{alpha:02x}d4",width=1,tags="dyn")
            except: pass
        rad=math.radians(self.angle)
        self.create_line(self.cx,self.cy,
                         self.cx+r*math.cos(rad),self.cy-r*math.sin(rad),
                         fill=ACCENT,width=2,tags="dyn")
        for bx,by,bc in self.blips:
            self.create_oval(bx-5,by-5,bx+5,by+5,fill=bc,outline=bc,tags="dyn")
        self.angle=(self.angle-3)%360
        self.after(35,self._spin)
    def update_blips(self,faces,bodies,vehicles,obstacles):
        self.blips=[]
        r=self.cx-14
        pairs=[(faces,"#00f5d4"),(bodies,WARN),(vehicles,DANGER),(obstacles,BLUE)]
        for lst,c in pairs:
            for _ in lst:
                self.blips.append((self.cx+random.randint(-r,r),
                                   self.cy+random.randint(-r,r), c))


class ObjectCounter(tk.Frame):
    def __init__(self, parent, label, colour, **kw):
        super().__init__(parent, bg=PANEL, **kw)
        tk.Label(self, text=label, font=("Courier New",7,"bold"),
                 fg=MUTED, bg=PANEL).pack()
        self.num = tk.Label(self, text="0", font=("Courier New",20,"bold"),
                            fg=colour, bg=PANEL, width=4)
        self.num.pack()
        self.bar = tk.Canvas(self, width=52, height=4,
                             bg=BORDER, highlightthickness=0)
        self.bar.pack(pady=(2,4))
        self._col = colour
    def set(self, n, maxn=5):
        self.num.config(text=str(n))
        self.bar.delete("all")
        if n>0:
            self.bar.create_rectangle(0,0,int(min(n/maxn,1)*52),4,
                                      fill=self._col,outline="")

# ═══════════════════════════════════════════════════
#  ZONE DANGER BAR  (one per lane)
# ═══════════════════════════════════════════════════
class ZoneDangerBar(tk.Frame):
    def __init__(self, parent, lane: str, **kw):
        col = LANE_COLORS[lane]
        super().__init__(parent, bg=CARD, **kw)
        tk.Label(self, text=lane.upper(), font=("Courier New",7,"bold"),
                 fg=col, bg=CARD, width=7, anchor="w").pack(side="left")
        self.bar = ttk.Progressbar(self, length=90, maximum=100)
        style_name = f"zone{lane}.Horizontal.TProgressbar"
        s = ttk.Style()
        s.configure(style_name, troughcolor=BORDER, background=col, thickness=6)
        self.bar.config(style=style_name)
        self.bar.pack(side="left", padx=4)
        self.lbl = tk.Label(self, text="0", font=("Courier New",7),
                            fg=col, bg=CARD, width=4)
        self.lbl.pack(side="left")
        self._col = col
        self._lane = lane

    def set(self, danger: float, is_current: bool):
        capped = min(100, danger)
        self.bar["value"] = capped
        self.lbl.config(text=f"{capped:.0f}")
        # flash red when dangerous + current
        col = DANGER if danger >= LaneChangeAI.THRESHOLD and is_current else self._col
        self.lbl.config(fg=col)

# ═══════════════════════════════════════════════════
#  MAIN DASHBOARD
# ═══════════════════════════════════════════════════
class LunaDashboard:

    def __init__(self, root: tk.Tk):
        self.root       = root
        root.title("LUNA v5.0 — Auto Lane Change  |  Object Detection  |  Safety AI")
        root.geometry("1220x780")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.trip_km    = 0.0
        self.tick       = 0
        self.score_sum  = 0
        self._accident  = False
        self._cam_photo = None
        self._speed     = 60

        self.lane_ai    = LaneChangeAI()
        self.vision     = VisionEngine(camera_index=0)
        self.cam_ok     = self.vision.start()

        self._build_ui()
        self._update_clock()

        status = "● CAMERA ACTIVE" if self.cam_ok else "● CAMERA FAILED"
        col    = SUCCESS if self.cam_ok else DANGER
        self._cam_status.config(text=status, fg=col)
        self._log("LUNA v5.0 started — Auto Lane Change ACTIVE")
        if self.cam_ok:
            self._log("Camera active — zone detection LIVE")
        else:
            self._log("⚠ No camera — simulated sensor data")

        self._render_loop()
        self._analytics_loop()

    # ─────────────────────────────────────────────
    #  UI BUILD
    # ─────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self.root, bg=CARD, height=52)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="◈ LUNA v5.0",
                 font=("Courier New",18,"bold"), fg=ACCENT, bg=CARD).pack(side="left",padx=16)
        tk.Label(hdr, text="Auto Lane Change  |  Object Detection  |  AI Safety Dashboard",
                 font=("Helvetica",9), fg=MUTED, bg=CARD).pack(side="left")
        rh = tk.Frame(hdr, bg=CARD); rh.pack(side="right", padx=14)
        self._cam_status = tk.Label(rh, text="● CONNECTING…",
                                    font=("Courier New",9), fg=WARN, bg=CARD)
        self._cam_status.pack(side="right", padx=8)
        self._clock = tk.Label(rh, text="", font=("Courier New",10),
                               fg=ACCENT, bg=CARD)
        self._clock.pack(side="right")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=6)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=BG, width=310)
        right.pack(side="right", fill="y", padx=(8,0))
        right.pack_propagate(False)

        self._build_camera_panel(left)
        self._build_lane_panel(left)
        self._build_object_counters(left)
        self._build_ai_panel(left)
        self._build_controls(left)
        self._build_right_column(right)

    def _card(self, parent, title, **kw):
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill="x", pady=3, **kw)
        tk.Label(outer, text=f"  {title}",
                 font=("Courier New",8,"bold"), fg=MUTED, bg=BORDER, anchor="w").pack(fill="x")
        inner = tk.Frame(outer, bg=CARD, padx=10, pady=8)
        inner.pack(fill="both", expand=True, padx=1, pady=(0,1))
        return inner

    # ── camera ───────────────────────────────────
    def _build_camera_panel(self, parent):
        card = self._card(parent, "LIVE CAMERA — Zone-Based Object Detection  (L / C / R)")
        self._cam_canvas = tk.Canvas(card, width=720, height=330,
                                     bg="#000008", highlightthickness=0)
        self._cam_canvas.pack()
        self._cam_canvas.create_text(360,165,text="🎥  Initialising camera…",
                                     fill=MUTED,font=("Courier New",13),tags="boot")

    # ── lane change panel ─────────────────────────
    def _build_lane_panel(self, parent):
        card = self._card(parent, "AUTO LANE CHANGE — AI Decision Engine")

        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x")

        # left: road visualiser
        self._lane_vis = LaneVisualiser(row)
        self._lane_vis.pack(side="left", padx=(0,14))

        # centre: status + zone danger
        mid = tk.Frame(row, bg=CARD)
        mid.pack(side="left", fill="y")

        tk.Label(mid, text="CURRENT LANE",
                 font=("Courier New",8,"bold"), fg=MUTED, bg=CARD).pack(anchor="w")
        self._cur_lane_lbl = tk.Label(mid, text="CENTER",
                                      font=("Courier New",22,"bold"),
                                      fg=ACCENT, bg=CARD)
        self._cur_lane_lbl.pack(anchor="w")

        tk.Label(mid, text="STATUS",
                 font=("Courier New",8,"bold"), fg=MUTED, bg=CARD).pack(anchor="w",pady=(8,0))
        self._lane_status = tk.Label(mid, text="Monitoring…",
                                     font=("Helvetica",10,"bold"),
                                     fg=SUCCESS, bg=CARD)
        self._lane_status.pack(anchor="w")

        tk.Label(mid, text="LAST CHANGE REASON",
                 font=("Courier New",7,"bold"), fg=MUTED, bg=CARD).pack(anchor="w",pady=(8,0))
        self._lane_reason = tk.Label(mid, text="—",
                                     font=("Courier New",9), fg=PURPLE, bg=CARD,
                                     wraplength=200, justify="left")
        self._lane_reason.pack(anchor="w")

        tk.Label(mid, text="ZONE DANGER SCORES",
                 font=("Courier New",7,"bold"), fg=MUTED, bg=CARD).pack(anchor="w",pady=(10,2))
        self._zone_bars = {}
        for lane in LANES:
            b = ZoneDangerBar(mid, lane)
            b.pack(anchor="w", pady=1)
            self._zone_bars[lane] = b

        # right: manual override buttons
        rt = tk.Frame(row, bg=CARD)
        rt.pack(side="left", padx=(14,0), fill="y")
        tk.Label(rt, text="MANUAL\nOVERRIDE",
                 font=("Courier New",8,"bold"), fg=MUTED, bg=CARD).pack(pady=(0,6))
        for lane in LANES:
            col = LANE_COLORS[lane]
            tk.Button(rt, text=f"← {lane}" if lane=="Left" else
                               (f"{lane} →" if lane=="Right" else f"  {lane}  "),
                      font=("Courier New",9,"bold"),
                      bg=BORDER, fg=col, bd=0, relief="flat",
                      cursor="hand2", width=10, height=2,
                      command=lambda l=lane: self._manual_lane(l)).pack(pady=2)

        # lane change history
        hist_frame = tk.Frame(card, bg=CARD)
        hist_frame.pack(fill="x", pady=(8,0))
        tk.Label(hist_frame, text="LANE CHANGE LOG",
                 font=("Courier New",7,"bold"), fg=MUTED, bg=CARD).pack(anchor="w")
        self._lane_log = tk.Text(hist_frame, height=3, bg=BG, fg=MUTED,
                                 font=("Courier New",8), relief="flat",
                                 state="disabled", wrap="word")
        self._lane_log.pack(fill="x")

    # ── object counters ───────────────────────────
    def _build_object_counters(self, parent):
        card = self._card(parent, "DETECTED OBJECTS")
        row  = tk.Frame(card, bg=CARD); row.pack(fill="x")
        self._ctr_face    = ObjectCounter(row,"FACES",  "#00f5d4")
        self._ctr_person  = ObjectCounter(row,"PERSONS",WARN)
        self._ctr_vehicle = ObjectCounter(row,"VEHICLES",DANGER)
        self._ctr_obs     = ObjectCounter(row,"OBSTACLES",BLUE)
        for i,w in enumerate([self._ctr_face,self._ctr_person,
                               self._ctr_vehicle,self._ctr_obs]):
            w.grid(row=0,column=i,padx=16,pady=4)
        tk.Label(card,text="MOTION LEVEL",font=("Courier New",7,"bold"),
                 fg=MUTED,bg=CARD).pack(anchor="w",pady=(4,0))
        s=ttk.Style(); s.theme_use("clam")
        s.configure("mot.Horizontal.TProgressbar",
                    troughcolor=BORDER,background=ACCENT,thickness=6)
        self._motion_bar=ttk.Progressbar(card,length=700,maximum=100,
                                          style="mot.Horizontal.TProgressbar")
        self._motion_bar.pack(fill="x")
        self._motion_lbl=tk.Label(card,text="0 %",font=("Courier New",8),
                                  fg=MUTED,bg=CARD)
        self._motion_lbl.pack(anchor="e")

    # ── AI panel ─────────────────────────────────
    def _build_ai_panel(self, parent):
        card = self._card(parent, "AI RECOMMENDATION")
        self._rec_lbl = tk.Label(card, text="  ▸  Initialising…",
                                 font=("Helvetica",11,"bold"),
                                 fg=MUTED, bg=CARD, anchor="w")
        self._rec_lbl.pack(fill="x")
        row=tk.Frame(card,bg=CARD); row.pack(fill="x",pady=(4,0))
        self._score_lbl=tk.Label(row,text="Safety: —",
                                 font=("Courier New",9),fg=ACCENT,bg=CARD)
        self._score_lbl.pack(side="left")
        self._trip_lbl=tk.Label(row,text="Trip: 0.00 km",
                                font=("Courier New",9),fg=PURPLE,bg=CARD)
        self._trip_lbl.pack(side="right")
        s=ttk.Style()
        s.configure("sc.Horizontal.TProgressbar",
                    troughcolor=BORDER,background=SUCCESS,thickness=6)
        self._score_bar=ttk.Progressbar(card,length=700,maximum=100,
                                         style="sc.Horizontal.TProgressbar")
        self._score_bar.pack(fill="x",pady=(3,0))

    # ── controls ─────────────────────────────────
    def _build_controls(self, parent):
        card=self._card(parent,"CONTROLS")
        row=tk.Frame(card,bg=CARD); row.pack(fill="x")
        cfg=dict(font=("Helvetica",10,"bold"),bd=0,relief="flat",
                 cursor="hand2",width=13,height=2)
        tk.Button(row,text="⏹  STOP",    bg=DANGER, fg=WHITE,
                  command=self._stop,    **cfg).pack(side="left",padx=4)
        tk.Button(row,text="▶  RESTART", bg=ACCENT, fg=BG,
                  command=self._restart, **cfg).pack(side="left",padx=4)
        tk.Button(row,text="📷 SNAPSHOT",bg=PURPLE, fg=WHITE,
                  command=self._snapshot,**cfg).pack(side="left",padx=4)
        tk.Button(row,text="↺  RESET",   bg=BORDER, fg=WHITE,
                  command=self._reset,   **cfg).pack(side="left",padx=4)

    # ── right column ──────────────────────────────
    def _build_right_column(self, parent):
        c1=self._card(parent,"RADAR")
        self._radar=Radar(c1,size=148); self._radar.pack(pady=2)

        c2=self._card(parent,"SPEEDOMETER")
        self._speedo=Speedometer(c2,size=145); self._speedo.pack(pady=2)

        c3=self._card(parent,"EVENT LOG")
        self._log_box=tk.Text(c3,height=13,bg=BG,fg=MUTED,
                              font=("Courier New",8),relief="flat",
                              state="disabled",wrap="word")
        scr=tk.Scrollbar(c3,command=self._log_box.yview,bg=BORDER)
        scr.pack(side="right",fill="y")
        self._log_box.config(yscrollcommand=scr.set)
        self._log_box.pack(fill="both",expand=True)

    # ─────────────────────────────────────────────
    #  CONTROL HANDLERS
    # ─────────────────────────────────────────────
    def _stop(self):
        self.vision.stop(); self.cam_ok=False
        self._cam_status.config(text="● CAMERA OFF",fg=MUTED)
        self._log("Camera stopped")

    def _restart(self):
        if not self.cam_ok:
            self.vision=VisionEngine(camera_index=0)
            self.cam_ok=self.vision.start()
            st="● CAMERA ACTIVE" if self.cam_ok else "● CAMERA FAILED"
            self._cam_status.config(text=st,fg=SUCCESS if self.cam_ok else DANGER)
            self._log("Camera restarted" if self.cam_ok else "⚠ Camera not found")
            if self.cam_ok: self._cam_canvas.delete("boot")

    def _snapshot(self):
        path=self.vision.snapshot()
        self._log(f"📷 {os.path.basename(path)}" if path else "⚠ Snapshot failed")

    def _reset(self):
        self.vision.stop(); self.cam_ok=False
        self.trip_km=0.0; self.tick=0; self.score_sum=0; self._accident=False
        self.lane_ai=LaneChangeAI()
        self._cam_status.config(text="● CAMERA OFF",fg=MUTED)
        self._speedo.set_speed(0); self._score_bar["value"]=0
        self._score_lbl.config(text="Safety: —")
        self._trip_lbl.config(text="Trip: 0.00 km")
        self._rec_lbl.config(text="  ▸  Idle — press RESTART",fg=MUTED)
        self._cur_lane_lbl.config(text="CENTER",fg=ACCENT)
        self._cam_canvas.delete("all")
        self._cam_canvas.create_text(360,165,text="Camera stopped — press RESTART",
                                     fill=MUTED,font=("Courier New",12),tags="boot")
        self._log("─── RESET ───")

    def _manual_lane(self, lane: str):
        old = self.lane_ai.current_lane
        self.lane_ai.manual_override(lane)
        if lane != old:
            self._log_lane(f"Manual override: {old} → {lane}")
            self._log(f"🔧 Manual lane change: {old} → {lane}")

    # ─────────────────────────────────────────────
    #  CAMERA RENDER  (~30 fps)
    # ─────────────────────────────────────────────
    def _render_loop(self):
        r = self.vision.latest()
        if r.frame_annotated is not None:
            img = cv2.cvtColor(r.frame_annotated, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img).resize((720,330), Image.LANCZOS)
            self._cam_photo = ImageTk.PhotoImage(pil)
            self._cam_canvas.delete("all")
            self._cam_canvas.create_image(0,0,anchor="nw",image=self._cam_photo)
        self.root.after(33, self._render_loop)

    # ─────────────────────────────────────────────
    #  ANALYTICS LOOP  (1 fps)
    # ─────────────────────────────────────────────
    def _analytics_loop(self):
        if self._accident:
            return

        r  = self.vision.latest()
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.trip_km += random.uniform(0.02, 0.05)
        self.tick    += 1

        if self.cam_ok:
            obstacle   = r.obstacle_detected
            pedestrian = r.pedestrian_detected
            self._speed = int(min(130, r.flow_speed + random.randint(20,45)))
            motion     = r.motion_pct
        else:
            # simulate zone data
            obstacle   = random.random() < 0.22
            pedestrian = random.random() < 0.13
            self._speed = random.randint(40, 120)
            motion     = random.uniform(0, 55)
            # fake zone counts
            for lane in LANES:
                r.zone_vehicles[lane]  = random.randint(0, 2) if obstacle  else 0
                r.zone_obstacles[lane] = random.randint(0, 1) if obstacle  else 0
                r.zone_faces[lane]     = random.randint(0, 1) if pedestrian else 0

        # ── AUTO LANE CHANGE ──────────────────────
        new_lane = self.lane_ai.evaluate(r, self._speed)
        if new_lane:
            old = self.lane_ai.current_lane
            self.lane_ai.begin_change(new_lane)
            self._log(f"🚗 AUTO LANE CHANGE: {old} → {new_lane}  [{self.lane_ai.reason}]")
            self._log_lane(f"{ts}  {old} → {new_lane}  ({self.lane_ai.reason})")
            beep(600, 200)
            # complete after animation time
            self.root.after(1500, self._finish_lane_change)

        # update lane visualiser
        cur  = self.lane_ai.current_lane
        tgt  = self.lane_ai.target_lane
        danger_map = {ln: r.zone_danger(ln) for ln in LANES}
        self._lane_vis.set_state(cur, tgt, self.lane_ai.changing,
                                 danger_map, self._speed)

        # lane UI labels
        col = LANE_COLORS.get(cur, ACCENT)
        self._cur_lane_lbl.config(text=cur.upper(), fg=col)
        if self.lane_ai.changing:
            self._lane_status.config(
                text=f"↔  Changing to {tgt}…", fg=WARN)
        else:
            self._lane_status.config(text="✔  Lane Stable", fg=SUCCESS)
        if self.lane_ai.history:
            last = self.lane_ai.history[-1]
            self._lane_reason.config(
                text=f"{last['time']}  {last['from']}→{last['to']}  [{last['reason']}]")

        # zone danger bars
        for lane in LANES:
            self._zone_bars[lane].set(danger_map[lane],
                                      lane == cur)

        # object counters
        self._ctr_face.set(len(r.faces))
        self._ctr_person.set(len(r.bodies))
        self._ctr_vehicle.set(len(r.vehicles))
        self._ctr_obs.set(len(r.obstacles))

        # motion bar
        self._motion_bar["value"] = motion
        self._motion_lbl.config(
            text=f"{motion:.1f} %",
            fg=DANGER if motion>60 else (WARN if motion>25 else MUTED))
        ttk.Style().configure("mot.Horizontal.TProgressbar",
            background=DANGER if motion>60 else (WARN if motion>25 else ACCENT))

        # speedometer + radar
        self._speedo.set_speed(self._speed)
        self._radar.update_blips(r.faces, r.bodies, r.vehicles, r.obstacles)

        # AI recommendation
        current_danger = danger_map.get(cur, 0)
        if current_danger >= LaneChangeAI.THRESHOLD:
            rec, rc = f"⚠  DANGER in {cur} lane — changing", DANGER
        elif obstacle and pedestrian:
            rec, rc = "⚠  Obstacle + Pedestrian — switching lane", WARN
        elif obstacle:
            rec, rc = "⚠  Obstacle detected — lane change triggered", WARN
        elif pedestrian:
            rec, rc = "🚶  Pedestrian — slowing down", WARN
        elif self._speed > 100:
            rec, rc = "🚀  Reduce Speed — over limit", WARN
        else:
            rec, rc = "✅  All Clear — driving safely", SUCCESS
        self._rec_lbl.config(text=f"  ▸  {rec}", fg=rc)

        # safety score
        score = 100
        if self._speed > 100: score -= 20
        elif self._speed > 80: score -= 10
        if obstacle:   score -= 15
        if pedestrian: score -= 10
        if current_danger >= LaneChangeAI.THRESHOLD: score -= 20
        score = max(0, score)
        self.score_sum += score
        avg = self.score_sum // self.tick
        bar_col = SUCCESS if avg>=75 else (WARN if avg>=50 else DANGER)
        ttk.Style().configure("sc.Horizontal.TProgressbar", background=bar_col)
        self._score_bar["value"] = avg
        self._score_lbl.config(text=f"Safety: {avg}/100", fg=bar_col)
        self._trip_lbl.config(text=f"Trip: {self.trip_km:.2f} km")

        # event log
        if len(r.vehicles)  > 0: self._log(f"[{ts}] 🚗 {len(r.vehicles)} vehicle(s)")
        if len(r.obstacles) > 0: self._log(f"[{ts}] ⚠ {len(r.obstacles)} obstacle(s)")
        if len(r.faces)     > 0: self._log(f"[{ts}] 👤 {len(r.faces)} face(s)")
        if len(r.bodies)    > 0: self._log(f"[{ts}] 🚶 {len(r.bodies)} person(s)")

        # accident
        if random.random() < 0.022:
            self._accident = True
            self._log(f"[{ts}] 🚨 ACCIDENT!")
            path = self.vision.snapshot()
            if path: self._log(f"📷 Snapshot: {os.path.basename(path)}")
            self._rec_lbl.config(
                text="  🚨  ACCIDENT — EMERGENCY PROTOCOL", fg=DANGER)
            self.root.after(120, lambda: EmergencyWindow(self.root, self._resume))
            return

        self.root.after(1000, self._analytics_loop)

    def _finish_lane_change(self):
        self.lane_ai.complete_change()
        self._lane_status.config(text="✔  Lane Change Complete", fg=SUCCESS)

    def _resume(self):
        self._accident = False
        self._log("Emergency cleared — resuming")
        self._analytics_loop()

    # ── helpers ───────────────────────────────────
    def _log(self, msg):
        self._log_box.config(state="normal")
        self._log_box.insert("end", msg+"\n")
        self._log_box.see("end")
        self._log_box.config(state="disabled")

    def _log_lane(self, msg):
        self._lane_log.config(state="normal")
        self._lane_log.insert("end", msg+"\n")
        self._lane_log.see("end")
        self._lane_log.config(state="disabled")

    def _update_clock(self):
        self._clock.config(
            text=datetime.datetime.now().strftime("%d %b %Y  %H:%M:%S"))
        self.root.after(1000, self._update_clock)


# ═══════════════════════════════════════════════════
#  EMERGENCY WINDOW
# ═══════════════════════════════════════════════════
class EmergencyWindow:
    def __init__(self, parent, on_close=None):
        self.cb=on_close; self._alarm=True
        self.win=tk.Toplevel(parent)
        self.win.title("LUNA — EMERGENCY")
        self.win.geometry("500x540"); self.win.configure(bg=DANGER)
        self.win.resizable(False,False); self.win.grab_set()
        self.win.protocol("WM_DELETE_WINDOW",self._close)
        self._build(); self._flash(); self._sound()

    def _build(self):
        tk.Label(self.win,text="🚨  ACCIDENT DETECTED  🚨",
                 font=("Courier New",18,"bold"),fg=WHITE,bg=DANGER).pack(pady=(26,4))
        tk.Label(self.win,text="EMERGENCY PROTOCOL ACTIVE",
                 font=("Helvetica",11),fg="#fecaca",bg=DANGER).pack()
        tk.Frame(self.win,bg=WHITE,height=1).pack(fill="x",padx=35,pady=16)
        box=tk.Frame(self.win,bg="#b91c1c",padx=22,pady=12); box.pack(padx=28,fill="x")
        for t,v in [("📍 GPS","Broadcasting"),("🚑 Emergency","Notified"),
                    ("📞 ICE Contact","Calling…"),("⚡ Airbag","Deployed"),
                    ("📷 Snapshot","Saved"),("🏥 Hospital","Routing…")]:
            r=tk.Frame(box,bg="#b91c1c"); r.pack(fill="x",pady=2)
            tk.Label(r,text=t,font=("Helvetica",9,"bold"),fg=WHITE,bg="#b91c1c",
                     width=16,anchor="w").pack(side="left")
            tk.Label(r,text=v,font=("Courier New",9),fg="#fecaca",
                     bg="#b91c1c").pack(side="left")
        tk.Frame(self.win,bg=WHITE,height=1).pack(fill="x",padx=35,pady=12)
        tk.Label(self.win,text="◈  SOS SIGNAL ACTIVE  ◈",
                 font=("Courier New",12,"bold"),fg="#fbbf24",bg=DANGER).pack()
        tk.Button(self.win,text="⛔  CLEAR EMERGENCY",
                  font=("Helvetica",10,"bold"),bg=BG,fg=WHITE,bd=0,
                  relief="flat",cursor="hand2",width=22,height=2,
                  command=self._close).pack(pady=18)
        tk.Label(self.win,
                 text=f"Incident: {datetime.datetime.now().strftime('%H:%M:%S')}",
                 font=("Courier New",8),fg="#fecaca",bg=DANGER).pack()

    def _flash(self):
        if not self.win.winfo_exists(): return
        bg="#b91c1c" if self.win["bg"]==DANGER else DANGER
        self.win.configure(bg=bg)
        for w in self.win.winfo_children():
            try:
                if isinstance(w,(tk.Label,tk.Frame)): w.configure(bg=bg)
            except: pass
        self.win.after(400,self._flash)

    def _sound(self):
        if self._alarm and self.win.winfo_exists():
            threading.Thread(target=lambda:beep(880,280),daemon=True).start()
            self.win.after(600,self._sound)

    def _close(self):
        self._alarm=False; self.win.destroy()
        if self.cb: self.cb()


# ═══════════════════════════════════════════════════
#  SPLASH
# ═══════════════════════════════════════════════════
class Splash:
    def __init__(self, root, on_ready):
        self.root=root; self.cb=on_ready
        self.win=tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.geometry("500x310+280+200")
        self.win.configure(bg=BG)
        self.p=0; self._build(); self._tick()

    def _build(self):
        tk.Label(self.win,text="◈  LUNA  v5.0",
                 font=("Courier New",32,"bold"),fg=ACCENT,bg=BG).pack(pady=(30,4))
        tk.Label(self.win,text="Auto Lane Change  |  Object Detection  |  Final Year Project",
                 font=("Helvetica",9),fg=MUTED,bg=BG).pack()
        tk.Label(self.win,text="Activating camera, vision engine & lane AI…",
                 font=("Helvetica",9),fg=PURPLE,bg=BG).pack(pady=(4,20))
        self.bf=tk.Frame(self.win,bg=BORDER,width=400,height=6); self.bf.pack()
        self.bv=tk.Frame(self.bf,bg=ACCENT,height=6,width=0); self.bv.place(x=0,y=0)
        self.sl=tk.Label(self.win,text="",font=("Courier New",9),fg=MUTED,bg=BG)
        self.sl.pack(pady=7)
        tk.Label(self.win,text="Dept. of CSE  |  OpenCV + Haar Cascades + Optical Flow + Lane AI",
                 font=("Helvetica",7),fg=BORDER,bg=BG).pack(side="bottom",pady=8)

    def _tick(self):
        msgs={0:"Loading Haar cascades…",25:"Starting MOG2 subtractor…",
              50:"Initialising Lane Change AI…",75:"Opening camera device…",96:"Ready."}
        for k,v in msgs.items():
            if self.p>=k: self.sl.config(text=v)
        self.bv.config(width=int(400*self.p/100))
        self.p+=2
        if self.p<=100: self.win.after(25,self._tick)
        else:           self.win.after(400,self._launch)

    def _launch(self):
        self.win.destroy(); self.root.deiconify(); self.cb()


# ═══════════════════════════════════════════════════
#  ENTRY
# ═══════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    Splash(root, lambda: LunaDashboard(root))
    root.mainloop()