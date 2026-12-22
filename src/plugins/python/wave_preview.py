"""On-screen instructions for a guided Wave dry run. Timing uses fresh camera frames."""
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class MotionGuide:
    hold_seconds = 3.0
    # Entry condition, Chinese cue, fallback English cue.
    steps = (
        ("selected", "张开手掌，四指自然并拢", "Open your palm, fingers together"),
        ("selected", "慢慢握拳", "Slowly make a fist"),
        ("selected", "只弯曲食指，其余手指伸直", "Bend only your index finger"),
        ("selected", "伸直五指，尽量张开指间距", "Spread all five fingers"),
        ("selected", "拇指横过手掌，触碰小指指尖", "Touch your thumb to your little finger"),
        ("empty", "双手移出镜头", "Move both hands out of view"),
        ("other", "只展示另一只手", "Show only the opposite hand"),
        ("selected", "将控制手放回镜头并张开", "Bring the control hand back, palm open"),
    )

    def __init__(self, side, min_score):
        self.side = side
        self.min_score = min_score
        self.index = 0
        self.elapsed = 0.0
        self.running = False
        self.last_frame = None
        self.state = "waiting"
        fonts = [Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                 Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")]
        font = next((p for p in fonts if p.exists()), None)
        self.chinese = font is not None
        self.fonts = [ImageFont.truetype(str(font or "DejaVuSans.ttf"), size) for size in (16, 25)]
        self._panel_key = self._panel = None

    def key(self, key):
        if key in (ord("r"), ord("R")):
            self.index, self.elapsed, self.running = 0, 0.0, True
        elif key == ord(" ") and self.index < len(self.steps):
            self.running = not self.running
        else:
            return
        self.last_frame = None
        logging.getLogger("wave_guide").info("step=%d running=%s", self.index + 1, self.running)

    def update(self, result, now):
        if result is None or now - result.received_monotonic >= result.output_timeout:
            self.state, self.last_frame, self.elapsed = "stale", None, 0.0
            return
        hands = result.hands
        confident = [h.handedness.lower() for h in hands if h.score >= self.min_score]
        if not hands:
            self.state = "empty"
        elif result.output_status.endswith(": tracking"):
            self.state = "selected"
        elif len(hands) == len(confident) == 1 and confident[0] in ("left", "right") and confident[0] != self.side:
            self.state = "other"
        else:
            self.state = "uncertain"
        if not self.running or self.index >= len(self.steps):
            return
        stamp = result.received_monotonic
        gap = stamp - self.last_frame if self.last_frame is not None else 0
        self.last_frame = stamp
        if self.state != self.steps[self.index][0]:
            self.elapsed = 0.0
            return
        self.elapsed = self.elapsed + gap if 0 <= gap < result.output_timeout else 0.0
        if self.elapsed >= self.hold_seconds:
            logging.getLogger("wave_guide").info("step=%d shown: %s", self.index + 1, self.steps[self.index][2])
            self.index += 1
            self.elapsed = 0.0
            self.last_frame = None
            self.running = self.index < len(self.steps)

    def draw(self, bgr):
        side = ("右手" if self.side == "right" else "左手") if self.chinese else self.side.title()
        state = {"empty": "无手", "selected": "已跟踪控制手", "other": "检测到另一只手",
                 "uncertain": "手侧不确定", "stale": "等待新画面", "waiting": "等待"}[self.state]
        if self.index < len(self.steps):
            step = self.steps[self.index]
            cue = step[1 if self.chinese else 2]
            if self.chinese and step[0] == "other":
                cue = "只展示左手，右手移出镜头" if self.side == "right" else "只展示右手，左手移出镜头"
            heading = f"{side}  ·  {self.index + 1}/{len(self.steps)}"
            seconds = math.ceil(self.hold_seconds - self.elapsed)
            if self.running:
                hint = f"保持 {seconds} 秒    空格暂停" if self.chinese else f"Hold {seconds}s    Space to pause"
            else:
                hint = "空格开始 / 继续" if self.chinese else "Space to start / resume"
        else:
            heading = side
            cue = "引导结束，可继续自由跟随" if self.chinese else "Guide finished. Free tracking continues."
            hint = ""
        heading += ("    跟踪状态：" + state) if self.chinese else ("    Tracking: " + self.state)
        hint = (hint + ("    R 重来    Q 退出" if self.chinese else "    R restart    Q quit")).strip()
        width = max(640, bgr.shape[1])
        key = (width, heading, cue, hint)
        if key != self._panel_key:
            panel = Image.new("RGB", (width, 102), "#17232b")
            draw = ImageDraw.Draw(panel)
            for y, text, font, color in [(4, heading, self.fonts[0], "#8de0d3"),
                                         (29, cue, self.fonts[1], "white"),
                                         (74, hint, self.fonts[0], "#c6d1d6")]:
                draw.text((16, y), text, font=font, fill=color)
            self._panel = np.asarray(panel)[:, :, ::-1]
            self._panel_key = key
        if bgr.shape[1] < width:
            bgr = np.pad(bgr, ((0, 0), (0, width - bgr.shape[1]), (0, 0)))
        return np.vstack((bgr, self._panel))
