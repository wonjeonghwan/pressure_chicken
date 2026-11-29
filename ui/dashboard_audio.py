"""Dashboard sounds. All mixer calls are made by the UI thread."""

from collections import deque
from pathlib import Path

import pygame


VOLUME_GROUPS = {
    "done": ("화구 완료 안내", 100),
    "warn30": ("완료 30초 전 안내", 80),
    "camera": ("카메라 연결 끊김", 20),
}


class DashboardAudio:
    def __init__(self, saved):
        saved = saved if isinstance(saved, dict) else {}
        self.volumes = {}
        for group, (_, default) in VOLUME_GROUPS.items():
            value = saved.get(group, default)
            self.volumes[group] = max(0, min(100, value)) if type(value) is int else default
        self.muted = False
        self.sounds = {}
        self.numbers = {}
        self.speech = self.alarm = self.sample = None
        self.speech_group = self.sample_group = None
        self.pending = deque()
        self.pending_alarms = 0
        self.open_group = None

    def init(self):
        try:
            pygame.mixer.init()
            pygame.mixer.set_reserved(3)
            self.speech, self.alarm, self.sample = (pygame.mixer.Channel(i) for i in range(3))
        except pygame.error as exc:
            print(f"[UI] 오디오 장치 초기화 실패: {exc}")
            return
        root = Path(__file__).resolve().parents[1] / "assets" / "sounds"

        def load(name):
            path = root / name
            if path.is_file():
                try:
                    return pygame.mixer.Sound(str(path))
                except pygame.error as exc:
                    print(f"[UI] 음원 로드 실패: {name}: {exc}")
            return None

        self.sounds = {group: load(file) for group, file in
                       (("done", "완료.mp3"), ("warn30", "30초+전.mp3"), ("camera", "cam_lost.wav"))}
        self.numbers = {i: snd for i in range(1, 31) if (snd := load(f"{i}번.mp3"))}

    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            self.pending.clear()
            self.pending_alarms = 0
            self.open_group = None
            for channel in (self.speech, self.alarm, self.sample):
                if channel is not None:
                    channel.stop()

    def set_volume(self, group, value):
        self.volumes[group] = value
        for channel, current in ((self.speech, self.speech_group), (self.alarm, "camera"),
                                 (self.sample, self.sample_group)):
            if channel is not None and current == group:
                if value:
                    channel.set_volume(value / 100)
                else:
                    channel.stop()
        if value == 0:
            self.pending = deque(item for item in self.pending if item[0] != group)
            if group == "camera":
                self.pending_alarms = 0
            if self.open_group == group:
                self.open_group = None

    def _seal_group(self):
        if self.open_group is not None:
            self.pending.append((self.open_group, self.sounds[self.open_group]))
            self.open_group = None

    def announce(self, group, bid):
        if self.muted or not self.volumes[group] or not self.sounds.get(group):
            return
        if self.open_group != group:
            self._seal_group()
        self.open_group = group
        if bid in self.numbers:
            self.pending.append((group, self.numbers[bid]))

    def flush(self):
        if self.pending_alarms and not self.alarm.get_busy():
            self._play_alarm()
        if self.speech is None or self.speech.get_busy():
            return
        if not self.pending:
            self._seal_group()
        if self.pending:
            group, sound = self.pending.popleft()
            self.sample.stop()
            self.speech_group = group
            self.speech.set_volume(self.volumes[group] / 100)
            self.speech.play(sound)

    def camera_lost(self):
        if not self.muted and self.volumes["camera"] and self.sounds.get("camera"):
            self.pending_alarms += 1
            if not self.alarm.get_busy():
                self._play_alarm()

    def _play_alarm(self):
        self.pending_alarms -= 1
        self.sample.stop()
        self.alarm.set_volume(self.volumes["camera"] / 100)
        self.alarm.play(self.sounds["camera"])

    def preview(self, group):
        if self.muted:
            return "전체 음소거 중입니다"
        if not self.volumes[group]:
            return "이 항목의 음량은 0%입니다"
        if not self.sounds.get(group):
            return "재생할 음원 또는 오디오 장치가 없습니다"
        if self.speech.get_busy() or self.pending or self.open_group or self.alarm.get_busy() or self.pending_alarms:
            return "안내음이 끝난 뒤 미리 듣기를 눌러 주세요"
        self.sample.stop()
        self.sample_group = group
        self.sample.set_volume(self.volumes[group] / 100)
        if group != "camera" and 1 in self.numbers:
            self.sample.play(self.numbers[1])
            self.sample.queue(self.sounds[group])
        else:
            self.sample.play(self.sounds[group])
        return None
