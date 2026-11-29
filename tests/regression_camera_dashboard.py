"""Regression tests for camera sharing, calibration coordinates and live timers."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import threading

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame

from core.data_logger import DataLogger
from core.detector import Detection, CLASS_POT_BODY
from core.frame_processor import FrameProcessor
from core.roi import scale_roi
from core.state_machine import BurnerRegistry, BurnerState
from sources.video_source import VideoSource
from sources.camera_pool import CameraPool
from sources.mf_enum import CameraDevice
from ui.ui_display import UIDisplay
from ui.dashboard_audio import DashboardAudio


class CameraSharing(unittest.TestCase):
    def test_live_switch_restart_failure_and_release(self):
        devices = [CameraDevice(i, key, key) for i, key in enumerate(("A", "B", "C"))]
        captures = []

        def create(cfg, log_event=None):
            capture = Mock(failed=cfg["device_key"] == "C")
            capture.release_pending = False
            capture.get_latest.return_value = (not capture.failed, None)
            captures.append(capture)
            return capture

        with patch("sources.camera_pool.list_cameras", return_value=devices), \
                patch("sources.camera_pool.VideoSource", side_effect=create):
            pool = CameraPool(10)
            a = {"id": 14, "index": 0}
            b = {"id": 18, "index": 1}
            pool.start(a, devices)
            first_b = pool.start(b, devices)
            switched = pool.select(a)
            self.assertIs(switched.source, first_b.source)
            self.assertEqual(len(captures), 2)
            captures[0].release.assert_called_once()
            pool.remove(18)
            first_b.source.release.assert_not_called()
            with patch("sources.camera_pool.list_cameras", return_value=devices[1:]):
                self.assertIsNone(pool.select(a))
                self.assertIs(pool.bindings[14].source, first_b.source)
            pool.close()
            first_b.source.release.assert_called_once()

            # Persisted symbolic link continues to work when the enumeration index changes.
            moved = [CameraDevice(0, "B", "B"), CameraDevice(1, "A", "A")]
            restarted = CameraPool(10)
            a.update(device_key="B", index=1)
            self.assertEqual(restarted.start(a, moved).device.index, 0)
            self.assertIs(restarted.start(dict(b, device_key="B"), moved).source,
                          restarted.bindings[14].source)
            restarted.close()
            captures[-1].release.assert_called_once()


    def test_reader_finishes_before_its_handle_is_released(self):
        entered = threading.Event()
        resume = threading.Event()
        src = VideoSource({"id": 1, "index": 0})
        cap = Mock()
        def blocked_read():
            entered.set()
            resume.wait(3)
            return False, None
        cap.read.side_effect = blocked_read
        src._cap = cap
        src.start_capture()
        try:
            self.assertTrue(entered.wait(2))
            src.release()
            self.assertTrue(src.release_pending)
            cap.release.assert_not_called()
        finally:
            resume.set()
            src._capture_thread.join(2)
        self.assertFalse(src.release_pending)
        cap.release.assert_called_once()

    def test_native_open_and_recovery_telemetry(self):
        log = Mock()
        src = VideoSource({"id": 14, "index": 1, "device_key": "usb-A"}, log_event=log)
        cap = Mock()
        cap.get.side_effect = [1280, 720]
        src._open_resolutions = Mock(return_value=cap)
        src._save_recovery_snapshot = Mock()
        with patch("sources.mf_enum.list_cameras", return_value=[CameraDevice(3, "usb-A", "port")]), \
                patch("sources.video_source._log_signal_event"):
            src.open()
            src._mark_down()
            src._mark_recovered(np.empty((720, 1280, 3), dtype=np.uint8))
        src._open_resolutions.assert_called_once_with(3)
        events = {call.args[0]: call.kwargs for call in log.call_args_list}
        self.assertEqual(events["camera_open_end"]["index"], 3)
        self.assertEqual(events["camera_recovered"]["resolution"], [1280, 720])
        self.assertTrue(events["camera_open_end"]["ok"])
        src.release()


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "store.json"
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "config/store_config.json")
                              .read_text(encoding="utf-8"))
        self.registry = BurnerRegistry()
        self.registry.reconcile(self.cfg["burners"])
        self.sources = {sc["id"]: Mock(signal_stable=True) for sc in self.cfg["sources"]}
        self.detector = Mock()
        self.detector.detect.return_value = []
        self.processor = FrameProcessor(self.sources, self.cfg["burners"], self.registry,
                                        self.detector, self.cfg)
        self.display = UIDisplay(self.cfg["ui"], self.registry, {}, self.cfg, str(self.path))
        self.display.init()
        self.addCleanup(self.display.quit)
        self.frames = {sid: np.zeros((720, 1280, 3), np.uint8) for sid in self.sources}

    def test_volume_panel_events_and_restart(self):
        ui = self.display
        ui.handle_event(pygame.event.Event(pygame.VIDEORESIZE, w=900, h=600))
        ui.render(self.frames, self.processor)
        self.assertFalse(ui._volume_button.colliderect(ui._cam_remove_rect))
        def mouse(event, pos):
            ui.handle_event(pygame.event.Event(event, button=1, pos=pos))
        mouse(pygame.MOUSEBUTTONDOWN, ui._volume_button.center)
        ui.render(self.frames, self.processor)
        ui._selected_id = 1
        ui.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s))
        self.assertFalse(self.registry.get(1).is_counting)
        self.assertTrue(ui._screen.get_rect().contains(ui._volume_panel))
        track = ui._volume_tracks["camera"]
        mouse(pygame.MOUSEBUTTONDOWN, track.center)
        mouse(pygame.MOUSEMOTION, track.midleft)
        self.assertEqual(ui.audio.volumes["camera"], 0)
        self.assertFalse(self.path.exists())
        mouse(pygame.MOUSEBUTTONUP, track.midleft)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["burners"], self.cfg["burners"])
        self.assertEqual(saved["sources"], self.cfg["sources"])
        restarted = UIDisplay(saved["ui"], self.registry, {}, saved, str(self.path))
        self.assertEqual(restarted.audio.volumes, {"done": 100, "warn30": 80, "camera": 0})
        mouse(pygame.MOUSEBUTTONDOWN, ui._volume_samples["camera"].center)
        self.assertIn("0%", ui._toast_msg)
        mouse(pygame.MOUSEBUTTONDOWN, ui._volume_samples["done"].center)
        self.assertTrue(ui.audio.sample.get_busy())
        ui.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
        self.assertTrue(ui.audio.muted)
        self.assertFalse(ui.audio.sample.get_busy())
        mouse(pygame.MOUSEBUTTONDOWN, ui._sound_rect.center)
        self.assertFalse(ui.audio.muted)
        self.assertEqual(ui.audio.volumes, restarted.audio.volumes)
        mouse(pygame.MOUSEBUTTONDOWN, ui._start_rects[1].center)
        self.assertFalse(ui._volume_open)
        self.assertFalse(self.registry.get(1).is_counting)

    def test_failed_volume_save_and_invalid_old_config(self):
        ui = self.display
        ui.render(self.frames, self.processor)
        ui._on_mouse_down(ui._volume_button.center)
        track = ui._volume_tracks["done"]
        ui._on_mouse_down(track.midleft)
        with patch("ui.ui_display.save_config", return_value=False):
            ui.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        self.assertEqual(ui.audio.volumes["done"], 100)
        self.assertIsNone(ui._volume_drag)
        self.assertIn("저장 실패", ui._toast_msg)
        self.assertFalse(self.path.exists())
        for saved in (None, "bad", [], {"done": True}):
            self.assertEqual(DashboardAudio(saved).volumes["done"], 100)
        self.assertEqual(DashboardAudio({"done": 120, "warn30": -3}).volumes,
                         {"done": 100, "warn30": 0, "camera": 20})

    def test_audio_channels_queue_preview_and_mute(self):
        audio = self.display.audio
        self.assertIsNone(audio.preview("done"))
        self.assertIs(audio.sample.get_queue(), audio.sounds["done"])
        audio.announce("warn30", 2)
        audio.announce("warn30", 3)
        audio.announce("done", 4)
        for group, clip in (("warn30", audio.numbers[2]), ("warn30", audio.numbers[3]),
                            ("warn30", audio.sounds["warn30"]), ("done", audio.numbers[4]),
                            ("done", audio.sounds["done"])):
            audio.flush()
            self.assertIs(audio.speech.get_sound(), clip)
            self.assertAlmostEqual(audio.speech.get_volume(), audio.volumes[group]/100, delta=.01)
            self.assertFalse(audio.sample.get_busy())
            self.assertIsNone(audio.sample.get_queue())
            self.assertIsNotNone(audio.preview("camera"))
            audio.speech.stop()
        audio.camera_lost()
        audio.camera_lost()
        self.assertEqual(audio.pending_alarms, 1)
        audio.alarm.stop()
        audio.flush()
        self.assertIs(audio.alarm.get_sound(), audio.sounds["camera"])
        self.assertEqual(audio.pending_alarms, 0)
        audio.announce("done", 1)
        audio.flush()
        audio.set_volume("camera", 5)
        self.assertAlmostEqual(audio.alarm.get_volume(), .05, delta=.01)
        self.assertAlmostEqual(audio.speech.get_volume(), 1, delta=.01)
        audio.set_volume("camera", 0)
        self.assertFalse(audio.alarm.get_busy())
        self.assertTrue(audio.speech.get_busy())
        audio.announce("warn30", 1)
        audio.set_volume("warn30", 0)
        audio.announce("warn30", 2)
        self.assertFalse(any(group == "warn30" for group, _ in audio.pending))
        audio.toggle_mute()
        audio.announce("done", 2)
        audio.toggle_mute()
        audio.flush()
        self.assertFalse(audio.speech.get_busy())
        self.assertFalse(audio.pending)

    def test_camera_alerts_require_continuous_recovery(self):
        ui = self.display
        ids = [sc["id"] for sc in self.cfg["sources"]]
        a, b = ids[:2]
        frame = object()
        def step(now, missing):
            frames = {sid: frame for sid in ids if sid not in missing}
            ui._update_camera_alerts(frames, now, self.processor)
        with patch.object(ui.audio, "camera_lost") as alarm:
            step(0, {a})
            step(2.9, {a})
            alarm.assert_not_called()
            step(3, {a})
            step(4, {b})
            step(5, {a, b})
            step(8, {a, b})
            self.assertEqual(alarm.call_count, 2)
            step(10, set())
            self.sources[a].receiving_frames = False
            step(19, set())  # stale capture buffer
            self.sources[a].receiving_frames = True
            step(20, set())
            step(29.9, set())
            self.assertIn(a, ui._cam_alerted)
            self.assertNotIn(b, ui._cam_alerted)
            step(30, set())
            self.assertNotIn(a, ui._cam_alerted)
            step(31, {a})
            step(34, {a})
            self.assertEqual(alarm.call_count, 3)

    def test_shared_camera_alert_once_even_in_focused_view(self):
        ui = self.display
        a, b = self.cfg["sources"][:2]
        a["device_key"] = b["device_key"] = "shared"
        ui._focus_camera_id = self.cfg["sources"][-1]["id"]
        other_frames = {sid: f for sid, f in self.frames.items() if sid not in (a["id"], b["id"])}
        ui.render(other_frames, self.processor)
        ui._cam_offline_since["shared"] -= 3
        with patch.object(ui.audio, "camera_lost") as alarm:
            ui.render(other_frames, self.processor)
            alarm.assert_called_once()
            ui._focus_camera_id = None
            ui.render(other_frames, self.processor)
            alarm.assert_called_once()

    def test_calibration_and_detection_use_same_reference(self):
        for sid, src in self.sources.items():
            src.get_latest.return_value = (True, self.frames[sid])
        # The marker is in burner's 720p ROI and outside its unscaled 1080p ROI.
        self.frames[14][541:558, 713:733] = 255

        def detect_marker(crop):
            ys, xs = np.where(crop[:, :, 0] == 255)
            if not len(xs):
                return []
            return [Detection(CLASS_POT_BODY, 1.0, int(xs.min()), int(ys.min()),
                              int(xs.max()) + 1, int(ys.max()) + 1)]

        self.detector.detect.side_effect = detect_marker
        self.processor.read_frames()
        self.processor.detect_and_update()
        self.assertEqual(self.processor.last_matched_boxes[10], (713, 541, 733, 558))
        ten = next(b for b in self.cfg["burners"] if b["id"] == 10)
        original = list(ten["roi"])
        roi = scale_roi(original, (1920, 1080), (1280, 720))
        self.assertEqual(roi, [624, 489, 198, 153])
        self.display.start_calibration()
        self.display.render(self.frames, self.processor)
        cell = self.display._cam_cells[14]
        screen_pos = (cell["rect"].x + round(original[0] * cell["scale"]),
                      cell["rect"].y + round(original[1] * cell["scale"]))
        sid, x, y = self.display._to_video_pos(screen_pos)
        self.assertEqual(sid, 14)
        self.assertAlmostEqual(x, original[0], delta=4)
        self.assertAlmostEqual(y, original[1], delta=4)
        self.display._on_mouse_down(screen_pos)
        self.sources[14].signal_stable = False
        self.display.render(self.frames, self.processor)
        self.assertIsNone(self.display._calib_op)
        self.assertIsNone(self.display._to_video_pos(screen_pos))
        self.display.render({}, self.processor)
        self.assertIsNone(self.display._to_video_pos(screen_pos))
        self.display.save_calibration()
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(next(b["roi"] for b in saved["burners"] if b["id"] == 10), original)
        self.assertEqual(saved["sources"][0]["roi_reference_size"], [1920, 1080])

        wrong_aspect = np.zeros((480, 640, 3), np.uint8)
        self.sources[14].get_latest.return_value = (True, wrong_aspect)
        self.sources[14].signal_stable = True
        self.processor.read_frames()
        self.processor.detect_and_update()
        self.assertIn(14, self.processor._src_unstable)
        self.display.start_calibration()
        self.display.render({14: wrong_aspect}, self.processor)
        self.assertFalse(self.display._can_edit(14))

    def test_card_body_toggles_only_its_check(self):
        ui = self.display
        first = self.registry.get(1)
        second = self.registry.get(2)
        first.update(True, False)
        second.manual_start()
        deadline = second._countdown_end
        ui.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3))
        ui.render(self.frames, self.processor)
        def click(pos):
            ui.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1))
            ui.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1))

        a, b = (ui._card_rects[bid] for bid in (1, 2))
        a_body = (a.centerx, a.top + 10)
        b_body = (b.centerx, b.top + 10)
        header = pygame.Rect(a.left + 4, a.top + 2, a.width - 45, 19)
        def header_pixels():
            return pygame.image.tostring(ui._screen.subsurface(header), "RGB")

        before = header_pixels()
        click(a_body)
        click(b_body)
        ui.render(self.frames, self.processor)
        self.assertNotEqual(header_pixels(), before)
        self.assertEqual(ui._checked_burner_ids, {1, 2})
        self.assertEqual(ui._selected_id, 3)
        self.assertEqual(first.state, BurnerState.POT_IDLE)
        self.assertEqual(second._countdown_end, deadline)
        click(a_body)
        ui.render(self.frames, self.processor)
        self.assertEqual(header_pixels(), before)
        self.assertEqual(ui._checked_burner_ids, {2})
        click(ui._prepare_rects[1].center)
        self.assertEqual(first.state, BurnerState.WAIT_SECOND)
        click(ui._start_rects[1].center)
        self.assertTrue(first.is_counting)
        click(ui._reset_rects[2].center)
        self.assertEqual(ui._checked_burner_ids, {2})

        ui._focus_camera_id = 14
        ui.render(self.frames, self.processor)
        click(a_body)
        self.assertEqual(ui._checked_burner_ids, {2})
        self.assertFalse(ui._card_rects)

    def test_overlap_and_layout_clicks(self):
        ui = self.display
        ui.config_data["card_positions"]["2"] = ui.config_data["card_positions"]["1"]
        ui.render(self.frames, self.processor)
        rect = ui._card_rects[2]
        pos = (rect.centerx, rect.y + 10)
        ui._on_mouse_down(pos)
        self.assertEqual(ui._checked_burner_ids, {2})
        ui.start_layout_mode()
        ui.render(self.frames, self.processor)
        ui._on_mouse_down(pos)
        self.assertEqual(ui._checked_burner_ids, {2})
        self.assertIsNotNone(ui._layout_drag_kind)

    def test_developer_controls_do_not_toggle_check(self):
        ui = self.display
        ui.handle_event(pygame.event.Event(pygame.VIDEORESIZE, w=1600, h=1080))
        ui.dev_mode = True
        ui.render(self.frames, self.processor)
        rect = ui._card_rects[1]
        ui._on_mouse_down((rect.x + 14, rect.y + 12))
        with patch.object(self.processor, "adjust_own_rms_threshold") as adjust:
            ui._on_mouse_down(ui._rms_up_rects[1].center)
            adjust.assert_called_with(1, 0.01)
            ui._on_mouse_down(ui._rms_down_rects[1].center)
            adjust.assert_called_with(1, -0.01)
        self.assertEqual(ui._checked_burner_ids, {1})

    def test_prepare_click_and_preserve_live_timer_on_save(self):
        first = self.registry.get(1)
        timer = self.registry.get(2)
        first.update(True, False)
        timer.manual_start()
        deadline = timer._countdown_end
        self.display.render(self.frames, self.processor)
        rect = self.display._prepare_rects[1]
        self.processor.oflow(1)._cv_hist.append(True)
        self.display._on_mouse_down(rect.center)
        self.display._on_mouse_down(rect.center)
        self.assertEqual(first.state, BurnerState.WAIT_SECOND)
        self.assertFalse(first.is_counting)
        self.assertFalse(self.processor.oflow(1)._cv_hist)
        self.display.render(self.frames, self.processor)
        self.assertNotIn(1, self.display._prepare_rects)
        first.update(True, True)
        self.assertEqual(first.state, BurnerState.POT_STEAMING_SECOND)
        self.display.start_calibration()
        b = next(x for x in self.display._calib_burners if x["id"] == 2)
        b["roi"] = [100, 200, 300, 400]
        b["countdown_first"] = 420
        self.display.on_config_reloaded = lambda cfg: self.registry.reconcile(
            cfg["burners"], self.display.new_burner_ids)
        self.display.save_calibration()
        self.assertIs(timer, self.registry.get(2))
        self.assertEqual(timer._countdown_end, deadline)
        self.assertEqual(timer._cd_first, 420)
        self.assertEqual(first.state, BurnerState.POT_STEAMING_SECOND)

    def test_runtime_telemetry(self):
        logger = DataLogger(self.tmp.name)
        logger.event("camera_switch", source_id=14)
        logger.record_ui(535, 23)
        self.processor.inference_ms = 47
        logger.update(self.registry, processor=self.processor)
        logger.close()
        log = next(Path(self.tmp.name).glob("*.jsonl"))
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(isinstance(row["ts"], float) for row in records))
        snap = next(row for row in records if row["event"] == "snapshot")
        self.assertEqual((snap["max_ui_loop_ms"], snap["max_render_ms"], snap["max_inference_ms"]),
                         (535, 23, 47))
        self.assertIn("ui_delay", [row["event"] for row in records])


class MainLoop(unittest.TestCase):
    def test_camera_switch_updates_only_selected_widget(self):
        import main
        devices = [CameraDevice(0, "A", "1"), CameraDevice(1, "B", "2")]
        frame = np.zeros((90, 160, 3), np.uint8)
        opened = []
        def camera(cfg, **kwargs):
            cap = Mock(failed=False, signal_stable=True, frame_size=(160, 90),
                       _latest_ts=0, _fail_count=0, release_pending=False)
            cap.get_latest.return_value = True, frame
            opened.append(cap)
            return cap

        registry_before = []
        class Driver(UIDisplay):
            ticks = 0
            def render(self, frames=None, processor=None):
                super().render(frames, processor)
                self.ticks += 1
                if self.ticks == 1:
                    self.on_camera_switch(None)
                    self._on_mouse_down(self._cam_cells[14]["rect"].center)
                    self._on_mouse_down(self._cam_switch_rect.center)
                elif not registry_before and self.config_data["sources"][0].get("device_key") == "B":
                    active = self._registry.get(1)
                    active.manual_start()
                    end = active._countdown_end
                    self._checked_burner_ids.add(1)
                    self.start_calibration()
                    self.save_calibration()
                    registry_before.append((active is self._registry.get(1),
                                            self._registry.get(1)._countdown_end == end,
                                            self._checked_burner_ids == {1}))
                    self.start_calibration()
                    self._calib_burners[0] = dict(self._calib_burners[0], id=None)
                    self.save_calibration()
                    registry_before[-1] += (not self._checked_burner_ids,)
                    pygame.event.post(pygame.event.Event(pygame.QUIT))
                elif self.ticks > 90:
                    raise AssertionError("camera switch did not finish")

        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "config.json")
            cfg = {"_path": str(path), "sources": [{"id": 14, "index": 0}, {"id": 18, "index": 1}],
                   "burners": [{"id": 1, "source_id": 14, "roi": [10, 10, 50, 45]}],
                   "log_dir": td, "frame_saver": {"enabled": False}, "stabilizer": {"enabled": False}}
            fake_detector = Mock(model_missing=True)
            fake_detector.detect.return_value = []
            with patch("main.list_cameras", return_value=devices), \
                    patch("sources.camera_pool.list_cameras", return_value=devices), \
                    patch("sources.camera_pool.VideoSource", side_effect=camera), \
                    patch("main.UIDisplay", Driver), patch("main.BurnerDetector", return_value=fake_detector):
                main.run(cfg)
            self.assertEqual(len(opened), 2)
            self.assertEqual(registry_before, [(True, True, True, True)])
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([s["index"] for s in saved["sources"]], [1, 1])
            self.assertEqual(saved["burners"], cfg["burners"])
            logs = [json.loads(row) for row in next(Path(td).glob("*.jsonl")).read_text().splitlines()]
            bound = [row for row in logs if row["event"] == "camera_bound"]
            self.assertEqual(len(bound), 1)
            self.assertEqual(bound[0]["widgets"], [14, 18])
            self.assertEqual([row["source_id"] for row in logs if row["event"] == "camera_switch"], [None, 14])
