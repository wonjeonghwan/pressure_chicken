"""One capture per physical device, shared by logical camera widgets."""
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Queue
from threading import Thread
from sources.mf_enum import CameraDevice, list_cameras
from sources.video_source import VideoSource


@dataclass
class Binding:
    device: CameraDevice
    source: VideoSource


class CameraPool:
    """Call mutations sequentially (startup, then the single camera worker)."""

    def __init__(self, fps, log=None):
        self.fps = fps
        self.log = log
        self.bindings = {}
        self._retiring = {}

    def _release_unused(self, binding):
        if all(b.source is not binding.source for b in self.bindings.values()):
            binding.source.release()
            if binding.source.release_pending:
                self._retiring[binding.device.key] = binding.source

    def _bind(self, cfg, device, initial=False):
        sid = cfg["id"]
        retiring = self._retiring.get(device.key)
        if retiring is not None:
            if retiring.release_pending:
                return None
            del self._retiring[device.key]
        existing = next((b for b in self.bindings.values() if b.device.key == device.key), None)
        if existing is not None:
            if not initial and not existing.source.get_latest()[0]:
                return None
            binding = Binding(device, existing.source)
        else:
            settings = dict(cfg, index=device.index, device_key=device.key, device_location=device.location)
            source = VideoSource(settings, log_event=self.log)
            source.open()
            if source.failed and not initial:
                source.release()
                return None
            source.start_capture(self.fps)
            binding = Binding(device, source)
        old = self.bindings.get(sid)
        self.bindings[sid] = binding
        if old:
            self._release_unused(old)
        return binding

    def start(self, cfg, devices):
        key = cfg.get("device_key")
        index = cfg.get("index", 0)
        device = next((d for d in devices if d.key == key), None)
        if key and device is None:
            device = CameraDevice(index, key, cfg.get("device_location", ""))
        if device is None and cfg.get("device_location"):
            device = next((d for d in devices if d.location == cfg["device_location"]), None)
        if device is None:
            device = next((d for d in devices if d.index == index), None)
        if device is None:
            # The widget stays offline until enumeration finds its port/index.
            device = CameraDevice(index, f"unassigned:{index}", cfg.get("device_location", ""))
            source = VideoSource(dict(cfg), log_event=self.log)
            source.failed = True
            binding = Binding(device, source)
            self.bindings[cfg["id"]] = binding
            return binding
        return self._bind(cfg, device, initial=True)

    def restore_missing(self, cfg):
        devices = list_cameras()
        location = cfg.get("device_location")
        if location:
            device = next((d for d in devices if d.location == location), None)
        else:
            device = next((d for d in devices if d.index == cfg.get("index", 0)), None)
        return self._bind(cfg, device) if device is not None else None

    def select(self, cfg, adding=False):
        devices = list_cameras()
        current = self.bindings.get(cfg["id"])
        if adding:
            used = {b.device.key for b in self.bindings.values()}
            devices = [d for d in devices if d.key not in used]
        elif current:
            # Cycle from the physical device's current enumeration position.
            index = next((d.index for d in devices if d.key == current.device.key),
                         current.device.index)
            devices = [d for d in devices if d.index > index] + [
                d for d in devices if d.index <= index and d.key != current.device.key]
        for device in devices:
            result = self._bind(cfg, device)
            if result is not None:
                return result
        return None

    def remove(self, sid):
        old = self.bindings.pop(sid, None)
        if old:
            self._release_unused(old)

    def close(self):
        for sid in list(self.bindings):
            self.remove(sid)


class CameraWorker:
    """Serial device control. A stalled native open must not hold the dashboard on exit."""
    def __init__(self, pool):
        self._pool = pool
        self._jobs = Queue()
        self._thread = Thread(target=self._run, name="camera-control", daemon=True)
        self._thread.start()

    def submit(self, operation, *args):
        result = Future()
        self._jobs.put((operation, args, result))
        return result

    def _run(self):
        try:
            while (job := self._jobs.get()) is not None:
                operation, args, result = job
                try:
                    result.set_result(operation(*args))
                except Exception as exc:
                    result.set_exception(exc)
        finally:
            self._pool.close()

    def close(self):
        self._jobs.put(None)
        self._thread.join(timeout=2.0)
