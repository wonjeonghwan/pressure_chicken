"""
압력밥솥 타이머 시스템 — 진입점

실행:
    uv run python main.py
    uv run python main.py --config config/store_001.json
    uv run python main.py --source-0 video_a.mp4
"""

import argparse
import json
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pygame

from sources.video_source import VideoSource
from sources.camera_utils import save_config
from sources.camera_pool import CameraPool, CameraWorker
from sources.mf_enum import list_cameras
from core.state_machine import BurnerRegistry
from core.detector import BurnerDetector
from core.frame_processor import FrameProcessor
from core.data_logger import DataLogger
from core.frame_saver import FrameSaver
from ui.ui_display import UIDisplay

DEFAULT_CONFIG = "config/store_config.json"


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[main] config.json 이 없습니다. 기본값으로 생성하고 시작합니다.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        default_cfg = {
            "sources": [{"id": 0, "type": "camera", "index": 0}],
            "burners": [],
            "motion": {},
            "model": {"weights": "models/pot_detector.pt", "confidence": 0.5},
            "ui": {"window_size": [1280, 720], "grid_cols": 2}
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default_cfg, f, indent=2)
        return default_cfg

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_source_overrides(config: dict, overrides: dict[int, str]) -> None:
    sources = config.get("sources", [])
    for sc in sources:
        sid = sc.get("id")
        if sid in overrides:
            sc["type"] = "file"
            sc["path"] = overrides[sid]


def _resolve_target_fps(ui_cfg: dict, n_cams: int) -> float:
    """target_fps: ui.target_fps 명시 > 카메라 수 기반 기본값 (1~2:15, 3~6:10, 7+:8)."""
    explicit = ui_cfg.get("target_fps")
    if explicit:
        return float(explicit)
    if n_cams <= 2:
        return 15.0
    if n_cams <= 6:
        return 10.0
    return 8.0


def run(config: dict, test_frames: int = 0, screenshot_path: str | None = None) -> None:
    sources_cfg  = config["sources"]
    burners_cfg  = config.get("burners", [])
    ui_cfg       = config.get("ui", {})
    model_cfg    = config.get("model", {})

    weights    = model_cfg.get("weights", "models/pot_detector.pt")
    confidence = model_cfg.get("confidence", 0.5)

    target_fps = _resolve_target_fps(ui_cfg, len(sources_cfg))
    _FRAME_INTERVAL = 1.0 / target_fps
    print(f"[main] target_fps={target_fps} (cams={len(sources_cfg)})")

    # 1) VideoSource
    sources = {}
    logger = DataLogger(log_dir=config.get("log_dir", "logs"))
    pool = CameraPool(target_fps, logger.event)
    devices = list_cameras() if any(sc.get("type", "camera") == "camera" for sc in sources_cfg) else []
    missing = []
    for sc in sources_cfg:
        if sc.get("type", "camera") == "camera":
            binding = pool.start(sc, devices)
            sources[sc["id"]] = binding.source
            if not binding.device.key.startswith("unassigned:"):
                sc.update(index=binding.device.index, device_key=binding.device.key,
                          device_location=binding.device.location)
            else:
                missing.append(sc["id"])
        else:
            vs = VideoSource(sc)
            vs.open()
            sc["_skip_frames"] = max(1, round(vs.fps / target_fps))
            sources[sc["id"]] = vs

    registry = BurnerRegistry()
    registry.reconcile(burners_cfg)
    burner_meta = {b["id"]: {"grid_pos": b.get("grid_pos", [0, b["id"] - 1])} for b in burners_cfg}

    # 3) Detector
    detector = BurnerDetector(weights, confidence)

    # 4) Processor
    processor = FrameProcessor(sources, burners_cfg, registry, detector, config)

    # 6-a) FrameSaver — 학습 데이터용 주기 스냅샷 (메인 루프 영향 없음)
    # 2026-07-26: 하루 2회 스냅샷 수집 재활성화 (interval_sec=43200 = 12시간)
    saver_cfg = config.get("frame_saver", {})
    frame_saver: FrameSaver | None = None
    if saver_cfg.get("enabled", True):
        frame_saver = FrameSaver(
            sources=sources,
            log_dir=config.get("log_dir", "logs"),
            interval_sec=int(saver_cfg.get("interval_sec", 43200)),
            jpeg_quality=int(saver_cfg.get("jpeg_quality", 92)),
        )
        frame_saver.start()

    def print_load_diagnostics(proc: FrameProcessor) -> None:
        """카메라별 ROI 합집합 면적 + 화구 수를 콘솔에 출력 — 매장 셋업 진단용."""
        # 각 source의 resize 또는 기본 해상도 추정
        res_by_src: dict[int, tuple[int, int]] = {}
        for sc in config.get("sources", []):
            r = sc.get("resize")
            if r and len(r) == 2:
                res_by_src[sc["id"]] = (int(r[0]), int(r[1]))
            else:
                vs = sources.get(sc["id"])
                if vs:
                    w, h = vs.frame_size
                    if w > 0 and h > 0:
                        res_by_src[sc["id"]] = (w, h)

        # 카메라별 coverage 계산
        for sc in config.get("sources", []):
            sid = sc["id"]
            cov = proc.estimate_roi_coverage(res_by_src.get(sid))
            info = cov.get(sid, {"n_burners": 0, "coverage": None})
            n_b = info["n_burners"]
            c = info["coverage"]
            if n_b == 0:
                print(f"[diag] Cam-{sid}: 화구 미할당")
                continue
            if c is None:
                print(f"[diag] Cam-{sid}: burners={n_b}, 해상도 미상 — 캘리브 후 확인")
                continue
            pct = c * 100
            tag = "✓ 가벼움" if pct < 40 else ("⚠ 적정" if pct < 65 else "⚠⚠ 카메라 추가 검토")
            print(f"[diag] Cam-{sid}: burners={n_b}, ROI 합집합={pct:.1f}%  → {tag}")

    print_load_diagnostics(processor)
    logger.log_camera_info(sources)

    # 6) UI
    display = UIDisplay(
        ui_cfg=ui_cfg,
        registry=registry,
        burner_meta=burner_meta,
        config_data=config,
        config_path=config.get("_path"),
        model_missing=detector.model_missing,
        logger=logger,
    )
    display.init()

    print("[main] 대시보드 시작. Q 로 종료.")

    import time as _time
    _last_detect     = 0.0
    # 감지 주기: ui.detect_fps 명시 시 그 값으로 고정, 없으면 target_fps.
    # 광학흐름 window/trigger·pot_absent_threshold 가 "프레임 수" 단위라 감지 주기가 바뀌면
    # 진동 판정 시간·이탈 판정 시간도 같이 바뀐다 → 부하 최적화로 루프가 빨라져도 기존에
    # 튜닝된 판정 시간이 유지되도록 실측 감지 주기로 고정하는 용도 (2026-09).
    _detect_fps = ui_cfg.get("detect_fps")
    _DETECT_INTERVAL = (1.0 / float(_detect_fps)) if _detect_fps else _FRAME_INTERVAL
    if _detect_fps:
        print(f"[main] detect_fps={_detect_fps} (감지 주기 고정, 캡처는 target_fps={target_fps})")

    current_frames = {}
    frame_count = 0
    running = True
    
    worker = CameraWorker(pool)
    pending = None
    next_restore = 0.0

    def handle_config_reloaded(new_cfg):
        nonlocal processor, burners_cfg
        burners_cfg = new_cfg.get("burners", [])
        registry.reconcile(burners_cfg, display.new_burner_ids)
        display._meta = {b["id"]: {"grid_pos": b.get("grid_pos", [0, b["id"] - 1])}
                         for b in burners_cfg}
        display._checked_burner_ids.intersection_update(display._meta)
        display._checked_burner_ids.difference_update(display.new_burner_ids)
        display._card_rects.clear()
        display._reset_hold.clear()
        display._reset_rects.clear()
        display._start_rects.clear()
        display._prepare_rects.clear()
        if display._selected_id not in display._meta:
            display._selected_id = None
        updated = FrameProcessor(sources, burners_cfg, registry, detector, config)
        updated.retain_tracking(processor, display.new_burner_ids)
        display.new_burner_ids.clear()
        processor = updated
        display._last_processor = processor

    def request_camera(sid=None, adding=False):
        nonlocal pending
        logger.event("camera_add" if adding else "camera_switch", source_id=sid)
        if pending is not None:
            display._show_toast("카메라 연결 처리 중입니다")
            return
        if adding:
            sid = max(sources, default=-1) + 1
            cfg = {"id": sid, "type": "camera", "label": f"Cam-{sid}"}
        else:
            cfg = next((sc for sc in sources_cfg if sc["id"] == sid and
                        sc.get("type", "camera") == "camera"), None)
            if cfg is None:
                display._show_toast("전환할 카메라 영상을 먼저 선택하세요")
                return
        pending = (worker.submit(pool.select, dict(cfg), adding), cfg, "add" if adding else "switch")
        display._show_toast(f"Cam-{sid} 연결 확인 중")

    def finish_camera_request():
        nonlocal pending
        if pending is None or not pending[0].done():
            return
        future, cfg, action = pending
        pending = None
        sid = cfg["id"]
        try:
            binding = future.result()
        except Exception as exc:
            logger.event("camera_switch_error", source_id=sid, error=str(exc))
            display._show_toast("카메라 연결 실패")
            return
        if binding is None:
            if action == "restore":
                return
            logger.event("camera_unavailable", source_id=sid)
            display._show_toast("연결할 다른 카메라가 없습니다")
            return
        dev = binding.device
        sources[sid] = binding.source
        cfg.update(index=dev.index, device_key=dev.key, device_location=dev.location)
        if sid in missing:
            missing.remove(sid)
        if action == "add":
            sources_cfg.append(cfg)
            handle_config_reloaded(config)
        else:
            processor.reset_source(sid)
            current_frames.pop(sid, None)
            display._cam_resize_cache.pop(sid, None)
        saved = save_config(config.get("_path"), config)
        logger.event("camera_bound", saved=saved, source_id=sid, index=dev.index, device_key=dev.key,
                     widgets=[i for i, src in sources.items() if src is binding.source])
        display._show_toast(f"Cam-{sid} → 카메라 {dev.index}" if saved else "카메라 연결됨 · 설정 저장 실패")

    def remove_camera(sid):
        if pending is not None or sid not in sources:
            return False
        if sid in missing:
            missing.remove(sid)
        removed = sources.pop(sid)
        current_frames.pop(sid, None)
        if any(sc["id"] == sid and sc.get("type") == "file" for sc in sources_cfg):
            removed.release()
        else:
            worker.submit(pool.remove, sid)
        sources_cfg[:] = [sc for sc in sources_cfg if sc["id"] != sid]
        config["burners"] = [b for b in config.get("burners", []) if b.get("source_id") != sid]
        save_config(config.get("_path"), config)
        handle_config_reloaded(config)
        return True

    display.on_camera_switch = request_camera
    display.on_config_reloaded = handle_config_reloaded
    display.on_camera_add = lambda: request_camera(adding=True)
    display.on_camera_remove = remove_camera

    try:
        while running:
            now = _time.monotonic()
            
            finish_camera_request()
            for event in pygame.event.get():
                if display.handle_event(event):
                    running = False

            if missing and pending is None and now >= next_restore:
                sid = missing.pop(0)
                missing.append(sid)
                cfg = next(sc for sc in sources_cfg if sc["id"] == sid)
                pending = (worker.submit(pool.restore_missing, dict(cfg)), cfg, "restore")
                next_restore = now + 5.0

            # 매장 감지와 캘리브레이션 미리보기
            # 여기서는 비디오 일시정지 상태가 아니면 프레임 Update
            if not display.video_paused:
                if not display.calibration_mode:
                    if now - _last_detect >= _DETECT_INTERVAL:
                        # 카메라 소스: get_latest() 비블로킹 — 캡처 스레드 버퍼에서 즉시 반환
                        # 파일 소스: read() 동기 — 기존 방식 유지
                        current_frames = processor.read_frames()
                        processor.detect_and_update()
                        logger.update(registry, sources, processor)
                        frame_count += 1
                        if _detect_fps:
                            # 고정 주기 유지 — UI 틱(33ms) 단위로 밀리는 지연을 누적시키지 않음.
                            # 한 주기 이상 밀렸으면(일시적 과부하) 몰아서 따라잡지 않고 현재 기준으로 재시작.
                            _scheduled = _last_detect + _DETECT_INTERVAL
                            _last_detect = _scheduled if now - _scheduled < _DETECT_INTERVAL else now
                        else:
                            _last_detect = now
                else:
                    # 캘리브레이션 모드: 감지 없이 화면만 갱신
                    current_frames = processor.read_frames()

            display.render(frames=current_frames, processor=processor)
            end = _time.monotonic()
            logger.record_ui((end - now) * 1000, display.last_render_ms)

            if test_frames > 0 and frame_count >= test_frames:
                print(f"[main] 테스트 {test_frames}프레임 한도 도달.")
                if screenshot_path:
                    try:
                        pygame.image.save(display._screen, screenshot_path)
                        print(f"[main] 스크린샷 저장: {screenshot_path}")
                    except Exception as e:
                        print(f"[main] 스크린샷 실패: {e}")
                running = False

    except KeyboardInterrupt:
        pass
    finally:
        if frame_saver:
            frame_saver.stop()
        worker.close()
        for sc in sources_cfg:
            if sc.get("type") == "file":
                sources[sc["id"]].release()
        logger.close()
        display.quit()
        print("[main] 종료.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default=DEFAULT_CONFIG)
    parser.add_argument("--source-0",  dest="source_0", default=None)
    parser.add_argument("--source-1",  dest="source_1", default=None)
    parser.add_argument("--test",      type=int, default=0)
    parser.add_argument("--screenshot", default=None, help="--test N과 함께 사용. N프레임 후 스크린샷 저장.")
    parser.add_argument("--headless",  action="store_true", help="SDL_VIDEODRIVER=dummy 강제 (GUI 없이 실행)")
    args = parser.parse_args()

    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    config = load_config(args.config)
    config["_path"] = args.config

    overrides = {}
    if args.source_0: overrides[0] = args.source_0
    if args.source_1: overrides[1] = args.source_1
    if overrides:
        apply_source_overrides(config, overrides)

    run(config, test_frames=args.test, screenshot_path=args.screenshot)


if __name__ == "__main__":
    main()
