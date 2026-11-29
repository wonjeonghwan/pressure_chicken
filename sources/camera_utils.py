import json
import os
import tempfile
import sys
import cv2
from sources.video_source import VideoSource


def save_config(path: str | None, config: dict) -> bool:
    if path is None:
        return True
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=os.path.dirname(os.path.abspath(path))) as f:
            temp_path = f.name
            json.dump({k: v for k, v in config.items() if k != "_path"},
                      f, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
        return True
    except (OSError, ValueError, TypeError) as err:
        print(f"[camera_utils] 설정 저장 실패: {err}")
        return False
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def _probe_index(index: int) -> bool:
    """존재 여부만 빠르게 확인하는 프로브 (DSHOW 사용).

    실사용 캡처는 MSMF(HW_ACCELERATION=NONE)로 여는데, 없는 index를 MSMF로 열어보면
    실패까지 훨씬 오래 걸려(수 초) switch_camera가 여러 index를 순회할 때 화면이
    멎은 것처럼 보인다. DSHOW는 없는 index에 대해 훨씬 빨리 실패하므로, 존재 여부
    확인은 DSHOW로 가볍게 하고 실제로 쓸 index만 open_camera()로 MSMF 정식 오픈한다.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    ok = cap.isOpened()
    cap.release()
    return ok


def open_camera(index: int) -> VideoSource | None:
    """지정 MSMF index로 카메라를 열고 프레임까지 확인. 실패 시 None."""
    cfg = {"type": "camera", "index": index}
    vs = VideoSource(cfg)
    vs.open()
    if vs.failed:
        return None
    ret, _ = vs.read()
    if not ret:
        vs.release()
        return None
    return vs


def find_unused_index(used_indices: set[int], max_try: int = 10) -> tuple[int, VideoSource] | None:
    """
    used_indices에 없는 MSMF index 중 실제로 프레임이 나오는 첫 번째를 반환.
    성공 시 (index, VideoSource) 반환; 없으면 None.
    """
    for candidate in range(max_try):
        if candidate in used_indices:
            continue
        vs = open_camera(candidate)
        if vs is not None:
            return candidate, vs
    return None


def switch_camera(
    sources: dict,
    source_id: int,
    current_index: int,
    config: dict | None = None,
    config_path: str | None = None,
    max_try: int = 10,
) -> int:
    """
    C 키로 카메라를 다음 사용 가능한 index로 전환.
    성공 시 새 index 반환; 실패 시 current_index 유지.

    다른 source가 이미 쓰는 index라도 건너뛰지 않고 그대로 열어서 보여준다 —
    카메라 재연결로 MSMF index가 재배열되면 config가 기억하는 "누가 어느 index를
    쓰는지"가 실제와 어긋날 수 있어서, 그 판단을 사람이 화면으로 직접 확인하게
    한다 (같은 물리 카메라를 두 source가 잠깐 동시에 띄우는 상태가 될 수 있음 —
    확인 후 반대편 source도 필요하면 수동으로 다시 전환).

    참고: 이 함수는 수동 '카메라 전환(C)' 버튼 전용.
          자동 카메라 추가는 main.py add_camera() 참조.
    """
    print(f"[camera_utils] 카메라 전환 시도 (현재 index={current_index})")
    for i in range(1, max_try + 1):
        next_index = (current_index + i) % max_try
        if not _probe_index(next_index):
            continue
        vs = open_camera(next_index)
        if vs is None:
            continue

        old_vs = sources.get(source_id)
        if old_vs:
            old_vs.release()
        sources[source_id] = vs

        if config is not None and config_path is not None:
            for sc in config.get("sources", []):
                if sc.get("id") == source_id:
                    sc["index"] = next_index
            save_config(config_path, config)

        print(f"[camera_utils] 전환 완료: {current_index} → {next_index}")
        return next_index

    print(f"[camera_utils] 전환 실패. 현재 index 유지: {current_index}")
    return current_index
