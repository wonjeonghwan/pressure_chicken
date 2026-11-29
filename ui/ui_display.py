"""
pygame 타이머 UI — 통합 대시보드
브랜드 컬러: 길가옆에 누룽지 삼계탕 (Yellow / Black / White)
단일 윈도우 지원, In-App 캘리브레이션 지원.
"""

from __future__ import annotations

from functools import lru_cache
import time
import os
import cv2
import numpy as np
import pygame

from ui.dashboard_audio import DashboardAudio, VOLUME_GROUPS
from sources.camera_utils import save_config
from core.roi import reference_size, same_aspect, scale_roi
from core.state_machine import BurnerRegistry, BurnerState, _STEAMING

# ── 브랜드 및 테마 색상 ───────────────────────────────────────────
_C_BRAND       = (255, 192, 0)     # 길가옆에 메인 옐로우
_C_BRAND_HOVER = (255, 210, 50)
_C_BG          = (20,  20,  20)    # 전체 배경 (진한 흑색)
_C_PANEL       = (35,  35,  35)    # 패널 배경
_C_TEXT_LIGHT  = (240, 240, 240)   # 기본 텍스트 백색
_C_TEXT_DARK   = (20,  20,  20)    # 검정 텍스트 (옐로우 위)
_C_SELECTED    = (255, 192, 0)     # 선택 테두리
_C_CARD_BG     = (45,  45,  45)
_C_CARD_BORDER = (60,  60,  60)

_C_WARNING_BG  = (180, 40,  40)
_C_SUCCESS     = (40, 180, 60)
_C_CONNECTED   = (40, 200, 80)   # 연결 상태 LED — 초록
_C_NO_FRAME    = (220, 170, 30)  # 연결됐으나 프레임 없음 — 주황
_C_FAILED      = (200, 60, 60)   # 열기 실패 — 빨강

_PAD = 8
_RESET_HOLD_S  = 1.0
_CELL_GAP      = 4               # 그리드 셀 간 여백
_HALF_CELL_ASPECT = 0.7           # half_cell_h = half_cell_w * 이 값
_DEFAULT_CAM_SIZE = [8, 7]        # 카메라 박스 기본 크기 (half-cell rows, cols)

_BURNER_COLORS = {
    BurnerState.EMPTY: (42, 42, 48),
    BurnerState.POT_IDLE: (225, 165, 10),
    BurnerState.POT_STEAMING_FIRST: (40, 167, 69),
    BurnerState.DONE_FIRST: (253, 126, 20),
    BurnerState.WAIT_SECOND: (52, 144, 222),
    BurnerState.POT_STEAMING_SECOND: (25, 110, 25),
    BurnerState.DONE_SECOND: (220, 53, 69),
}


def _number_badge(font, bid, color, checked, compact):
    white = (255, 255, 255)
    digits = font.render(str(bid), True, white if checked else color)
    ink = digits.get_bounding_rect()
    pad_x, pad_y = (4, 2) if compact else (7, 3)
    badge = pygame.Surface((ink.w + 2 * pad_x, ink.h + 2 * pad_y), pygame.SRCALPHA)
    bounds = badge.get_rect()
    if checked or compact:
        pygame.draw.rect(badge, _C_PANEL if checked else _C_BRAND, bounds, border_radius=6)
    if checked:
        pygame.draw.rect(badge, white, bounds, width=1 if compact else 2, border_radius=6)
    badge.blit(digits, (pad_x, pad_y), ink)
    return badge


class UIDisplay:
    """단일 통합 Pygame 대시보드"""

    def __init__(
        self,
        ui_cfg: dict,
        registry: BurnerRegistry,
        burner_meta: dict,
        config_data: dict,
        config_path: str,
        model_missing: bool = True,
        logger=None,
    ):
        self._cfg          = ui_cfg
        self._registry     = registry
        self._meta         = burner_meta
        self.config_data   = config_data
        self.config_path   = config_path
        self._model_missing = model_missing
        self._logger       = logger

        self._screen: pygame.Surface | None = None
        self._clock:  pygame.time.Clock | None = None
        self._fonts:  dict | None = None

        self._selected_id: int | None = None
        self._checked_burner_ids: set[int] = set()
        self._selected_camera_id: int | None = None  # 선택된 카메라 source_id
        self._reset_hold:  dict[int, float] = {}

        self._card_rects:  dict[int, pygame.Rect] = {}
        self._prepare_rects = {}
        self._cam_switch_rect = None
        self.new_burner_ids = set()
        self._original_calib_burners = []
        self._reset_rects: dict[int, pygame.Rect] = {}
        self._start_rects: dict[int, pygame.Rect] = {}

        # 개발자 모드 — 화구별 단독 rms_threshold 조정 삼각형 (dev_mode에서만 채워짐)
        self._rms_up_rects:     dict[int, pygame.Rect] = {}
        self._rms_down_rects:   dict[int, pygame.Rect] = {}
        self._last_processor = None  # render()에서 매 프레임 갱신 — 이벤트 핸들러에서 참조용

        # UI 상태
        self.show_mask = True
        self.video_paused = False
        self.dev_mode = False

        # 영상 오버레이 상태 — 다카메라 그리드용
        # source_id → {"rect": pygame.Rect, "scale": float, "frame_size": (w, h)}
        self._cam_cells: dict[int, dict] = {}
        # source_id → (원본 frame 객체, (w,h), 축소 이미지) — 같은 프레임 반복 렌더 시 resize 생략
        self._cam_resize_cache: dict[int, tuple] = {}
        # 단일 카메라 호환용 (마지막으로 렌더링된 셀)
        self._cam_rect = pygame.Rect(0, 0, 0, 0)
        self._cam_scale = 1.0
        # 캘리브레이션 시 마지막으로 드래그가 시작된 source_id
        self._calib_active_source: int | None = None

        # 캘리브레이션 (설정) 모드
        self.calibration_mode = False
        self._calib_drag_start = None
        self._calib_drag_end = None
        self._calib_dragging = False
        self._calib_burners = []
        self._calib_selected_idx: int | None = None  # 선택된 화구 인덱스
        self._calib_op: str | None = None            # 'new' | 'move' | 'resize'
        self._calib_resize_dir: str | None = None    # 'nw'|'n'|'ne'|'e'|'se'|'s'|'sw'|'w'
        self._calib_op_origin: list | None = None    # 드래그 시작 시점 roi [x,y,w,h]
        self._calib_op_start: tuple | None = None    # 드래그 시작 시점 video pos (vx, vy)
        self._calib_cross_target: tuple[int, int, int] | None = None  # 'move' 중 다른 카메라 위 (src_id, vx, vy)

        # 통합 캔버스 배치 모드 — 카메라 박스 + 화구 카드를 반칸(half-cell) 단위 그리드에 자유 배치
        self.layout_mode = False
        self._layout_cols: int = int(self._cfg.get("layout_cols", 16))  # 반칸 단위 전체 열 수
        self._layout_positions: dict[int, list[int]] = {}         # bid → [row, col] (화구 작업본)
        self._layout_camera_positions: dict[int, list[int]] = {}  # source_id → [row, col] (카메라 작업본)
        self._layout_camera_sizes: dict[int, list[int]] = {}      # source_id → [rows, cols] (카메라 크기 작업본)
        self._layout_drag_kind: str | None = None   # 'burner' | 'camera' | 'resize'
        self._layout_drag_id: int | None = None
        self._layout_drag_pos: tuple[int, int] = (0, 0)
        self._layout_drag_offset: tuple[int, int] = (0, 0)  # 클릭 지점 - 오브젝트 좌측상단 (그랩 오프셋)
        self._layout_btn_rect: pygame.Rect | None = None
        self._cam_box_rects: dict[int, pygame.Rect] = {}       # source_id → 카메라 박스 전체 rect (드래그용)
        self._cam_resize_handles: dict[int, pygame.Rect] = {}  # source_id → 리사이즈 핸들 rect (배치모드)

        # 캔버스(영상+카드 통합 영역) 좌표계 — 매 렌더마다 갱신
        self._canvas_origin: tuple[int, int] = (0, 0)
        self._half_cell_w: int = 0
        self._half_cell_h: int = 0
        self._layout_rows: int = 1  # 보이는 캔버스 영역의 반칸 행 수 (매 프레임 갱신)

        # 외부 콜백
        self.on_camera_switch = None
        self.on_config_reloaded = None
        self.on_camera_add = None       # 콜백() → 새 source dict 추가 후 reload 트리거 / None 반환 시 실패
        self.on_camera_remove = None    # 콜백(source_id) → 제거 후 reload

        # 카메라 +/- 버튼 hitbox
        self._cam_add_rect: pygame.Rect | None = None
        self._cam_remove_rect: pygame.Rect | None = None
        self._toast_msg: str | None = None
        self._toast_until: float = 0.0

        # 신규 추가 상태 변수 (소리 및 트래킹)
        self.audio = DashboardAudio(config_data.get("audio_volumes"))
        self._sound_rect = self._volume_button = None
        self._volume_open = False
        self._volume_drag = None
        self._volume_panel = pygame.Rect(0, 0, 390, 190)
        self._volume_close = pygame.Rect(0, 0, 48, 26)
        self._volume_tracks = {}
        self._volume_samples = {}
        self._saved_volumes = self.audio.volumes.copy()
        self._prev_remaining: dict[int, float] = {}
        self._prev_states: dict[int, BurnerState] = {}
        self._camera_keys = {}
        self._cam_offline_since = {}
        self._cam_alerted = set()
        self._cam_recovery_since = {}
        self._sorted_burners_cache = []

        # 카메라 박스 표시 토글 (V) — 끄면 카메라 없이 화구 카드만
        self._video_hidden: bool = False
        # 카메라 풀뷰(단독 확대) — 영상 더블클릭으로 토글
        self._focus_camera_id: int | None = None
        self._last_click_src: int | None = None
        self._last_click_time: float = 0.0

    def init(self) -> None:
        pygame.init()
        # Responsive 기본 1280x720
        w, h = self._cfg.get("window_size", [1280, 720])
        w = max(w, 1024)
        h = max(h, 600)
        self._screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        pygame.display.set_caption("길가옆에 압력밥솥 타이머 시스템")
        self._clock = pygame.time.Clock()
        self._fonts = _load_fonts()
        self._number_badge = lru_cache(maxsize=256)(_number_badge)
        self._button_label = lru_cache(maxsize=32)(self._fonts["btn"].render)
        self._font_path = _resolve_font_path()
        self._font_cache: dict[int, pygame.font.Font] = {}

        self.audio.init()

        # Config에 화구가 없으면 자동 캘리브레이션 진입
        if not self.config_data.get("burners", []):
            self.start_calibration()

    def quit(self) -> None:
        self._finish_volume_drag()
        pygame.quit()

    def start_calibration(self):
        self.calibration_mode = True
        self._calib_burners = [dict(b) for b in self.config_data.get("burners", [])]
        self._original_calib_burners = list(self._calib_burners)
        self._calib_drag_start = None
        self._calib_drag_end = None
        self._calib_dragging = False
        self._calib_selected_idx = None
        self._calib_op = None
        self._calib_resize_dir = None
        self._calib_op_origin = None
        self._calib_op_start = None
        self._calib_cross_target = None
        self._selected_id = None
        self._selected_camera_id = None  # 캘리브 진입 시 카메라 선택 해제
        print("[UI] 캘리브레이션 가이드 모드 시작")

    def _renumber_calib(self) -> None:
        """저장 정책: 카메라별로 화구를 묶되, 카메라 묶음 순서는 리스트에 처음 등장한 순서를
        그대로 유지 (같은 카메라 안에서는 기존 list 위치 = 그린/정렬 순서 유지).

        주의: 예전엔 화면 배치(layout_pos, row/col) 기준으로 정렬했었다 — 그런데 배치 모드(L)에서
        카메라 위치를 옮기기만 해도 전체 화구 번호가 재배정되어 버리는 부작용이 있었음
        (예: 1번 카메라에 1~5번을 그려놨는데, 카메라를 화면상 다른 자리로 옮긴 뒤 F모드에서
        아무 화구나 하나만 옮기고 저장해도 1~5번이 엉뚱한 카메라로 넘어가 버림). 화면 위치는
        배치 모드에서 언제든 바뀔 수 있는 값이라 정렬 기준으로 쓰기엔 불안정함. 대신 카메라
        묶음 순서를 "화구 리스트에 이미 존재하던 순서"로 고정하면, 배치 모드에서 카메라를
        옮기는 것만으로는 번호가 절대 바뀌지 않는다. 신규 카메라의 첫 화구는 그릴 때 리스트
        맨 뒤에 추가되므로 자연히 새 그룹으로 이어붙는다.

        번호 재부여 정책: 기존에 이미 번호(id)가 있는 화구는 절대 건드리지 않는다 — 화구를
        지웠다가(또는 카메라를 뽑았다가) 다시 그려도 남아있는 다른 화구들의 번호가 밀리지
        않도록 하기 위함(카드 위치는 번호에 귀속되므로, 번호가 안 밀려야 [[_burner_grid_pos]]로
        기억해둔 위치도 계속 맞게 적용된다). 새로 그려서 아직 id가 없는(None) 화구만 가장 작은
        빈 번호를 채워 넣는다 — 그 결과 번호에 구멍(1,2,5,6처럼)이 생길 수 있지만, 지워진
        카메라를 재연결해 같은 개수/순서로 다시 그리면 예전 빈 번호를 그대로 재사용하게 되어
        해당 번호에 저장된 카드 위치를 자동으로 되찾는다.

        선택된 화구 인덱스도 재정렬 후 동일 화구를 가리키도록 갱신.
        """
        selected_obj = (
            self._calib_burners[self._calib_selected_idx]
            if self._calib_selected_idx is not None and self._calib_selected_idx < len(self._calib_burners)
            else None
        )

        # source_id별로 묶되, 그룹 순서는 리스트에 처음 등장한 순서 그대로 (화면 배치와 무관)
        group_order: list[int] = []
        groups: dict[int, list[dict]] = {}
        for b in self._calib_burners:
            sid = b.get("source_id", 0)
            if sid not in groups:
                groups[sid] = []
                group_order.append(sid)
            groups[sid].append(b)
        self._calib_burners = [b for sid in group_order for b in groups[sid]]

        # 아직 번호가 없는(None) 화구에만 가장 작은 빈 번호를 채움 — 기존 번호는 그대로 유지
        used_ids = {b["id"] for b in self._calib_burners if b.get("id") is not None}
        next_candidate = 1
        for b in self._calib_burners:
            if b.get("id") is None:
                while next_candidate in used_ids:
                    next_candidate += 1
                b["id"] = next_candidate
                used_ids.add(next_candidate)

        # 선택 인덱스 재바인딩
        if selected_obj is not None:
            try:
                self._calib_selected_idx = self._calib_burners.index(selected_obj)
            except ValueError:
                self._calib_selected_idx = None

    def _move_selected_within_camera(self, direction: int) -> bool:
        """선택된 화구를 같은 카메라 안에서 한 칸 이동. direction=-1=앞, +1=뒤. 성공 시 True.

        번호(id)는 이제 _renumber_calib에서 자동으로 밀리지 않으므로(구멍 허용 정책), 이 조작은
        위치와 함께 두 화구의 id 값을 직접 맞바꿔 "번호 순서를 바꾼다"는 원래 의도를 유지한다
        — 사용자가 [ / ] 키로 명시적으로 요청한 경우에만 번호가 바뀐다.
        """
        if self._calib_selected_idx is None:
            return False
        n = len(self._calib_burners)
        if not (0 <= self._calib_selected_idx < n):
            return False
        cur_idx = self._calib_selected_idx
        cur = self._calib_burners[cur_idx]
        sid = cur.get("source_id", 0)

        # 이동 대상 인덱스 — 같은 source_id 안의 인접 항목
        step = 1 if direction > 0 else -1
        target_idx = cur_idx + step
        while 0 <= target_idx < n:
            other = self._calib_burners[target_idx]
            if other.get("source_id", 0) == sid:
                # 두 항목의 위치와 번호(id)를 함께 맞바꿈
                cur["id"], other["id"] = other["id"], cur["id"]
                self._calib_burners[cur_idx], self._calib_burners[target_idx] = other, cur
                self._calib_selected_idx = target_idx
                self._renumber_calib()
                return True
            # 다른 카메라 만나면 더 못 감
            if self._calib_burners[target_idx].get("source_id", 0) != sid:
                break
            target_idx += step
        return False

    # ── 통합 캔버스 배치 모드 (카메라 박스 + 화구 카드, 반칸 단위) ──────────
    # 화구 카드 = 2×2 반칸 고정 크기. 카메라 박스 = source별 layout_size (반칸 단위).
    def _max_grid_rows(self) -> int:
        """config 기준 콘텐츠 최대 row 범위 (반칸 단위). _half_cell_h 계산에 사용."""
        max_row = 0
        for sc in self.config_data.get("sources", []):
            r, _ = self._camera_layout_pos(sc["id"])
            rows, _ = self._camera_layout_size(sc["id"])
            max_row = max(max_row, r + rows)
        for b in self.config_data.get("burners", []):
            r, _ = self._burner_grid_pos(b["id"])
            max_row = max(max_row, r + 2)
        return max(max_row, 10)  # 최소 10행 보장

    def _default_grid_pos(self, bid: int) -> list[int]:
        """grid_pos 미지정 화구의 기본 위치 — 등장 순서로 2반칸씩 가로로 배치."""
        burners = self.config_data.get("burners", [])
        idx = next((i for i, b in enumerate(burners) if b["id"] == bid), 0)
        cols_per_row = max(1, self._layout_cols // 2)
        row_group = idx // cols_per_row
        idx_in_row = idx % cols_per_row
        return [row_group * 2, idx_in_row * 2]

    def _burner_grid_pos(self, bid: int) -> list[int]:
        """카드 위치는 화구 번호(id)에 영구적으로 귀속된 card_positions에서 우선 조회한다.

        burners 리스트의 화구 항목 자체는 카메라 제거/ROI 재캘리브레이션 때마다 통째로
        지워졌다 다시 생기지만(그 번호가 나중에 재사용될 수도, 안 될 수도 있음),
        card_positions는 배치(L) 모드에서만 기록되고 그 외엔 절대 지워지지 않으므로,
        같은 번호가 사라졌다 다시 생겨도(예: 카메라 재연결 후 재캘리브레이션) 배치 모드로
        한 번 잡아둔 위치를 그대로 유지한다.
        """
        pos = self.config_data.get("card_positions", {}).get(str(bid))
        if pos is not None:
            r, c = pos
            return [int(r), int(c)]
        cfg = next((b for b in self.config_data.get("burners", []) if b["id"] == bid), None)
        if cfg and "grid_pos" in cfg:
            r, c = cfg["grid_pos"]
            return [int(r), int(c)]
        return self._default_grid_pos(bid)

    def _camera_layout_size(self, src_id: int) -> list[int]:
        sc = next((s for s in self.config_data.get("sources", []) if s["id"] == src_id), None)
        if sc and "layout_size" in sc:
            r, c = sc["layout_size"]
            return [int(r), int(c)]
        return list(_DEFAULT_CAM_SIZE)

    def _default_camera_pos(self, src_id: int) -> list[int]:
        """layout_pos 미지정 카메라 기본 위치 — 화구 영역 아래쪽부터, 그리드 폭(layout_cols)을
        넘기지 않도록 줄바꿈하며 배치."""
        sources = self.config_data.get("sources", [])
        idx = next((i for i, s in enumerate(sources) if s["id"] == src_id), 0)
        cam_h, cam_w = _DEFAULT_CAM_SIZE
        base_row = 8  # 화구 기본 배치 영역(약 4줄) 아래 여유
        cols_per_row = max(1, self._layout_cols // cam_w)
        row_group = idx // cols_per_row
        idx_in_row = idx % cols_per_row
        return [base_row + row_group * cam_h, idx_in_row * cam_w]

    def _camera_layout_pos(self, src_id: int) -> list[int]:
        sc = next((s for s in self.config_data.get("sources", []) if s["id"] == src_id), None)
        if sc and "layout_pos" in sc:
            r, c = sc["layout_pos"]
            return [int(r), int(c)]
        return self._default_camera_pos(src_id)

    def start_layout_mode(self) -> None:
        self.layout_mode = True
        self._layout_positions = {
            bsm.burner_id: self._burner_grid_pos(bsm.burner_id)
            for bsm in self._registry.all()
        }
        self._layout_camera_positions = {
            sc["id"]: self._camera_layout_pos(sc["id"])
            for sc in self.config_data.get("sources", [])
        }
        self._layout_camera_sizes = {
            sc["id"]: self._camera_layout_size(sc["id"])
            for sc in self.config_data.get("sources", [])
        }
        self._layout_drag_kind = None
        self._layout_drag_id = None
        self._selected_id = None
        print("[UI] 배치 모드 시작")

    def cancel_layout_mode(self) -> None:
        self.layout_mode = False
        self._layout_drag_kind = None
        self._layout_drag_id = None

    def save_layout(self) -> None:
        self.layout_mode = False
        self._layout_drag_kind = None
        self._layout_drag_id = None
        card_positions = self.config_data.setdefault("card_positions", {})
        for b in self.config_data.get("burners", []):
            pos = self._layout_positions.get(b["id"])
            if pos is not None:
                b["grid_pos"] = [int(pos[0]), int(pos[1])]
                card_positions[str(b["id"])] = [int(pos[0]), int(pos[1])]
        for sc in self.config_data.get("sources", []):
            pos = self._layout_camera_positions.get(sc["id"])
            if pos is not None:
                sc["layout_pos"] = [int(pos[0]), int(pos[1])]
            size = self._layout_camera_sizes.get(sc["id"])
            if size is not None:
                sc["layout_size"] = [int(size[0]), int(size[1])]
        if not save_config(self.config_path, self.config_data):
            self._show_toast("설정을 저장할 수 없습니다")
        print("[UI] 배치 저장 완료")
        if getattr(self, "on_config_reloaded", None):
            self.on_config_reloaded(self.config_data)

    def _layout_cell_at(
        self, pos: tuple[int, int], size: tuple[int, int] = (1, 1),
    ) -> tuple[int, int] | None:
        """픽셀 좌표(좌측상단 기준 앵커) → (row, col) 반칸 그리드 좌표. 캔버스 원점/반칸크기 기준.

        size=(rows, cols): 배치할 오브젝트의 반칸 크기. 오브젝트가 그리드 밖으로
        삐져나가 화면 밖에서 찾을 수 없게 되는 일을 막기 위해, 우측/하단 경계 안에
        들어오도록 좌표를 함께 clamp한다.
        """
        if self._half_cell_w <= 0 or self._half_cell_h <= 0:
            return None
        size_rows, size_cols = size
        gx, gy = self._canvas_origin
        rel_x = max(0, pos[0] - gx)
        rel_y = max(0, pos[1] - gy)
        col = int(rel_x // self._half_cell_w)
        row = int(rel_y // self._half_cell_h)
        max_col = max(0, self._layout_cols - size_cols)
        max_row = max(0, self._layout_rows - size_rows)
        col = max(0, min(max_col, col))
        row = max(0, min(max_row, row))
        return (row, col)

    def _layout_drag_anchor(self) -> tuple[int, int]:
        """드래그 중인 오브젝트의 좌측상단 앵커 픽셀 좌표 (그랩 오프셋 보정, 비스냅)."""
        ox, oy = self._layout_drag_offset
        return (self._layout_drag_pos[0] - ox, self._layout_drag_pos[1] - oy)

    def _layout_resize_dims(self, src_id: int, drag_pos: tuple[int, int]) -> list[int]:
        """카메라 박스 좌측상단 기준으로 drag_pos까지의 거리를 반칸 단위 (rows, cols)로 환산. 최소 2x2."""
        if self._half_cell_w <= 0 or self._half_cell_h <= 0:
            return list(self._camera_layout_size(src_id))
        gx, gy = self._canvas_origin
        row, col = self._layout_camera_positions.get(src_id, self._camera_layout_pos(src_id))
        ox = gx + col * self._half_cell_w
        oy = gy + row * self._half_cell_h
        max_cols = max(2, self._layout_cols - col)
        max_rows = max(2, self._layout_rows - row)
        cols = max(2, min(max_cols, round((drag_pos[0] - ox) / self._half_cell_w)))
        rows = max(2, min(max_rows, round((drag_pos[1] - oy) / self._half_cell_h)))
        return [rows, cols]

    def _show_toast(self, msg: str, duration_s: float = 2.5) -> None:
        self._toast_msg = msg
        self._toast_until = time.monotonic() + duration_s

    def _persist_config_data(self) -> None:
        """현재 메모리상의 config_data를 그대로 디스크에 반영 (개발자 모드의 화구별 rms_threshold 설정 등 즉시 저장)."""
        if not save_config(self.config_path, self.config_data):
            self._show_toast("설정을 저장할 수 없습니다")

    def save_calibration(self):
        self._cancel_lost_drag()
        self._renumber_calib()
        if not save_config(self.config_path, dict(self.config_data, burners=self._calib_burners)):
            self._show_toast("화구 설정 저장 실패 · 편집 내용을 유지합니다")
            return
        self.calibration_mode = False
        self.new_burner_ids = {b["id"] for b in self._calib_burners
                               if not any(b is original for original in self._original_calib_burners)}
        self.config_data["burners"] = self._calib_burners
        print(f"[UI] 캘리브레이션 저장 완료 ({len(self._calib_burners)}개 화구)")
        
        # 콜백이 있다면 즉시 반영
        if getattr(self, "on_config_reloaded", None):
            self.on_config_reloaded(self.config_data)
        else:
            print("[UI] 변경된 설정은 다음 실행 혹은 내부 레지스트리 재등록 후 적용됩니다.")

    # ── Pygame Event Handling ────────────────────────────────────────────────
    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.QUIT:
            self._finish_volume_drag()
            return True
        if event.type == pygame.WINDOWFOCUSLOST and self._volume_open:
            self._finish_volume_drag()

        if event.type == pygame.VIDEORESIZE:
            self._finish_volume_drag()
            w, h = max(event.w, 900), max(event.h, 600)
            self._screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
            return False

        if event.type == pygame.KEYDOWN:
            return self._on_keydown(event)

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._on_mouse_down(event.pos)

        if event.type == pygame.MOUSEMOTION:
            self._on_mouse_move(event.pos)

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._on_mouse_up(event.pos)

        return False

    def _on_keydown(self, event: pygame.event.Event) -> bool:
        key = event.key
        
        # 공통 단축키
        if key == pygame.K_q:
            self._finish_volume_drag()
            return True # 종료
        if key == pygame.K_n:
            self._toggle_mute()
            return False
        if self._volume_open:
            if key == pygame.K_ESCAPE:
                self._close_volume_panel()
            return False
            
        if key == pygame.K_SPACE:
            self.video_paused = not self.video_paused
            return False

        if self.calibration_mode:
            # 편집 도중 신호가 끊긴 소스도 키보드로 수정할 수 없게 한다.
            edit_idx = -1 if key == pygame.K_z else self._calib_selected_idx
            if key in (pygame.K_z, pygame.K_DELETE, pygame.K_BACKSPACE,
                       pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET) and self._calib_burners:
                if edit_idx is not None and not self._can_edit(self._calib_burners[edit_idx]["source_id"]):
                    return False
            # 캘리브레이션 전용 키
            if key == pygame.K_RETURN or key == pygame.K_KP_ENTER:
                self.save_calibration()
            elif key == pygame.K_ESCAPE:
                self.calibration_mode = False  # 원복
                self._calib_selected_idx = None
            elif key == pygame.K_z:
                if self._calib_burners:
                    self._calib_burners.pop()
                    self._renumber_calib()
                    self._calib_selected_idx = None
            elif key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                if self._calib_selected_idx is not None and 0 <= self._calib_selected_idx < len(self._calib_burners):
                    self._calib_burners.pop(self._calib_selected_idx)
                    self._renumber_calib()
                    self._calib_selected_idx = None
            elif key == pygame.K_LEFTBRACKET:
                # 선택된 화구를 같은 카메라 안에서 한 칸 앞으로 (ID ↓)
                self._move_selected_within_camera(-1)
            elif key == pygame.K_RIGHTBRACKET:
                # 선택된 화구를 같은 카메라 안에서 한 칸 뒤로 (ID ↑)
                self._move_selected_within_camera(+1)
            return False

        if self.layout_mode:
            # 배치 모드 전용 키
            if key == pygame.K_RETURN or key == pygame.K_KP_ENTER:
                self.save_layout()
            elif key == pygame.K_ESCAPE:
                self.cancel_layout_mode()
            return False

        # 일반 운용 단축키
        if key == pygame.K_m:
            self.show_mask = not self.show_mask
        elif key == pygame.K_c:
            if self.on_camera_switch:
                self.on_camera_switch(self._selected_camera_id)
        elif key == pygame.K_ESCAPE:
            self._selected_id = None
            self._selected_camera_id = None
            self._focus_camera_id = None
        elif key == pygame.K_f:
            self.start_calibration()
        elif key == pygame.K_l:
            self.start_layout_mode()
        elif key == pygame.K_d:
            self.dev_mode = not self.dev_mode
        elif key == pygame.K_v:
            self._video_hidden = not self._video_hidden
            self._show_toast("영상 숨김 (카드만 보기)" if self._video_hidden else "영상 표시")

        # 화구 선택
        num_map = {
            pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3,
            pygame.K_4: 4, pygame.K_5: 5, pygame.K_6: 6,
            pygame.K_7: 7, pygame.K_8: 8, pygame.K_9: 9,
            pygame.K_0: 10,
        }
        if key in num_map:
            bid = num_map[key]
            try:
                self._registry.get(bid)
                self._selected_id = bid
            except KeyError:
                pass

        if self._selected_id is not None:
            bsm = self._registry.get(self._selected_id)
            if key == pygame.K_r:
                if self._logger:
                    self._logger.log_manual_action(self._selected_id, "reset", bsm.state.name)
                bsm.manual_reset()
            elif key == pygame.K_s:
                if self._logger:
                    self._logger.log_manual_action(self._selected_id, "start", bsm.state.name)
                bsm.manual_start()

        return False

    # ── Mouse Handling ───────────────────────────────────────────────────────
    def _can_edit(self, sid):
        cell = self._cam_cells.get(sid, {})
        return cell.get("editable", False) and (
            self._last_processor is None or self._last_processor.source_stable(sid))

    def _cancel_lost_drag(self):
        if self._calib_op is None or self._can_edit(self._calib_active_source):
            return
        if self._calib_op_origin is not None and self._calib_selected_idx is not None:
            self._calib_burners[self._calib_selected_idx]["roi"] = self._calib_op_origin
        self._calib_op = self._calib_active_source = self._calib_cross_target = None
        self._calib_drag_start = self._calib_drag_end = None
        self._calib_dragging = False

    def _to_video_pos(self, pos: tuple[int, int]) -> tuple[int, int, int] | None:
        """Pygame 좌표 → (source_id, vx, vy). 어느 카메라 셀에도 안 걸리면 None."""
        for src_id, cell in self._cam_cells.items():
            rect = cell["rect"]
            if self.calibration_mode and not self._can_edit(src_id):
                continue
            if rect.collidepoint(pos):
                scale = cell["scale"]
                vx = (pos[0] - rect.x) / scale
                vy = (pos[1] - rect.y) / scale
                return (src_id, int(vx), int(vy))
        return None

    def _on_mouse_down(self, pos: tuple[int, int]) -> None:
        if self._volume_open:
            self._volume_click(pos)
            return
        if self._volume_button and self._volume_button.collidepoint(pos):
            self._reset_hold.clear()
            self._volume_open = True
            self._layout_volume_panel()
            return
        if self._sound_rect and self._sound_rect.collidepoint(pos):
            self._toggle_mute()
            return
        if self.layout_mode:
            # 리사이즈 핸들 우선 확인 (카메라 박스 모서리)
            for src_id, rect in self._cam_resize_handles.items():
                if rect.collidepoint(pos):
                    self._layout_drag_kind = 'resize'
                    self._layout_drag_id = src_id
                    self._layout_drag_pos = pos
                    self._layout_drag_offset = (0, 0)
                    return
            for bid, rect in self._card_rects.items():
                if rect.collidepoint(pos):
                    self._layout_drag_kind = 'burner'
                    self._layout_drag_id = bid
                    self._layout_drag_pos = pos
                    self._layout_drag_offset = (pos[0] - rect.x, pos[1] - rect.y)
                    return
            for src_id, rect in self._cam_box_rects.items():
                if rect.collidepoint(pos):
                    self._layout_drag_kind = 'camera'
                    self._layout_drag_id = src_id
                    self._layout_drag_pos = pos
                    self._layout_drag_offset = (pos[0] - rect.x, pos[1] - rect.y)
                    return
            return

        if self.calibration_mode:
            v_pos = self._to_video_pos(pos)
            if v_pos:
                src_id, vx, vy = v_pos

                # 1. 선택된 ROI의 핸들 클릭 → 리사이즈
                if self._calib_selected_idx is not None:
                    sel = self._calib_burners[self._calib_selected_idx]
                    if sel.get("source_id") == src_id:
                        handle = self._calib_resize_hit(sel["roi"], vx, vy)
                        if handle:
                            self._calib_op = 'resize'
                            self._calib_resize_dir = handle
                            self._calib_op_origin = list(sel["roi"])
                            self._calib_op_start = (vx, vy)
                            self._calib_active_source = src_id
                            return

                # 2. 기존 ROI 내부 클릭 → 선택 + 이동
                hit_idx = None
                for idx in range(len(self._calib_burners) - 1, -1, -1):
                    b = self._calib_burners[idx]
                    if b.get("source_id") != src_id:
                        continue
                    rx, ry, rw, rh = b["roi"]
                    if rx <= vx <= rx + rw and ry <= vy <= ry + rh:
                        hit_idx = idx
                        break

                if hit_idx is not None:
                    self._calib_selected_idx = hit_idx
                    self._calib_op = 'move'
                    self._calib_op_origin = list(self._calib_burners[hit_idx]["roi"])
                    self._calib_op_start = (vx, vy)
                    self._calib_active_source = src_id
                else:
                    # 3. 빈 영역 드래그 → 새 ROI 그리기
                    self._calib_selected_idx = None
                    self._calib_op = 'new'
                    self._calib_active_source = src_id
                    self._calib_dragging = True
                    self._calib_drag_start = (vx, vy)
                    self._calib_drag_end = (vx, vy)
            else:
                self._calib_selected_idx = None
            return

        if self._cam_switch_rect and self._cam_switch_rect.collidepoint(pos):
            if self.on_camera_switch:
                self.on_camera_switch(self._selected_camera_id)
            return

        # 소리 토글 버튼 클릭 (px 영역 정의 필요하나 렌더링 때 저장해 둔 Rect 사용)
        # 배치 모드 버튼 클릭
        if getattr(self, "_layout_btn_rect", None) and self._layout_btn_rect.collidepoint(pos):
            self.start_layout_mode()
            return

        # 카메라 +/- 버튼
        if self._cam_add_rect and self._cam_add_rect.collidepoint(pos):
            if self.on_camera_add:
                ok = self.on_camera_add()
                if ok is not None:
                    self._show_toast("카메라 추가됨" if ok else "추가 가능한 카메라 없음")
            return
        if self._cam_remove_rect and self._cam_remove_rect.collidepoint(pos):
            if self._selected_camera_id is None:
                self._show_toast("제거할 카메라를 영상에서 먼저 클릭하세요")
            elif self.on_camera_remove:
                target_sid = self._selected_camera_id
                ok = self.on_camera_remove(target_sid)
                if ok:
                    self._show_toast(f"Cam-{target_sid} 제거됨")
                    self._selected_camera_id = None
                else:
                    self._show_toast(f"Cam-{target_sid} 제거 실패")
            return

        # 겹치는 카드에서는 마지막에 그린 카드만 클릭을 받는다.
        for bid, rect in reversed(self._card_rects.items()):
            if rect.collidepoint(pos):
                self._on_burner_click(bid, pos)
                return

        # 영상 영역 클릭 → 단일클릭=카메라 선택 토글 / 더블클릭=풀뷰 토글
        v_pos = self._to_video_pos(pos)
        if v_pos:
            src_id = v_pos[0]
            now = time.monotonic()
            if self._last_click_src == src_id and (now - self._last_click_time) < 0.4:
                # 더블클릭 → 풀뷰(단독 확대) 토글
                self._focus_camera_id = None if self._focus_camera_id == src_id else src_id
                self._show_toast("풀뷰 (더블클릭으로 그리드 복귀)" if self._focus_camera_id else "그리드 보기")
                self._last_click_src = None
            else:
                self._selected_camera_id = src_id if self._selected_camera_id != src_id else None
                self._last_click_src = src_id
                self._last_click_time = now
            return

    def _on_burner_click(self, bid: int, pos: tuple[int, int]) -> None:
        bsm = self._registry.get(bid)
        if self._reset_rects[bid].collidepoint(pos):
            if bsm.state == BurnerState.DONE_SECOND:
                if self._logger:
                    self._logger.log_manual_action(bid, "reset", bsm.state.name)
                bsm.manual_reset()
            else:
                self._reset_hold[bid] = time.monotonic()
            return
        if self._start_rects[bid].collidepoint(pos):
            if self._logger:
                self._logger.log_manual_action(bid, "start", bsm.state.name)
            bsm.manual_start()
            return
        prepare = self._prepare_rects.get(bid)
        if prepare and prepare.collidepoint(pos):
            if self._last_processor and self._last_processor.prepare_second(bid):
                if self._logger:
                    self._logger.log_manual_action(bid, "prepare_second", "POT_IDLE")
            return
        for controls, delta in ((self._rms_up_rects, 0.01), (self._rms_down_rects, -0.01)):
            arrow = controls.get(bid)
            if arrow and arrow.collidepoint(pos):
                if self._last_processor is not None:
                    self._last_processor.adjust_own_rms_threshold(bid, delta)
                    self._persist_config_data()
                return

        if bid in self._checked_burner_ids:
            self._checked_burner_ids.remove(bid)
        else:
            self._checked_burner_ids.add(bid)

    def _on_mouse_move(self, pos: tuple[int, int]) -> None:
        if self._volume_open:
            if self._volume_drag:
                self._slide_volume(pos[0])
            return
        if self.layout_mode and self._layout_drag_kind is not None:
            self._layout_drag_pos = pos
            return
        self._cancel_lost_drag()
        if self.calibration_mode and self._calib_op is not None:
            v_pos = self._to_video_pos(pos)

            if self._calib_op == 'move' and self._calib_selected_idx is not None:
                if v_pos and v_pos[0] == self._calib_active_source:
                    self._calib_cross_target = None
                    _, vx, vy = v_pos
                    ox, oy, ow, oh = self._calib_op_origin
                    dx = vx - self._calib_op_start[0]
                    dy = vy - self._calib_op_start[1]
                    fw, fh = self._cam_cells[v_pos[0]]["frame_size"]
                    left = max(0, min(ox + dx, fw - ow))
                    top = max(0, min(oy + dy, fh - oh))
                    self._calib_burners[self._calib_selected_idx]["roi"] = [left, top, ow, oh]
                else:
                    # 다른 카메라 위(혹은 영상 바깥)로 드래그 중 — 원래 위치는 그대로 두고
                    # 드롭 지점만 기록해 미리보기로 보여준다 (마우스 뗄 때 실제로 소속 변경)
                    self._calib_cross_target = v_pos
                return

            if v_pos and v_pos[0] == self._calib_active_source:
                _, vx, vy = v_pos
                if self._calib_op == 'new':
                    self._calib_drag_end = (vx, vy)
                elif self._calib_op == 'resize' and self._calib_selected_idx is not None:
                    self._apply_calib_resize(vx, vy)

    def _on_mouse_up(self, pos: tuple[int, int]) -> None:
        if self._volume_open:
            if self._volume_drag:
                self._slide_volume(pos[0])
                self._finish_volume_drag()
            return
        if self.layout_mode and self._layout_drag_kind is not None:
            if self._layout_drag_kind == 'resize':
                sid = self._layout_drag_id
                self._layout_camera_sizes[sid] = self._layout_resize_dims(sid, pos)
            else:
                ox, oy = self._layout_drag_offset
                anchor = (pos[0] - ox, pos[1] - oy)
                if self._layout_drag_kind == 'burner':
                    bid = self._layout_drag_id
                    target = self._layout_cell_at(anchor, size=(2, 2))
                    if target is not None:
                        occupant = next(
                            (b for b, p in self._layout_positions.items()
                             if b != bid and tuple(p) == target),
                            None,
                        )
                        if occupant is not None:
                            self._layout_positions[occupant] = list(self._layout_positions[bid])
                        self._layout_positions[bid] = [target[0], target[1]]
                elif self._layout_drag_kind == 'camera':
                    sid = self._layout_drag_id
                    cam_size = self._layout_camera_sizes.get(sid, self._camera_layout_size(sid))
                    target = self._layout_cell_at(anchor, size=tuple(cam_size))
                    if target is not None:
                        self._layout_camera_positions[sid] = [target[0], target[1]]
            self._layout_drag_kind = None
            self._layout_drag_id = None
            return

        self._cancel_lost_drag()
        if self.calibration_mode and self._calib_op is not None:
            if self._calib_op == 'new' and self._calib_dragging:
                self._calib_dragging = False
                if self._calib_drag_start and self._calib_drag_end and self._calib_active_source is not None:
                    x1, y1 = self._calib_drag_start
                    x2, y2 = self._calib_drag_end
                    roi = [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)]
                    if roi[2] > 20 and roi[3] > 20:
                        self._calib_burners.append({
                            "id": None,  # _renumber_calib()가 가장 작은 빈 번호를 채워줌
                            "source_id": self._calib_active_source,
                            "countdown_first": 720,
                            "countdown_second": 270,
                            "done_first_timeout": 150,
                            "pot_absent_threshold": 30,
                            "roi": roi
                        })
                        self._renumber_calib()
                self._calib_drag_start = None
                self._calib_drag_end = None
            elif self._calib_op == 'move' and self._calib_selected_idx is not None and self._calib_cross_target is not None:
                new_src, vx, vy = self._calib_cross_target
                b = self._calib_burners[self._calib_selected_idx]
                if new_src != b.get("source_id") and self._can_edit(new_src):
                    _, _, rw, rh = b["roi"]
                    cell = self._cam_cells.get(new_src)
                    frame_w, frame_h = cell["frame_size"]
                    _, _, rw, rh = scale_roi([0, 0, rw, rh],
                                             self._cam_cells[b["source_id"]]["frame_size"], cell["frame_size"])
                    new_x = max(0, min(max(0, frame_w - rw), vx - rw // 2))
                    new_y = max(0, min(max(0, frame_h - rh), vy - rh // 2))
                    b["source_id"] = new_src
                    b["roi"] = [new_x, new_y, rw, rh]
                    self._show_toast(f"화구를 Cam-{new_src}로 이동함")
                    self._renumber_calib()
            self._calib_cross_target = None
            self._calib_op = None
            self._calib_resize_dir = None
            self._calib_op_origin = None
            self._calib_op_start = None
            self._calib_active_source = None
            return

        self._reset_hold.clear()

    # ── Rendering ────────────────────────────────────────────────────────────
    def render(self, frames: dict = None, processor = None) -> None:
        if self._screen is None:
            return

        render_start = time.monotonic()
        self._last_processor = processor
        self._card_rects.clear()
        self._start_rects.clear()
        self._reset_rects.clear()
        self._rms_up_rects.clear()
        self._rms_down_rects.clear()
        self._prepare_rects.clear()
        for burner in self._registry.all():
            self._observe_burner_audio(burner)
        self.audio.flush()

        # 길게 누르기 버튼 처리
        now = time.monotonic()
        for bid, start_t in list(self._reset_hold.items()):
            if now - start_t >= _RESET_HOLD_S:
                bsm = self._registry.get(bid)
                if self._logger:
                    self._logger.log_manual_action(bid, "reset", bsm.state.name)
                bsm.manual_reset()
                del self._reset_hold[bid]

        self._update_camera_alerts(frames or {}, now, processor)
        sw, sh = self._screen.get_size()
        self._screen.fill(_C_BG)

        canvas_y0 = self._draw_toolbar(sw)
        canvas_h = max(0, sh - canvas_y0)

        # 통합 캔버스 좌표계 (반칸 그리드) 갱신 — 매 프레임 창 크기에 맞춰 재계산
        self._canvas_origin = (0, canvas_y0)
        self._half_cell_w = max(1, sw // max(1, self._layout_cols))
        _h_from_width  = max(1, int(self._half_cell_w * _HALF_CELL_ASPECT))
        _max_rows      = self._max_grid_rows()
        _h_from_height = max(1, canvas_h // max(1, _max_rows))
        self._half_cell_h = min(_h_from_width, _h_from_height)

        if self.calibration_mode:
            self._draw_canvas_cameras(frames or {}, processor, sw, canvas_y0, canvas_h, force_all=True)
            self._cancel_lost_drag()
            self._draw_calibration_overlay(sw, canvas_h, canvas_y0)
        elif self.layout_mode:
            self._draw_layout_editor(frames or {}, processor, sw, canvas_y0, canvas_h)
        else:
            self._draw_canvas_cameras(frames or {}, processor, sw, canvas_y0, canvas_h, force_all=False)
            if self._focus_camera_id is None:
                self._draw_canvas_burners()

        if self._volume_open:
            self._draw_volume_panel()

        # Toast (있으면)
        if self._toast_msg and time.monotonic() < self._toast_until:
            toast = self._fonts["label"].render(self._toast_msg, True, _C_TEXT_DARK)
            pad = 14
            box = pygame.Rect(0, 0, toast.get_width() + pad * 2, toast.get_height() + 12)
            box.midbottom = (sw // 2, sh - 24)
            pygame.draw.rect(self._screen, _C_BRAND, box, border_radius=6)
            self._screen.blit(toast, toast.get_rect(center=box.center))

        pygame.display.flip()
        self.last_render_ms = (time.monotonic() - render_start) * 1000
        if self._clock:
            self._clock.tick(30) # 30fps UI Redraw

    def _camera_is_lost(self, sid, now):
        since = self._cam_offline_since.get(self._camera_keys.get(sid))
        return since is not None and now - since >= 3

    def _update_camera_alerts(self, frames, now, processor):
        # 같은 장치를 공유하는 위젯은 경고 이력도 공유한다.
        self._camera_keys.clear()
        representatives = {}
        for sc in self.config_data.get("sources", []):
            sid = sc["id"]
            key = sc.get("device_key") or sid
            self._camera_keys[sid] = key
            if key not in representatives or frames.get(sid) is not None:
                representatives[key] = sid
        self._cam_alerted.intersection_update(representatives)
        for times in (self._cam_offline_since, self._cam_recovery_since):
            for key in times.keys() - representatives.keys():
                del times[key]
        if self.video_paused:
            self._cam_recovery_since.clear()
            return
        for key, sid in representatives.items():
            if frames.get(sid) is None:
                self._cam_recovery_since.pop(key, None)
                self._cam_offline_since.setdefault(key, now)
                if key not in self._cam_alerted and self._camera_is_lost(sid, now):
                    self._cam_alerted.add(key)
                    self.audio.camera_lost()
            else:
                self._cam_offline_since.pop(key, None)
                if key in self._cam_alerted:
                    if processor is not None and not processor.source_receiving(sid):
                        self._cam_recovery_since.pop(key, None)
                    elif now - self._cam_recovery_since.setdefault(key, now) >= 10:
                        self._cam_alerted.remove(key)
                        del self._cam_recovery_since[key]

    def _draw_canvas_cameras(
        self, frames: dict, processor, sw: int, canvas_y0: int, canvas_h: int, *, force_all: bool,
    ) -> None:
        """카메라 박스들을 반칸 그리드의 layout_pos/layout_size 위치에 그린다.

        force_all=True (캘리브레이션 모드): 풀뷰/영상숨김 무시하고 전체 카메라 표시.
        풀뷰(_focus_camera_id) 지정 시 해당 카메라만 캔버스 전체로 크게 표시.
        오프라인 추적은 항상 전체 카메라 대상으로 수행.
        """
        all_sources = self.config_data.get("sources", [])
        if not all_sources:
            self._cam_cells.clear()
            return

        if self._video_hidden and not force_all:
            self._cam_cells.clear()
            return

        self._cam_cells.clear()
        self._cam_box_rects.clear()

        if not force_all and self._focus_camera_id is not None:
            focused = [s for s in all_sources if s["id"] == self._focus_camera_id]
            if not focused:
                self._focus_camera_id = None
            else:
                sc = focused[0]
                margin = 20
                ox, oy = margin, canvas_y0 + margin
                cw, ch = max(1, sw - margin * 2), max(1, canvas_h - margin * 2)
                cell_bg = pygame.Rect(ox, oy, cw, ch)
                pygame.draw.rect(self._screen, _C_PANEL, cell_bg, border_radius=4)
                self._draw_camera_cell(sc, frames.get(sc["id"]), processor, ox, oy, cw, ch)
                if self._camera_is_lost(sc["id"], time.monotonic()) and int(time.time() * 3) % 2 == 0:
                    pygame.draw.rect(self._screen, _C_FAILED, cell_bg, width=4, border_radius=4)
                hint = self._fonts["small"].render("더블클릭으로 그리드 복귀", True, _C_BRAND)
                self._screen.blit(hint, (ox + 8, oy + ch - 22))
                return

        gx, gy = self._canvas_origin
        for sc in all_sources:
            src_id = sc["id"]
            row, col = self._camera_layout_pos(src_id)
            rows, cols = self._camera_layout_size(src_id)
            ox = gx + col * self._half_cell_w
            oy = gy + row * self._half_cell_h
            cw = max(1, cols * self._half_cell_w)
            ch = max(1, rows * self._half_cell_h)

            cell_bg = pygame.Rect(ox, oy, cw, ch)
            self._cam_box_rects[src_id] = cell_bg
            pygame.draw.rect(self._screen, _C_PANEL, cell_bg, border_radius=4)

            frame = frames.get(src_id)
            self._draw_camera_cell(sc, frame, processor, ox, oy, cw, ch)
            # 오프라인이라 _cam_cells에 못 등록됐을 경우를 위한 클릭용 폴백 rect
            # (frame이 None이면 _draw_camera_cell이 좌표 매핑을 등록하지 않고 반환함)
            self._cam_cells.setdefault(src_id, {"rect": cell_bg, "scale": 1.0, "frame_size": (cw, ch)})

            if self._camera_is_lost(src_id, time.monotonic()):
                if int(time.time() * 3) % 2 == 0:
                    pygame.draw.rect(self._screen, _C_FAILED, cell_bg, width=4, border_radius=4)
            elif self._selected_camera_id == src_id:
                pygame.draw.rect(self._screen, _C_BRAND, cell_bg, width=4, border_radius=4)

    def _draw_canvas_burners(self) -> None:
        """화구 카드들을 반칸 그리드의 grid_pos 위치(2×2 반칸 고정 크기)에 그린다."""
        gx, gy = self._canvas_origin
        w = 2 * self._half_cell_w
        h = 2 * self._half_cell_h
        for bsm in self._registry.all():
            row, col = self._burner_grid_pos(bsm.burner_id)
            x = gx + col * self._half_cell_w
            y = gy + row * self._half_cell_h
            self._draw_burner_card(bsm, x, y, w, h)

    def _draw_camera_cell(self, sc: dict, frame, processor, ox: int, oy: int, cw: int, ch: int):
        """단일 카메라 셀 렌더링. frame이 None이면 '연결 안 됨' 표시."""
        src_id = sc["id"]
        label = sc.get("label", f"Cam-{src_id}")

        # 헤더 (라벨 + 연결 상태) — 가독성 위해 크게
        header_h = 30
        header_rect = pygame.Rect(ox, oy, cw, header_h)
        pygame.draw.rect(self._screen, _C_CARD_BG, header_rect)
        pygame.draw.line(self._screen, _C_BRAND, (ox, oy + header_h - 1), (ox + cw, oy + header_h - 1), 1)

        size = (frame.shape[1], frame.shape[0]) if frame is not None else None
        reference = reference_size(sc, size) if size else None
        compatible = size is not None and same_aspect(reference, size)
        if compatible and self.calibration_mode and (processor is None or processor.source_stable(src_id)):
            sc.setdefault("roi_reference_size", list(reference))
        if frame is None:
            status_color = _C_FAILED
            status_text = "● 프레임 없음"
        elif not compatible:
            status_color = _C_WARNING_BG
            status_text = f"화면비 변경 · 감지 보류 {size[0]}×{size[1]}"
        elif processor is not None and not processor.source_stable(src_id):
            # 끊김/재연결 직후 유예 구간 — 이 카메라 화구들의 상태는 감지로 바뀌지 않고 유지됨
            status_color = _C_NO_FRAME
            status_text = "● 재연결 안정화 중 (상태 유지)"
        else:
            status_color = _C_CONNECTED
            status_text = "● 연결됨"

        pygame.draw.circle(self._screen, status_color, (ox + 12, oy + header_h // 2), 6)
        label_surf = self._fonts["label"].render(f"[Cam-{src_id}]  {label}", True, _C_BRAND)
        self._screen.blit(label_surf, (ox + 26, oy + 6))
        status_surf = self._fonts["small"].render(status_text, True, status_color)
        self._screen.blit(status_surf, (ox + cw - status_surf.get_width() - 8, oy + 8))

        video_area_y = oy + header_h
        video_area_h = ch - header_h

        if frame is None:
            no_signal = self._fonts["label"].render("⛔ 신호 없음", True, _C_FAILED)
            self._screen.blit(no_signal, no_signal.get_rect(center=(ox + cw // 2, video_area_y + video_area_h // 2)))
            # 좌표 매핑은 비워둠 (드래그 불가)
            return

        # ── 화면 표시 크기로 먼저 축소 (오버레이/색변환 비용을 표시 해상도로 제한) ──
        # 원본(카메라) 해상도가 화면 셀보다 훨씬 크므로, 축소를 먼저 하고
        # 오버레이 좌표를 scale만큼 줄여서 작은 이미지 위에 그리면
        # cvtColor/rectangle/fillPoly 등의 픽셀 연산 비용이 scale^2배로 줄어든다.
        oh, ow = frame.shape[:2]
        scale = min(cw / ow, video_area_h / oh)
        nw, nh = max(1, int(ow * scale)), max(1, int(oh * scale))
        # 화면은 30fps로 다시 그리지만 카메라 프레임은 감지 주기(초당 수 회)에만 바뀐다 —
        # 같은 프레임 객체·같은 크기면 축소 결과를 재사용 (오버레이는 복사본 위에 매번 새로 그림)
        cached = self._cam_resize_cache.get(src_id)
        if cached is not None and cached[0] is frame and cached[1] == (nw, nh):
            vis = cached[2].copy()
        else:
            base = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            self._cam_resize_cache[src_id] = (frame, (nw, nh), base)
            vis = base.copy()

        def _s(v: float) -> int:
            return int(round(v * scale))

        line_w = max(1, _s(2))
        thin_w = max(1, _s(1))

        if not self.calibration_mode and compatible:
            burners_of_src = [b for b in self.config_data.get("burners", []) if b.get("source_id") == src_id]
            for cfg in burners_of_src:
                bid = cfg["id"]
                try:
                    bsm = self._registry.get(bid)
                except KeyError:
                    continue

                if "roi" in cfg:
                    x, y, w, h = scale_roi(cfg["roi"], reference, size)
                    cv2.rectangle(vis, (_s(x), _s(y)), (_s(x + w), _s(y + h)), (100, 100, 100), thin_w)

                if processor:
                    r_c, g_c, b_c = bsm.color
                    color_bgr = (b_c, g_c, r_c)

                    if bid in processor.last_matched_boxes:
                        bx1, by1, bx2, by2 = (_s(v) for v in processor.last_matched_boxes[bid])
                        cv2.rectangle(vis, (bx1, by1), (bx2, by2), color_bgr, thin_w)
                        length = max(2, _s(12))
                        for pt1, pt2 in [
                            ((bx1, by1), (bx1+length, by1)), ((bx1, by1), (bx1, by1+length)),
                            ((bx2, by1), (bx2-length, by1)), ((bx2, by1), (bx2, by1+length)),
                            ((bx1, by2), (bx1+length, by2)), ((bx1, by2), (bx1, by2-length)),
                            ((bx2, by2), (bx2-length, by2)), ((bx2, by2), (bx2, by2-length))
                        ]:
                            cv2.line(vis, pt1, pt2, color_bgr, line_w)

                        text = f"#{bid}"
                        fs = max(0.3, (1.2 if self.dev_mode else 0.5) * scale)
                        thick = max(1, _s(3 if self.dev_mode else 1))
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
                        pad = max(1, _s(6))
                        cv2.rectangle(vis, (bx1, by1 - th - pad), (bx1 + tw + pad, by1), color_bgr, -1)
                        text_c = (0, 0, 0) if (g_c > 150 or r_c > 150) else (255, 255, 255)
                        cv2.putText(vis, text, (bx1 + max(1, _s(3)), by1 - max(1, _s(3))), cv2.FONT_HERSHEY_SIMPLEX, fs, text_c, thick)

                    if bid in processor.last_weight_boxes:
                        wx1, wy1, wx2, wy2 = (_s(v) for v in processor.last_weight_boxes[bid])
                        if self.show_mask and bid in processor.last_mask_xys:
                            pts = (processor.last_mask_xys[bid] * scale).astype(np.int32)
                            overlay = vis.copy()
                            cv2.fillPoly(overlay, [pts], (0, 200, 255))
                            cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
                            cv2.polylines(vis, [pts], True, (0, 180, 255), thin_w)
                        if self.show_mask:
                            cv2.rectangle(vis, (wx1, wy1), (wx2, wy2), (255, 255, 255), thin_w)
                            score = bsm.vibration_score
                            g1, g2 = max(1, _s(3)), max(2, _s(8))
                            cv2.rectangle(vis, (wx1, wy2+g1), (wx2, wy2+g2), (60, 60, 60), -1)
                            fill_w = int((wx2 - wx1) * min(score, 1.0))
                            cgauge = (0, 200, 0) if score < 1.0 else (0, 60, 255)
                            if fill_w > 0:
                                cv2.rectangle(vis, (wx1, wy2+g1), (wx1+fill_w, wy2+g2), cgauge, -1)
                            if self.dev_mode and bsm.current_angle is not None:
                                # 예전엔 0.4*scale(최소 0.25)로 축소되어 카메라 박스가 작으면 거의
                                # 안 보였음 — 기준 크기를 크게 올리고 검은 테두리(stroke)를 둘러
                                # 어떤 배경 위에서도 잘 읽히게 함.
                                score_txt = f"RMS: {bsm.current_angle:.3f}"
                                rms_fs = max(0.6, 0.9 * scale)
                                rms_thick = max(2, _s(3))
                                rms_pos = (wx1, wy1 - max(6, _s(10)))
                                cv2.putText(vis, score_txt, rms_pos, cv2.FONT_HERSHEY_SIMPLEX,
                                            rms_fs, (0, 0, 0), rms_thick + 3, cv2.LINE_AA)
                                cv2.putText(vis, score_txt, rms_pos, cv2.FONT_HERSHEY_SIMPLEX,
                                            rms_fs, (0, 255, 0), rms_thick, cv2.LINE_AA)

                    # Dev 모드 전용 — vent(class=2) 검출 박스 (weight와의 혼동 디버깅용, 자홍색)
                    if self.dev_mode and bid in processor.last_vent_boxes:
                        vent_color = (255, 0, 255)
                        for vbox in processor.last_vent_boxes[bid]:
                            vx1, vy1, vx2, vy2 = (_s(v) for v in vbox)
                            cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), vent_color, thin_w)
                            cv2.putText(vis, "vent", (vx1, max(0, vy1 - max(2, _s(4)))),
                                        cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.4 * scale),
                                        vent_color, max(1, _s(1)), cv2.LINE_AA)

        # BGR → RGB 변환 (이미 표시 크기로 축소된 이미지라 변환 비용이 작음)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        surf = pygame.image.frombuffer(rgb.tobytes(), (nw, nh), 'RGB')

        cx = ox + (cw - nw) // 2
        cy = video_area_y + (video_area_h - nh) // 2
        cell_rect = pygame.Rect(cx, cy, nw, nh)
        self._screen.blit(surf, (cx, cy))

        # 셀 좌표 매핑 저장 (마우스 이벤트에서 사용)
        self._cam_cells[src_id] = {
            "rect": cell_rect,
            "scale": scale * ow / reference[0],
            "frame_size": reference,
            "editable": compatible and (processor is None or processor.source_stable(src_id)),
        }
        # 단일 카메라 호환용
        self._cam_rect = cell_rect
        self._cam_scale = scale

        if self.video_paused:
            pause_surf = pygame.Surface((nw, nh), pygame.SRCALPHA)
            pause_surf.fill((0, 0, 0, 120))
            txt = self._fonts["small"].render("일시정지", True, _C_BRAND)
            pause_surf.blit(txt, txt.get_rect(center=(nw//2, nh//2)))
            self._screen.blit(pause_surf, (cx, cy))

    def _calib_resize_hit(self, roi: list, vx: int, vy: int) -> str | None:
        """선택된 ROI의 8개 핸들 중 (vx, vy)가 닿는 핸들 이름 반환. 없으면 None."""
        x, y, w, h = roi
        r = max(12, int(min(w, h) * 0.08))
        handles = {
            'nw': (x,       y      ), 'n':  (x+w//2, y      ), 'ne': (x+w,   y      ),
            'e':  (x+w,     y+h//2 ),
            'se': (x+w,     y+h    ), 's':  (x+w//2, y+h    ), 'sw': (x,     y+h    ),
            'w':  (x,       y+h//2 ),
        }
        for name, (hx, hy) in handles.items():
            if abs(vx - hx) <= r and abs(vy - hy) <= r:
                return name
        return None

    def _apply_calib_resize(self, vx: int, vy: int) -> None:
        """리사이즈 드래그 중 선택된 ROI를 방향에 맞게 실시간 갱신."""
        if self._calib_selected_idx is None or self._calib_op_origin is None or self._calib_op_start is None:
            return
        ox, oy, ow, oh = self._calib_op_origin
        dx = vx - self._calib_op_start[0]
        dy = vy - self._calib_op_start[1]
        d = self._calib_resize_dir or ''
        MIN = 30

        if 'w' in d:
            new_x = ox + dx
            new_w = ow - dx
            if new_w < MIN:
                new_x = ox + ow - MIN
                new_w = MIN
        else:
            new_x = ox
            new_w = max(MIN, ow + (dx if 'e' in d else 0))

        if 'n' in d:
            new_y = oy + dy
            new_h = oh - dy
            if new_h < MIN:
                new_y = oy + oh - MIN
                new_h = MIN
        else:
            new_y = oy
            new_h = max(MIN, oh + (dy if 's' in d else 0))

        self._calib_burners[self._calib_selected_idx]["roi"] = [new_x, new_y, new_w, new_h]

    def _draw_calibration_overlay(self, box_w, box_h, canvas_y0: int = 0):
        """캘리브레이션 모드 — 확정된 화구를 각 source_id 셀에 매핑해서 표시."""
        # 1. 확정된 화구들 (셀별 좌표 변환)
        for idx, b in enumerate(self._calib_burners):
            src_id = b.get("source_id", 0)
            cell = self._cam_cells.get(src_id)
            if not self._can_edit(src_id):
                continue
            rx, ry, rw, rh = b["roi"]
            scale = cell["scale"]
            sx = int(rx * scale) + cell["rect"].x
            sy = int(ry * scale) + cell["rect"].y
            sw = int(rw * scale)
            sh = int(rh * scale)

            is_selected = (idx == self._calib_selected_idx)
            border_color = (255, 80, 80) if is_selected else _C_BRAND
            border_w = 4 if is_selected else 2
            pygame.draw.rect(self._screen, border_color, (sx, sy, sw, sh), border_w)
            pygame.draw.rect(self._screen, border_color, (sx, sy, 26, 22))
            txt = self._fonts["id"].render(str(b["id"]), True, _C_TEXT_DARK)
            self._screen.blit(txt, (sx + 4, sy + 1))

            if is_selected:
                hs = 10  # 핸들 크기 (px)
                for fx, fy in [(0,0),(0.5,0),(1,0),(1,0.5),(1,1),(0.5,1),(0,1),(0,0.5)]:
                    hx_s = int(sx + fx * sw)
                    hy_s = int(sy + fy * sh)
                    pygame.draw.rect(self._screen, (20, 20, 20),    (hx_s-hs//2,   hy_s-hs//2,   hs,   hs))
                    pygame.draw.rect(self._screen, (255,255,255),   (hx_s-hs//2+1, hy_s-hs//2+1, hs-2, hs-2))

        # 2. 드래그 중인 임시 사각형 (활성 셀 위에)
        if self._calib_dragging and self._calib_drag_start and self._calib_drag_end and self._calib_active_source is not None:
            cell = self._cam_cells.get(self._calib_active_source)
            if cell:
                rx = min(self._calib_drag_start[0], self._calib_drag_end[0])
                ry = min(self._calib_drag_start[1], self._calib_drag_end[1])
                rw = abs(self._calib_drag_end[0] - self._calib_drag_start[0])
                rh = abs(self._calib_drag_end[1] - self._calib_drag_start[1])
                scale = cell["scale"]
                sx = int(rx * scale) + cell["rect"].x
                sy = int(ry * scale) + cell["rect"].y
                sw = int(rw * scale)
                sh = int(rh * scale)
                pygame.draw.rect(self._screen, (255, 100, 100), (sx, sy, sw, sh), 2)

        # 2b. 다른 카메라로 드래그 중인 화구 미리보기 (드롭하면 그 카메라 소속으로 바뀜)
        if (self._calib_op == 'move' and self._calib_selected_idx is not None
                and self._calib_cross_target is not None):
            new_src, vx, vy = self._calib_cross_target
            sel = self._calib_burners[self._calib_selected_idx]
            cell = self._cam_cells.get(new_src)
            if cell and new_src != sel.get("source_id"):
                _, _, rw, rh = scale_roi(sel["roi"], self._cam_cells[sel["source_id"]]["frame_size"],
                                         cell["frame_size"])
                scale = cell["scale"]
                sx = int((vx - rw / 2) * scale) + cell["rect"].x
                sy = int((vy - rh / 2) * scale) + cell["rect"].y
                sw = int(rw * scale)
                sh = int(rh * scale)
                pygame.draw.rect(self._screen, (100, 220, 255), (sx, sy, sw, sh), 2)

        # 3. 상단 안내 바 (캔버스 영역 상단에 오버레이)
        banner = pygame.Surface((box_w, 60), pygame.SRCALPHA)
        banner.fill((0, 0, 0, 180))
        self._screen.blit(banner, (0, canvas_y0))
        title = self._fonts["title"].render("🛠 화구 설정 (Calibration) 모드", True, _C_BRAND)
        n_per_src: dict[int, int] = {}
        for b in self._calib_burners:
            sid = b.get("source_id", 0)
            n_per_src[sid] = n_per_src.get(sid, 0) + 1
        summary = "  ".join(f"Cam-{sid}:{n}" for sid, n in sorted(n_per_src.items())) or "아직 화구 없음"
        sel_hint = f" | 선택:#{self._calib_burners[self._calib_selected_idx]['id']} (DEL=삭제, [ ]=순서변경)" \
                   if self._calib_selected_idx is not None and self._calib_selected_idx < len(self._calib_burners) else ""
        desc = self._fonts["small"].render(
            f"빈곳드래그=새화구  ROI드래그=이동  ↔핸들=크기조절  DEL=삭제  [ ]=ID앞뒤  Z=이전취소  ENTER=저장  ESC=취소  ({summary}){sel_hint}",
            True, _C_TEXT_LIGHT
        )
        self._screen.blit(title, (20, canvas_y0 + 8))
        self._screen.blit(desc, (20, canvas_y0 + 36))

    def _toggle_mute(self):
        self.audio.toggle_mute()
        self._show_toast("전체 음소거" if self.audio.muted else "전체 음소거 해제")

    def _layout_volume_panel(self):
        panel = self._volume_panel
        panel.topright = (min(self._screen.get_width() - 12, self._volume_button.right),
                          self._volume_button.bottom + 5)
        self._volume_close.topright = (panel.right - 14, panel.y + 10)
        for i, group in enumerate(VOLUME_GROUPS):
            y = panel.y + 58 + 45 * i
            self._volume_tracks[group] = pygame.Rect(panel.x + 143, y - 10, 118, 22)
            self._volume_samples[group] = pygame.Rect(panel.right - 78, y - 13, 64, 27)

    def _draw_volume_panel(self):
        self._layout_volume_panel()
        panel = self._volume_panel
        pygame.draw.rect(self._screen, _C_PANEL, panel, border_radius=8)
        pygame.draw.rect(self._screen, (112, 112, 120), panel, 1, border_radius=8)
        title = "음량 설정 · 전체 음소거 중" if self.audio.muted else "음량 설정"
        self._screen.blit(self._fonts["label"].render(title, True, _C_BRAND), (panel.x + 14, panel.y + 10))
        self._draw_btn(self._volume_close, "닫기", (66, 66, 72))
        for group, (label, _) in VOLUME_GROUPS.items():
            track = self._volume_tracks[group]
            value = self.audio.volumes[group]
            x = track.left + round((track.w - 1) * value / 100)
            y = track.centery
            self._screen.blit(self._button_label(label, True, _C_TEXT_LIGHT), (panel.x + 14, y - 10))
            pygame.draw.line(self._screen, (100, 100, 105), (track.left, y), (track.right - 1, y), 4)
            pygame.draw.line(self._screen, _C_BRAND, (track.left, y), (x, y), 4)
            pygame.draw.circle(self._screen, _C_TEXT_LIGHT, (x, y), 6)
            pct = self._fonts["small"].render(f"{value}%", True, _C_TEXT_LIGHT)
            self._screen.blit(pct, pct.get_rect(midright=(panel.right - 87, y)))
            self._draw_btn(self._volume_samples[group], "미리 듣기", (66, 66, 72))

    def _volume_click(self, pos):
        if self._sound_rect.collidepoint(pos):
            self._toggle_mute()
        elif self._volume_close.collidepoint(pos) or not self._volume_panel.collidepoint(pos):
            self._close_volume_panel()
        else:
            for group, track in self._volume_tracks.items():
                if track.inflate(12, 4).collidepoint(pos):
                    self._volume_drag = group
                    self._slide_volume(pos[0])
                    return
                if self._volume_samples[group].collidepoint(pos):
                    message = self.audio.preview(group)
                    if message:
                        self._show_toast(message)
                    return

    def _slide_volume(self, x):
        track = self._volume_tracks[self._volume_drag]
        value = max(0, min(100, round(100 * (x - track.x) / (track.w - 1))))
        if value != self.audio.volumes[self._volume_drag]:
            self.audio.set_volume(self._volume_drag, value)

    def _finish_volume_drag(self):
        self._volume_drag = None
        if self.audio.volumes == self._saved_volumes:
            return
        volumes = self.audio.volumes.copy()
        if save_config(self.config_path, dict(self.config_data, audio_volumes=volumes)):
            self.config_data["audio_volumes"] = volumes
            self._saved_volumes = volumes
        else:
            for group, value in self._saved_volumes.items():
                self.audio.set_volume(group, value)
            self._show_toast("음량 저장 실패 · 이전 음량으로 복원했습니다")

    def _close_volume_panel(self):
        self._finish_volume_drag()
        self._volume_open = False
        if self.audio.sample is not None:
            self.audio.sample.stop()

    def _draw_toolbar(self, sw: int) -> int:
        """상단 통합 툴바 (헤더 + 버튼 + 카메라 관리). 반환값 = 캔버스 시작 y."""
        header_h = 50
        pygame.draw.rect(self._screen, _C_BRAND, (0, 0, sw, header_h))
        title_surf = self._fonts["title"].render("길가옆에 압력밥솥 타이머", True, _C_TEXT_DARK)
        self._screen.blit(title_surf, (16, 14))

        oy = header_h + 6
        if self._model_missing:
            wrng = pygame.Rect(10, oy, sw - 20, 30)
            pygame.draw.rect(self._screen, _C_WARNING_BG, wrng, border_radius=6)
            msg = self._fonts["small"].render("⚠ AI 모델 없음 (수동 구동만 가능)", True, _C_TEXT_LIGHT)
            self._screen.blit(msg, (20, oy + 7))
            oy += 38

        toolbar_h = 40 + (22 if self.dev_mode else 0)
        toolbar_rect = pygame.Rect(10, oy, sw - 20, toolbar_h)
        pygame.draw.rect(self._screen, _C_CARD_BG, toolbar_rect, border_radius=6)
        by = oy + 12

        conf_btn   = self._fonts["small"].render("⚙ 설정(F)", True, _C_BRAND if not self.calibration_mode else _C_TEXT_LIGHT)
        layout_btn = self._fonts["small"].render("🪄 배치(L)", True, _C_BRAND if not self.layout_mode else _C_TEXT_LIGHT)
        mask_btn   = self._fonts["small"].render(f"Mask(M): {'ON' if self.show_mask else 'OFF'}", True, _C_BRAND if self.show_mask else _C_TEXT_LIGHT)
        cam_btn    = self._fonts["small"].render("카메라 전환(C)", True, _C_TEXT_LIGHT)
        dev_btn    = self._fonts["small"].render(f"Dev(D): {'ON' if self.dev_mode else 'OFF'}", True, _C_BRAND if self.dev_mode else _C_TEXT_LIGHT)
        play_btn   = self._fonts["small"].render("일시정지(Space)" if not self.video_paused else "재생(Space)", True, _C_BRAND if self.video_paused else _C_TEXT_LIGHT)
        hide_btn   = self._fonts["small"].render(f"영상(V): {'숨김' if self._video_hidden else '표시'}", True, _C_BRAND if self._video_hidden else _C_TEXT_LIGHT)
        sound_btn  = self._fonts["small"].render(f"소리(N): {'OFF' if self.audio.muted else 'ON'}", True, _C_FAILED if self.audio.muted else _C_BRAND)

        xs = [20, 110, 200, 300, 420, 500, 620, 710]
        items = [conf_btn, layout_btn, mask_btn, cam_btn, dev_btn, play_btn, hide_btn, sound_btn]
        for surf, x in zip(items, xs):
            self._screen.blit(surf, (x, by))

        self._cam_switch_rect = pygame.Rect(xs[3], oy + 6, cam_btn.get_width(), 28)
        self._layout_btn_rect = pygame.Rect(xs[1], oy + 6, 80, 28)
        self._sound_rect      = pygame.Rect(xs[7], oy + 6, 90, 28)
        self._volume_button = pygame.Rect(self._sound_rect.right, oy + 6, 78, 28)
        self._draw_btn(self._volume_button, "음량 설정", (66, 66, 72))

        # 카메라 대수 + +/- 버튼 (우측 정렬)
        n_cams = len(self.config_data.get("sources", []))
        sel_hint = f" (선택:Cam-{self._selected_camera_id})" if self._selected_camera_id is not None else ""
        btn_w, btn_h = 64, 26
        add_x = sw - 16 - btn_w
        rem_x = add_x - btn_w - 6
        label = f"카메라 {n_cams}대{sel_hint}"
        narrow = rem_x - 16 - self._fonts["small"].size(label)[0] < self._volume_button.right + 8
        mid_y = header_h // 2 if narrow else oy + 20
        cam_label = self._fonts["small"].render(label, True, _C_TEXT_DARK if narrow else _C_TEXT_LIGHT)
        self._screen.blit(cam_label, cam_label.get_rect(midright=(rem_x - 16, mid_y)))
        self._cam_remove_rect = pygame.Rect(rem_x, mid_y - btn_h // 2, btn_w, btn_h)
        self._cam_add_rect    = pygame.Rect(add_x, mid_y - btn_h // 2, btn_w, btn_h)
        rem_active = self._selected_camera_id is not None
        rem_color = (180, 60, 60) if rem_active else (60, 60, 70)
        rem_text = f"−Cam{self._selected_camera_id}" if rem_active else "− 제거"
        pygame.draw.rect(self._screen, rem_color, self._cam_remove_rect, border_radius=4)
        pygame.draw.rect(self._screen, _C_SUCCESS, self._cam_add_rect, border_radius=4)
        rem_surf = self._fonts["btn"].render(rem_text, True, _C_TEXT_LIGHT)
        add_surf = self._fonts["btn"].render("+추가", True, _C_TEXT_LIGHT)
        self._screen.blit(rem_surf, rem_surf.get_rect(center=self._cam_remove_rect.center))
        self._screen.blit(add_surf, add_surf.get_rect(center=self._cam_add_rect.center))

        # 개발자 모드 — 전체(global) rms_threshold 표시 (화구 카드에는 화구별 단독값만 표시)
        if self.dev_mode and self._last_processor is not None:
            g_thr = self._last_processor.get_global_rms_threshold()
            g_surf = self._fonts["small"].render(f"🛠 전체 RMS threshold: {g_thr:.2f}", True, _C_BRAND)
            self._screen.blit(g_surf, (20, by + 22))

        oy += toolbar_h + 8
        return oy

    def _draw_layout_editor(
        self, frames: dict, processor, sw: int, canvas_y0: int, canvas_h: int,
    ) -> None:
        """배치 모드 — 카메라 박스 + 화구 카드를 반칸 그리드 위에서 드래그로 재배치."""
        gx, gy = self._canvas_origin
        cols = max(1, self._layout_cols)
        rows = max(1, canvas_h // self._half_cell_h) if self._half_cell_h else 1
        self._layout_rows = rows

        # 그리드 라인
        for c in range(cols + 1):
            x = gx + c * self._half_cell_w
            pygame.draw.line(self._screen, (60, 60, 70), (x, gy), (x, gy + rows * self._half_cell_h), 1)
        for r in range(rows + 1):
            y = gy + r * self._half_cell_h
            pygame.draw.line(self._screen, (60, 60, 70), (gx, y), (gx + cols * self._half_cell_w, y), 1)

        # 카메라 박스 (드래그/리사이즈 가능) — 항상 좌측상단 기준으로 스냅된 실제 위치/크기를 그린다
        self._cam_cells.clear()
        self._cam_box_rects.clear()
        self._cam_resize_handles.clear()
        for sc in self.config_data.get("sources", []):
            src_id = sc["id"]
            row, col = self._layout_camera_positions.get(src_id, self._camera_layout_pos(src_id))
            rsize, csize = self._layout_camera_sizes.get(src_id, self._camera_layout_size(src_id))
            ox = gx + col * self._half_cell_w
            oy_box = gy + row * self._half_cell_h
            cw = max(1, csize * self._half_cell_w)
            ch = max(1, rsize * self._half_cell_h)

            is_active = self._layout_drag_id == src_id
            if is_active and self._layout_drag_kind == 'camera':
                anchor = self._layout_drag_anchor()
                target = self._layout_cell_at(anchor, size=(rsize, csize))
                if target is not None:
                    ox = gx + target[1] * self._half_cell_w
                    oy_box = gy + target[0] * self._half_cell_h
            elif is_active and self._layout_drag_kind == 'resize':
                live_rows, live_cols = self._layout_resize_dims(src_id, self._layout_drag_pos)
                cw = max(1, live_cols * self._half_cell_w)
                ch = max(1, live_rows * self._half_cell_h)

            cell_bg = pygame.Rect(ox, oy_box, cw, ch)
            self._cam_box_rects[src_id] = cell_bg
            pygame.draw.rect(self._screen, _C_PANEL, cell_bg, border_radius=4)
            frame = (frames or {}).get(src_id)
            self._draw_camera_cell(sc, frame, processor, ox, oy_box, cw, ch)
            # 오프라인이라 _cam_cells에 못 등록됐을 경우를 위한 드래그용 폴백 rect
            self._cam_cells.setdefault(src_id, {"rect": cell_bg, "scale": 1.0, "frame_size": (cw, ch)})
            border_color = _C_BRAND if is_active and self._layout_drag_kind in ('camera', 'resize') else (120, 200, 255)
            border_w = 3 if is_active else 2
            pygame.draw.rect(self._screen, border_color, cell_bg, width=border_w, border_radius=4)

            # 리사이즈 핸들 (우하단 모서리, ↘ 모양)
            hs = 14
            handle_rect = pygame.Rect(cell_bg.right - hs, cell_bg.bottom - hs, hs, hs)
            self._cam_resize_handles[src_id] = handle_rect
            pygame.draw.rect(self._screen, _C_BRAND, handle_rect, border_radius=3)
            pygame.draw.line(
                self._screen, _C_TEXT_DARK,
                (handle_rect.x + 3, handle_rect.bottom - 3), (handle_rect.right - 3, handle_rect.y + 3), 2,
            )

        # 화구 카드 (드래그 가능) — 좌측상단 기준으로 스냅된 실제 위치를 그린다
        w = 2 * self._half_cell_w
        h = 2 * self._half_cell_h
        for bsm in self._registry.all():
            bid = bsm.burner_id
            row, col = self._layout_positions.get(bid, [0, 0])
            x = gx + col * self._half_cell_w
            y = gy + row * self._half_cell_h
            is_dragging = self._layout_drag_kind == 'burner' and self._layout_drag_id == bid
            if is_dragging:
                anchor = self._layout_drag_anchor()
                target = self._layout_cell_at(anchor, size=(2, 2))
                if target is not None:
                    x = gx + target[1] * self._half_cell_w
                    y = gy + target[0] * self._half_cell_h
            self._draw_burner_card(bsm, x, y, w, h)
            if is_dragging:
                pygame.draw.rect(self._screen, _C_BRAND, (x, y, w, h), width=3, border_radius=8)

        # 안내 배너
        banner = pygame.Surface((sw, 36), pygame.SRCALPHA)
        banner.fill((0, 0, 0, 180))
        self._screen.blit(banner, (0, canvas_y0))
        title = self._fonts["small"].render(
            "🪄 배치 모드 — 드래그=이동, 카메라 모서리 핸들=크기조절   ENTER=저장  ESC=취소",
            True, _C_BRAND,
        )
        self._screen.blit(title, (10, canvas_y0 + 9))

    @staticmethod
    def _card_text_color(bg_color: tuple) -> tuple:
        r, g, b = bg_color
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
        return _C_TEXT_DARK if lum > 0.4 else _C_TEXT_LIGHT

    def _dynamic_font(self, size: int) -> pygame.font.Font:
        """카드 크기에 비례하는 화구 번호 폰트 — 크기별 캐시."""
        size = max(8, int(size))
        f = self._font_cache.get(size)
        if f is None:
            f = pygame.font.Font(self._font_path, size) if self._font_path else pygame.font.Font(None, size + 4)
            f.set_bold(True)
            self._font_cache[size] = f
        return f

    def _observe_burner_audio(self, bsm):
        bid = bsm.burner_id
        # 알림음 재생 제어 (작업 E)
        cur_rem = bsm.remaining_seconds
        prev_rem = self._prev_remaining.get(bid, cur_rem)

        # 1) 완료 30초 전 예고 (남은 시간이 30초 선을 막 통과했을 때)
        BS = BurnerState
        if bsm.is_counting and prev_rem > 30 >= cur_rem > 0:
            self.audio.announce("warn30", bid)

        # 2) 완료 순간 전이 (STEAMING -> DONE_FIRST 또는 DONE_SECOND)
        prev_st = self._prev_states.get(bid, bsm.state)
        if prev_st in (BS.POT_STEAMING_FIRST, BS.POT_STEAMING_SECOND) and bsm.state in (BS.DONE_FIRST, BS.DONE_SECOND):
            self.audio.announce("done", bid)

        self._prev_remaining[bid] = cur_rem
        self._prev_states[bid] = bsm.state

    def _draw_burner_card(self, bsm, x, y, w, h):
        bid = bsm.burner_id
        selected = bid == self._selected_id
        BS = BurnerState

        # --- 섀도우(그림자) 효과 렌더링 (세련된 입체감) ---
        shadow_rect = pygame.Rect(x + 2, y + 3, w - 2, h - 2)
        pygame.draw.rect(self._screen, (15, 15, 18), shadow_rect, border_radius=8)

        card_rect = pygame.Rect(x, y, w - 2, h - 2)
        self._card_rects[bid] = card_rect

        # 완료 화구 전역 동기화 점멸 적용
        bg_color = _BURNER_COLORS[bsm.state]
        if bsm.state == BS.DONE_SECOND and int(time.time() * 2) % 2:
            bg_color = (80, 15, 20)

        pygame.draw.rect(self._screen, bg_color, card_rect, border_radius=8)

        # 세련된 보더라인 (선택 테두리는 브랜드 컬러, 평소에는 은은한 반투명 느낌의 테두리)
        bcolor = _C_SELECTED if selected else (80, 80, 90)
        border_w = 2 if selected else 1
        pygame.draw.rect(self._screen, bcolor, card_rect, border_w, border_radius=8)

        tc = self._card_text_color(bg_color)

        prepare = bsm.state == BS.POT_IDLE and not self.layout_mode
        if prepare:
            rect = pygame.Rect(card_rect.right - 37, y + 4, 33, 18)
            self._prepare_rects[bid] = rect
            self._draw_btn(rect, "재벌", (45, 100, 160))

        # --- 2. 개발자 모드: 화구 단독 rms_threshold가 표준(global)과 다를 때만 자동 점등되는 표시등.
        # (과거 카메라 번호 배지가 있던 우상단 자리 — 배지는 불필요해 제거하고 표시등을 그 자리로 옮김.
        #  클릭으로 켜고 끄던 방식은 폐지, 값이 표준과 다르면 자동으로 켜진다.)
        if self.dev_mode and not self.layout_mode and self._last_processor is not None:
            own_thr = self._last_processor.get_own_rms_threshold(bid)
            global_thr = self._last_processor.get_global_rms_threshold()
            is_custom = abs(own_thr - global_thr) > 1e-6
            r = 7
            tcx = x + w - r - 10 - (36 if prepare else 0)
            tcy = y + 5 + r
            if is_custom:
                pygame.draw.circle(self._screen, _C_BRAND, (tcx, tcy), r)
            else:
                pygame.draw.circle(self._screen, (70, 70, 75), (tcx, tcy), r)
                pygame.draw.circle(self._screen, (140, 140, 150), (tcx, tcy), r, 1)

        # --- 1. 화구 번호 — 카드에서 가장 크고 눈에 잘 보이는 핵심 요소.
        # 상태/타이머/게이지/버튼이 들어갈 하단 footer를 제외한 나머지 영역을
        # 전부 채우는 크기로 렌더링하고, 가로 중앙에 배치한다.
        footer_h = 62  # 상태줄(24px) + 게이지 + 버튼 영역에 필요한 고정 높이 — 상태 텍스트가 게이지바에 가려지지 않도록 여유 확보
        checked = bid in self._checked_burner_ids
        if self.dev_mode:
            num_zone_h = 20
            badge = self._number_badge(self._fonts["small"], bid, _C_TEXT_DARK, checked, True)
            self._screen.blit(badge, badge.get_rect(midleft=(x + 8, y + 12)))
        else:
            num_zone_h = max(20, h - footer_h)
            num_size = max(22, int(num_zone_h * 0.85))
            num_font = self._dynamic_font(num_size)
            badge = self._number_badge(num_font, bid, tc, checked, False)
            self._screen.blit(badge, badge.get_rect(center=(card_rect.centerx, y + 2 + num_zone_h // 2)))
        body_y = y + num_zone_h + 2

        # --- 3. 상태 메시지 및 타이머 — 번호 아래 보조 정보 한 줄 ---
        if bsm.state in (BS.EMPTY, BS.POT_IDLE, BS.WAIT_SECOND, BS.DONE_SECOND):
            status_text = {
                BS.EMPTY: "대기",
                BS.POT_IDLE: "준비",
                BS.WAIT_SECOND: "재벌대기",
                BS.DONE_SECOND: "완료!",
            }.get(bsm.state, "대기")
            st_surf = self._fonts["card_status"].render(status_text, True, tc)
            self._screen.blit(st_surf, (x + 8, body_y))
        else:
            # 타이머 작동 중인 상태 (STEAMING_FIRST, STEAMING_SECOND, DONE_FIRST) — 단계+시간 한 줄로 결합
            ph_label = "냉각중" if bsm.state == BS.DONE_FIRST else bsm.phase_label
            t_color = _C_BRAND if bsm.state == BS.DONE_FIRST else tc
            combined = f"{ph_label} {bsm.status_label}"
            f_timer = self._fonts["label"] if self.dev_mode else self._fonts["card_status"]
            time_surf = f_timer.render(combined, True, t_color)
            self._screen.blit(time_surf, (x + 8, body_y))

        # --- 4. 개발자 모드 전용 RMS 수치 오버레이 (일반 모드는 완전 격리) ---
        if self.dev_mode:
            rms_val = bsm.current_angle
            rms_text = f"RMS: {rms_val:.3f}" if rms_val is not None else "RMS: -"
            rms_surf = self._fonts["small"].render(rms_text, True, tc)
            self._screen.blit(rms_surf, (x + 8, body_y + 16))

            # --- 4b. 화구 단독 rms_threshold 표시 + 위/아래 삼각형(0.01 단위 조정) ---
            if not self.layout_mode and self._last_processor is not None:
                own_thr = self._last_processor.get_own_rms_threshold(bid)
                thr_surf = self._fonts["small"].render(f"Thr: {own_thr:.2f}", True, tc)
                thr_y = body_y + 34
                self._screen.blit(thr_surf, (x + 8, thr_y))

                tri_x = x + 8 + thr_surf.get_width() + 8
                tri_w, tri_h = 14, 8
                up_rect   = pygame.Rect(tri_x, thr_y - 1, tri_w, tri_h)
                down_rect = pygame.Rect(tri_x, thr_y + tri_h + 2, tri_w, tri_h)
                self._draw_triangle(up_rect, tc, "up")
                self._draw_triangle(down_rect, tc, "down")
                self._rms_up_rects[bid]   = up_rect
                self._rms_down_rects[bid] = down_rect
            else:
                self._rms_up_rects.pop(bid, None)
                self._rms_down_rects.pop(bid, None)
        else:
            self._rms_up_rects.pop(bid, None)
            self._rms_down_rects.pop(bid, None)

        # --- 5. 진동 게이지 (슬림하고 예쁜 라운드 게이지바) ---
        gauge_x, gauge_y = x + 8, y + h - 34
        gauge_w, gauge_h = w - 18, 4
        pygame.draw.rect(self._screen, (30, 30, 35), (gauge_x, gauge_y, gauge_w, gauge_h), border_radius=2)
        score = max(0.0, min(1.0, bsm.vibration_score))
        if score > 0:
            fill_color = _C_SUCCESS if score < 1.0 else _C_WARNING_BG
            pygame.draw.rect(self._screen, fill_color,
                             (gauge_x, gauge_y, int(gauge_w * score), gauge_h), border_radius=2)

        # --- 6. 하단 버튼 영역 (버튼 크기 리스케일로 침범 제거) ---
        if bsm.state in (BS.EMPTY, BS.POT_IDLE): start_label = "시작"
        elif bsm.state == BS.POT_STEAMING_FIRST: start_label = "완료"
        elif bsm.state == BS.DONE_FIRST: start_label = "바로 재벌"
        elif bsm.state == BS.WAIT_SECOND: start_label = "재벌 시작"
        elif bsm.state == BS.POT_STEAMING_SECOND: start_label = "완료"
        else: start_label = "시작"

        bw = (gauge_w - 4) // 2
        bh = 20
        by = y + h - bh - 6

        btn_r = pygame.Rect(x + 8, by, bw, bh)
        btn_s = pygame.Rect(btn_r.right + 4, by, gauge_w - bw - 4, bh)

        self._reset_rects[bid] = btn_r
        self._start_rects[bid] = btn_s

        hold_prog = min(1.0, (time.monotonic() - self._reset_hold[bid]) / _RESET_HOLD_S) if bid in self._reset_hold else 0.0

        # 버튼 색상 조화
        btn_s_color = _C_SUCCESS
        if bsm.state == BS.DONE_FIRST:
            btn_s_color = (253, 126, 20)  # 세련된 오렌지

        self._draw_btn(btn_r, "초기화", (70, 70, 75), hold_prog)
        self._draw_btn(btn_s, f"{start_label}(S)" if selected else start_label, btn_s_color)

    def _draw_triangle(self, rect: pygame.Rect, color, direction: str) -> None:
        """개발자 모드 rms_threshold 조정용 위/아래 삼각형 버튼."""
        if direction == "up":
            pts = [(rect.centerx, rect.top), (rect.left, rect.bottom), (rect.right, rect.bottom)]
        else:
            pts = [(rect.centerx, rect.bottom), (rect.left, rect.top), (rect.right, rect.top)]
        pygame.draw.polygon(self._screen, color, pts)

    def _draw_btn(self, rect: pygame.Rect, text: str, color, hold=0.0):
        pygame.draw.rect(self._screen, color, rect, border_radius=4)
        if hold > 0:
            fill = pygame.Rect(rect.x, rect.y, int(rect.w * hold), rect.h)
            pygame.draw.rect(self._screen, _C_WARNING_BG, fill, border_radius=4)
        
        surf = self._button_label(text, True, _C_TEXT_LIGHT)
        self._screen.blit(surf, surf.get_rect(center=rect.center))

def _resolve_font_path() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/NanumGothic.ttf"
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def _load_fonts() -> dict:
    font_path = _resolve_font_path()
    def mk(size, bold=False):
        f = pygame.font.Font(font_path, size) if font_path else pygame.font.Font(None, size + 4)
        if bold:
            f.set_bold(True)
        return f
    return {
        "title": mk(22, bold=True),
        "id": mk(18),
        "label": mk(16),
        "timer": mk(26, bold=True),
        "btn": mk(13),
        "small": mk(13),
        "card_num": mk(20, bold=True),
        "card_timer": mk(22, bold=True),
        "card_status": mk(18, bold=True)
    }
