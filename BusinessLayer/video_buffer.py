"""Bộ đệm video trong RAM (nén JPEG) và bộ vẽ kết quả AI trực tiếp lên khung hình.

Mục tiêu:
  * Giữ các khung hình của file video trong RAM dưới dạng JPEG nhẹ (~60-100 KB/khung 720p)
    để tua (seek) và phát lại tức thì mà không cần giải mã lại từ ổ đĩa hay chạy lại AI.
  * Giữ một vòng đệm nhỏ các khung hình gốc (raw numpy) gần nhất để khi luồng AI trả kết quả
    bất đồng bộ, hệ thống vẽ trực tiếp box + nhãn tiếng Việt lên khung gốc sạch rồi lưu đè
    bản JPEG đã vẽ vào video trong RAM (không bao giờ vẽ chồng 2 lần hoặc đưa ảnh đã vẽ vào AI).
  * Tự giới hạn dung lượng RAM tối đa (mặc định 512 MB / video): nếu video quá dài vượt ngưỡng,
    giải phóng bớt byte JPEG cũ nhất nhưng vẫn giữ metadata `tracks` siêu nhẹ để khi tua lại
    vẫn tái tạo được hình đã vẽ kết quả AI mà không cần quét lại.

Lớp này thuộc BusinessLayer: KHÔNG phụ thuộc PySide6/Qt.
"""
from __future__ import annotations

import importlib.util
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = ImageDraw = ImageFont = None


# Bảng màu đồng bộ với giao diện (BGR cho OpenCV)
BGR_KNOWN = (94, 197, 34)       # #22c55e - xanh lá
BGR_UNKNOWN = (68, 68, 239)     # #ef4444 - đỏ
BGR_PENDING = (11, 158, 245)    # #f59e0b - cam vàng
BGR_FOCUS = (248, 189, 56)      # #38bdf8 - xanh dương sáng

KIND_BGR = {
    "known": BGR_KNOWN,
    "unknown": BGR_UNKNOWN,
    "pending": BGR_PENDING,
}


# ====================================================================== Vẽ nhãn tiếng Việt & Box lên frame
def _discover_unicode_font_path() -> str | None:
    """Tìm font TrueType hỗ trợ đầy đủ tiếng Việt trên cả Linux và Windows (không cần import nặng)."""
    candidates = [
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        # Windows
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/tahomabd.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # Fallback: font DejaVuSans-Bold đi kèm gói matplotlib (dùng find_spec để không phải import matplotlib)
    try:
        spec = importlib.util.find_spec("matplotlib")
        if spec and spec.origin:
            mpl_font = Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
            if mpl_font.is_file():
                return str(mpl_font)
    except Exception:
        pass
    return None


_FONT_PATH = _discover_unicode_font_path()


@lru_cache(maxsize=16)
def _get_pil_font(font_size: int):
    if ImageFont is None:
        return None
    if _FONT_PATH:
        try:
            return ImageFont.truetype(_FONT_PATH, font_size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow bản cũ
        return ImageFont.load_default()


@lru_cache(maxsize=512)
def _render_label_chip(text: str, bgr: tuple[int, int, int], font_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Dựng sẵn ảnh nhãn bo góc (chip BGR + alpha mask float32) và cache lại để dán lên frame cực nhanh."""
    rgb = (bgr[2], bgr[1], bgr[0])
    if Image is None or ImageDraw is None:
        # Dự phòng chỉ dùng OpenCV nếu thiếu Pillow
        scale = max(0.45, font_size / 26.0)
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        w, h = tw + 14, th + baseline + 10
        chip = np.empty((h, w, 3), dtype=np.uint8)
        chip[:] = bgr
        cv2.putText(chip, text, (7, th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        alpha = np.ones((h, w, 1), dtype=np.float32)
        return chip, alpha

    font = _get_pil_font(font_size)
    dummy = Image.new("RGBA", (1, 1))
    d0 = ImageDraw.Draw(dummy)
    bbox = d0.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    pad_x, pad_y = max(6, font_size // 2), max(3, font_size // 4)
    w, h = tw + pad_x * 2, th + pad_y * 2
    radius = min(5, h // 2)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=(*rgb, 240))
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=(255, 255, 255, 255))

    arr = np.asarray(img, dtype=np.uint8)
    chip_bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return chip_bgr, alpha


def _draw_dotted_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                      bgr: tuple[int, int, int], thickness: int = 2, step: int = 8) -> None:
    """Vẽ khung nét đứt cho khuôn mặt."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    half = max(2, step // 2)
    for x in range(x1, x2, step):
        xe = min(x + half, x2)
        cv2.line(img, (x, y1), (xe, y1), bgr, thickness)
        cv2.line(img, (x, y2), (xe, y2), bgr, thickness)
    for y in range(y1, y2, step):
        ye = min(y + half, y2)
        cv2.line(img, (x1, y), (x1, ye), bgr, thickness)
        cv2.line(img, (x2, y), (x2, ye), bgr, thickness)


def draw_tracks_on_frame(frame: np.ndarray, tracks: Sequence, copy: bool = True) -> np.ndarray:
    """Vẽ danh sách TrackView (box người, box mặt nét đứt, nhãn tiếng Việt) lên khung hình BGR."""
    out = frame.copy() if copy else frame
    if not tracks:
        return out

    fh, fw = out.shape[:2]
    scale = max(1.0, min(fh, fw) / 540.0)
    base_thick = max(2, int(round(2.0 * scale)))
    focus_thick = max(3, int(round(3.5 * scale)))
    font_size = max(13, min(28, int(round(14.0 * scale))))

    for t in tracks:
        focused = bool(getattr(t, "focused", False))
        bgr = BGR_FOCUS if focused else KIND_BGR.get(getattr(t, "kind", "pending"), BGR_PENDING)
        x1, y1, x2, y2 = (int(v) for v in t.box)
        bx1, by1 = max(0, x1), max(0, y1)
        bx2, by2 = min(fw - 1, x2), min(fh - 1, y2)
        if bx2 <= bx1 or by2 <= by1:
            continue

        cv2.rectangle(out, (bx1, by1), (bx2, by2), bgr, focus_thick if focused else base_thick, cv2.LINE_AA)

        face_box = getattr(t, "face_box", None)
        if face_box and not focused:
            fx1, fy1, fx2, fy2 = (int(v) for v in face_box)
            _draw_dotted_rect(out, fx1, fy1, fx2, fy2, bgr, thickness=max(1, base_thick - 1))

        score = getattr(t, "score", 0.0)
        kind = getattr(t, "kind", "pending")
        label = str(getattr(t, "label", ""))
        text = label if (kind != "known" or not score) else f"{label}  {score:.2f}"
        if focused:
            text = f"[Focus] {text}"

        chip, alpha = _render_label_chip(text, bgr, font_size)
        ch, cw = chip.shape[:2]
        cy1 = by1 - ch - 2 if by1 - ch - 2 >= 0 else by1 + 2
        cx1 = min(max(0, bx1), max(0, fw - cw))
        cy2, cx2 = min(fh, cy1 + ch), min(fw, cx1 + cw)
        sh, sw = cy2 - cy1, cx2 - cx1
        if sh > 0 and sw > 0:
            roi = out[cy1:cy2, cx1:cx2]
            a = alpha[:sh, :sw]
            blended = roi.astype(np.float32) * (1.0 - a) + chip[:sh, :sw].astype(np.float32) * a
            out[cy1:cy2, cx1:cx2] = blended.astype(np.uint8)

    return out


# ====================================================================== Bộ đệm Video trong RAM
@dataclass
class FrameSlot:
    jpg: bytes | None = None          # dữ liệu ảnh JPEG hiện tại trong RAM (gốc hoặc đã vẽ kết quả AI)
    raw_jpg: bytes | None = None      # giữ tạm bản JPEG gốc cho đến khi AI chốt kết quả frame này
    annotated: bool = False           # ảnh trong `jpg` đã được vẽ box/nhãn AI chưa
    processed: bool = False           # frame này đã qua pipeline/AI quét xong chưa
    tracks: tuple = ()                # snapshot tuple[TrackView, ...] tại frame này


class RamVideoBuffer:
    """Lưu trữ và quản lý các frame của một video trong RAM."""

    def __init__(self, max_mb: float = 512.0, jpeg_quality: int = 85, recent_raw_limit: int = 48):
        self.max_bytes = max(32 * 1024 * 1024, int(float(max_mb) * 1024 * 1024))
        self.jpeg_quality = int(max(50, min(98, jpeg_quality)))
        self.recent_raw_limit = max(8, int(recent_raw_limit))

        self._lock = threading.RLock()
        self._slots: dict[int, FrameSlot] = {}
        self._jpg_order: OrderedDict[int, int] = OrderedDict()   # vidx -> số byte đang chiếm
        self._recent_raw: OrderedDict[int, np.ndarray] = OrderedDict()
        self._used_bytes = 0
        self._max_buffered_idx = -1

    # ------------------------------------------------------------------ mã hoá / giải mã
    def _encode(self, frame: np.ndarray) -> bytes | None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return buf.tobytes() if ok else None

    @staticmethod
    def _decode(jpg: bytes | None) -> np.ndarray | None:
        if not jpg:
            return None
        arr = np.frombuffer(jpg, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _account_slot(self, vidx: int, slot: FrameSlot, protect_idx: int = -1) -> None:
        old = self._jpg_order.pop(vidx, 0)
        self._used_bytes -= old
        new_bytes = (len(slot.jpg) if slot.jpg else 0) + (len(slot.raw_jpg) if slot.raw_jpg else 0)
        if new_bytes > 0:
            self._jpg_order[vidx] = new_bytes
            self._used_bytes += new_bytes
        # Giải phóng bớt byte JPEG cũ nhất nếu vượt ngân sách RAM (vẫn giữ metadata tracks/processed)
        while self._used_bytes > self.max_bytes and len(self._jpg_order) > 4:
            evict_idx, evict_sz = next(iter(self._jpg_order.items()))
            if evict_idx in (vidx, protect_idx):
                if len(self._jpg_order) <= 1:
                    break
                self._jpg_order.move_to_end(evict_idx)
                continue
            self._jpg_order.pop(evict_idx, None)
            self._used_bytes -= evict_sz
            s = self._slots.get(evict_idx)
            if s is not None:
                s.jpg = None
                s.raw_jpg = None

    def _remember_raw(self, vidx: int, raw_frame: np.ndarray) -> None:
        self._recent_raw[vidx] = raw_frame
        self._recent_raw.move_to_end(vidx)
        while len(self._recent_raw) > self.recent_raw_limit:
            self._recent_raw.popitem(last=False)

    def _get_clean_unlocked(self, vidx: int) -> np.ndarray | None:
        raw = self._recent_raw.get(vidx)
        if raw is not None:
            return raw
        slot = self._slots.get(vidx)
        if slot is None:
            return None
        if slot.raw_jpg is not None:
            return self._decode(slot.raw_jpg)
        if not slot.annotated and slot.jpg is not None:
            return self._decode(slot.jpg)
        return None

    # ------------------------------------------------------------------ nạp & truy xuất frame
    def store_raw(self, vidx: int, raw_frame: np.ndarray, provisional_tracks: Sequence = ()) -> tuple[np.ndarray, bool, bool, tuple]:
        """Lưu một frame gốc mới đọc từ file video vào RAM.
        Nếu đang có `provisional_tracks` (kết quả AI hiện hành trong khi chờ lượt quét tiếp theo),
        vẽ tạm lên bản hiển thị trong RAM để video không bị nhấp nháy giữa 2 lượt AI,
        nhưng vẫn giữ `raw_frame` sạch để khi lượt AI của frame này hoàn tất sẽ vẽ chính xác đè lên.
        Trả về: (display_frame, annotated, processed, tracks_tuple).
        """
        with self._lock:
            self._remember_raw(vidx, raw_frame)
            if vidx > self._max_buffered_idx:
                self._max_buffered_idx = vidx

            slot = self._slots.get(vidx)
            if slot is not None and slot.processed:
                # Đã có kết quả chốt từ trước (ví dụ byte JPEG từng bị evict rồi đọc lại từ đĩa)
                if slot.tracks:
                    drawn = draw_tracks_on_frame(raw_frame, slot.tracks, copy=True)
                    slot.jpg = self._encode(drawn)
                    slot.raw_jpg = None
                    slot.annotated = True
                    self._account_slot(vidx, slot)
                    return drawn, True, True, slot.tracks
                slot.jpg = self._encode(raw_frame)
                slot.raw_jpg = None
                slot.annotated = False
                self._account_slot(vidx, slot)
                return raw_frame, False, True, ()

            if slot is None:
                slot = FrameSlot()
                self._slots[vidx] = slot

            raw_bytes = self._encode(raw_frame)
            tracks_tup = tuple(provisional_tracks) if provisional_tracks else ()
            if tracks_tup:
                drawn = draw_tracks_on_frame(raw_frame, tracks_tup, copy=True)
                slot.jpg = self._encode(drawn)
                slot.raw_jpg = raw_bytes
                slot.annotated = True
                slot.tracks = tracks_tup
                self._account_slot(vidx, slot)
                return drawn, True, False, tracks_tup

            slot.jpg = raw_bytes
            slot.raw_jpg = None
            slot.annotated = False
            slot.tracks = ()
            self._account_slot(vidx, slot)
            return raw_frame, False, False, ()

    def get_frame_for_playback(self, vidx: int) -> tuple[np.ndarray | None, bool, bool, tuple]:
        """Đọc frame `vidx` từ RAM để phát / tua.
        Trả về (frame, annotated, processed, tracks); frame=None nếu frame chưa có byte JPEG trong RAM.
        """
        with self._lock:
            slot = self._slots.get(vidx)
            if slot is None or slot.jpg is None:
                return None, False, (slot.processed if slot else False), (slot.tracks if slot else ())
            self._jpg_order.move_to_end(vidx)
            frame = self._decode(slot.jpg)
            if frame is None:
                return None, False, slot.processed, slot.tracks
            return frame, slot.annotated, slot.processed, slot.tracks

    def get_clean_frame(self, vidx: int) -> np.ndarray | None:
        """Lấy frame gốc chưa vẽ box cho AI / đăng ký khuôn mặt / tính histogram focus."""
        with self._lock:
            return self._get_clean_unlocked(vidx)

    # ------------------------------------------------------------------ lưu kết quả AI vào RAM
    def apply_ai_result(self, start_vidx: int, end_vidx: int, tracks: Sequence,
                        finalize: bool = True, current_vidx: int = -1) -> np.ndarray | None:
        """Vẽ kết quả AI `tracks` lên dải frame `[start_vidx .. end_vidx]` đang có trong RAM và lưu lại.
        Nếu `current_vidx` nằm trong dải được cập nhật, trả về ảnh BGR mới của `current_vidx` để UI cập nhật ngay.
        """
        if end_vidx < start_vidx:
            return None
        tracks_tup = tuple(tracks) if tracks else ()
        updated_current: np.ndarray | None = None

        with self._lock:
            for vidx in range(max(0, start_vidx), end_vidx + 1):
                slot = self._slots.get(vidx)
                if slot is None:
                    continue
                if slot.processed and finalize:
                    # Không vẽ đè lên frame đã chốt trước đó trừ khi nó chỉ mới vẽ tạm (processed=False)
                    continue

                if tracks_tup:
                    clean = self._get_clean_unlocked(vidx)
                    if clean is None:
                        continue
                    drawn = draw_tracks_on_frame(clean, tracks_tup, copy=True)
                    slot.jpg = self._encode(drawn)
                    slot.annotated = True
                    slot.tracks = tracks_tup
                    if finalize:
                        slot.processed = True
                        slot.raw_jpg = None  # đã chốt kết quả AI -> giải phóng bản raw_jpg phụ để tiết kiệm RAM
                    self._account_slot(vidx, slot, protect_idx=current_vidx)
                    if vidx == current_vidx:
                        updated_current = drawn
                else:
                    # AI xác nhận không có người trong khung này -> đảm bảo giữ khung sạch
                    if slot.annotated:
                        clean = self._get_clean_unlocked(vidx)
                        if clean is not None:
                            slot.jpg = slot.raw_jpg or self._encode(clean)
                            if vidx == current_vidx:
                                updated_current = clean
                    slot.annotated = False
                    slot.tracks = ()
                    if finalize:
                        slot.processed = True
                        slot.raw_jpg = None
                    self._account_slot(vidx, slot, protect_idx=current_vidx)

        return updated_current

    def mark_idle_range(self, start_vidx: int, end_vidx: int) -> None:
        """Đánh dấu dải frame không có chuyển động/không có người là đã xử lý (0 tốn CPU mã hoá lại)."""
        if end_vidx < start_vidx:
            return
        with self._lock:
            for vidx in range(max(0, start_vidx), end_vidx + 1):
                slot = self._slots.get(vidx)
                if slot is not None and not slot.processed and not slot.annotated:
                    slot.processed = True
                    slot.raw_jpg = None
                    self._account_slot(vidx, slot)

    # ------------------------------------------------------------------ thống kê
    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    @property
    def cached_frame_count(self) -> int:
        with self._lock:
            return len(self._jpg_order)

    def buffered_ratio(self, total_frames: int) -> float:
        if total_frames <= 0:
            return 0.0
        with self._lock:
            if self._max_buffered_idx < 0:
                return 0.0
            return min(1.0, (self._max_buffered_idx + 1) / float(total_frames))

    def is_processed(self, vidx: int) -> bool:
        with self._lock:
            s = self._slots.get(vidx)
            return bool(s and s.processed)

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self._jpg_order.clear()
            self._recent_raw.clear()
            self._used_bytes = 0
            self._max_buffered_idx = -1
