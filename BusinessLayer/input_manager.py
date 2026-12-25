from __future__ import annotations

import os
import threading
import time
from typing import Sequence

# Dùng TCP cho RTSP để đỡ vỡ hình/mất gói. Phải đặt trước khi mở VideoCapture đầu tiên.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from BusinessLayer.video_buffer import RamVideoBuffer  # noqa: E402
from Utils.logger import get_logger  # noqa: E402

log = get_logger("Input")


class SourceKind:
    WEBCAM = "webcam"
    STREAM = "stream"
    FILE = "file"


class Status:
    CONNECTING = "connecting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    ENDED = "ended"
    ERROR = "error"
    STOPPED = "stopped"


def classify_source(source) -> str:
    if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        return SourceKind.WEBCAM
    s = str(source).strip().lower()
    if s.startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")):
        return SourceKind.STREAM
    return SourceKind.FILE


class InputManager:
    def __init__(self, source, kind: str | None = None, name: str | None = None,
                 loop: bool = False, reconnect_delay: float = 2.0,
                 ram_cache_mb: float = 512.0, jpeg_quality: int = 85):
        self.source = int(source) if isinstance(source, str) and source.strip().isdigit() else source
        self.kind = kind or classify_source(self.source)
        self.name = name or str(source)
        self.loop = loop
        self.reconnect_delay = reconnect_delay

        self.status = Status.CONNECTING
        self.fps = 0.0            # FPS khai báo của nguồn (dùng để canh nhịp file video)
        self.measured_fps = 0.0   # FPS thực tế đo được
        self.width = 0
        self.height = 0
        self.progress = 0.0       # 0..1, chỉ có nghĩa với file video
        self.total_frames = 0     # tổng số khung của file video

        self.ram_buffer: RamVideoBuffer | None = (
            RamVideoBuffer(max_mb=ram_cache_mb, jpeg_quality=jpeg_quality)
            if self.kind == SourceKind.FILE else None
        )

        self._lock = threading.RLock()
        self._frame: np.ndarray | None = None         # khung hiển thị (đã có kết quả AI nếu ở trong RAM)
        self._clean_frame: np.ndarray | None = None   # khung gốc sạch chưa vẽ box (cho AI / đăng ký mặt)
        self._frame_id = 0                            # tăng mỗi khi sang khung đầu vào mới
        self._render_id = 0                           # tăng mỗi khi hình hiển thị đổi (kể cả khi AI vừa vẽ đè)
        self._current_frame_idx = -1                  # chỉ số khung hiện tại trong video (0-based)
        self._frame_annotated = False                 # self._frame đã được vẽ box/nhãn AI chưa
        self._frame_processed = False                 # khung hiện tại đã qua AI quét xong trong RAM chưa
        self._frame_tracks: tuple = ()                # snapshot tracks của khung hiện tại trong RAM
        self._seek_epoch = 0                          # tăng mỗi lần tua / phát lại từ đầu
        self._live_tracks: tuple = ()                 # tracks tạm thời giữa 2 lượt AI trong cùng seek_epoch
        self._live_tracks_epoch = -1

        self._ctrl_cond = threading.Condition()
        self._paused = False
        self._seek_target: int | None = None
        self._cap_pos = 0

        self._last_pub = 0.0
        self._stop_evt = threading.Event()
        self._cap = None
        self._thread = threading.Thread(target=self._run, name=f"Input-{self.name}", daemon=True)

    # ------------------------------------------------------------------ vòng đời & thuộc tính
    @property
    def is_live(self) -> bool:
        return self.kind != SourceKind.FILE

    @property
    def ended(self) -> bool:
        return self.status == Status.ENDED

    @property
    def paused(self) -> bool:
        return self._paused if self.kind == SourceKind.FILE else False

    @property
    def current_frame_idx(self) -> int:
        with self._lock:
            return self._current_frame_idx

    @property
    def seek_epoch(self) -> int:
        with self._lock:
            return self._seek_epoch

    @property
    def duration_sec(self) -> float:
        if self.kind != SourceKind.FILE or self.fps <= 0 or self.total_frames <= 0:
            return 0.0
        return self.total_frames / self.fps

    @property
    def position_sec(self) -> float:
        if self.kind != SourceKind.FILE or self.fps <= 0:
            return 0.0
        idx = self.current_frame_idx
        if idx < 0:
            return 0.0
        dur = self.duration_sec
        pos = (idx + 1) / self.fps
        return min(dur, pos) if dur > 0 else pos

    @property
    def buffered_progress(self) -> float:
        if self.ram_buffer is None or self.total_frames <= 0:
            return 0.0
        return self.ram_buffer.buffered_ratio(self.total_frames)

    def start(self) -> "InputManager":
        log.info("[%s] Bắt đầu đọc (%s): %s", self.name, self.kind, self.source)
        self._thread.start()
        return self

    def stop(self, wait: bool = True) -> None:
        self._stop_evt.set()
        with self._ctrl_cond:
            self._ctrl_cond.notify_all()
        if wait and self._thread.is_alive():
            self._thread.join(timeout=2.0)  # luồng sở hữu cap nên tự release khi thoát
        if self.ram_buffer is not None:
            self.ram_buffer.clear()
        self.status = Status.STOPPED

    # ------------------------------------------------------------------ điều khiển phát video (Pause / Tua)
    def set_paused(self, paused: bool) -> bool:
        """Tạm dừng / tiếp tục phát cho nguồn video file. Trả về trạng thái paused mới."""
        if self.kind != SourceKind.FILE:
            return False
        paused = bool(paused)
        with self._ctrl_cond:
            if not paused and (self.status == Status.ENDED or
                               (self.total_frames > 0 and self.current_frame_idx >= self.total_frames - 1)):
                # Đang ở cuối video mà bấm Play -> phát lại từ đầu từ bộ đệm RAM
                self._seek_target = 0
                self.status = Status.RUNNING
            self._paused = paused
            if paused:
                self.measured_fps = 0.0
                self._last_pub = 0.0
            self._ctrl_cond.notify_all()
        return self._paused

    def toggle_pause(self) -> bool:
        """Đảo trạng thái Play/Pause của video file. Trả về trạng thái paused mới."""
        if self.kind != SourceKind.FILE:
            return False
        want_pause = not (self._paused or self.status == Status.ENDED)
        return self.set_paused(want_pause)

    def seek_frame(self, frame_idx: int) -> None:
        """Tua tới khung `frame_idx` (0-based) cho nguồn video file."""
        if self.kind != SourceKind.FILE:
            return
        target = max(0, int(frame_idx))
        if self.total_frames > 0:
            target = min(target, self.total_frames - 1)
        with self._ctrl_cond:
            self._seek_target = target
            self._ctrl_cond.notify_all()

    def seek_ratio(self, ratio: float) -> None:
        """Tua theo tỉ lệ thanh thời gian 0.0 .. 1.0."""
        if self.kind != SourceKind.FILE or self.total_frames <= 0:
            return
        r = min(1.0, max(0.0, float(ratio)))
        target = int(round(r * max(0, self.total_frames - 1)))
        self.seek_frame(target)

    # ------------------------------------------------------------------ truy xuất khung hình & đồng bộ AI -> RAM
    def get_frame(self):
        """Trả về (frame_id, frame) phục vụ tương thích ngược."""
        with self._lock:
            return self._frame_id, self._frame

    def get_clean_frame(self):
        """Trả về (frame_id, clean_frame) chưa vẽ box để AI / đăng ký mặt / focus xử lý chuẩn xác."""
        with self._lock:
            fid = self._frame_id
            vidx = self._current_frame_idx
            clean = self._clean_frame
            fallback = self._frame
        if clean is not None:
            return fid, clean
        if self.ram_buffer is not None and vidx >= 0:
            buf_clean = self.ram_buffer.get_clean_frame(vidx)
            if buf_clean is not None:
                return fid, buf_clean
        return fid, fallback

    def get_view_snapshot(self) -> dict:
        """Ảnh chụp nguyên tử dữ liệu hiển thị cho UI (SourceView)."""
        with self._lock:
            return {
                "render_id": self._render_id,
                "frame": self._frame,
                "video_idx": self._current_frame_idx,
                "annotated": self._frame_annotated,
                "processed": self._frame_processed,
                "tracks": self._frame_tracks,
                "seek_epoch": self._seek_epoch,
            }

    def get_motion_snapshot(self) -> dict:
        """Ảnh chụp nguyên tử cho luồng Motion/AI."""
        with self._lock:
            return {
                "frame_id": self._frame_id,
                "clean_frame": self._clean_frame if self._clean_frame is not None else self._frame,
                "video_idx": self._current_frame_idx,
                "annotated": self._frame_annotated,
                "processed": self._frame_processed,
                "tracks": self._frame_tracks,
                "seek_epoch": self._seek_epoch,
            }

    def commit_ai_result(self, start_vidx: int, ai_vidx: int, tracks: Sequence, seek_epoch: int) -> None:
        """Khi AI quét xong `ai_vidx`, vẽ và lưu kết quả vào các frame tương ứng trong video RAM."""
        if self.ram_buffer is None or ai_vidx < 0:
            return
        tracks_tup = tuple(tracks) if tracks else ()
        with self._lock:
            same_epoch = (seek_epoch == self._seek_epoch)
            cur_idx = self._current_frame_idx if same_epoch else -1
            if same_epoch:
                self._live_tracks = tracks_tup
                self._live_tracks_epoch = seek_epoch

        eff_start = max(0, min(start_vidx, ai_vidx)) if same_epoch else ai_vidx
        u1 = self.ram_buffer.apply_ai_result(eff_start, ai_vidx, tracks_tup, finalize=True, current_vidx=cur_idx)
        u2 = None
        if same_epoch and cur_idx > ai_vidx:
            # Các frame vừa đọc thêm trong vài chục ms AI đang suy luận -> cập nhật hình tạm (finalize=False)
            u2 = self.ram_buffer.apply_ai_result(ai_vidx + 1, cur_idx, tracks_tup, finalize=False, current_vidx=cur_idx)

        updated_cur = u2 if u2 is not None else u1
        if same_epoch:
            with self._lock:
                if seek_epoch == self._seek_epoch and self._current_frame_idx == cur_idx and cur_idx >= eff_start:
                    if updated_cur is not None:
                        self._frame = updated_cur
                    self._frame_annotated = bool(tracks_tup)
                    self._frame_tracks = tracks_tup
                    if cur_idx <= ai_vidx:
                        self._frame_processed = True
                    self._render_id += 1

    def clear_live_tracks(self, seek_epoch: int) -> None:
        """Xoá tracks tạm khi cổng AI đóng (hết người)."""
        with self._lock:
            if seek_epoch == self._seek_epoch:
                self._live_tracks = ()

    def mark_idle_frames(self, start_vidx: int, end_vidx: int, seek_epoch: int) -> None:
        """Đánh dấu dải frame yên tĩnh (không có người) là đã xử lý trong RAM."""
        if self.ram_buffer is None or end_vidx < 0:
            return
        with self._lock:
            if seek_epoch != self._seek_epoch:
                return
            cur_idx = self._current_frame_idx
        self.ram_buffer.mark_idle_range(max(0, start_vidx), end_vidx)
        with self._lock:
            if seek_epoch == self._seek_epoch and start_vidx <= cur_idx <= end_vidx and not self._frame_annotated:
                self._frame_processed = True

    # ------------------------------------------------------------------ nội bộ
    def _bump_seek_epoch(self) -> None:
        with self._lock:
            self._seek_epoch += 1
            self._live_tracks = ()
            self._live_tracks_epoch = -1

    def _get_provisional_tracks(self) -> tuple:
        with self._lock:
            if self._live_tracks and self._live_tracks_epoch == self._seek_epoch:
                return self._live_tracks
            return ()

    def _publish(self, frame: np.ndarray, clean_frame: np.ndarray | None = None,
                 video_idx: int = -1, annotated: bool = False,
                 processed: bool = False, tracks: tuple = ()) -> None:
        now = time.perf_counter()
        with self._lock:
            self._frame = frame
            self._clean_frame = clean_frame
            self._current_frame_idx = video_idx
            self._frame_annotated = annotated
            self._frame_processed = processed
            self._frame_tracks = tracks
            self._frame_id += 1
            self._render_id += 1
            if video_idx >= 0 and self.total_frames > 0:
                self.progress = min(1.0, (video_idx + 1) / float(self.total_frames))
        if self._last_pub and not self._paused:
            dt = now - self._last_pub
            if dt > 0:
                inst = 1.0 / dt
                self.measured_fps = inst if self.measured_fps == 0 else 0.9 * self.measured_fps + 0.1 * inst
        self._last_pub = now

    def _open(self) -> bool:
        try:
            if self.kind == SourceKind.WEBCAM:
                backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
                cap = cv2.VideoCapture(int(self.source), backend)
            elif self.kind == SourceKind.STREAM:
                cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(str(self.source))
        except Exception:
            log.exception("[%s] Lỗi mở nguồn", self.name)
            return False
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1 or fps > 240:
            fps = 30.0
        self.fps = float(fps)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.kind == SourceKind.FILE:
            self.total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            self._cap_pos = 0
        self._cap = cap
        return True

    def _run(self) -> None:
        first = True
        while not self._stop_evt.is_set():
            self.status = Status.CONNECTING if first else Status.RECONNECTING
            first = False
            if not self._open():
                if self.kind == SourceKind.FILE:
                    log.error("[%s] Không mở được file: %s", self.name, self.source)
                    self.status = Status.ERROR
                    return
                log.warning("[%s] Không kết nối được, thử lại sau %.0fs", self.name, self.reconnect_delay)
                self.status = Status.RECONNECTING
                if self._stop_evt.wait(self.reconnect_delay):
                    break
                continue

            self.status = Status.RUNNING
            self._last_pub = 0.0
            try:
                finished = self._read_file() if self.kind == SourceKind.FILE else self._read_live()
            finally:
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
            if self.kind == SourceKind.FILE:
                if not self._stop_evt.is_set():
                    self.status = Status.ENDED if finished else Status.ERROR
                return
            if self._stop_evt.is_set():
                break
            log.warning("[%s] Mất tín hiệu, đang kết nối lại...", self.name)
            self.status = Status.RECONNECTING
            if self._stop_evt.wait(self.reconnect_delay):
                break
        self.status = Status.STOPPED

    def _read_live(self) -> bool:
        """Đọc liên tục để luôn có khung mới nhất. Trả về khi mất tín hiệu."""
        fails = 0
        while not self._stop_evt.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                fails += 1
                if fails >= 10:
                    return False
                time.sleep(0.05)
                continue
            fails = 0
            self._publish(frame, clean_frame=frame)
        return True

    def _fetch_file_frame(self, cap, idx: int):
        """Lấy frame `idx`: ưu tiên đọc từ bộ đệm RAM (đã có kết quả AI vẽ sẵn), chưa có mới giải mã từ file."""
        assert self.ram_buffer is not None
        ram_frame, annotated, processed, tracks = self.ram_buffer.get_frame_for_playback(idx)
        if ram_frame is not None:
            clean = None if processed else self.ram_buffer.get_clean_frame(idx)
            return ram_frame, clean, annotated, processed, tracks

        if self._cap_pos != idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._cap_pos = idx
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            return None, None, False, False, ()
        self._cap_pos = idx + 1

        provisional = self._get_provisional_tracks()
        disp, annotated, processed, tracks = self.ram_buffer.store_raw(
            idx, raw_frame, provisional_tracks=provisional
        )
        return disp, (None if processed else raw_frame), annotated, processed, tracks

    def _read_file(self) -> bool:
        """Phát file đúng FPS gốc kết hợp bộ đệm RAM, hỗ trợ Pause và Tua (Seek) mượt mà."""
        cap = self._cap
        interval = 1.0 / max(1.0, self.fps)
        idx = 0
        next_tick = time.perf_counter()

        while not self._stop_evt.is_set():
            seek_idx: int | None = None
            is_paused = False
            with self._ctrl_cond:
                if self._seek_target is not None:
                    seek_idx = self._seek_target
                    self._seek_target = None
                is_paused = self._paused

            # 1. Xử lý yêu cầu tua ngay lập tức (kể cả khi đang tạm dừng hoặc đã kết thúc)
            if seek_idx is not None:
                idx = max(0, seek_idx)
                if self.total_frames > 0:
                    idx = min(idx, self.total_frames - 1)
                self._bump_seek_epoch()
                disp, clean, annotated, processed, tracks = self._fetch_file_frame(cap, idx)
                if disp is not None:
                    if self.status == Status.ENDED and (self.total_frames <= 0 or idx < self.total_frames - 1 or not is_paused):
                        self.status = Status.RUNNING
                    elif self.status == Status.ENDED and is_paused and idx < max(1, self.total_frames - 1):
                        self.status = Status.RUNNING
                    self._last_pub = 0.0
                    self._publish(disp, clean_frame=clean, video_idx=idx,
                                  annotated=annotated, processed=processed, tracks=tracks)
                    idx += 1
                next_tick = time.perf_counter() + interval
                continue

            # 2. Đang tạm dừng (hoặc dừng ở cuối file chờ người dùng tua / bấm phát lại)
            if is_paused:
                self.measured_fps = 0.0
                self._last_pub = 0.0
                with self._ctrl_cond:
                    if self._paused and self._seek_target is None and not self._stop_evt.is_set():
                        self._ctrl_cond.wait(timeout=0.1)
                next_tick = time.perf_counter()
                continue

            # 3. Canh nhịp theo FPS gốc của video
            now = time.perf_counter()
            wait_s = next_tick - now
            if wait_s > 0:
                with self._ctrl_cond:
                    if not self._paused and self._seek_target is None and not self._stop_evt.is_set():
                        self._ctrl_cond.wait(timeout=wait_s)
                continue
            if -wait_s > 0.25:
                next_tick = now

            # 4. Đọc frame kế tiếp (từ RAM nếu đã đệm, hoặc giải mã từ file vào RAM)
            disp, clean, annotated, processed, tracks = self._fetch_file_frame(cap, idx)
            if disp is None:
                if idx > 0:
                    self.total_frames = idx
                self.progress = 1.0
                if self.loop:
                    idx = 0
                    self._bump_seek_epoch()
                    next_tick = time.perf_counter()
                    continue
                with self._ctrl_cond:
                    self.status = Status.ENDED
                    self._paused = True
                    self.measured_fps = 0.0
                    self._last_pub = 0.0
                continue

            if self.status == Status.ENDED:
                self.status = Status.RUNNING
            idx += 1
            if idx > self.total_frames:
                self.total_frames = idx
            self._publish(disp, clean_frame=clean, video_idx=idx - 1,
                          annotated=annotated, processed=processed, tracks=tracks)
            next_tick += interval

        return True
