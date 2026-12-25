"""Unit & Integration tests cho tính năng:
  1. Đệm video trong RAM (RamVideoBuffer) + vẽ kết quả AI tiếng Việt vào frame trong RAM.
  2. InputManager với file video: Pause/Play, Tua (Seek), và phát lại sau khi kết thúc (ENDED).
  3. SmartVisionPipeline: quét AI -> vẽ & lưu kết quả vào video RAM -> tua lại không cần quét lại AI.
  4. Giao diện VideoGrid / VideoTile: chỉ ô video đang được focus mới hiện thanh thời gian & nút Pause.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from BusinessLayer.input_manager import InputManager, SourceKind, Status
from BusinessLayer.pipeline import SmartVisionPipeline, SourceView, TrackView
from BusinessLayer.video_buffer import BGR_KNOWN, RamVideoBuffer, draw_tracks_on_frame
from DataLayer.vector_db import FaceDatabase
from Utils.config import Config
from Utils.event_bus import EventBus


def _make_temp_video(path: Path, num_frames: int = 24, fps: float = 20.0, size=(320, 240)) -> None:
    """Tạo một file video ngắn hợp lệ để kiểm thử."""
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), "Không mở được VideoWriter để tạo video test"
    for i in range(num_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Vẽ một khối sáng di chuyển theo chỉ số khung để phân biệt từng frame
        x = 20 + (i * 8) % (w - 80)
        cv2.rectangle(img, (x, 40), (x + 50, 180), (180, 180, 180), -1)
        writer.write(img)
    writer.release()


class _FakeEngine:
    """Engine AI giả lập phục vụ kiểm thử tích hợp không cần GPU/model nặng."""
    device = "CPU-MOCK"
    face_device = "CPU-MOCK"

    def __init__(self):
        self.detect_calls = 0

    def set_person_conf(self, conf: float) -> None:
        pass

    def detect_persons(self, frame: np.ndarray) -> list[dict]:
        self.detect_calls += 1
        return [{"box": [30, 35, 110, 195], "confidence": 0.92}]

    def detect_persons_roi(self, frame: np.ndarray, roi) -> list[dict]:
        self.detect_calls += 1
        return [{"box": [30, 35, 110, 195], "confidence": 0.92}]

    def process_faces(self, frame: np.ndarray, person_box) -> list[dict]:
        return []

    def largest_face(self, frame: np.ndarray):
        return None


# ===========================================================================
# 1. Kiểm thử vẽ kết quả AI & RamVideoBuffer
# ===========================================================================
class TestRamVideoBuffer(unittest.TestCase):
    def test_draw_tracks_vietnamese_and_box(self):
        """draw_tracks_on_frame phải vẽ box và nhãn tiếng Việt lên bản sao, không sửa ảnh gốc."""
        raw = np.zeros((240, 320, 3), dtype=np.uint8)
        tv = TrackView(
            track_id=1,
            box=(40, 50, 140, 200),
            label="Nguyễn Văn Trường",
            kind="known",
            score=0.87,
            face_box=(65, 58, 115, 105),
        )
        drawn = draw_tracks_on_frame(raw, [tv], copy=True)
        self.assertEqual(int(raw.sum()), 0, "Ảnh gốc không được bị thay đổi khi copy=True")
        self.assertGreater(int(drawn.sum()), 0, "Ảnh sau khi vẽ phải chứa box và nhãn")
        # Cạnh trên của box người tại (90, 50) phải mang màu xanh lá BGR_KNOWN
        px = drawn[50, 90]
        self.assertGreater(int(px[1]), 150)  # kênh G cao

    def test_store_and_apply_ai_result_in_ram(self):
        """Lưu frame gốc vào RAM -> cập nhật kết quả AI -> đọc lại từ RAM phải có hình đã vẽ."""
        buf = RamVideoBuffer(max_mb=64, jpeg_quality=90)
        raw0 = np.zeros((200, 300, 3), dtype=np.uint8)
        raw1 = np.zeros((200, 300, 3), dtype=np.uint8)
        buf.store_raw(0, raw0)
        buf.store_raw(1, raw1)

        tv = TrackView(track_id=2, box=(20, 30, 120, 170), label="NGƯỜI LẠ", kind="unknown", score=0.41)
        updated = buf.apply_ai_result(0, 1, [tv], finalize=True, current_vidx=1)
        self.assertIsNotNone(updated)

        for idx in (0, 1):
            frame, annotated, processed, tracks = buf.get_frame_for_playback(idx)
            self.assertIsNotNone(frame)
            self.assertTrue(annotated)
            self.assertTrue(processed)
            self.assertEqual(len(tracks), 1)
            self.assertEqual(tracks[0].label, "NGƯỜI LẠ")
            # Kiểm tra ảnh giải mã từ JPEG trong RAM thực sự đã có pixel đỏ của box
            self.assertGreater(int(frame.max()), 100)


# ===========================================================================
# 2. Kiểm thử InputManager (RAM playback, Pause/Play, Seek, Replay sau ENDED)
# ===========================================================================
class TestInputManagerVideoControls(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.video_path = Path(self._tmpdir.name) / "sample.avi"
        _make_temp_video(self.video_path, num_frames=20, fps=25.0)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_pause_seek_and_replay_from_ram(self):
        inp = InputManager(str(self.video_path), kind=SourceKind.FILE, name="sample.avi")
        inp.start()
        try:
            # Chờ video đọc được ít nhất vài khung
            deadline = time.time() + 3.0
            while inp.current_frame_idx < 3 and time.time() < deadline:
                time.sleep(0.02)
            self.assertGreaterEqual(inp.current_frame_idx, 3)
            self.assertGreater(inp.duration_sec, 0.5)

            # Tạm dừng
            self.assertTrue(inp.set_paused(True))
            self.assertTrue(inp.paused)
            time.sleep(0.08)
            idx_paused = inp.current_frame_idx
            time.sleep(0.12)
            self.assertEqual(inp.current_frame_idx, idx_paused, "Khi paused chỉ số khung không được tự tăng")

            # Tua về khung đầu tiên trong khi đang tạm dừng
            inp.seek_frame(0)
            deadline = time.time() + 1.5
            while inp.current_frame_idx != 0 and time.time() < deadline:
                time.sleep(0.02)
            self.assertEqual(inp.current_frame_idx, 0)
            self.assertTrue(inp.paused)

            # Tua gần cuối rồi tiếp tục phát cho tới ENDED
            inp.seek_ratio(0.85)
            time.sleep(0.06)
            inp.set_paused(False)
            deadline = time.time() + 3.0
            while inp.status != Status.ENDED and time.time() < deadline:
                time.sleep(0.03)
            self.assertEqual(inp.status, Status.ENDED)
            self.assertAlmostEqual(inp.progress, 1.0, places=2)

            # Bấm toggle_pause() khi đã ENDED -> phải tự phát lại từ khung 0 từ RAM
            inp.toggle_pause()
            deadline = time.time() + 2.0
            restarted = False
            while time.time() < deadline:
                if inp.status == Status.RUNNING and 0 <= inp.current_frame_idx < 10:
                    restarted = True
                    break
                time.sleep(0.02)
            self.assertTrue(restarted, "Phải phát lại được từ đầu sau khi video ENDED")
        finally:
            inp.stop()


# ===========================================================================
# 3. Kiểm thử tích hợp Pipeline: AI vẽ lưu vào RAM & không quét lại khi tua về
# ===========================================================================
class TestPipelineRamVideoIntegration(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.video_path = Path(self._tmpdir.name) / "ai_video.avi"
        _make_temp_video(self.video_path, num_frames=18, fps=15.0)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_pipeline_draws_into_ram_and_skips_rescan_on_rewind(self):
        fake_engine = _FakeEngine()
        cfg = Config({
            "detection": {"ai_fps": 15, "idle_ai_fps": 5, "no_person_timeout": 2.0, "motion_hold": 1.0},
            "motion": {"fps": 20, "confirm_frames": 2},
            "events": {"save_snapshot": False},
            "discord": {"notify_video": False},
            "video": {"ram_cache_mb": 64, "jpeg_quality": 85},
        })
        db = FaceDatabase(Path(self._tmpdir.name) / "faces.json")
        pipeline = SmartVisionPipeline(cfg, db=db, bus=EventBus(), engine_factory=lambda: fake_engine)
        pipeline.start()
        try:
            self.assertTrue(pipeline.ai_ready.wait(timeout=2.0))
            sid = pipeline.add_source(str(self.video_path), kind=SourceKind.FILE)

            # Chờ video phát hết lượt đầu để toàn bộ frame được quét và vẽ vào RAM
            ctx = pipeline._sources[sid]
            deadline = time.time() + 4.0
            while ctx.input.status != Status.ENDED and time.time() < deadline:
                time.sleep(0.03)
            time.sleep(0.1)  # chờ lượt AI cuối cùng commit vào RAM

            self.assertGreater(fake_engine.detect_calls, 0)
            buf = ctx.input.ram_buffer
            self.assertIsNotNone(buf)
            # Phải có các frame đã được đánh dấu processed và annotated trong RAM
            annotated_frames = 0
            for i in range(ctx.input.total_frames):
                _, ann, proc, _ = buf.get_frame_for_playback(i)
                if ann and proc:
                    annotated_frames += 1
            self.assertGreater(annotated_frames, 0, "Phải có các frame được vẽ kết quả AI và lưu trong RAM")

            # Đánh dấu tất cả các frame còn lại là processed (nếu có khung cuối giữa 2 nhịp AI) rồi kiểm tra tua lại
            calls_before_rewind = fake_engine.detect_calls
            # Tua về một frame đã có kết quả AI vẽ sẵn trong RAM
            target_idx = next(
                i for i in range(ctx.input.total_frames)
                if buf.get_frame_for_playback(i)[1] and buf.get_frame_for_playback(i)[2]
            )
            ctx.input.seek_frame(target_idx)
            time.sleep(0.12)

            view = pipeline.get_view(sid)
            self.assertIsNotNone(view)
            self.assertTrue(view.frame_annotated, "Frame tua lại từ RAM phải báo đã được vẽ kết quả AI")
            self.assertGreaterEqual(len(view.tracks), 1)
            self.assertEqual(
                fake_engine.detect_calls,
                calls_before_rewind,
                "Tua về frame đã xử lý trong RAM không được gọi lại model AI",
            )
        finally:
            pipeline.stop()


# ===========================================================================
# 4. Kiểm thử Giao diện: Chỉ ô video đang focus mới hiện thanh thời gian & Pause
# ===========================================================================
class TestFocusedVideoControlsUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_only_focused_video_tile_shows_controls(self):
        from PresentLayer.Component.video_grid import VideoGrid

        class _StubPipeline:
            def get_view(self, sid: str, aspect=None):
                kind = SourceKind.WEBCAM if sid == "cam1" else SourceKind.FILE
                return SourceView(
                    source_id=sid, name=sid, kind=kind, status=Status.RUNNING,
                    frame_id=1, frame=np.zeros((120, 160, 3), dtype=np.uint8),
                    fps=25.0, progress=0.4, gate="active", ai_ms=12.0,
                    paused=False, position_sec=12.0, duration_sec=30.0,
                    buffered_progress=0.6, frame_annotated=True,
                )

        grid = VideoGrid(_StubPipeline(), per_page=4)
        grid.resize(900, 600)
        grid.show()

        # Trường hợp 1: Chỉ có 1 video trên màn hình -> tự động có thanh điều khiển
        grid.set_sources([("vid1", "a.mp4", SourceKind.FILE)])
        grid.refresh()
        self.assertFalse(grid._tiles["vid1"].controls.isHidden())
        self.assertEqual(grid._tiles["vid1"].controls.lbl_time.text(), "00:12 / 00:30")

        # Trường hợp 2: Có 2 video -> chỉ video đang được chọn (selected) có thanh điều khiển, ô còn lại ẩn
        grid.set_sources([("vid1", "a.mp4", SourceKind.FILE), ("vid2", "b.mp4", SourceKind.FILE)])
        grid.select_source("vid1")
        grid.refresh()
        self.assertFalse(grid._tiles["vid1"].controls.isHidden())
        self.assertTrue(grid._tiles["vid2"].controls.isHidden())

        # Nhấp chuyển chọn sang vid2 -> vid2 hiện thanh điều khiển, vid1 ẩn đi
        grid.select_source("vid2")
        grid.refresh()
        self.assertTrue(grid._tiles["vid1"].controls.isHidden())
        self.assertFalse(grid._tiles["vid2"].controls.isHidden())

        # Trường hợp 3: Thêm camera và chọn ô camera -> cả camera lẫn các video không chọn đều ẩn thanh thời gian
        grid.set_sources([
            ("vid1", "a.mp4", SourceKind.FILE),
            ("cam1", "Camera 0", SourceKind.WEBCAM),
        ])
        grid.select_source("cam1")
        grid.refresh()
        self.assertTrue(grid._tiles["cam1"].controls.isHidden(), "Nguồn camera không được hiện thanh thời gian")
        self.assertTrue(grid._tiles["vid1"].controls.isHidden(), "Video không được focus phải ẩn thanh thời gian")

        grid.close()


if __name__ == "__main__":
    unittest.main()
