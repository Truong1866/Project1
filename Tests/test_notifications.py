"""Unit & UI tests cho hệ thống thông báo đa kênh (Discord Webhook & Telegram Bot)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from BusinessLayer.discord_notifier import DiscordNotifier, parse_webhooks
from BusinessLayer.notification_manager import NotificationManager
from BusinessLayer.telegram_notifier import TelegramNotifier, parse_chat_ids, validate_bot_token
from Utils.config import Config
from Utils.event_bus import NOTIFY_MESSAGE, EventBus


class _DummyHTTPResponse:
    def __init__(self, body: bytes = b'{"ok": true}'):
        self._buf = io.BytesIO(body)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestNotificationParsers(unittest.TestCase):
    def test_parse_webhooks(self):
        valid, invalid = parse_webhooks(
            "https://discord.com/api/webhooks/111/aaa, http://insecure.local/hook, not_a_url"
        )
        self.assertEqual(valid, ["https://discord.com/api/webhooks/111/aaa"])
        self.assertEqual(len(invalid), 2)

    def test_validate_telegram_credentials(self):
        self.assertEqual(validate_bot_token("123456789:ABCdefGHIjkl_123-xyz"), "123456789:ABCdefGHIjkl_123-xyz")
        self.assertEqual(validate_bot_token("bot123456789:ABCdefGHIjkl_123-xyz"), "123456789:ABCdefGHIjkl_123-xyz")
        self.assertEqual(validate_bot_token("bad-token"), "")

        cids, bad = parse_chat_ids("123456, -100987654321, @my_alert_channel, bad#id")
        self.assertEqual(cids, ["123456", "-100987654321", "@my_alert_channel"])
        self.assertEqual(bad, ["bad#id"])


class TestNotificationManagerDelivery(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_independent_toggles_and_persistence(self):
        cfg = Config({"discord": {"enabled": False, "min_interval_sec": 0.05},
                      "telegram": {"enabled": False, "min_interval_sec": 0.05}}, root=self.root)
        bus = EventBus()
        mgr = NotificationManager.from_config(cfg, bus)
        calls: list[tuple[str, dict]] = []

        def _fake_urlopen(req, timeout=10):
            calls.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _DummyHTTPResponse()

        try:
            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                # 1. Cả hai đều tắt -> không gửi đi đâu
                bus.publish(NOTIFY_MESSAGE, text="#12:00:00 #1 vào")
                time.sleep(0.08)
                self.assertEqual(len(calls), 0)

                # 2. Chỉ bật Telegram Bot -> chỉ gửi tới Telegram
                ok, _ = mgr.update_settings(
                    discord_enabled=False,
                    telegram_enabled=True,
                    telegram_bot_token="123456789:ABCdefGHIjklMNOpqrs",
                    telegram_chat_id="-100555666",
                    min_interval_sec=0.05,
                )
                self.assertTrue(ok)
                bus.publish(NOTIFY_MESSAGE, text="#12:00:01 #2 #Trường vào")
                deadline = time.time() + 1.5
                while len(calls) < 1 and time.time() < deadline:
                    time.sleep(0.02)
                self.assertEqual(len(calls), 1)
                self.assertIn("api.telegram.org/bot123456789:ABCdefGHIjklMNOpqrs/sendMessage", calls[0][0])
                self.assertEqual(calls[0][1]["chat_id"], "-100555666")
                self.assertIn("#Trường vào", calls[0][1]["text"])

                # 3. Bật cả Discord lẫn Telegram Bot -> gửi đồng thời tới cả hai nơi
                calls.clear()
                ok, _ = mgr.update_settings(
                    discord_enabled=True,
                    discord_webhooks="https://discord.com/api/webhooks/999/secret_token",
                    telegram_enabled=True,
                    telegram_bot_token="123456789:ABCdefGHIjklMNOpqrs",
                    telegram_chat_id="-100555666",
                    min_interval_sec=0.05,
                )
                self.assertTrue(ok)
                bus.publish(NOTIFY_MESSAGE, text="#12:00:05 #3 ra")
                deadline = time.time() + 1.5
                while len(calls) < 2 and time.time() < deadline:
                    time.sleep(0.02)
                self.assertEqual(len(calls), 2)
                urls = [u for u, _ in calls]
                self.assertTrue(any("discord.com/api/webhooks" in u for u in urls))
                self.assertTrue(any("api.telegram.org/bot" in u for u in urls))

                # 4. Kiểm tra gửi tin nhắn thử (send_once)
                ok_dc, _ = NotificationManager.test_channel(
                    "discord", discord_webhooks="https://discord.com/api/webhooks/999/secret_token"
                )
                ok_tg, _ = NotificationManager.test_channel(
                    "telegram",
                    telegram_bot_token="123456789:ABCdefGHIjklMNOpqrs",
                    telegram_chat_id="-100555666",
                )
                self.assertTrue(ok_dc)
                self.assertTrue(ok_tg)
        finally:
            mgr.stop()

        # 5. Kiểm tra cấu hình đã lưu vào config.local.yaml và nạp lại chính xác
        reloaded = Config.load(root=self.root)
        self.assertTrue(reloaded.get("discord.enabled"))
        self.assertEqual(reloaded.get("discord.web_hooks"), ["https://discord.com/api/webhooks/999/secret_token"])
        self.assertTrue(reloaded.get("telegram.enabled"))
        self.assertEqual(reloaded.get("telegram.chat_id"), "-100555666")


class TestNotifySettingsUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_toggle_shows_and_hides_channel_input_fields(self):
        from PresentLayer.Component.settings_panel import SettingsPanel

        panel = SettingsPanel({
            "discord_enabled": False,
            "discord_webhooks": "",
            "telegram_enabled": False,
            "telegram_bot_token": "",
            "telegram_chat_id": "",
        })
        # Mở tab "Thông báo"
        notify_idx = next(i for i in range(panel.tabs.count()) if panel.tabs.tabText(i) == "Thông báo")
        panel.tabs.setCurrentIndex(notify_idx)
        panel.show()

        # Ban đầu cả hai kênh đều tắt -> cả hai vùng điền thông tin đều ẩn
        self.assertTrue(panel.discord_fields.isHidden())
        self.assertTrue(panel.telegram_fields.isHidden())

        received: list[dict] = []
        panel.notifySettingsChanged.connect(received.append)

        # Bật Discord -> hiện vùng điền Webhook URL, Telegram vẫn ẩn
        panel.sw_discord.setChecked(True)
        self.assertFalse(panel.discord_fields.isHidden())
        self.assertTrue(panel.telegram_fields.isHidden())
        self.assertTrue(received[-1]["discord_enabled"])

        # Bật Telegram Bot -> hiện vùng điền Bot Token + Chat ID
        panel.sw_telegram.setChecked(True)
        self.assertFalse(panel.discord_fields.isHidden())
        self.assertFalse(panel.telegram_fields.isHidden())
        self.assertTrue(received[-1]["telegram_enabled"])

        # Tắt lại Discord -> vùng điền Discord ẩn đi, Telegram vẫn hiển thị
        panel.sw_discord.setChecked(False)
        self.assertTrue(panel.discord_fields.isHidden())
        self.assertFalse(panel.telegram_fields.isHidden())

        panel.close()


if __name__ == "__main__":
    unittest.main()
