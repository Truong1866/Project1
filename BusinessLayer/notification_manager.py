"""Quản lý tập trung các kênh gửi thông báo (Discord Webhook & Telegram Bot).

Cho phép:
  * Bật/tắt độc lập từng kênh (Discord, Telegram Bot) hoặc bật cả hai cùng lúc ngay trên giao diện.
  * Cập nhật nóng thông tin kết nối (Webhook URL, Bot Token, Chat ID, khoảng cách giữa 2 tin)
    mà không cần khởi động lại ứng dụng.
  * Lưu bền vững cấu hình vào `config.local.yaml` (đã nằm trong .gitignore để bảo mật token).
  * Gửi tin nhắn kiểm tra kết nối ("Gửi thử") cho từng kênh với phản hồi lỗi rõ ràng bằng tiếng Việt.
"""
from __future__ import annotations

import threading
import time

from BusinessLayer.discord_notifier import DiscordNotifier, parse_webhooks
from BusinessLayer.telegram_notifier import TelegramNotifier, parse_chat_ids, validate_bot_token
from Utils.config import Config
from Utils.event_bus import EventBus
from Utils.logger import get_logger

log = get_logger("NotifyMgr")


class NotificationManager:
    def __init__(self, cfg: Config, bus: EventBus):
        self.cfg = cfg
        self.bus = bus
        self._lock = threading.RLock()

        dc = cfg.section("discord")
        tg = cfg.section("telegram")

        # Lưu nguyên chuỗi người dùng đã cấu hình để hiển thị lại trên UI
        raw_hooks = dc.get("web_hooks") or []
        if isinstance(raw_hooks, list):
            self._discord_webhooks_text = ", ".join(str(h).strip() for h in raw_hooks if str(h).strip())
        else:
            self._discord_webhooks_text = str(raw_hooks).strip()
        valid_hooks, _ = parse_webhooks(self._discord_webhooks_text)

        # Nếu chưa có webhook nào được cấu hình thì mặc định trạng thái công tắc trên UI là Tắt;
        # nếu đã có webhook hợp lệ và config không tắt thì bật sẵn.
        self._discord_enabled = bool(dc.get("enabled", True)) and bool(valid_hooks)

        self._telegram_bot_token = str(tg.get("bot_token", "") or "").strip()
        raw_cids = tg.get("chat_id", "")
        if isinstance(raw_cids, list):
            self._telegram_chat_id = ", ".join(str(c).strip() for c in raw_cids if str(c).strip())
        else:
            self._telegram_chat_id = str(raw_cids or "").strip()
        valid_tok = validate_bot_token(self._telegram_bot_token)
        valid_cids, _ = parse_chat_ids(self._telegram_chat_id)
        self._telegram_enabled = bool(tg.get("enabled", False)) and bool(valid_tok) and bool(valid_cids)

        self._min_interval_sec = max(1.0, float(dc.get("min_interval_sec", tg.get("min_interval_sec", 2.0))))

        self.discord = DiscordNotifier(
            webhooks=valid_hooks,
            min_interval=self._min_interval_sec,
            enabled=self._discord_enabled,
        )
        self.telegram = TelegramNotifier(
            bot_token=valid_tok,
            chat_ids=valid_cids,
            min_interval=self._min_interval_sec,
            enabled=self._telegram_enabled,
        )

        self.discord.attach(bus)
        self.telegram.attach(bus)

    @classmethod
    def from_config(cls, cfg: Config, bus: EventBus) -> "NotificationManager":
        mgr = cls(cfg, bus)
        mgr.start()
        return mgr

    def start(self) -> None:
        self.discord.start()
        self.telegram.start()
        log.info(
            "NotificationManager sẵn sàng (Discord: %s | Telegram: %s).",
            "BẬT" if self.discord.is_active else "TẮT",
            "BẬT" if self.telegram.is_active else "TẮT",
        )

    def stop(self) -> None:
        self.discord.stop()
        self.telegram.stop()

    # ------------------------------------------------------------------ đọc / ghi cấu hình từ UI
    def get_settings(self) -> dict:
        with self._lock:
            return {
                "discord_enabled": self._discord_enabled,
                "discord_webhooks": self._discord_webhooks_text,
                "telegram_enabled": self._telegram_enabled,
                "telegram_bot_token": self._telegram_bot_token,
                "telegram_chat_id": self._telegram_chat_id,
                "min_interval_sec": self._min_interval_sec,
            }

    def update_settings(self, *, persist: bool = True, **kw) -> tuple[bool, str]:
        """Áp dụng thay đổi từ giao diện (bật/tắt kênh, thông tin kết nối, giãn cách) và lưu vào config.local.yaml."""
        with self._lock:
            if "discord_enabled" in kw:
                self._discord_enabled = bool(kw["discord_enabled"])
            if "discord_webhooks" in kw:
                self._discord_webhooks_text = str(kw["discord_webhooks"] or "").strip()
            if "telegram_enabled" in kw:
                self._telegram_enabled = bool(kw["telegram_enabled"])
            if "telegram_bot_token" in kw:
                self._telegram_bot_token = str(kw["telegram_bot_token"] or "").strip()
            if "telegram_chat_id" in kw:
                self._telegram_chat_id = str(kw["telegram_chat_id"] or "").strip()
            if "min_interval_sec" in kw:
                self._min_interval_sec = max(0.5, float(kw["min_interval_sec"]))

            valid_hooks, invalid_hooks = parse_webhooks(self._discord_webhooks_text)
            clean_tok = validate_bot_token(self._telegram_bot_token)
            valid_cids, invalid_cids = parse_chat_ids(self._telegram_chat_id)

            self.discord.configure(
                enabled=self._discord_enabled,
                webhooks=valid_hooks,
                min_interval=self._min_interval_sec,
            )
            self.telegram.configure(
                enabled=self._telegram_enabled,
                bot_token=clean_tok,
                chat_ids=valid_cids,
                min_interval=self._min_interval_sec,
            )

            patch = {
                "discord": {
                    "enabled": self._discord_enabled,
                    "min_interval_sec": self._min_interval_sec,
                    "web_hooks": valid_hooks if valid_hooks else (
                        [self._discord_webhooks_text] if self._discord_webhooks_text else []
                    ),
                },
                "telegram": {
                    "enabled": self._telegram_enabled,
                    "min_interval_sec": self._min_interval_sec,
                    "bot_token": self._telegram_bot_token,
                    "chat_id": self._telegram_chat_id,
                },
            }
            if "notify_video" in kw:
                patch["discord"]["notify_video"] = bool(kw["notify_video"])

            if persist:
                try:
                    self.cfg.update_local(patch)
                except Exception:
                    log.exception("Không lưu được cấu hình thông báo vào config.local.yaml")
                    return False, "Đã áp dụng tạm thời nhưng không ghi được file config.local.yaml."

            warnings = []
            if self._discord_enabled:
                if invalid_hooks:
                    warnings.append("Webhook Discord chưa đúng định dạng https://")
                elif not valid_hooks:
                    warnings.append("Chưa nhập Discord Webhook URL")
            if self._telegram_enabled:
                if not self._telegram_bot_token:
                    warnings.append("Chưa nhập Telegram Bot Token")
                elif not clean_tok:
                    warnings.append("Telegram Bot Token chưa đúng định dạng")
                elif invalid_cids:
                    warnings.append("Telegram Chat ID chưa hợp lệ")
                elif not valid_cids:
                    warnings.append("Chưa nhập Telegram Chat ID")

            if warnings:
                return False, " · ".join(warnings)
            return True, "Đã lưu và áp dụng cài đặt thông báo."

    # ------------------------------------------------------------------ gửi tin nhắn thử
    @staticmethod
    def test_channel(channel: str, **creds) -> tuple[bool, str]:
        when = time.strftime("%H:%M:%S", time.localtime())
        sample = f"🔔 [Smart Vision {when}] Kết nối thông báo {channel.upper()} hoạt động tốt!"
        if channel == "discord":
            return DiscordNotifier.send_once(creds.get("discord_webhooks", ""), sample)
        if channel == "telegram":
            return TelegramNotifier.send_once(
                creds.get("telegram_bot_token", ""),
                creds.get("telegram_chat_id", ""),
                sample,
            )
        return False, f"Kênh thông báo không xác định: {channel}"
