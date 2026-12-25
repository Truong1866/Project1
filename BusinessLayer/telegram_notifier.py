"""Gửi cảnh báo "người vào / ra / bị che khuất" qua Telegram Bot API.

  * Lắng nghe EventBus (NOTIFY_MESSAGE) trên luồng ngầm riêng, KHÔNG chặn luồng AI hay luồng Discord.
  * Sử dụng `urllib.request` chuẩn của Python (không cần cài thêm thư viện ngoài).
  * Chờ bằng Condition.wait(timeout): 0% CPU khi rảnh, gom dòng theo đợt và tôn trọng rate-limit HTTP 429.
  * Hỗ trợ cấu hình trực tiếp khi ứng dụng đang chạy (`configure`) và gửi thử (`send_once`).
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request

from Utils.event_bus import NOTIFY_MESSAGE, EventBus
from Utils.logger import get_logger

log = get_logger("Telegram")

MAX_LINES_PER_MSG = 20      # giới hạn Telegram 4096 ký tự / tin nhắn
MAX_PENDING = 200
_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]{10,}$")
_CHAT_ID_RE = re.compile(r"^(-?\d+|@[A-Za-z0-9_]{4,})$")


def validate_bot_token(token: str | None) -> str:
    """Làm sạch và kiểm tra định dạng Telegram Bot Token (vd: 123456789:ABCdef...). Trả về '' nếu không hợp lệ."""
    t = str(token or "").strip()
    if t.lower().startswith("bot") and ":" in t and t[3:4].isdigit():
        t = t[3:]
    return t if _TOKEN_RE.match(t) else ""


def parse_chat_ids(raw) -> tuple[list[str], list[str]]:
    """Tách và kiểm tra danh sách Chat ID (số nguyên âm/dương hoặc @channelusername).
    Trả về (danh_sách_hợp_lệ, danh_sách_không_hợp_lệ).
    """
    if not raw:
        return [], []
    if isinstance(raw, (int, float)):
        items = [str(int(raw))]
    elif isinstance(raw, str):
        items = [p.strip() for p in re.split(r"[,;\s]+", raw) if p.strip()]
    else:
        items = []
        for entry in raw:
            for p in re.split(r"[,;\s]+", str(entry)):
                if p.strip():
                    items.append(p.strip())
    valid, invalid = [], []
    for cid in items:
        if _CHAT_ID_RE.match(cid):
            if cid not in valid:
                valid.append(cid)
        else:
            invalid.append(cid)
    return valid, invalid


class TelegramNotifier:
    API_BASE = "https://api.telegram.org"

    def __init__(self, bot_token: str = "", chat_ids: list[str] | str | None = None,
                 min_interval: float = 2.0, timeout: float = 10.0, enabled: bool = False):
        self.bot_token: str = validate_bot_token(bot_token)
        valid_cids, _ = parse_chat_ids(chat_ids or [])
        self.chat_ids: list[str] = valid_cids
        self.enabled: bool = bool(enabled)
        self.min_interval = max(0.0, float(min_interval))
        self.timeout = float(timeout)

        self._cv = threading.Condition()
        self._pending: list[str] = []
        self._next_allowed = 0.0
        self._started = False
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="TelegramNotifier", daemon=True)

    @classmethod
    def from_config(cls, cfg, bus: EventBus) -> "TelegramNotifier | None":
        tg = cfg.section("telegram")
        token = validate_bot_token(tg.get("bot_token", ""))
        cids, _ = parse_chat_ids(tg.get("chat_id", ""))
        if not tg.get("enabled", False) or not token or not cids:
            log.info("Telegram: tắt hoặc chưa đủ bot_token / chat_id -> không gửi cảnh báo.")
            return None
        notifier = cls(token, cids, min_interval=float(tg.get("min_interval_sec", 2.0)), enabled=True)
        notifier.attach(bus)
        notifier.start()
        log.info("Telegram: bật cảnh báo (%d chat_id, cách nhau >= %.1fs).", len(cids), notifier.min_interval)
        return notifier

    @property
    def is_active(self) -> bool:
        with self._cv:
            return self.enabled and bool(self.bot_token) and bool(self.chat_ids)

    def configure(self, enabled: bool, bot_token: str, chat_ids: list[str] | str,
                  min_interval: float | None = None) -> None:
        """Cập nhật trạng thái bật/tắt, Bot Token và Chat ID ngay khi đang chạy."""
        clean_token = validate_bot_token(bot_token)
        valid_cids, _ = parse_chat_ids(chat_ids)
        with self._cv:
            self.enabled = bool(enabled)
            self.bot_token = clean_token
            self.chat_ids = valid_cids
            if min_interval is not None:
                self.min_interval = max(0.0, float(min_interval))
            if not self.enabled or not self.bot_token or not self.chat_ids:
                self._pending.clear()
            self._cv.notify_all()

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(NOTIFY_MESSAGE, self.on_message)

    def start(self) -> None:
        with self._cv:
            if self._started:
                return
            self._started = True
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        if self._started and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------ nhận tin nhắn
    def on_message(self, ev: dict) -> None:
        text = str(ev.get("text", "")).strip()
        if not text:
            return
        with self._cv:
            if not self.enabled or not self.bot_token or not self.chat_ids:
                return
            self._pending.append(text)
            if len(self._pending) > MAX_PENDING:
                del self._pending[0]
            self._cv.notify()

    # ------------------------------------------------------------------ luồng gửi
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stopped:
                    if not self._pending or not self.enabled or not self.bot_token or not self.chat_ids:
                        self._cv.wait()
                        continue
                    wait = self._next_allowed - time.monotonic()
                    if wait <= 0:
                        break
                    self._cv.wait(timeout=wait)
                if self._stopped:
                    return
                token = self.bot_token
                cids = list(self.chat_ids)
                min_iv = self.min_interval
                batch = self._pending[:MAX_LINES_PER_MSG]
                del self._pending[:len(batch)]

            content = "\n".join(batch)
            retry_after = self._send(content, token=token, chat_ids=cids)

            with self._cv:
                self._next_allowed = time.monotonic() + max(min_iv, retry_after)

    # ------------------------------------------------------------------ HTTP
    def _send(self, content: str, token: str | None = None, chat_ids: list[str] | None = None) -> float:
        tok = self.bot_token if token is None else token
        cids = self.chat_ids if chat_ids is None else chat_ids
        if not tok or not cids:
            return 0.0
        url = f"{self.API_BASE}/bot{tok}/sendMessage"
        retry_after = 0.0
        for cid in cids:
            body = json.dumps({
                "chat_id": cid,
                "text": content,
                "disable_web_page_preview": True,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Content-Type": "application/json",
                "User-Agent": "SmartVision/1.0",
            })
            try:
                with urllib.request.urlopen(req, timeout=self.timeout):
                    pass
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = self._parse_retry_after(e)
                    retry_after = max(retry_after, wait)
                    log.warning("Telegram bị giới hạn tốc độ (429), thử lại sau %.0fs", wait)
                else:
                    # Không bao giờ log URL vì chứa Bot Token
                    log.warning("Telegram gửi tới chat_id=%s lỗi HTTP %s", cid, e.code)
            except Exception as e:  # noqa: BLE001
                log.warning("Telegram gửi tới chat_id=%s thất bại: %s", cid, type(e).__name__)
        return retry_after

    @classmethod
    def send_once(cls, bot_token_raw: str, chat_ids_raw, content: str,
                  timeout: float = 10.0) -> tuple[bool, str]:
        """Gửi thử 1 tin nhắn qua Telegram Bot và trả về (thành_công, thông_báo_tiếng_Việt)."""
        raw_tok = str(bot_token_raw or "").strip()
        if not raw_tok:
            return False, "Vui lòng nhập Bot Token của Telegram."
        token = validate_bot_token(raw_tok)
        if not token:
            return False, "Bot Token không đúng định dạng (ví dụ hợp lệ: 123456789:ABCdef...)."

        valid_cids, invalid_cids = parse_chat_ids(chat_ids_raw)
        if invalid_cids:
            return False, f"Chat ID không hợp lệ: {invalid_cids[0]} (nhập số ID hoặc @channel)."
        if not valid_cids:
            return False, "Vui lòng nhập Chat ID người nhận hoặc nhóm."

        url = f"{cls.API_BASE}/bot{token}/sendMessage"
        for cid in valid_cids:
            body = json.dumps({
                "chat_id": cid,
                "text": content,
                "disable_web_page_preview": True,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Content-Type": "application/json",
                "User-Agent": "SmartVision/1.0",
            })
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                    if not data.get("ok", True):
                        return False, f"Telegram từ chối gửi tới {cid}: {data.get('description', 'lỗi không rõ')}"
            except urllib.error.HTTPError as e:
                desc = cls._parse_error_desc(e)
                if e.code in (401, 404):
                    return False, "Bot Token không hợp lệ hoặc không tồn tại (HTTP 401/404)."
                if e.code == 400:
                    return False, f"Chat ID '{cid}' không hợp lệ hoặc chưa bấm /start với Bot ({desc})."
                if e.code == 403:
                    return False, f"Bot bị chặn hoặc chưa có quyền gửi vào '{cid}' (HTTP 403)."
                if e.code == 429:
                    wait = cls._parse_retry_after(e)
                    return False, f"Telegram đang giới hạn tốc độ, thử lại sau {wait:.0f}s."
                return False, f"Telegram lỗi HTTP {e.code}: {desc}"
            except urllib.error.URLError as e:
                return False, f"Không kết nối được tới Telegram ({e.reason})."
            except Exception as e:  # noqa: BLE001
                return False, f"Gửi thử Telegram thất bại ({type(e).__name__})."

        return True, f"Đã gửi tin nhắn thử tới Telegram thành công ({len(valid_cids)} Chat ID)."

    @staticmethod
    def _parse_error_desc(e: urllib.error.HTTPError) -> str:
        try:
            payload = json.loads(e.read().decode("utf-8", errors="replace"))
            return str(payload.get("description") or f"HTTP {e.code}")
        except Exception:  # noqa: BLE001
            return f"HTTP {e.code}"

    @staticmethod
    def _parse_retry_after(e: urllib.error.HTTPError) -> float:
        try:
            hdr = e.headers.get("Retry-After")
            if hdr:
                return float(hdr)
            payload = json.loads(e.read().decode("utf-8", errors="replace"))
            return float((payload.get("parameters") or {}).get("retry_after") or payload.get("retry_after") or 5)
        except Exception:  # noqa: BLE001
            return 5.0
