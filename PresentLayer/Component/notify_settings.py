"""Tab "Thông báo" trong bảng cài đặt: chọn nơi nhận cảnh báo với công tắc bật/tắt cho Discord và Telegram Bot.

Khi bật một kênh, vùng điền thông tin tương ứng sẽ hiện ra:
  * Discord      : Webhook URL (hỗ trợ ẩn/hiện token, lưu & gửi thử).
  * Telegram Bot : Bot Token + Chat ID (hỗ trợ ẩn/hiện token, lưu & gửi thử).
Khi tắt kênh, vùng nhập liệu của kênh đó tự động ẩn gọn lại.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSpinBox, QToolButton, QVBoxLayout, QWidget)


def _note(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    lb.setStyleSheet("color:#8a94a6;font-size:12px;")
    return lb


class ToggleSwitch(QCheckBox):
    """Công tắc gạt Bật/Tắt dạng viên thuốc (pill switch)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(42, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        on = self.isChecked()

        track_color = QColor("#2563eb") if on else QColor("#2b3342")
        if self.underMouse():
            track_color = QColor("#3b82f6") if on else QColor("#374151")

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(QRectF(0, 0, w, h), h / 2.0, h / 2.0)

        margin = 3.0
        knob_d = h - 2 * margin
        cx = (w - margin - knob_d / 2.0) if on else (margin + knob_d / 2.0)
        p.setBrush(QColor("#ffffff") if on else QColor("#cbd5e1"))
        p.drawEllipse(QPointF(cx, h / 2.0), knob_d / 2.0, knob_d / 2.0)
        p.end()


def _make_secret_input(placeholder: str, initial: str = "") -> tuple[QWidget, QLineEdit]:
    """Ô nhập chuỗi nhạy cảm (Webhook / Bot Token) kèm nút Hiện/Ẩn."""
    wrap = QWidget()
    row = QHBoxLayout(wrap)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)

    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setText(initial)
    edit.setEchoMode(QLineEdit.EchoMode.Password)

    btn_eye = QToolButton()
    btn_eye.setText("Hiện")
    btn_eye.setCheckable(True)
    btn_eye.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_eye.setStyleSheet(
        "QToolButton{background:#1d2330;border:1px solid #2b3342;border-radius:5px;padding:4px 8px;color:#cbd5e1;font-size:11px;}"
        "QToolButton:hover{background:#252c3b;color:white;}"
    )

    def _toggle_echo(show: bool) -> None:
        edit.setEchoMode(QLineEdit.EchoMode.Normal if show else QLineEdit.EchoMode.Password)
        btn_eye.setText("Ẩn" if show else "Hiện")

    btn_eye.toggled.connect(_toggle_echo)
    row.addWidget(edit, 1)
    row.addWidget(btn_eye)
    return wrap, edit


def _set_badge(lbl: QLabel, on: bool) -> None:
    if on:
        lbl.setText("Đang bật")
        lbl.setStyleSheet(
            "background:rgba(34,197,94,35);color:#4ade80;border-radius:4px;padding:2px 7px;font-size:11px;font-weight:600;"
        )
    else:
        lbl.setText("Đang tắt")
        lbl.setStyleSheet(
            "background:rgba(148,163,184,25);color:#8a94a6;border-radius:4px;padding:2px 7px;font-size:11px;"
        )


def build_notify_tab(panel, d: dict) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(8, 10, 8, 8)
    lay.setSpacing(10)

    lay.addWidget(_note("Chọn một hoặc cả hai kênh bên dưới để nhận cảnh báo khi có người vào / ra / bị che khuất."))

    card_css = (
        "QFrame#NotifyCard{background:#11151d;border:1px solid #283040;border-radius:8px;}"
    )

    # ================================================================== 1. DISCORD
    discord_card = QFrame()
    discord_card.setObjectName("NotifyCard")
    discord_card.setStyleSheet(card_css)
    dc_lay = QVBoxLayout(discord_card)
    dc_lay.setContentsMargins(10, 9, 10, 9)
    dc_lay.setSpacing(8)

    dc_head = QHBoxLayout()
    dc_title = QLabel("Discord")
    dc_title.setStyleSheet("font-weight:600;font-size:13px;color:#f1f5f9;")
    dc_badge = QLabel()
    sw_discord = ToggleSwitch()
    dc_on_init = bool(d.get("discord_enabled", False))
    sw_discord.setChecked(dc_on_init)
    _set_badge(dc_badge, dc_on_init)
    dc_head.addWidget(dc_title)
    dc_head.addSpacing(6)
    dc_head.addWidget(dc_badge)
    dc_head.addStretch()
    dc_head.addWidget(sw_discord)
    dc_lay.addLayout(dc_head)

    dc_fields = QWidget()
    dc_flay = QVBoxLayout(dc_fields)
    dc_flay.setContentsMargins(0, 4, 0, 0)
    dc_flay.setSpacing(6)
    dc_flay.addWidget(QLabel("Webhook URL"))
    dc_hook_wrap, edit_dc_hook = _make_secret_input(
        "https://discord.com/api/webhooks/...",
        str(d.get("discord_webhooks", "") or ""),
    )
    dc_flay.addWidget(dc_hook_wrap)
    dc_flay.addWidget(_note("Lấy trong Cài đặt kênh Discord > Tích hợp > Webhook (nhiều URL cách nhau dấu phẩy)."))

    dc_actions = QHBoxLayout()
    btn_dc_save = QPushButton("Lưu")
    btn_dc_test = QPushButton("Gửi thử")
    dc_actions.addWidget(btn_dc_save)
    dc_actions.addWidget(btn_dc_test)
    dc_actions.addStretch()
    dc_flay.addLayout(dc_actions)

    lbl_dc_status = _note("")
    lbl_dc_status.hide()
    dc_flay.addWidget(lbl_dc_status)

    dc_fields.setVisible(dc_on_init)
    dc_lay.addWidget(dc_fields)
    lay.addWidget(discord_card)

    # ================================================================== 2. TELEGRAM BOT
    tg_card = QFrame()
    tg_card.setObjectName("NotifyCard")
    tg_card.setStyleSheet(card_css)
    tg_lay = QVBoxLayout(tg_card)
    tg_lay.setContentsMargins(10, 9, 10, 9)
    tg_lay.setSpacing(8)

    tg_head = QHBoxLayout()
    tg_title = QLabel("Telegram Bot")
    tg_title.setStyleSheet("font-weight:600;font-size:13px;color:#f1f5f9;")
    tg_badge = QLabel()
    sw_tg = ToggleSwitch()
    tg_on_init = bool(d.get("telegram_enabled", False))
    sw_tg.setChecked(tg_on_init)
    _set_badge(tg_badge, tg_on_init)
    tg_head.addWidget(tg_title)
    tg_head.addSpacing(6)
    tg_head.addWidget(tg_badge)
    tg_head.addStretch()
    tg_head.addWidget(sw_tg)
    tg_lay.addLayout(tg_head)

    tg_fields = QWidget()
    tg_flay = QVBoxLayout(tg_fields)
    tg_flay.setContentsMargins(0, 4, 0, 0)
    tg_flay.setSpacing(6)
    tg_flay.addWidget(QLabel("Bot Token"))
    tg_tok_wrap, edit_tg_token = _make_secret_input(
        "123456789:ABCdefGHIjklMNOpqrsTUVwxyz",
        str(d.get("telegram_bot_token", "") or ""),
    )
    tg_flay.addWidget(tg_tok_wrap)
    tg_flay.addWidget(QLabel("Chat ID"))
    edit_tg_chat = QLineEdit()
    edit_tg_chat.setPlaceholderText("VD: 123456789 hoặc -1001234567890")
    edit_tg_chat.setText(str(d.get("telegram_chat_id", "") or ""))
    tg_flay.addWidget(edit_tg_chat)
    tg_flay.addWidget(_note("Tạo bot qua @BotFather, nhắn /start với bot rồi điền Chat ID người nhận/nhóm."))

    tg_actions = QHBoxLayout()
    btn_tg_save = QPushButton("Lưu")
    btn_tg_test = QPushButton("Gửi thử")
    tg_actions.addWidget(btn_tg_save)
    tg_actions.addWidget(btn_tg_test)
    tg_actions.addStretch()
    tg_flay.addLayout(tg_actions)

    lbl_tg_status = _note("")
    lbl_tg_status.hide()
    tg_flay.addWidget(lbl_tg_status)

    tg_fields.setVisible(tg_on_init)
    tg_lay.addWidget(tg_fields)
    lay.addWidget(tg_card)

    # ================================================================== 3. TUỲ CHỌN CHUNG
    common_form = QFormLayout()
    common_form.setContentsMargins(2, 4, 2, 0)
    common_form.setVerticalSpacing(8)
    spin_interval = QSpinBox()
    spin_interval.setRange(1, 60)
    spin_interval.setSuffix(" giây")
    spin_interval.setValue(max(1, int(round(float(d.get("notify_min_interval", 2))))))
    common_form.addRow("Giãn cách tối thiểu", spin_interval)
    lay.addLayout(common_form)

    chk_notify_video = QCheckBox("Gửi thông báo cho cả nguồn video file (mặc định tắt)")
    chk_notify_video.setChecked(bool(d.get("notify_video", False)))
    lay.addWidget(chk_notify_video)
    lay.addStretch()

    # ================================================================== Gắn thuộc tính & sự kiện vào SettingsPanel
    panel.sw_discord = sw_discord
    panel.discord_fields = dc_fields
    panel.edit_discord_webhook = edit_dc_hook
    panel.btn_discord_test = btn_dc_test
    panel.lbl_discord_status = lbl_dc_status

    panel.sw_telegram = sw_tg
    panel.telegram_fields = tg_fields
    panel.edit_telegram_token = edit_tg_token
    panel.edit_telegram_chat_id = edit_tg_chat
    panel.btn_telegram_test = btn_tg_test
    panel.lbl_telegram_status = lbl_tg_status
    panel.chk_notify_video = chk_notify_video
    panel.spin_notify_interval = spin_interval

    def _collect_payload() -> dict:
        return {
            "discord_enabled": sw_discord.isChecked(),
            "discord_webhooks": edit_dc_hook.text().strip(),
            "telegram_enabled": sw_tg.isChecked(),
            "telegram_bot_token": edit_tg_token.text().strip(),
            "telegram_chat_id": edit_tg_chat.text().strip(),
            "min_interval_sec": spin_interval.value(),
            "notify_video": chk_notify_video.isChecked(),
        }

    def _emit_save(channel_feedback: str | None = None) -> None:
        payload = _collect_payload()
        payload["_channel"] = channel_feedback
        panel.notifySettingsChanged.emit(payload)

    def _on_discord_toggled(on: bool) -> None:
        _set_badge(dc_badge, on)
        dc_fields.setVisible(on)
        if not on:
            lbl_dc_status.hide()
        panel.request_relayout()
        _emit_save("discord" if on else None)

    def _on_tg_toggled(on: bool) -> None:
        _set_badge(tg_badge, on)
        tg_fields.setVisible(on)
        if not on:
            lbl_tg_status.hide()
        panel.request_relayout()
        _emit_save("telegram" if on else None)

    sw_discord.toggled.connect(_on_discord_toggled)
    sw_tg.toggled.connect(_on_tg_toggled)

    btn_dc_save.clicked.connect(lambda: _emit_save("discord"))
    btn_tg_save.clicked.connect(lambda: _emit_save("telegram"))
    edit_dc_hook.returnPressed.connect(lambda: _emit_save("discord"))
    edit_tg_token.returnPressed.connect(lambda: _emit_save("telegram"))
    edit_tg_chat.returnPressed.connect(lambda: _emit_save("telegram"))
    spin_interval.valueChanged.connect(lambda _: _emit_save(None))

    def _on_notify_video_toggled(v: bool) -> None:
        panel.settingChanged.emit("notify_video", v)
        _emit_save(None)

    chk_notify_video.toggled.connect(_on_notify_video_toggled)

    btn_dc_test.clicked.connect(lambda: panel.testNotifyRequested.emit("discord", _collect_payload()))
    btn_tg_test.clicked.connect(lambda: panel.testNotifyRequested.emit("telegram", _collect_payload()))

    return w
