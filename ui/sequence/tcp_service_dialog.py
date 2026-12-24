"""TCP 监听及工况启动指令。"""
import json
import time

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtNetwork import QHostAddress, QTcpServer, QTcpSocket
from PyQt5.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSpinBox, QVBoxLayout)
from ui.appearance.typography import stylesheet
from ui.i18n import tr
from ui.config_dialog_theme import build_config_dialog_stylesheet

_INITIALIZE_TIMEOUT_SECONDS = 5
_INITIALIZE_POLL_MS = 50


def _valid_text(value):
    # JSON escapes can introduce lone surrogates even on a UTF-8 connection.
    if not isinstance(value, str):
        return False
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


class TcpServiceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr('TCP 服务设置'))
        self.setStyleSheet(stylesheet(build_config_dialog_stylesheet()))
        self.server = QTcpServer(self)
        self._clients = {}
        self._plc_controller = None
        self._pending_plc = None
        self._plc_timer = QTimer(self)
        self._plc_timer.setSingleShot(True)
        self._plc_timer.timeout.connect(self._resume_plc_command)
        self._plc_owner = None
        self.server.newConnection.connect(self._accept)
        self.host = QLineEdit('127.0.0.1')
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(9000)
        self.status = QLabel(tr('未启动'))
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(380)
        self.active_station_sn_codes = None
        self.start_button = QPushButton(tr('启动服务'))
        self.stop_button = QPushButton(tr('停止服务'))
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_service)
        self.stop_button.clicked.connect(self.stop_service)
        form = QFormLayout()
        form.addRow(tr('监听 IP：'), self.host)
        form.addRow(tr('端口：'), self.port)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

    def _confirm_end_round(self):
        box = QDialog(self)
        box.setWindowTitle(tr("当前测试尚未完成"))
        box.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(16)
        message = QLabel(tr("还有工况未录制。启动 TCP 服务将结束本轮手动测试，已保存的录音将保留。"))
        message.setWordWrap(True)
        message.setMinimumWidth(360)
        layout.addWidget(message)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton(tr("取消"))
        proceed = QPushButton(tr("结束本轮并启动"))
        cancel.clicked.connect(box.reject)
        proceed.clicked.connect(box.accept)
        actions.addWidget(cancel)
        actions.addWidget(proceed)
        layout.addLayout(actions)
        cancel.setDefault(True)
        cancel.setFocus()
        try:
            return box.exec_() == QDialog.Accepted
        finally:
            box.deleteLater()

    def _can_start_service(self):
        controller = self._plc_controller
        if controller is None:
            return True
        reason = controller.tcp_start_block_reason()
        if reason:
            self.status.setText(reason)
            return False
        round_id = controller.unfinished_round_id
        if round_id is not None:
            if not self._confirm_end_round():
                self.status.setText(tr('未启动'))
                return False
            # The modal dialog runs a nested event loop. Only end the confirmed round.
            reason = controller.tcp_start_block_reason()
            if reason or controller.unfinished_round_id != round_id:
                self.status.setText(reason or tr("测试状态已变化，请重新启动 TCP 服务。"))
                return False
        return True

    def start_service(self):
        address = QHostAddress()
        if not address.setAddress(self.host.text().strip()):
            self.status.setText(tr('IP 地址无效'))
            return
        if not self._can_start_service():
            return
        if not self.server.listen(address, self.port.value()):
            self.status.setText(tr('启动失败：') + self.server.errorString())
            return
        # A failed bind must leave the operator's partial round resumable.
        if self._plc_controller is not None:
            self._plc_controller.set_tcp_service_running(True)
        self.status.setText(tr('监听中：%s:%s') % (self.host.text().strip(), self.port.value()))
        self.host.setEnabled(False)
        self.port.setEnabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def stop_service(self):
        self.server.close()
        for client in self.server.findChildren(QTcpSocket):
            client.abort()
            client.deleteLater()
        if self._plc_controller is not None:
            self._plc_controller.set_tcp_service_running(False)
        self.host.setEnabled(True)
        self.port.setEnabled(True)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status.setText(tr('未启动'))

    @property
    def has_connected_client(self):
        return bool(self._clients)

    def set_plc_controller(self, controller):
        self._plc_controller = controller

    def publish_result(self, result):
        client = self._plc_owner
        if client is not None and client.state() == QTcpSocket.ConnectedState:
            self._send(client, result)

    @staticmethod
    def _send(client, message):
        client.write((json.dumps(message, ensure_ascii=False) + '\n').encode('utf-8'))
        client.flush()

    def _clear_pending_plc(self):
        self._plc_timer.stop()
        self._pending_plc = None
        self._plc_controller.set_plc_initializing(False)

    def _resume_plc_command(self):
        pending = self._pending_plc
        if pending is None:
            return
        client, request_id, deadline = pending
        if client not in self._clients or client.state() != QTcpSocket.ConnectedState:
            self._clear_pending_plc()
            return
        remaining = deadline - time.monotonic()
        # Only an existing owner may wait for the round it just cancelled.
        # A new connection gets the normal admission result immediately.
        if client is self._plc_owner and remaining > 0 and self._plc_controller.plc_finishing:
            self._plc_timer.start(max(1, min(_INITIALIZE_POLL_MS, int(remaining * 1000))))
            return
        try:
            # A delayed Qt tick must not grant control after the wait expired.
            if remaining <= 0:
                ok, detail = False, '等待上一轮 PLC 录音资源释放超时，请重新初始化'
            else:
                ok, detail = self._plc_controller.plc_initialize()
            if self._pending_plc is not pending:
                return
            if ok:
                self._plc_owner = client
                if detail:
                    self.status.setText(detail)
            self._reply(client, 'initialize', request_id, ok, detail)
        finally:
            if self._pending_plc is pending:
                self._clear_pending_plc()

    def _handle_plc_command(self, client, message):
        kind = message.get('type')
        request_id = message.get('request_id')
        if not _valid_text(kind):
            kind = ''
        if not _valid_text(request_id):
            request_id = None
        if kind not in ('initialize', 'start_forward', 'start_reverse'):
            ok, detail = False, '未知指令'
        elif (not request_id or self._plc_controller is None or self._plc_owner not in (None, client)
              or (self._pending_plc is not None and self._pending_plc[0] is not client)):
            ok, detail = False, 'PLC 接口未就绪或请求无效'
        elif kind == 'initialize':
            if self._pending_plc is not None and self._pending_plc[1] == request_id:
                return
            self._plc_timer.stop()
            self._pending_plc = (client, request_id, time.monotonic() + _INITIALIZE_TIMEOUT_SECONDS)
            self._plc_controller.set_plc_initializing(True)
            if client is self._plc_owner:
                self._plc_controller.clear_plc_round()
            self._resume_plc_command()
            return
        elif self._pending_plc is not None:
            ok, detail = False, 'PLC 正在初始化'
        elif client is not self._plc_owner:
            ok, detail = False, '请先初始化 PLC'
        elif kind == 'start_reverse':
            ok, detail = self._plc_controller.plc_start('reverse', request_id)
        else:
            ok, detail = self._start_forward(request_id, message.get('sn_codes'))
        if ok is None:
            # A pending reverse gets one deferred response, even if repeated.
            return
        self._reply(client, kind, request_id, ok, detail)

    def _reply(self, client, kind, request_id, ok, detail):
        reply = {'type': 'plc_ack', 'command': kind, 'request_id': request_id,
                 'success': ok, 'message': detail}
        if kind == 'initialize' and ok:
            reply['station_count'] = self._plc_controller.plc_station_count()
        self._send(client, reply)

    def _start_forward(self, request_id, codes):
        controller = self._plc_controller
        if controller.plc_requires_initialization():
            return False, '请先初始化 PLC'
        count = controller.plc_station_count()
        if (not isinstance(codes, list) or len(codes) != 4
                or not all(_valid_text(code) for code in codes)
                or not all(code.strip() for code in codes[:count]) or any(codes[count:])):
            return False, f'前 {count} 个配置工位需要 SN，未配置工位必须为空'
        self.active_station_sn_codes = tuple(codes)
        try:
            return controller.plc_start('forward', request_id)
        finally:
            self.active_station_sn_codes = None

    def _accept(self):
        while self.server.hasPendingConnections():
            client = self.server.nextPendingConnection()
            self._clients[client] = bytearray()
            client.readyRead.connect(lambda c=client: self._read(c))
            client.disconnected.connect(lambda c=client: self._disconnect(c))

    def _disconnect(self, client):
        if self._pending_plc is not None and self._pending_plc[0] is client:
            self._clear_pending_plc()
        if client is self._plc_owner:
            self._plc_owner = None
            self._plc_controller.clear_plc_round()
        self._clients.pop(client, None)
        client.deleteLater()

    def _read(self, client):
        data = self._clients.get(client)
        if data is None:
            return
        data.extend(bytes(client.readAll()))
        while b'\n' in data:
            line, _, remainder = data.partition(b'\n')
            data[:] = remainder
            if len(line) > 4096:
                client.abort()
                return
            try:
                message = json.loads(line.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                message = None
            self._handle_plc_command(client, message if isinstance(message, dict) else {})
        if len(data) > 4096:
            client.abort()
