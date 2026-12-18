"""TCP 监听及工况启动指令。"""
import json
import time

from PyQt5.QtCore import QTimer
from PyQt5.QtNetwork import QHostAddress, QTcpServer, QTcpSocket
from PyQt5.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSpinBox, QVBoxLayout)
from ui.appearance.typography import stylesheet
from ui.i18n import tr
from ui.config_dialog_theme import build_config_dialog_stylesheet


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

    def start_service(self):
        address = QHostAddress()
        if not address.setAddress(self.host.text().strip()):
            self.status.setText(tr('IP 地址无效'))
            return
        if not self.server.listen(address, self.port.value()):
            self.status.setText(tr('启动失败：') + self.server.errorString())
            return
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
        self.host.setEnabled(True)
        self.port.setEnabled(True)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status.setText(tr('未启动'))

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
        """断开或重新初始化时撤销还没启动的任务。"""
        self._plc_timer.stop()
        self._pending_plc = None

    def _resume_plc_command(self):
        """资源释放后仅执行一次，超时交给原有准入检查返回错误。"""
        if self._pending_plc is None:
            return
        client, message, deadline = self._pending_plc
        if client is not self._plc_owner or client not in self._clients:
            self._clear_pending_plc()
            return
        if time.monotonic() < deadline and self._plc_controller.plc_finishing:
            self._plc_timer.start(50)
            return
        self._clear_pending_plc()
        self._handle_plc_command(client, message, resumed=True)

    def _handle_plc_command(self, client, message, resumed=False):
        kind = message.get('type')
        request_id = message.get('request_id')
        if not _valid_text(kind):
            kind = ''
        if not _valid_text(request_id):
            request_id = None
        if kind not in ('initialize', 'start_forward', 'start_reverse'):
            ok, detail = False, '未知指令'
        elif not request_id or self._plc_controller is None or self._plc_owner not in (None, client):
            ok, detail = False, 'PLC 接口未就绪或请求无效'
        elif kind == 'initialize':
            if client is self._plc_owner and not resumed:
                self._clear_pending_plc()
                self._plc_controller.clear_plc_round()
                if getattr(self._plc_controller, 'plc_finishing', False):
                    self._pending_plc = (client, message, time.monotonic() + 5)
                    self._plc_timer.start(50)
                    return
            ok, detail = self._plc_controller.plc_initialize()
            if ok:
                self._plc_owner = client
                if detail:
                    self.status.setText(detail)
        elif client is not self._plc_owner:
            ok, detail = False, '请先初始化 PLC'
        elif kind == 'start_reverse':
            ok, detail = self._plc_controller.plc_start('reverse', request_id)
        else:
            ok, detail = self._start_forward(request_id, message.get('sn_codes'))
        if ok is None:
            # A pending reverse gets one deferred response, even if repeated.
            return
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
        if client is self._plc_owner:
            self._plc_owner = None
            self._clear_pending_plc()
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
