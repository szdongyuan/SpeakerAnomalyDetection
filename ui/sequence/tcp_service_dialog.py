"""TCP 监听及工况启动指令。"""
import json
import logging
from PyQt5.QtNetwork import QHostAddress, QTcpServer, QTcpSocket
from PyQt5.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSpinBox, QVBoxLayout)
from ui.appearance.typography import stylesheet
from ui.i18n import tr
from ui.config_dialog_theme import build_config_dialog_stylesheet


class TcpServiceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr('TCP 服务设置'))
        self.setStyleSheet(stylesheet(build_config_dialog_stylesheet()))
        self.server = QTcpServer(self)
        self._clients = {}
        self._start_button = None
        self._plc_controller = None
        self._plc_owner = None
        self.server.newConnection.connect(self._accept)
        self.host = QLineEdit('127.0.0.1')
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(9000)
        self.status = QLabel(tr('未启动'))
        self._station_sn_by_client = {}
        self.active_station_sn_codes = None
        self.triggering_start = False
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

    def set_start_button(self, button):
        self._start_button = button

    def set_plc_controller(self, controller):
        self._plc_controller = controller

    def publish_result(self, result):
        message = (json.dumps(result, ensure_ascii=False) + '\n').encode('utf-8')
        if result.get('type') in ('plc_ack', 'forward_complete', 'plc_error', 'plc_results'):
            client = self._plc_owner
            if client is not None and client.state() == QTcpSocket.ConnectedState:
                client.write(message)
                client.flush()  # Start sending before plot updates occupy the GUI thread.
            return
        for client in list(self._clients):
            if client.state() == QTcpSocket.ConnectedState:
                client.write(message)
                client.flush()

    def _accept(self):
        while self.server.hasPendingConnections():
            client = self.server.nextPendingConnection()
            self._clients[client] = bytearray()
            client.readyRead.connect(lambda c=client: self._read(c))
            client.disconnected.connect(lambda c=client: self._disconnect(c))

    def _disconnect(self, client):
        if client is self._plc_owner:
            self._plc_owner = None
            self._plc_controller.plc_disconnected()
        self._clients.pop(client, None)
        self._station_sn_by_client.pop(client, None)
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
            if line.strip().startswith(b'{'):
                try:
                    message = json.loads(line.decode('utf-8'))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    message = None
                if isinstance(message, dict) and message.get('type') in ('initialize', 'start_forward', 'start_reverse', 'abort'):
                    kind, request_id = message['type'], message.get('request_id')
                    ok, error = False, 'PLC 接口未就绪或请求无效'
                    if (self._plc_controller is not None and isinstance(request_id, str) and request_id
                            and self._plc_owner in (None, client)):
                        if kind == 'initialize':
                            ok, error = self._plc_controller.plc_initialize()
                            if ok:
                                self._plc_owner = client
                                if error:
                                    self.status.setText(error)
                        elif kind == 'abort' and client is self._plc_owner:
                            ok, error = self._plc_controller.plc_abort(request_id)
                        elif client is self._plc_owner:
                            codes = message.get('sn_codes')
                            count = self._plc_controller.plc_station_count()
                            if kind == 'start_forward' and self._plc_controller.plc_requires_initialization():
                                error = '请先初始化 PLC'
                            elif kind == 'start_forward' and (not isinstance(codes, list) or len(codes) != 4
                                    or not all(isinstance(x, str) for x in codes)
                                    or not all(code.strip() for code in codes[:count]) or any(codes[count:])):
                                error = f'前 {count} 个配置工位需要 SN，未配置工位必须为空'
                            else:
                                self.active_station_sn_codes = tuple(codes) if kind == 'start_forward' else None
                                try:
                                    ok, error = self._plc_controller.plc_start(
                                        'forward' if kind == 'start_forward' else 'reverse', request_id)
                                finally:
                                    self.active_station_sn_codes = None
                    if ok is None:
                        # Reverse acknowledgement is pending or this is a duplicate.
                        continue
                    reply = {'type': 'plc_ack', 'command': kind, 'request_id': request_id,
                             'success': ok, 'message': error}
                    if kind == 'initialize' and ok:
                        reply['station_count'] = self._plc_controller.plc_station_count()
                    client.write((json.dumps(reply, ensure_ascii=False) + '\n').encode('utf-8'))
                    client.flush()
                    continue
                if isinstance(message, dict) and message.get('type') == 'station_sn_codes':
                    codes = message.get('sn_codes')
                    if isinstance(codes, list) and len(codes) == 4 and all(isinstance(code, str) for code in codes):
                        self._station_sn_by_client[client] = tuple(codes)
                        logging.getLogger('core').info('收到 PLC 工位 SN 报文: %s',
                                                       json.dumps(message, ensure_ascii=False))
                        client.write((json.dumps({'type': 'station_sn_codes_received'}, ensure_ascii=False) + '\n').encode('utf-8'))
                        client.flush()
                        continue
                    logging.getLogger('core').warning('收到无效的 PLC 工位 SN 报文: %r', line)
            if line.strip() != b'true':
                response = {'success': False, 'error': '未知指令'}
            elif self._start_button is None or not self._start_button.isEnabled():
                self._station_sn_by_client.pop(client, None)
                response = {'success': False, 'error': '检测项目未就绪或正在运行'}
            else:
                self.active_station_sn_codes = self._station_sn_by_client.pop(client, None)
                # A PLC start is valid even if no station SN packet preceded it.
                self.triggering_start = True
                try:
                    self._start_button.click()
                finally:
                    self.triggering_start = False
                    self.active_station_sn_codes = None
                response = {'success': True, 'status': '启动指令已提交'}
            client.write((json.dumps(response, ensure_ascii=False) + '\n').encode('utf-8'))
            client.flush()
        if len(data) > 4096:
            client.abort()
