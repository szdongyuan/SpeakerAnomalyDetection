import json
from types import SimpleNamespace

from PyQt5.QtWidgets import QApplication
from ui.sequence.tcp_service_dialog import TcpServiceDialog


class Client:
    def __init__(self):
        self.input = b''
        self.output = []
    def readAll(self):
        data, self.input = self.input, b''
        return data
    def write(self, data): self.output.append(json.loads(bytes(data)))
    def abort(self): pass


def test_plc_commands_preserve_sn_and_owner(qapp):
    dialog = TcpServiceDialog()
    calls = []
    controller = SimpleNamespace(
        plc_initialize=lambda: (True, ''),
        plc_station_count=lambda: 4,
        plc_start=lambda direction, rid: (calls.append((direction, rid, dialog.active_station_sn_codes)) or (True, '')),
        plc_abort=lambda: calls.append(('abort',)),
    )
    dialog.set_plc_controller(controller)
    client = Client()
    dialog._clients[client] = bytearray()
    def send(message):
        client.input = (json.dumps(message) + '\n').encode()
        dialog._read(client)
        return client.output[-1]
    assert send({'type': 'initialize', 'request_id': 'init'})['success']
    assert send({'type': 'start_forward', 'request_id': 'r', 'sn_codes': ['1', '2', '3', '4']})['success']
    assert calls[-1] == ('forward', 'r', ('1', '2', '3', '4'))
    assert send({'type': 'start_reverse', 'request_id': 'r'})['success']
    assert send({'type': 'abort', 'request_id': 'r'})['success']
    assert calls[-1] == ('abort',)
