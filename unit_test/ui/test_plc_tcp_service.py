import json
from types import SimpleNamespace

from PyQt5.QtNetwork import QTcpSocket

from ui.sequence.tcp_service_dialog import TcpServiceDialog


class Client:
    def __init__(self):
        self.input = b''
        self.output = []
        self.flushed = []
    def readAll(self):
        data, self.input = self.input, b''
        return data
    def write(self, data): self.output.append(json.loads(bytes(data)))
    def state(self): return QTcpSocket.ConnectedState
    def flush(self): self.flushed.append(len(self.output))
    def abort(self): pass


def test_legacy_station_sn_ack_flushes_immediately(qt_app):
    dialog = TcpServiceDialog()
    client = Client()
    dialog._clients[client] = bytearray()
    client.input = b'{"type":"station_sn_codes","sn_codes":["A","B","",""]}\n'

    dialog._read(client)

    assert client.output == [{'type': 'station_sn_codes_received'}]
    assert client.flushed == [1]


def test_plc_commands_preserve_sn_and_owner(qt_app):
    dialog = TcpServiceDialog()
    calls = []
    controller = SimpleNamespace(
        plc_initialize=lambda: (True, ''),
        plc_requires_initialization=lambda: False,
        plc_station_count=lambda: 4,
        plc_start=lambda direction, rid: (calls.append((direction, rid, dialog.active_station_sn_codes)) or (True, '')),
        plc_abort=lambda rid: (calls.append(('abort', rid)) or (True, '')),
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
    assert calls[-1] == ('abort', 'r')
    assert client.flushed == [1, 2, 3, 4]


def test_plc_events_flush_only_to_owner(qt_app):
    dialog = TcpServiceDialog()
    owner, observer = Client(), Client()
    dialog._clients = {owner: bytearray(), observer: bytearray()}
    dialog._plc_owner = owner
    for kind in ('forward_complete', 'plc_ack', 'plc_results', 'plc_error'):
        dialog.publish_result({'type': kind})
    assert owner.flushed == [1, 2, 3, 4]
    assert not observer.output and not observer.flushed
