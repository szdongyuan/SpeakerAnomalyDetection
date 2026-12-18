import json
from types import SimpleNamespace

from PyQt5.QtNetwork import QTcpSocket

from ui.sequence.tcp_service_dialog import TcpServiceDialog


def plc_command(client, wait, command, request_id, **fields):
    data = json.dumps(dict(type=command, request_id=request_id, **fields))
    client.write((data + '\n').encode())
    client.flush()
    wait(client.canReadLine)
    reply = json.loads(bytes(client.readLine()))
    assert (reply['type'], reply['command'], reply['request_id']) == ('plc_ack', command, request_id)
    return reply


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


def test_removed_commands_and_invalid_json_only_get_negative_ack(qt_app):
    dialog = TcpServiceDialog()
    client = Client()
    dialog._clients[client] = bytearray()
    client.input = b'{"type":"station_sn_codes","sn_codes":["A","B","",""]}\ntrue\n{bad}\n'

    dialog._read(client)

    assert [item['command'] for item in client.output] == ['station_sn_codes', '', '']
    assert all(item['type'] == 'plc_ack' and not item['success'] for item in client.output)
    assert client.flushed == [1, 2, 3]


def test_invalid_unicode_does_not_interrupt_following_commands(qt_app):
    dialog = TcpServiceDialog()
    client = Client()
    dialog._clients[client] = bytearray()
    dialog.set_plc_controller(SimpleNamespace(
        plc_initialize=lambda: (True, ''), plc_station_count=lambda: 1,
        plc_requires_initialization=lambda: False,
    ))
    client.input = (
        b'{"type":"\\ud800"}\n'
        b'{"type":"initialize","request_id":"\\udfff"}\n'
        b'{"type":"initialize","request_id":"init"}\n'
        b'{"type":"start_forward","request_id":"1","sn_codes":["\\ud800","","",""]}\n'
    )
    dialog._read(client)
    assert [reply['success'] for reply in client.output] == [False, False, True, False]
    assert dialog.active_station_sn_codes is None


def test_plc_commands_preserve_sn_and_owner(qt_app):
    dialog = TcpServiceDialog()
    calls = []
    controller = SimpleNamespace(
        plc_initialize=lambda: (True, ''),
        plc_requires_initialization=lambda: False,
        plc_station_count=lambda: 4,
        plc_start=lambda direction, rid: (calls.append((direction, rid, dialog.active_station_sn_codes)) or (True, '')),
        clear_plc_round=lambda: calls.append(('clear',)),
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
    assert not send({'type': 'abort', 'request_id': 'r'})['success']
    assert calls[-1][0] == 'reverse'
    client.deleteLater = lambda: None
    dialog._disconnect(client)
    assert calls[-1] == ('clear',)
    assert client.flushed == [1, 2, 3, 4]


def test_plc_events_flush_only_to_owner(qt_app):
    dialog = TcpServiceDialog()
    owner, observer = Client(), Client()
    dialog._clients = {owner: bytearray(), observer: bytearray()}
    dialog._plc_owner = owner
    for kind in ('forward_complete', 'reverse_complete', 'plc_ack', 'plc_results', 'plc_error'):
        dialog.publish_result({'type': kind})
    assert owner.flushed == [1, 2, 3, 4, 5]
    assert not observer.output and not observer.flushed


def test_reinitialize_replaces_pending_request(qt_app):
    dialog = TcpServiceDialog()
    client = Client()
    dialog._clients[client] = bytearray()
    dialog._plc_owner = client
    calls = []
    ctrl = SimpleNamespace(plc_finishing=True, plc_station_count=lambda: 1,
                           clear_plc_round=lambda: calls.append('clear'),
                           plc_initialize=lambda: (calls.append('init') or (True, '')))
    dialog.set_plc_controller(ctrl)
    for rid in ('old', 'new'):
        dialog._handle_plc_command(client, {'type': 'initialize', 'request_id': rid})
    assert not client.output
    ctrl.plc_finishing = False
    dialog._resume_plc_command()
    assert calls == ['clear', 'clear', 'init']
    assert client.flushed == [1]
    assert client.output[-1]['request_id'] == 'new'
