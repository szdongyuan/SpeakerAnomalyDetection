import json
from types import SimpleNamespace

import pytest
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
        set_plc_initializing=lambda active: None,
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
        set_plc_initializing=lambda active: None,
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
    assert not send({'type': 'unknown', 'request_id': 'r'})['success']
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
                           set_plc_initializing=lambda active: None,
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


@pytest.mark.parametrize("released_late", [False, True])
def test_owner_reinitialization_wait_is_exclusive_and_bounded(qt_app, monkeypatch, released_late):
    from ui.sequence import tcp_service_dialog

    now = 10.0
    monkeypatch.setattr(tcp_service_dialog, 'time', SimpleNamespace(monotonic=lambda: now))
    dialog = TcpServiceDialog()
    first, other = Client(), Client()
    dialog._clients = {first: bytearray(), other: bytearray()}
    dialog._plc_owner = first
    locks = []
    ctrl = SimpleNamespace(plc_finishing=True, set_plc_initializing=locks.append, clear_plc_round=lambda: None,
                           plc_initialize=lambda: (True, ''), plc_station_count=lambda: 2)
    dialog.set_plc_controller(ctrl)
    dialog._handle_plc_command(first, dict(type='initialize', request_id='first'))
    dialog._handle_plc_command(other, dict(type='initialize', request_id='other'))
    assert not other.output[-1]['success'] and dialog._plc_owner is first
    now += 4.99
    dialog._handle_plc_command(first, dict(type='initialize', request_id='first'))
    dialog._resume_plc_command()
    assert not first.output and locks == [True]
    now = 15.0
    if released_late:
        # A delayed Qt timer sees an available device after the deadline.
        now += 0.012
        ctrl.plc_finishing = False
    dialog._resume_plc_command()
    assert locks == [True, False] and not dialog._plc_timer.isActive()
    reply, = first.output
    assert not reply['success'] and '超时' in reply['message']
    assert reply['request_id'] == 'first' and 'station_count' not in reply
    ctrl.plc_finishing = False
    dialog._resume_plc_command()
    assert len(first.output) == 1 and dialog._plc_owner is first
    dialog._handle_plc_command(first, dict(type='initialize', request_id='retry'))
    assert first.output[-1]['success'] and dialog._plc_owner is first
