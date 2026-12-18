from unit_test.ui.test_plc_handoff import capture, plc, rounds
from unit_test.ui.test_motor_workbench_controller import recording_workbench, paired_recording_workbench, workbench, config


def test_waits_for_reverse_command(plc):
    w = plc
    assert w.controller.plc_initialize()[0]
    sent = []
    w.controller.tcp_result_callback = sent.append
    assert w.controller.plc_start('forward', 'r1')[0]
    assert len(w.requests) == 1
    capture(w, 0)
    w.complete(0)
    assert w.controller._plc_phase == 'waiting_reverse'
    assert sent[-1]['type'] == 'forward_complete'
    w.controller.start_recording()
    assert len(w.requests) == 1
    assert not w.controller.plc_start('reverse', 'wrong')[0]
    assert w.controller.plc_start('reverse', 'r1')[0]
    assert len(w.requests) == 2
    capture(w, 1)
    capture(w, 1)
    assert [item['type'] for item in sent] == ['forward_complete', 'reverse_complete']
    assert sent[1]['request_id'] == 'r1'
    assert sent[1]['round_id'] == sent[0]['round_id']
    w.complete(1)
    assert len(sent) == 2
    assert w.controller._plc_phase == 'waiting_results'


def test_clear_round_cancels_and_suppresses_late_forward(plc):
    w = plc
    assert w.controller.plc_initialize()[0]
    sent, cancelled = [], []
    w.service.cancel = cancelled.append
    w.controller.tcp_result_callback = sent.append
    assert w.controller.plc_start('forward', 'r1')[0]
    w.controller.clear_plc_round()
    assert cancelled == [w.requests[0].request_id]
    w.complete(0, outcome='cancelled')
    assert not any(item['type'] == 'forward_complete' for item in sent)
    assert w.controller.plc_requires_initialization()
    assert w.controller.plc_initialize()[0]
    assert w.controller.plc_start('forward', 'r2')[0]


def test_clear_round_suppresses_late_success(plc):
    w = plc
    assert w.controller.plc_initialize()[0]
    w.service.cancel = lambda request: None
    sent = []
    w.controller.tcp_result_callback = sent.append
    assert w.controller.plc_start('forward', 'r1')[0]
    w.controller.clear_plc_round()
    w.complete(0)
    assert not any(item['type'] == 'forward_complete' for item in sent)
    assert w.controller.plc_requires_initialization()
    assert w.controller.plc_initialize()[0]
    assert w.controller.plc_start('forward', 'r2')[0]


def test_clear_round_during_reverse_suppresses_late_completion(plc):
    w = plc
    assert w.controller.plc_initialize()[0]
    w.service.cancel = lambda request: None
    sent = []
    w.controller.tcp_result_callback = sent.append
    assert w.controller.plc_start('forward', 'r2')[0]
    capture(w, 0)
    w.complete(0)
    assert w.controller.plc_start('reverse', 'r2')[0]
    w.controller.clear_plc_round()
    capture(w, 1)
    w.complete(1)
    assert [m['type'] for m in sent if m['type'].endswith('_complete')] == ['forward_complete']
