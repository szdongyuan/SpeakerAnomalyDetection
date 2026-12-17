from datetime import datetime

import pytest

from unit_test.ui.test_plc_handoff import (
    config, workbench, recording_workbench, paired_recording_workbench, configure_stations, plc, rounds,
)
from ui.sequence.motor_workbench_controller import MotorWorkbenchController
from ui.sequence.workbench_result_state import WorkbenchResultState


@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_initialization_accepts_configured_station_count(count, plc):
    w = plc
    configure_stations(w, count)
    assert w.controller.plc_initialize() == (True, '')
    assert w.controller.plc_station_count() == count


@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_plc_result_uses_only_configured_stations(count):
    state = WorkbenchResultState()
    conditions = ('forward', 'reverse')
    station_ids = [str(i) for i in range(1, count + 1)]
    stations = [(sid, int(sid), ('SPL',)) for sid in station_ids]
    expected = {(condition, sid) for condition in conditions for sid in station_ids}
    state.open_round('r1', analysis_version='v', source_identity='source', recorded_at=datetime.now(),
                     condition_ids=conditions, stations=stations, product_code='', expected_analysis_keys=expected)
    controller = MotorWorkbenchController.__new__(MotorWorkbenchController)
    controller._result_state = state
    controller._tcp_spl_values, controller._tcp_failed, controller._tcp_result_sent = {}, set(), False
    controller._plc_phase, controller._plc_request_id, controller._plc_round_id = 'waiting_results', 'cmd1', 'r1'
    sent = []
    controller.tcp_result_callback = sent.append
    for condition in conditions:
        for sid in station_ids:
            item = {'config_key': 'SPL', 'analysis_type': 'SPL', 'channel_index': 0,
                    'execution_status': '分析完成', 'judgement_status': 'completed',
                    'judgement': 'OK', 'metrics': {'overall_spl': 60.0}}
            payload = {'station_id': sid, 'condition_id': condition, 'execution_status': '分析完成',
                       'error': None, 'instance_results': [item]}
            state.receive('r1', sid, condition, payload)
            controller._publish_completed_tcp_round({'station_id': sid, 'condition_id': condition,
                'round_id': 'r1', 'condition_ids': conditions}, payload)
    results = [item for item in sent if item['type'] == 'plc_results']
    assert len(results) == 1
    assert [item['station'] for item in results[0]['stations']] == list(range(1, count + 1))
