from datetime import datetime

import pytest

from ui.sequence.motor_workbench_controller import MotorWorkbenchController
from ui.sequence.workbench_result_state import WorkbenchResultState


def run_round(*, failed=None, missing_spl=None):
    state = WorkbenchResultState()
    conditions = ('forward', 'reverse')
    stations = [(str(i), i, ('SPL',)) for i in range(1, 5)]
    expected = {(condition, station) for condition in conditions for station, _, _ in stations}
    state.open_round('r1', analysis_version='v', source_identity='source', recorded_at=datetime.now(),
                     condition_ids=conditions, stations=stations, product_code='', expected_analysis_keys=expected)
    controller = MotorWorkbenchController.__new__(MotorWorkbenchController)
    controller._result_state = state
    controller._tcp_spl_values = {}
    controller._tcp_failed = set()
    controller._tcp_result_sent = False
    sent = []
    controller.tcp_result_callback = sent.append
    for condition in ('reverse', 'forward'):
        for station in ('4', '2', '1', '3'):
            bad = (condition, station) == failed
            value = None if (condition, station) == missing_spl else 60.0
            item = {'config_key': 'SPL', 'analysis_type': 'SPL', 'channel_index': 0,
                    'execution_status': '分析完成', 'judgement_status': 'completed',
                    'judgement': 'OK', 'metrics': {'overall_spl': value}}
            payload = {'station_id': station, 'condition_id': condition,
                       'execution_status': '分析失败' if bad else '分析完成', 'error': None,
                       'instance_results': [item]}
            snapshot = state.receive('r1', station, condition, payload)
            assert snapshot is not None
            context = {'station_id': station, 'condition_id': condition,
                       'round_id': 'r1', 'condition_ids': conditions}
            controller._publish_completed_tcp_round(context, payload)
            if (condition, station) != ('forward', '3'):
                assert sent == []
    controller._publish_completed_tcp_round(context, payload)
    return sent


def test_all_four_stations_finish_before_one_set_is_sent():
    sent = run_round()
    assert [item['station'] for item in sent] == [1, 2, 3, 4]
    assert all(item['round_id'] == 'r1' and item['forward'] == item['reverse'] == 'OK' for item in sent)
    assert all(item['forward_spl'] == item['reverse_spl'] == 60.0 for item in sent)


@pytest.mark.parametrize('kwargs', [{'failed': ('forward', '1')}, {'missing_spl': ('reverse', '2')}])
def test_failure_reports_alarm_without_partial_results(kwargs):
    sent = run_round(**kwargs)
    assert len(sent) == 1 and sent[0]['type'] == 'analysis_failed' and sent[0]['success'] is False
