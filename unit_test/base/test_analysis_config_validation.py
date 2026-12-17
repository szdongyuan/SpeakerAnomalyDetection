import pytest

from base.analysis_config_validation import ai_execution_issue
from base.test_queue_catalog import has_automatic_judgment


def test_queue_requires_a_pinned_ai_model_for_automatic_judgement():
    item = dict(type="AI", analyse_model_name="model")
    assert not has_automatic_judgment({"AI": item}, ["AI"])
    item.update(model_id="1" * 32, model_digest="2" * 64, model_version="1")
    assert has_automatic_judgment({"AI": item}, ["AI"])


@pytest.mark.parametrize("config, kind", [
    ({}, "MissingAiModel"),
    ({"analyse_model_name": "candidate"}, "UnboundAiModel"),
])
def test_unbound_model_is_rejected(config, kind):
    assert ai_execution_issue(config)[0] == kind
