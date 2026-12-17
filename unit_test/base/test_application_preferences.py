import pytest

from base.application_preferences import ApplicationPreferences, PreferencesError


def test_missing_file_uses_chinese_without_creating_file(tmp_path):
    store = ApplicationPreferences(tmp_path / "preferences.json")
    assert store.load_language() == "zh_CN"
    assert not store.path.exists()


@pytest.mark.parametrize("language", ["zh_CN", "en_US"])
def test_language_survives_new_store(tmp_path, language):
    path = tmp_path / "nested/preferences.json"
    ApplicationPreferences(path).save_language(language)
    assert ApplicationPreferences(path).load_language() == language


@pytest.mark.parametrize("text", ["{", "null", "[]", '{"language":"fr_FR"}', '{}'])
def test_invalid_file_is_reported_and_preserved(tmp_path, text):
    store = ApplicationPreferences(tmp_path / "preferences.json")
    store.path.write_text(text, encoding="utf-8")
    with pytest.raises(PreferencesError):
        store.load_language()
    assert store.path.read_text(encoding="utf-8") == text


def test_failed_replace_keeps_old_preference_and_cleans_temporary(tmp_path, monkeypatch):
    import base.application_preferences as module
    store = ApplicationPreferences(tmp_path / "preferences.json")
    store.save_language("zh_CN")
    def fail(*args):
        raise PermissionError("file locked")
    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(PreferencesError):
        store.save_language("en_US")
    assert store.load_language() == "zh_CN"
    assert list(tmp_path.iterdir()) == [store.path]


def test_unknown_language_is_not_written(tmp_path):
    store = ApplicationPreferences(tmp_path / "preferences.json")
    with pytest.raises(ValueError):
        store.save_language("fr_FR")
    assert not store.path.exists()


def test_frozen_preference_lives_beside_executable(tmp_path, monkeypatch):
    import base.application_preferences as module

    monkeypatch.setattr(module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(module.sys, "executable", str(tmp_path / "Application.exe"))
    monkeypatch.setattr(module, "DEFAULT_DIR", str(tmp_path / "temporary_unpack"))
    store = ApplicationPreferences()
    assert store.path == tmp_path / "ui/ui_config/application_preferences.json"
    store.save_language("en_US")
    assert ApplicationPreferences().load_language() == "en_US"
