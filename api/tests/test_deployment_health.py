"""Check deployment verification against the model selected in the Web App."""

import importlib.util
import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def health_check(monkeypatch):
    """Load the standalone health checker with isolated release settings."""
    for key in ('AZURE_MODEL_SETTINGS_JSON', 'EXPECTED_MODEL_MODE', 'EXPECTED_RUN_ID',
                'LIGHT_MODEL_RUN_ID', 'ADVANCED_MODEL_RUN_ID'):
        monkeypatch.delenv(key, raising=False)
    path = Path(__file__).resolve().parents[2] / '.github/scripts/check_api_health.py'
    spec = importlib.util.spec_from_file_location('deployment_health', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_light_release_keeps_existing_run_pin(health_check, monkeypatch):
    """Support existing callers that provide only EXPECTED_RUN_ID."""
    monkeypatch.setenv('EXPECTED_RUN_ID', 'light-run')
    assert health_check.expected_release() == ('light', 'light-run')


@pytest.mark.parametrize('mode', ['light', 'advanced'])
def test_azure_settings_select_the_mode_and_run(health_check, monkeypatch, mode):
    """Prefer the selected Azure run over GitHub or legacy run settings."""
    settings = [
        {'name': 'API_MODEL_MODE', 'value': f' {mode.upper()} '},
        {'name': 'LIGHT_MODEL_RUN_ID', 'value': 'azure-light-run'},
        {'name': 'ADVANCED_MODEL_RUN_ID', 'value': 'azure-advanced-run'},
    ]
    monkeypatch.setenv('AZURE_MODEL_SETTINGS_JSON', json.dumps(settings))
    monkeypatch.setenv('EXPECTED_RUN_ID', 'old-run')
    monkeypatch.setenv(f'{mode.upper()}_MODEL_RUN_ID', 'github-run')
    assert health_check.expected_release() == (mode, f'azure-{mode}-run')


def test_advanced_mode_uses_its_optional_github_run_pin(health_check, monkeypatch):
    """Use the advanced GitHub pin when the Web App selects a run by name."""
    monkeypatch.setenv('AZURE_MODEL_SETTINGS_JSON', json.dumps([
        {'name': 'API_MODEL_MODE', 'value': 'advanced'},
    ]))
    monkeypatch.setenv('LIGHT_MODEL_RUN_ID', 'light-run')
    monkeypatch.setenv('ADVANCED_MODEL_RUN_ID', 'advanced-run')
    assert health_check.expected_release() == ('advanced', 'advanced-run')


def test_unpinned_advanced_release(health_check, monkeypatch):
    """Accept a run chosen by name when no exact expected run was supplied."""
    monkeypatch.setenv('EXPECTED_MODEL_MODE', 'advanced')
    assert health_check.expected_release() == ('advanced', '')


def test_azure_without_a_mode_uses_api_default(health_check, monkeypatch):
    """Match the API's light default when the Azure setting is absent."""
    monkeypatch.setenv('AZURE_MODEL_SETTINGS_JSON', '[]')
    monkeypatch.setenv('EXPECTED_MODEL_MODE', 'advanced')
    assert health_check.expected_release() == ('light', '')


def test_invalid_mode_fails_before_polling(health_check, monkeypatch):
    """Reject a configuration error instead of waiting for a healthy release."""
    monkeypatch.setenv('EXPECTED_MODEL_MODE', 'unsupported')
    with pytest.raises(SystemExit, match='light or advanced'):
        health_check.expected_release()


@pytest.mark.parametrize(('actual_mode', 'actual_run', 'accepted'), [
    ('advanced', 'selected-run', True),
    ('light', 'selected-run', False),
    ('advanced', 'previous-run', False),
])
def test_health_requires_the_selected_mode_and_run(
    health_check, monkeypatch, actual_mode, actual_run, accepted,
):
    """Reject a stale release even when its /health status is ok."""
    monkeypatch.setenv('HEALTH_URL', 'https://api.example/health')
    monkeypatch.setenv('EXPECTED_MODEL_MODE', 'advanced')
    monkeypatch.setenv('EXPECTED_RUN_ID', 'selected-run')
    payload = {'status': 'ok', 'model_mode': actual_mode, 'model_run_id': actual_run}
    monkeypatch.setattr(health_check, 'urlopen', lambda *_args, **_kwargs: io.BytesIO(
        json.dumps(payload).encode('utf-8'),
    ))
    times = iter([0, 1, 601])
    monkeypatch.setattr(health_check.time, 'monotonic', lambda: next(times))
    monkeypatch.setattr(health_check.time, 'sleep', lambda _seconds: None)
    if accepted:
        health_check.main()
    else:
        with pytest.raises(SystemExit, match='within 10 minutes'):
            health_check.main()
