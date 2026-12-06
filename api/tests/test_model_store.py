"""Cover the two persisted model formats supported by advanced serving."""

from types import SimpleNamespace

import mlflow
import mlflow.pytorch
import pytest
import torch
from transformers import AutoConfig, AutoModel

from app import model_store


def test_earlier_run_loads_its_complete_pytorch_model(monkeypatch):
    """An existing run remains usable when it has no separate checkpoint."""
    loaded = torch.nn.Linear(2, 2)
    calls = []

    def load_model(uri, **kwargs):
        calls.append((uri, kwargs))
        return loaded

    monkeypatch.setattr(mlflow.pytorch, 'load_model', load_model)
    client = SimpleNamespace(list_artifacts=lambda _run: [SimpleNamespace(path='decision_threshold.json')])
    settings = SimpleNamespace(model_artifact_path='selected_model')
    result = model_store._load_advanced_model(mlflow, client, 'earlier-run', settings)
    assert result is loaded
    assert calls == [('runs:/earlier-run/selected_model', {'map_location': 'cpu', 'weights_only': False})]


def test_complete_model_uses_the_configured_artifact_path(monkeypatch):
    """Preserve the configurable model location for earlier runs."""
    loaded = torch.nn.Linear(2, 2)
    calls = []
    monkeypatch.setattr(mlflow.pytorch, 'load_model', lambda uri, **_kwargs: calls.append(uri) or loaded)
    client = SimpleNamespace(list_artifacts=lambda _run: [])
    settings = SimpleNamespace(model_artifact_path='custom_model')
    assert model_store._load_advanced_model(mlflow, client, 'run', settings) is loaded
    assert calls == ['runs:/run/custom_model']


def test_checkpoint_run_keeps_the_existing_reconstruction(tmp_path, monkeypatch):
    """Prefer the standalone checkpoint and reproduce all recorded weights."""
    original = model_store.FrozenTransformerClassifier(torch.nn.Linear(2, 2), 2, 3, 0.1).module
    checkpoint = tmp_path / 'transformer_checkpoint.pt'
    torch.save({'state_dict': original.state_dict()}, checkpoint)
    downloads = []

    def download_artifacts(run_id, artifact_path, _directory):
        downloads.append((run_id, artifact_path))
        return str(checkpoint)

    client = SimpleNamespace(
        list_artifacts=lambda _run: [SimpleNamespace(path='transformer_checkpoint.pt')],
        download_artifacts=download_artifacts,
    )
    payloads = {
        'transformer_model_config.json': {'model_type': 'distilbert'},
        'inference_contract.json': {'classifier_hidden_units': 3, 'classifier_dropout': 0.1},
    }
    monkeypatch.setattr(model_store, '_read_json_artifact', lambda _client, _run, path: payloads[path])
    monkeypatch.setattr(AutoConfig, 'from_pretrained', lambda *_args, **_kwargs: SimpleNamespace(hidden_size=2))
    monkeypatch.setattr(AutoModel, 'from_config', lambda _config: torch.nn.Linear(2, 2))

    def fail_legacy_load(*_args, **_kwargs):
        pytest.fail('A checkpoint run must use its recorded state_dict.')

    monkeypatch.setattr(mlflow.pytorch, 'load_model', fail_legacy_load)
    result = model_store._load_advanced_model(mlflow, client, 'checkpoint-run', SimpleNamespace(model_artifact_path='selected_model'))
    assert downloads == [('checkpoint-run', 'transformer_checkpoint.pt')]
    assert all(torch.equal(value, result.state_dict()[key]) for key, value in original.state_dict().items())
