"""Wait for the deployed API to finish loading its configured MLflow model."""

import json
import os
import time
from urllib.error import URLError
from urllib.request import urlopen


def expected_release() -> tuple[str, str]:
    """Read the expected mode and run, giving Azure app settings precedence."""
    settings = {}
    mode = os.environ.get('EXPECTED_MODEL_MODE', 'light')
    azure_settings = os.environ.get('AZURE_MODEL_SETTINGS_JSON')
    if azure_settings:
        settings = {entry['name']: entry['value'] for entry in json.loads(azure_settings)}
        mode = settings.get('API_MODEL_MODE', 'light')
    mode = mode.strip().lower()
    if mode not in {'light', 'advanced'}:
        raise SystemExit('Expected model mode must be light or advanced.')
    run_setting = f'{mode.upper()}_MODEL_RUN_ID'
    run_id = (settings.get(run_setting) or os.environ.get(run_setting)
              or os.environ.get('EXPECTED_RUN_ID', ''))
    return mode, run_id.strip()


def main() -> None:
    """Wait for the configured light or advanced release to become healthy."""
    url = os.environ['HEALTH_URL']
    expected_mode, expected_run_id = expected_release()
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=10) as response:
                payload = json.load(response)
            run_id = payload.get('model_run_id')
            if (payload.get('status') == 'ok' and payload.get('model_mode') == expected_mode
                    and run_id and (not expected_run_id or run_id == expected_run_id)):
                print(f"Healthy {expected_mode} release: run {run_id}")
                return
            print(f'Waiting for expected healthy {expected_mode} release:', payload, flush=True)
        except (URLError, TimeoutError, OSError, ValueError) as error:
            print(f'Waiting for API startup: {type(error).__name__}: {error}', flush=True)
        time.sleep(10)
    raise SystemExit('API did not report the expected healthy release within 10 minutes.')


if __name__ == '__main__':
    main()
