"""Exercise the actual album preflight and peak calibration without network or device I/O."""
import pytest

from rnext.album import peaks, preflight


def test_offline_doctor_calibrates_real_peak_meters_and_skips_external_io(monkeypatch):
    for name in ('_key', '_account', '_phone', '_colab'):
        monkeypatch.setattr(preflight, name, lambda: pytest.fail('external check in offline mode'))
    result = preflight.doctor(offline=True, drive=True, enable_colab=True)
    checks = {item['name']: item for item in result['checks']}
    assert result['ready'], checks
    assert checks['peak meters'] == {'name': 'peak meters', 'status': 'ok', 'detail': peaks.POLICY}
    assert checks['album pipeline']['detail'] == 'rnext.album.pipeline'
    for name in ('openai-api.env', 'rclone gdrive:', 'colab', 'adb'):
        assert checks[name]['status'] == 'skipped'


def test_meter_miscalibration_blocks_readiness_and_disabled_colab_is_not_probed(monkeypatch):
    monkeypatch.setattr(peaks, 'measure', lambda *a, **kw: {'broken': -1.})
    monkeypatch.setattr(preflight, '_colab', lambda: pytest.fail('disabled plugin was probed'))
    monkeypatch.setattr(preflight, '_key', lambda: 'mock')
    monkeypatch.setattr(preflight, '_phone', lambda: 'mock')
    result = preflight.doctor(drive=False)
    checks = {item['name']: item for item in result['checks']}
    assert not result['ready']
    assert checks['peak meters']['status'] == 'error' and checks['peak meters']['detail'] == 'ValueError'
    assert checks['colab']['status'] == checks['rclone gdrive:']['status'] == 'skipped'
