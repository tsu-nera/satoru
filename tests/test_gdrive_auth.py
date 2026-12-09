"""lib.gdrive_auth のテスト"""

import base64
import json

import pytest

from lib import gdrive_auth


def test_reads_base64_key_from_env(monkeypatch):
    info = {'type': 'service_account', 'client_email': 'sa@example.iam.gserviceaccount.com'}
    seen = {}

    def fake_from_info(value, scopes):
        seen['info'] = value
        seen['scopes'] = scopes
        return 'creds'

    monkeypatch.setattr(gdrive_auth.service_account.Credentials, 'from_service_account_info', fake_from_info)
    environ = {'GDRIVE_SA_KEY_B64': base64.b64encode(json.dumps(info).encode()).decode()}

    assert gdrive_auth.load_service_account_credentials(['scope'], environ=environ) == 'creds'
    assert seen == {'info': info, 'scopes': ['scope']}


def test_explicit_file_wins_over_env(tmp_path, monkeypatch):
    key_file = tmp_path / 'sa.json'
    key_file.write_text('{}')
    monkeypatch.setattr(gdrive_auth.service_account.Credentials, 'from_service_account_file',
                        lambda path, scopes: ('file', path))

    creds = gdrive_auth.load_service_account_credentials(
        ['scope'], str(key_file), environ={'GDRIVE_SA_KEY_B64': 'ignored'})
    assert creds == ('file', str(key_file))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        gdrive_auth.load_service_account_credentials(['scope'], str(tmp_path / 'none.json'), environ={})


def test_no_key_raises():
    with pytest.raises(ValueError, match='GDRIVE_SA_KEY_B64'):
        gdrive_auth.load_service_account_credentials(['scope'], environ={})
