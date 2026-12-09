"""lib.env.load_env のテスト"""

import os

import pytest

from lib.env import SecretsDecryptError, load_env


def test_load_env_reads_dotenv(tmp_path, monkeypatch):
    dotenv = tmp_path / '.env'
    dotenv.write_text('SATORU_TEST_KEY=from_dotenv\n')
    monkeypatch.delenv('SATORU_TEST_KEY', raising=False)

    assert load_env(dotenv) is True
    assert os.environ['SATORU_TEST_KEY'] == 'from_dotenv'


def test_load_env_does_not_override_shell_env(tmp_path, monkeypatch):
    """シェルで export 済みの値を .env が上書きしない"""
    dotenv = tmp_path / '.env'
    dotenv.write_text('SATORU_TEST_KEY=from_dotenv\n')
    monkeypatch.setenv('SATORU_TEST_KEY', 'from_shell')

    load_env(dotenv)
    assert os.environ['SATORU_TEST_KEY'] == 'from_shell'


def test_load_env_missing_file(tmp_path):
    assert load_env(tmp_path / 'nonexistent.env') is False


def _fake_decrypt(values):
    calls = []

    def decrypt(path):
        calls.append(path)
        return values
    return decrypt, calls


def test_load_env_reads_secrets_named_in_dotenv(tmp_path):
    """.env の SATORU_SECRETS_ENV が指す secrets を復号して入れる。secrets は .env より優先"""
    secrets = tmp_path / 'secrets.env'
    secrets.write_text('encrypted')
    dotenv = tmp_path / '.env'
    dotenv.write_text(f'SATORU_SECRETS_ENV={secrets}\nKEY_A=from_dotenv\nKEY_B=only_dotenv\n')
    decrypt, calls = _fake_decrypt({'KEY_A': 'from_secrets', 'GDRIVE_SA_KEY_B64': 'abc'})
    environ: dict[str, str] = {}

    assert load_env(dotenv, decrypt=decrypt, environ=environ) is True
    assert calls == [secrets]
    assert environ['KEY_A'] == 'from_secrets'
    assert environ['KEY_B'] == 'only_dotenv'
    assert environ['GDRIVE_SA_KEY_B64'] == 'abc'


def test_load_env_shell_env_wins_over_secrets(tmp_path):
    secrets = tmp_path / 'secrets.env'
    secrets.write_text('encrypted')
    decrypt, _ = _fake_decrypt({'KEY_A': 'from_secrets'})
    environ = {'SATORU_SECRETS_ENV': str(secrets), 'KEY_A': 'from_shell'}

    assert load_env(tmp_path / 'nonexistent.env', decrypt=decrypt, environ=environ) is False
    assert environ['KEY_A'] == 'from_shell'


def test_load_env_without_secrets_var_does_not_decrypt(tmp_path):
    dotenv = tmp_path / '.env'
    dotenv.write_text('KEY_A=from_dotenv\n')
    decrypt, calls = _fake_decrypt({})
    environ: dict[str, str] = {}

    load_env(dotenv, decrypt=decrypt, environ=environ)
    assert calls == []
    assert environ == {'KEY_A': 'from_dotenv'}


def test_load_env_missing_secrets_file_raises(tmp_path):
    """指定された secrets が無いときは黙って .env に落ちない"""
    dotenv = tmp_path / '.env'
    dotenv.write_text(f'SATORU_SECRETS_ENV={tmp_path / "missing.env"}\n')
    decrypt, _ = _fake_decrypt({})

    with pytest.raises(SecretsDecryptError):
        load_env(dotenv, decrypt=decrypt, environ={})
