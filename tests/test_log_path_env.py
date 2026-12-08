"""ログCSVのパスを環境変数から解決するテスト（SATORU_SESSION_LOG / SATORU_RESONANCE_LOG）"""

from pathlib import Path

import pandas as pd
import pytest

from lib.session_log import default_log_path, read_session_log, write_to_csv
from scripts import elitehrv
from scripts.annotate_session import annotate_session


def test_session_log_path_unset_is_error(monkeypatch):
    monkeypatch.delenv('SATORU_SESSION_LOG', raising=False)
    with pytest.raises(RuntimeError, match='SATORU_SESSION_LOG'):
        default_log_path()


def test_session_log_path_empty_is_error(monkeypatch):
    monkeypatch.setenv('SATORU_SESSION_LOG', '')
    with pytest.raises(RuntimeError, match='SATORU_SESSION_LOG'):
        default_log_path()


def test_resonance_log_path_unset_is_error(monkeypatch):
    monkeypatch.delenv('SATORU_RESONANCE_LOG', raising=False)
    with pytest.raises(RuntimeError, match='SATORU_RESONANCE_LOG'):
        elitehrv.default_log_path()


def test_tilde_is_expanded(monkeypatch):
    monkeypatch.setenv('SATORU_SESSION_LOG', '~/x/session_log.csv')
    monkeypatch.setenv('SATORU_RESONANCE_LOG', '~/x/resonance_log.csv')
    assert default_log_path() == Path.home() / 'x' / 'session_log.csv'
    assert elitehrv.default_log_path() == Path.home() / 'x' / 'resonance_log.csv'


def test_upsert_and_annotate_write_to_env_path(tmp_path, monkeypatch):
    log = tmp_path / 'private' / 'session_log.csv'
    monkeypatch.setenv('SATORU_SESSION_LOG', str(log))
    results = {
        'data_info': {'start_time': pd.Timestamp('2026-12-09 07:00:00'), 'duration_sec': 600.0}
    }

    assert write_to_csv(results) == log
    annotate_session('latest', meditation_type='samatha', focus=4)

    row = read_session_log().set_index('timestamp').loc['2026-12-09 07:00:00']
    assert row['meditation_type'] == 'samatha'
    assert row['focus_rating'] == 4
    assert list(tmp_path.rglob('*.csv')) == [log]
