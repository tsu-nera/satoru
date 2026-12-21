"""センサーの記録不良（拍の取りこぼし・fNIRSの未記録）を検出し、値を出さないことのテスト"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib.loaders.base import clean_rr_intervals
from lib.report.steps_physio import analyze_fnirs, analyze_hrv, analyze_respiration
from lib.report.steps_summary import compute_hrv_mean_best
from lib.session_log import RR_DERIVED_COLUMNS, _extract_session_data
from lib.templates.renderer import MeditationReportRenderer


def _slow_breathing_rr(n_beats: int = 600) -> np.ndarray:
    """RR = 1000 + 80 sin(2π t / 15)。周期15秒 = 4 bpm の低速呼吸相当のゆらぎ"""
    t = 0.0
    out = []
    for _ in range(n_beats):
        rr = 1000.0 + 80.0 * math.sin(2 * math.pi * t / 15.0)
        t += rr / 1000.0
        out.append(rr)
    return np.array(out)


def _double_beats(rr: np.ndarray, start: int, run: int) -> np.ndarray:
    """start から run 拍連続で、2拍分を1拍にまとめた約2倍の RR にする"""
    merged = rr[start:start + 2 * run].reshape(run, 2).sum(axis=1)
    return np.concatenate([rr[:start], merged, rr[start + 2 * run:]])


def _with_missed_runs(rr: np.ndarray, starts: list[int], run: int) -> np.ndarray:
    for start in sorted(starts, reverse=True):
        rr = _double_beats(rr, start, run)
    return rr


class TestCleanRrIntervals:
    @pytest.mark.parametrize('run', [2, 3])
    def test_consecutive_missed_beats_are_all_corrected(self, run):
        # 上限2000msの絶対閾値だけでは拾えないよう、2000ms未満の約2倍値にする
        broken = _with_missed_runs(_slow_breathing_rr() * 0.9, [100, 300], run)
        assert broken.max() < 2000

        cleaned, quality = clean_rr_intervals(broken, return_quality=True)

        assert cleaned.max() < 1100
        assert quality['outliers_count'] == 2 * run
        assert quality['total_intervals'] == len(broken)
        assert quality['quality_rate'] == pytest.approx(100 - quality['outliers_percent'])
        # 取りこぼし以外の拍（直後の正常な拍を含む）は変えない
        normal = broken < 1100
        np.testing.assert_array_equal(cleaned[normal], broken[normal])

    def test_example_from_issue(self):
        rr = np.array([1000] * 6 + [1974, 1938, 983] + [1000] * 6)
        cleaned, quality = clean_rr_intervals(rr, return_quality=True)
        assert quality['outliers_count'] == 2
        assert cleaned.max() <= 1000
        assert cleaned[8] == 983

    def test_slow_breathing_is_unchanged(self):
        rr = _slow_breathing_rr()
        cleaned, quality = clean_rr_intervals(rr, return_quality=True)
        np.testing.assert_array_equal(cleaned, rr)
        assert quality['outliers_count'] == 0

    def test_absolute_limits_still_apply(self):
        # 局所中央値からは外れていないが、max_rr を超える値
        rr = np.array([1950.0] * 5 + [2010.0] + [1950.0] * 5)
        _, quality = clean_rr_intervals(rr, return_quality=True)
        assert quality['outliers_count'] == 1


def _run_hrv(tmp_path: Path, rr: np.ndarray) -> dict:
    """SelfLoops ファイルから HRV・呼吸の解析を通し、results を返す"""
    path = tmp_path / 'selfloops_2026-11-05--07-53-44.csv'
    times = np.concatenate([[0.0], np.cumsum(rr)[:-1]])
    rows = '\n'.join(f'{t:.0f},{60000 / v:.0f},{v:.0f}' for t, v in zip(times, rr))
    path.write_text(f'05 11月 2026 07:53:44\ntimestamp,bpm,rr\n{rows}\n', encoding='utf-8')

    results: dict = {
        'data_info': {'start_time': pd.Timestamp('2026-11-05 07:53:44'), 'duration_sec': 600.0},
        'hsi_stats': {},
        'mean_metrics': {},
        'best_metrics': {},
    }
    hr_data = {'heart_rate': 60000 / rr, 'time': times / 1000}
    pair = analyze_hrv(None, tmp_path, results, path, hr_data)
    assert pair is not None
    analyze_respiration(pair[1], results)
    compute_hrv_mean_best(results, results['mean_metrics'], results['best_metrics'])
    return results


def _render(results: dict) -> str:
    renderer = MeditationReportRenderer()
    return renderer.render_report(renderer.build_context(results, Path('session.csv')))


class TestUnreliableRr:
    def test_high_outlier_rate_blanks_rr_columns(self, tmp_path, capsys):
        broken = _with_missed_runs(_slow_breathing_rr(), list(range(80, 580, 25)), 2)
        results = _run_hrv(tmp_path, broken)

        assert results['rr_quality_stats']['outliers_percent'] > 5
        assert '⚠️' in capsys.readouterr().out
        # 解析と図は従来どおり出る
        assert 'hrv_stats' in results
        assert (tmp_path / results['hrv_img']).exists()

        record = _extract_session_data(results)
        assert all(math.isnan(record[col]) for col in RR_DERIVED_COLUMNS)
        assert record['duration_min'] == pytest.approx(10.0)
        assert '信頼できません' in _render(results)

    def test_low_outlier_rate_keeps_rr_columns(self, tmp_path):
        broken = _with_missed_runs(_slow_breathing_rr(), [150, 300, 450], 2)
        results = _run_hrv(tmp_path, broken)

        assert 0 < results['rr_quality_stats']['outliers_percent'] <= 5
        record = _extract_session_data(results)
        assert all(math.isfinite(record[col]) for col in RR_DERIVED_COLUMNS)
        assert '信頼できません' not in _render(results)


def _optics_df(varying: tuple[str, ...]) -> pd.DataFrame:
    time = np.arange(0, 60, 1 / 64)
    df = pd.DataFrame({'Time_sec': time})
    df['TimeStamp'] = pd.Timestamp('2026-11-05 07:53:44') + pd.to_timedelta(time, unit='s')
    for i, col in enumerate(['Optics1', 'Optics2', 'Optics3', 'Optics4'], start=1):
        wave = 0.02 * i * np.sin(2 * np.pi * time / 20 + i) if col in varying else 0.0
        df[col] = 1.0 + 0.1 * i + wave
    return df


class TestFnirsUnrecorded:
    def test_constant_optics_is_skipped(self, tmp_path, capsys):
        results: dict = {}
        assert analyze_fnirs(_optics_df(()), tmp_path, results) is None

        out = capsys.readouterr().out
        assert '⚠️' in out
        assert '失敗しました' not in out
        assert results == {'fnirs_unrecorded': True}
        assert list(tmp_path.iterdir()) == []

        report = _render(results)
        assert '記録されていません' in report
        for text in ('統計サマリー', 'Laterality', 'nan', 'fNIRS時系列'):
            assert text not in report

    @pytest.mark.parametrize('varying', [
        ('Optics1', 'Optics2', 'Optics3', 'Optics4'),
        ('Optics3',),  # 1チャネルでも変動していれば未記録とはみなさない
    ])
    def test_varying_optics_is_analyzed(self, tmp_path, varying):
        results: dict = {}
        assert analyze_fnirs(_optics_df(varying), tmp_path, results) is not None

        assert 'fnirs_unrecorded' not in results
        assert (tmp_path / results['fnirs_img']).exists()
        report = _render(results)
        assert '統計サマリー' in report
        assert 'Laterality' in report
        assert '記録されていません' not in report
