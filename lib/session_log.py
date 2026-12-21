"""
セッションログCSV管理

瞑想セッションの主要指標をCSVに記録・管理する機能を提供します。

保存先は環境変数 `SATORU_SESSION_LOG` で指定する（未設定ならエラー。`.env` に書く）。
個人の健康データなので public な satoru には置かず、private のデータリポジトリに置く。
カラムは固定ではなく、
`_extract_session_data()` が返すキーがそのまま列になります。
新しい指標を追加したいときは `_extract_session_data()` にキーを足すだけでよく、
既存行はその列がNaNのまま残ります。逆にキーを削っても既存列は保持されます。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

#: 既知カラムの推奨並び順。ここに無いキーは末尾に回る（列の増減を妨げない）。
CANONICAL_COLUMNS: List[str] = [
    'timestamp',
    'duration_min',
    'fm_theta_rel_mean',
    'fm_theta_rel_best',
    'iaf_mean',
    'iaf_best',
    'alpha_mean',
    'alpha_best',
    'beta_mean',
    'beta_best',
    'theta_alpha_mean',
    'theta_alpha_best',
    'hrv_mean',
    'hrv_best',
    'mw_count',
    'mw_rate_per_min',
    'mw_time_to_first_tap_s',
    'aperiodic_exponent',
    'alpha_osc_db',
    'alpha_cf_hz',
    'delta_rel_pct',
    'theta_rel_pct',
    'alpha_rel_pct',
    'artifact_reject_pct',
    'montage',
    'valid_coverage_pct',
    'breathing_rate_bpm',
    'breathing_rate_std',
    'rsa_amplitude_ms',
    'rsa_band_power_ms2',
    'tp9_valid_pct',
    'tp10_valid_pct',
    'tp_iaf_hz',
    'tp_alpha_db_first',
    'tp_alpha_db_last',
    'tp_delta_db_first',
    'tp_delta_db_last',
    'tp_alpha_cog_hz',
    'tp_log_beta_alpha',
    'pipeline_version',
    'meditation_type',
    'focus_rating',
    'drowsiness_rating',
    'note',
]

#: 手入力の注釈列（scripts/annotate_session.py で書く）。分析の再実行でも backfill でも
#: 計算結果では上書きせず、既存行の値を残す。
ANNOTATION_COLUMNS: List[str] = [
    'meditation_type',
    'focus_rating',
    'drowsiness_rating',
    'note',
]

#: 1〜5 の整数で入れる主観評価列。CSVには整数のまま書く。
RATING_COLUMNS: List[str] = ['focus_rating', 'drowsiness_rating']

#: backfill で計算結果に上書きさせない列。SelfLoops・タップログ・手入力など
#: backfill では再計算できない列。手入力列を増やしたらここに足す。
BACKFILL_PRESERVED_COLUMNS: List[str] = [
    'hrv_mean',
    'hrv_best',
    'mw_count',
    'mw_rate_per_min',
    'mw_time_to_first_tap_s',
    'breathing_rate_bpm',
    'breathing_rate_std',
    'rsa_amplitude_ms',
    'rsa_band_power_ms2',
    *ANNOTATION_COLUMNS,
]

#: R-R間隔から計算する列。`results['rr_unreliable']` が立った回は NaN にする。
RR_DERIVED_COLUMNS: List[str] = [
    'hrv_mean',
    'hrv_best',
    'breathing_rate_bpm',
    'breathing_rate_std',
    'rsa_amplitude_ms',
    'rsa_band_power_ms2',
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


SESSION_LOG_ENV = 'SATORU_SESSION_LOG'


def env_path(var: str) -> Path:
    """
    環境変数 `var` からパスを読む（`~` は展開する）。

    既定パスへのフォールバックは持たない。未設定・空なら変数名を含むエラーにする。
    """
    value = os.environ.get(var, '').strip()
    if not value:
        raise RuntimeError(f'環境変数 {var} が設定されていません（.env に書くこと。.env.example 参照）')
    return Path(value).expanduser()


def default_log_path() -> Path:
    """セッションログCSVのパス（環境変数 `SATORU_SESSION_LOG`）。"""
    return env_path(SESSION_LOG_ENV)


def get_pipeline_version(repo_root: Optional[Path] = None) -> str:
    """
    行の値をどのコードで計算したかを示す識別子を返す。

    `git rev-parse --short HEAD` の値。`lib/`・`scripts/` に未コミットの変更が
    あれば末尾に `-dirty` を付ける。git が使えない環境では空文字。

    Parameters
    ----------
    repo_root : Path, optional
        git を実行するディレクトリ。省略時はこのリポジトリのルート。
    """
    cwd = repo_root if repo_root is not None else PROJECT_ROOT
    try:
        head = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=cwd, check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ['git', 'status', '--porcelain', '--', 'lib', 'scripts'],
            cwd=cwd, check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ''
    return f'{head}-dirty' if status else head


def _order_columns(columns) -> List[str]:
    """CANONICAL_COLUMNS の順を優先しつつ、未知の列を末尾に並べる。"""
    known = [c for c in CANONICAL_COLUMNS if c in columns]
    unknown = sorted(c for c in columns if c not in CANONICAL_COLUMNS)
    return known + unknown


def _mw_stat(results: Dict, key: str) -> float:
    """`results['mind_wandering']` から1指標を取り出す。

    タップログが無い日は `mind_wandering` キー自体が無いため NaN になる
    （未記録とタップ0回を区別するため、`or` によるフォールバックで
    0 を NaN に潰さないよう注意すること。0 はfalsyだが有効な値）。
    """
    mind_wandering = results.get('mind_wandering')
    if mind_wandering is None:
        return float('nan')
    value = mind_wandering.get(key)
    return float('nan') if value is None else float(value)


def _extract_session_data(results: Dict) -> Dict:
    """
    分析結果からセッションログ用のデータを抽出する。

    ここで返したキーがそのままCSVの列になる。指標を追加するときは
    キーを足すだけでよい（既存CSVは自動でその列が追加され、過去行はNaN）。

    Parameters
    ----------
    results : dict
        分析結果を格納した辞書

    Returns
    -------
    dict
        セッションデータの辞書

    Raises
    ------
    ValueError
        start_timeが見つからない場合
    """
    info = results.get('data_info', {})
    # 主要EEG列は常に前頭（AF7/AF8, Fpz基準）だけで計算した値にする。
    # 全チャネルの値はTPの接触状態でチャネル構成が変わり、セッション間で比較できないため。
    # TPを含む値はレポート本文でのみ使う。2026-10-28 より前の行は基準が違う（montage列が空）。
    frontal = results.get('frontal_metrics') or {}
    eeg_mean = frontal.get('mean_metrics') or {}
    eeg_best = frontal.get('best_metrics') or {}
    # HRVはEEGのチャネル構成と無関係なので全体の値を使う
    mean_metrics = results.get('mean_metrics', {})
    best_metrics = results.get('best_metrics', {})
    # 非周期成分（1/f）はmean_metrics/best_metricsに載らないため、
    # resultsから直接読む（追加し忘れるとサイレントに欠落するため注意）。
    aperiodic_info = results.get('aperiodic_frontal') or {}

    start_time = info.get('start_time')
    if start_time is None:
        raise ValueError('results["data_info"]["start_time"]が見つかりません')

    duration_sec = info.get('duration_sec')
    duration_min = duration_sec / 60.0 if duration_sec is not None else float('nan')

    alpha_peak = aperiodic_info.get('alpha_peak')

    artifact_summary = results.get('artifact_summary') or {}
    rejected_ratio = artifact_summary.get('rejected_ratio')

    respiration = results.get('respiration_result')
    # 耳側（TP9/TP10）の有効率とIAF。TPの有効窓が足りない日のIAFは空欄
    tp_metrics = results.get('tp_metrics') or {}

    record = {
        'timestamp': start_time.strftime('%Y-%m-%d %H:%M:%S'),
        'duration_min': duration_min,
        # Fmθは全帯域に対する相対値。絶対値は電極ゲインに支配され比較できない。
        'fm_theta_rel_mean': eeg_mean.get('fm_theta_mean', float('nan')),
        'fm_theta_rel_best': eeg_best.get('fm_theta_best', float('nan')),
        'iaf_mean': eeg_mean.get('iaf_mean', float('nan')),
        'iaf_best': eeg_best.get('iaf_best', float('nan')),
        'alpha_mean': eeg_mean.get('alpha_mean', float('nan')),
        'alpha_best': eeg_best.get('alpha_best', float('nan')),
        'beta_mean': eeg_mean.get('beta_mean', float('nan')),
        'beta_best': eeg_best.get('beta_best', float('nan')),
        'theta_alpha_mean': eeg_mean.get('theta_alpha_mean', float('nan')),
        'theta_alpha_best': eeg_best.get('theta_alpha_best', float('nan')),
        'hrv_mean': mean_metrics.get('hrv_mean', float('nan')),
        'hrv_best': best_metrics.get('hrv_best', float('nan')),
        'mw_count': _mw_stat(results, 'tap_count'),
        'mw_rate_per_min': _mw_stat(results, 'tap_rate_per_min'),
        'mw_time_to_first_tap_s': _mw_stat(results, 'time_to_first_tap_s'),
        'aperiodic_exponent': aperiodic_info.get('exponent', float('nan')),
        'alpha_osc_db': aperiodic_info.get('alpha_osc_db', float('nan')),
        'alpha_cf_hz': alpha_peak['center_hz'] if alpha_peak is not None else float('nan'),
        # δ相対パワーと振幅除外率は低周波ドリフト混入の判定に使う
        # （両者が並走して高いときはδ/θ由来の指標を割り引いて読む）。
        'delta_rel_pct': eeg_mean.get('delta_rel_pct', float('nan')),
        'theta_rel_pct': eeg_mean.get('theta_rel_pct', float('nan')),
        'alpha_rel_pct': eeg_mean.get('alpha_rel_pct', float('nan')),
        'artifact_reject_pct': (
            rejected_ratio * 100 if rejected_ratio is not None else float('nan')
        ),
        # 主要EEG列の算出に使ったチャネルと基準（例: 'AF7+AF8/Fpz'）と、その有効率
        'montage': frontal.get('montage', ''),
        'valid_coverage_pct': frontal.get('valid_coverage_pct', float('nan')),
        'breathing_rate_bpm': (
            respiration.breathing_rate if respiration is not None else float('nan')
        ),
        'breathing_rate_std': (
            respiration.breathing_rate_std if respiration is not None else float('nan')
        ),
        'rsa_amplitude_ms': (
            respiration.rsa_amplitude_mean if respiration is not None else float('nan')
        ),
        # 呼吸追従帯のパワー。超低速呼吸では固定HF帯が空になるため、
        # 副交感神経活動の評価はこちらとRSA振幅・RMSSD（hrv_mean）で行う。
        'rsa_band_power_ms2': (results.get('rsa_band') or {}).get('power', float('nan')),
        'tp9_valid_pct': tp_metrics.get('tp9_valid_pct', float('nan')),
        'tp10_valid_pct': tp_metrics.get('tp10_valid_pct', float('nan')),
        'tp_iaf_hz': tp_metrics.get('tp_iaf_hz', float('nan')),
        # TPのα・δ絶対パワー（dB）の入り（最初の3分）と終わり（最後の完全な3分）。
        # 相対%ではδの減少がαの増加に見えるため、深まりはこちらで見る
        'tp_alpha_db_first': tp_metrics.get('tp_alpha_db_first', float('nan')),
        'tp_alpha_db_last': tp_metrics.get('tp_alpha_db_last', float('nan')),
        'tp_delta_db_first': tp_metrics.get('tp_delta_db_first', float('nan')),
        'tp_delta_db_last': tp_metrics.get('tp_delta_db_last', float('nan')),
        # 観測窓（経過2〜8分）のα重心周波数とlog10(β/α)。ゲインに左右されないので日付を跨いで比べる
        'tp_alpha_cog_hz': tp_metrics.get('tp_alpha_cog_hz', float('nan')),
        'tp_log_beta_alpha': tp_metrics.get('tp_log_beta_alpha', float('nan')),
        'pipeline_version': results.get('pipeline_version', ''),
    }
    # 拍の取りこぼしが多い回は、補間後の値ももっともらしいだけで信頼できない
    if results.get('rr_unreliable'):
        record.update(dict.fromkeys(RR_DERIVED_COLUMNS, float('nan')))
    return record


def read_session_log(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """
    セッションログCSVを読み込む。

    Parameters
    ----------
    csv_path : Path, optional
        読み込むCSVパス。省略時は `$SATORU_SESSION_LOG`。

    Returns
    -------
    pd.DataFrame
        timestamp昇順のDataFrame。ファイルが無い場合は空のDataFrame。
    """
    if csv_path is None:
        csv_path = default_log_path()

    if not Path(csv_path).exists():
        return pd.DataFrame(columns=['timestamp'])

    df = pd.read_csv(csv_path)
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def write_to_csv(
    results: Dict,
    csv_path: Optional[Path] = None,
) -> Path:
    """
    セッションログCSVにセッションデータを upsert する。

    同一 timestamp の行が既にある場合は追記せず上書きする。分析の再実行で
    行が重複しないようにするため（ローカル実行が主経路のため再実行は頻繁に起きる）。

    列は固定ではない。新しいキーが来れば列が増え、過去行はNaNになる。
    既存CSVにしかない列も保持される。

    Parameters
    ----------
    results : dict
        分析結果を格納した辞書。以下のキーを参照する：
        - 'data_info': {'start_time': pd.Timestamp, 'duration_sec': float}
        - 'frontal_metrics' / 'aperiodic_frontal'（主要EEG列）
        - 'mean_metrics' / 'best_metrics'（HRV）
        - 'artifact_summary' / 'respiration_result'（あれば）
        - 'rr_unreliable'（True なら RR_DERIVED_COLUMNS を NaN にする）
    csv_path : Path, optional
        出力先CSVパス。省略時は `$SATORU_SESSION_LOG`。

    Returns
    -------
    Path
        書き込んだCSVファイルのパス
    """
    if csv_path is None:
        csv_path = default_log_path()
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    new_record = _extract_session_data(results)
    df_new = pd.DataFrame([new_record])

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if 'timestamp' in df.columns:
            # 同一timestampの既存行を落としてから追記する（upsert）。
            # 手入力の注釈は計算結果に無いので既存行から引き継ぐ
            same = df['timestamp'] == new_record['timestamp']
            for col in ANNOTATION_COLUMNS:
                if same.any() and col in df.columns:
                    df_new[col] = df.loc[same, col].iloc[-1]
            df = df[~same]
        df = pd.concat([df, df_new], ignore_index=True)
    else:
        df = df_new

    _save(df, csv_path)
    return csv_path


def _save(df: pd.DataFrame, csv_path: Path) -> None:
    """列を並べ替え、timestamp 昇順で CSV に書き出す。"""
    df = df[_order_columns(df.columns)]
    for col in RATING_COLUMNS:
        if col in df.columns:
            # float_format で 4.000 にならないよう整数型（欠損可）にする
            df[col] = pd.to_numeric(df[col]).round().astype('Int64')
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp').reset_index(drop=True)
    df.to_csv(csv_path, index=False, float_format='%.3f')


def write_backfill_row(
    results: Dict,
    existing_timestamp: str,
    csv_path: Optional[Path] = None,
    preserved_columns: Optional[List[str]] = None,
) -> Path:
    """
    生データから再計算した結果で、既存の1行を書き換える（backfill 用）。

    `write_to_csv` と違い、行の追加はしない。計算結果の開始時刻が既存行と
    秒単位でずれても新しい行を作らないよう、`existing_timestamp` の行を更新する。
    `preserved_columns` の列は計算結果にかかわらず既存行の値を残す。

    Parameters
    ----------
    results : dict
        `run_full_analysis` の戻り値
    existing_timestamp : str
        更新する既存行の timestamp（'%Y-%m-%d %H:%M:%S'）
    csv_path : Path, optional
        セッションログCSV。省略時は `$SATORU_SESSION_LOG`。
    preserved_columns : list of str, optional
        既存値を残す列。省略時は `BACKFILL_PRESERVED_COLUMNS`。

    Raises
    ------
    ValueError
        `existing_timestamp` の行が無い場合
    """
    if csv_path is None:
        csv_path = default_log_path()
    csv_path = Path(csv_path)
    if preserved_columns is None:
        preserved_columns = BACKFILL_PRESERVED_COLUMNS

    df = pd.read_csv(csv_path)
    mask = df['timestamp'] == existing_timestamp
    if not mask.any():
        raise ValueError(f'session_log に timestamp={existing_timestamp} の行がありません')

    record = _extract_session_data(results)
    record['timestamp'] = existing_timestamp
    for key, value in record.items():
        if key in preserved_columns:
            continue
        if key not in df.columns:
            df[key] = pd.Series([float('nan')] * len(df), dtype=object)
        elif isinstance(value, str) and df[key].dtype != object:
            df[key] = df[key].astype(object)
        df.loc[mask, key] = value

    _save(df, csv_path)
    return csv_path
