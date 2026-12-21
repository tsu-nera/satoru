"""
fNIRS / 動作検出+心拍数 / HRV / 呼吸の解析ステップ

各関数は `results` dict を引数で受け取って直接 mutate し、後続ブロックが使う
中間オブジェクトを return する（部分的な results 書き込み挙動を維持するため、
results をコピーして最後にマージしてはいけない）。
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib import (
    analyze_fnirs as compute_fnirs,
)
from lib import (
    analyze_motion as compute_motion,
)
from lib import (
    get_heart_rate_data,
    get_optics_data,
)
from lib.loaders.selfloops import has_selfloops_rows
from lib.visualization import (
    create_motion_stats_table,
    plot_fnirs_muse_style,
    plot_motion_heart_rate,
)

from .step import analysis_step

#: R-R間隔の外れ値率（%）がこれを超えた回は、補間してもHRV・呼吸の値を信頼できないとみなす。
#: 根拠: SelfLoops 22回分に clean_rr_intervals の判定（前後5拍の中央値との差20%以上）を当てると、
#: HRVが読めない2回が 7.9% と 14.7%、残りは 4.7% 以下だった。判定方法を変えたら決め直すこと。
RR_OUTLIER_LIMIT_PERCENT = 5.0

#: fNIRS解析に使うOpticsチャネル（get_optics_data のキー）
FNIRS_CHANNELS = ('left_730', 'left_850', 'right_730', 'right_850')


def _usable_selfloops(selfloops_data):
    """SelfLoopsファイルが存在しデータ行を持つか（ヘッダーだけの空ファイルは「無し」扱い）。"""
    return bool(selfloops_data) and selfloops_data.exists() and has_selfloops_rows(str(selfloops_data))


def _is_optics_unrecorded(optics_data):
    """使用する4チャネルがすべて全区間で一定（または有効値なし）なら True。"""
    for channel in FNIRS_CHANNELS:
        values = np.asarray(optics_data[channel], dtype=float)
        values = values[np.isfinite(values)]
        if values.size > 0 and values.min() != values.max():
            return False
    return True


@analysis_step('fNIRS解析', exceptions=(KeyError,))
def analyze_fnirs(df, img_dir, results):
    """fNIRS統計・時系列プロットを計算し、results に格納する。"""
    fnirs_results = None
    optics_data = get_optics_data(df)
    if optics_data and len(optics_data['time']) > 0:
        if _is_optics_unrecorded(optics_data):
            print('⚠️  fNIRS解析スキップ: Opticsの値が全区間で一定です（光のデータが記録されていません）')
            results['fnirs_unrecorded'] = True
            return None

        print('計算中: fNIRS統計...')
        fnirs_results = compute_fnirs(optics_data)

        # fNIRS統計をDataFrame化（lateralityを除外してleft/rightのみ）
        hemisphere_stats = {k: v for k, v in fnirs_results['stats'].items() if k != 'laterality'}
        df_stats = pd.DataFrame(hemisphere_stats).T
        df_stats = df_stats.rename(
            index={"left": "左半球", "right": "右半球"},
            columns={
                "hbo_mean": "HbO平均", "hbo_min": "HbO最小", "hbo_max": "HbO最大",
                "hbr_mean": "HbR平均", "hbr_min": "HbR最小", "hbr_max": "HbR最大",
                "hbt_mean": "HbT平均", "hbd_mean": "HbD平均",
            },
        )
        results['fnirs_stats'] = df_stats[
            ["HbO平均", "HbO最小", "HbO最大", "HbR平均", "HbR最小", "HbR最大", "HbT平均", "HbD平均"]
        ]
        results['fnirs_laterality'] = fnirs_results['stats']['laterality']

        print('プロット中: fNIRS時系列...')
        fig_fnirs, _ = plot_fnirs_muse_style(fnirs_results)
        fnirs_img_name = 'fnirs_muse_style.png'
        fig_fnirs.savefig(img_dir / fnirs_img_name, dpi=150, bbox_inches='tight')
        plt.close(fig_fnirs)
        results['fnirs_img'] = fnirs_img_name

    return fnirs_results


@analysis_step('心拍数データまたは動作検出解析')
def analyze_motion_and_hr(df, img_dir, results, selfloops_data):
    """心拍数データ取得・動作検出（加速度・ジャイロ）を行い、results に格納する。"""
    # 心拍数データ取得（Selfloops優先、なければMuse）
    if _usable_selfloops(selfloops_data):
        # Selfloopsデータから心拍数を取得
        print(f'Loading Selfloops HR data: {selfloops_data}')
        # 別名で束縛する。同名でimportするとget_heart_rate_dataが関数スコープの
        # ローカル変数になり、else側（Muse経路）がUnboundLocalErrorで落ちる
        from lib.loaders.base import get_heart_rate_data as get_hr_from_ecg
        from lib.loaders.selfloops import load_selfloops_csv
        sl_df = load_selfloops_csv(str(selfloops_data), warmup_seconds=0.0)
        hr_data = get_hr_from_ecg(sl_df)
        hr_data_source = 'Selfloops'
    else:
        # Museデータから心拍数を取得
        hr_data = get_heart_rate_data(df)
        hr_data_source = 'Muse'

    results['hr_data_source'] = hr_data_source  # レポート表示用

    # 動作検出（10秒間隔）
    print('計算中: 動作検出（加速度・ジャイロ）...')
    motion_result = compute_motion(df, interval='10s')

    # 統計情報をDataFrame化（心拍数情報を含む）
    motion_stats = create_motion_stats_table(motion_result, hr_data=hr_data)

    # 時系列プロット（動作検出のみ、心拍数は含まない）
    print('プロット中: 動作検出時系列...')
    motion_img_name = 'motion_only.png'
    fig_motion, _ = plot_motion_heart_rate(motion_result, hr_data=None, df=df)
    fig_motion.savefig(img_dir / motion_img_name, dpi=150, bbox_inches='tight')
    plt.close(fig_motion)

    # postureネスト構造で保存（テンプレート用）
    results['posture'] = {
        'motion_img': motion_img_name,
        'summary_table': motion_stats,
    }

    # 内部処理用データ
    results['motion_ratio'] = motion_result['motion_ratio']

    return hr_data


@analysis_step('HRV解析', show_traceback=True)
def analyze_hrv(df, img_dir, results, selfloops_data, hr_data):
    """自律神経系分析（HRV）。成功時は (hrv_result, hrv_data) を返す。"""
    hrv_result = None
    hrv_data = None

    if selfloops_data and selfloops_data.exists() and not _usable_selfloops(selfloops_data):
        print(f'⚠️  HRV解析スキップ: SelfLoopsファイルにデータ行がありません（{selfloops_data.name}）')
        return hrv_result, hrv_data

    if _usable_selfloops(selfloops_data):
        print('計算中: HRV解析（自律神経系）...')
        from lib.loaders.selfloops import get_hrv_data, load_selfloops_csv
        from lib.sensors.ecg.hrv import calculate_hrv_standard_set

        # Selfloopsファイルパスを保存（レポート表示用）
        results['selfloops_file'] = selfloops_data.name

        sl_df = load_selfloops_csv(str(selfloops_data), warmup_seconds=60.0)
        hrv_data = get_hrv_data(sl_df, clean_artifacts=True)

        # R-R間隔の品質情報を保存
        if 'quality_stats' in hrv_data:
            results['rr_quality_stats'] = hrv_data['quality_stats']
            quality_stats = hrv_data['quality_stats']
            print(f"  R-R間隔品質: {quality_stats['quality_rate']:.1f}% "
                  f"({quality_stats['outliers_count']}/{quality_stats['total_intervals']} outliers)")
            if quality_stats['outliers_percent'] > RR_OUTLIER_LIMIT_PERCENT:
                results['rr_unreliable'] = True
                print(f"⚠️  R-R間隔の外れ値率が{quality_stats['outliers_percent']:.1f}%で"
                      f"{RR_OUTLIER_LIMIT_PERCENT:.0f}%を超えています。HRV・呼吸の値は信頼できないため、"
                      "session_logには書きません")

        # セッション時間チェック
        total_duration = hrv_data['time'][-1] - hrv_data['time'][0]
        if total_duration < 180:
            print(f'⚠️  HRV解析スキップ: 記録時間が短すぎます（{total_duration:.0f}秒 < 180秒）')
        else:
            hrv_result = calculate_hrv_standard_set(hrv_data)
            results['hrv_stats'] = hrv_result.statistics
            results['hrv_result'] = hrv_result  # 時系列データ用に保存

            print('プロット中: HRV時系列...')
            from lib.sensors.ecg.analysis import analyze_hrv as compute_hrv_indices
            from lib.sensors.ecg.visualization.hrv_plot import plot_hrv_frequency, plot_hrv_time_series

            hrv_img_name = 'hrv_time_series.png'
            plot_hrv_time_series(
                hrv_result,
                img_path=str(img_dir / hrv_img_name),
                title='HRV Time Series Analysis',
                hr_data=hr_data
            )
            results['hrv_img'] = hrv_img_name

            # HRV周波数解析
            print('プロット中: HRV周波数解析...')
            hrv_freq_img_name = 'hrv_frequency.png'
            hrv_indices = compute_hrv_indices(hrv_data, show=False)
            plot_hrv_frequency(
                hrv_data,
                hrv_indices=hrv_indices,
                img_path=str(img_dir / hrv_freq_img_name)
            )
            results['hrv_freq_img'] = hrv_freq_img_name

    return hrv_result, hrv_data


@analysis_step('呼吸分析', show_traceback=True)
def analyze_respiration(hrv_data, results):
    """呼吸分析（ECG-Derived Respiration）。"""
    respiration_result = None

    if hrv_data is not None:
        print('計算中: 呼吸分析（ECG-Derived Respiration）...')
        from lib.sensors.ecg.respiration import calculate_breathing_rate

        respiration_result = calculate_breathing_rate(
            hrv_data,
            target_fs=8.0,
            window_minutes=3.0
        )

        # 結果を保存（内部処理用）
        results['respiration_result'] = respiration_result

        print(
            f'  平均BR: {respiration_result.breathing_rate:.1f} bpm'
            f' ({respiration_result.breathing_rate_method})'
        )
        print(
            f'  RSA振幅 (peak-valley): {respiration_result.rsa_amplitude_mean:.1f} ms'
            f' ({respiration_result.rsa_cycle_count} cycles)'
        )
        if respiration_result.is_slow_breathing:
            print('  注意: 呼吸が0.15Hz未満のためLF/HF比は自律神経バランスとして解釈不能')

        # 呼吸周波数に追従するRSAバンドのパワー（固定HF帯の代替）
        from lib.sensors.ecg.hrv import calculate_rsa_band_power

        rsa_band = calculate_rsa_band_power(
            hrv_data['rr_intervals_clean'],
            respiration_result.breathing_rate,
            sampling_rate=hrv_data.get('sampling_rate', 1000),
        )
        if rsa_band is not None:
            results['rsa_band'] = rsa_band
            print(
                f'  RSAバンド: {rsa_band["band_low_hz"]:.3f}-{rsa_band["band_high_hz"]:.3f} Hz'
                f' / {rsa_band["power"]:.1f} ms²'
            )

    return respiration_result


@analysis_step('タップログ読み込み', show_traceback=True)
def load_tap_log_step(tap_data, results):
    """タップ打刻ログを読み込む。無ければ None を返す（任意データ）。"""
    if not (tap_data and tap_data.exists()):
        return None

    print(f'Loading tap log: {tap_data}')
    from lib.loaders.tap_log import load_tap_log_csv

    tap_df = load_tap_log_csv(tap_data)
    results['tap_log_file'] = tap_data.name
    return tap_df


@analysis_step('マインドワンダリング分析', show_traceback=True)
def analyze_mind_wandering(tap_df, segment_result, results):
    """タップ打刻ログからマインドワンダリング指標を計算する。"""
    if tap_df is None:
        return None

    print('計算中: マインドワンダリング分析...')
    from lib.mind_wandering import calculate_mind_wandering_stats, calculate_segment_tap_counts

    results['mind_wandering'] = calculate_mind_wandering_stats(tap_df)
    if segment_result is not None:
        results['mind_wandering_segments'] = calculate_segment_tap_counts(
            tap_df, segment_result.segments
        )
    return results['mind_wandering']
