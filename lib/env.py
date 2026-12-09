"""
`.env` と暗号化した secrets ファイルの読み込み

Pythonスクリプトを `uv run python scripts/xxx.py` で直接起動した場合、シェル
スクリプト（`scripts/download_data.sh` など）を経由しないため `.env` が読まれず、
`os.environ.get(...)` が黙って None を返す。argparse の `default=` は import 時に
評価されるので、**argparse より前**に `load_env()` を呼ぶこと。

探す順は 環境変数 → secrets ファイル → `.env`。既存の環境変数は上書きしない。

- secrets ファイル: Drive の認証鍵・フォルダ ID の正本。sops + age で値だけ暗号化した
  dotenv で、場所は `SATORU_SECRETS_ENV`（環境変数か `.env`）で指す。`sops -d` で復号し、
  平文はディスクに書かない。指定されているのに復号できないときは `.env` に落ちず例外にする
- `.env`: マシン固有の値（secrets ファイルや session_log の場所）
"""

import io
import os
import subprocess
from pathlib import Path
from typing import Callable, MutableMapping

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECRETS_VAR = 'SATORU_SECRETS_ENV'


class SecretsDecryptError(RuntimeError):
    """secrets ファイルが指定されているのに読めない（無い・sops が無い・秘密鍵が宛先に無い）"""


def decrypt_secrets(path: Path) -> dict[str, str]:
    """sops で path を復号して dotenv として読む"""
    try:
        result = subprocess.run(
            ['sops', '-d', '--input-type', 'dotenv', '--output-type', 'dotenv', str(path)],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError as e:
        raise SecretsDecryptError(f'{path} を復号できません: sops がありません（pacman -S sops age）') from e
    if result.returncode != 0:
        raise SecretsDecryptError(
            f'{path} を復号できません（~/.config/sops/age/keys.txt の秘密鍵が宛先に入っているか確認）\n'
            f'{result.stderr.strip()}')
    return {k: v for k, v in dotenv_values(stream=io.StringIO(result.stdout)).items() if v is not None}


def load_env(
    dotenv_path: Path | None = None,
    decrypt: Callable[[Path], dict[str, str]] = decrypt_secrets,
    environ: MutableMapping[str, str] = os.environ,
) -> bool:
    """
    secrets ファイルとリポジトリルートの `.env` を環境変数に読み込む。

    Parameters
    ----------
    dotenv_path : Path, optional
        読み込む `.env` のパス。省略時はリポジトリルートの `.env`。
    decrypt, environ
        テストで差し替える。

    Returns
    -------
    bool
        `.env` が存在して読み込まれた場合 True、存在しない場合 False。
    """
    path = dotenv_path if dotenv_path is not None else PROJECT_ROOT / '.env'
    exists = path.is_file()
    secrets_path = environ.get(SECRETS_VAR) or (dotenv_values(path).get(SECRETS_VAR) if exists else None)
    if secrets_path:
        secrets_file = Path(secrets_path).expanduser()
        if not secrets_file.is_file():
            raise SecretsDecryptError(f'{SECRETS_VAR} の指す secrets ファイルがありません: {secrets_file}')
        for key, value in decrypt(secrets_file).items():
            if value and not environ.get(key):
                environ[key] = value
    if not exists:
        return False
    for key, dotenv_value in dotenv_values(path).items():
        if dotenv_value is not None and key not in environ:
            environ[key] = dotenv_value
    return True
