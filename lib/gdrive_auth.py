"""
Google Drive のサービスアカウント認証（読み取り・リネーム用）

鍵は secrets ファイル（lib/env.py）の `GDRIVE_SA_KEY_B64`（サービスアカウント JSON を base64 にしたもの）
から読む。`--credentials` で JSON ファイルを渡したときだけファイルから読む。
書き込み（アップロード）は SA ではできないので OAuth（upload_to_gdrive.py）を使う。
"""

import base64
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from google.oauth2 import service_account

SA_KEY_VAR = 'GDRIVE_SA_KEY_B64'


def load_service_account_credentials(
    scopes: Sequence[str],
    credentials_path: Optional[str] = None,
    environ: Mapping[str, str] = os.environ,
) -> Any:
    """credentials_path（JSON ファイル）か環境変数 GDRIVE_SA_KEY_B64 から認証情報を作る"""
    if credentials_path:
        path = Path(credentials_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'認証情報ファイルが見つかりません: {path}')
        return service_account.Credentials.from_service_account_file(str(path), scopes=scopes)
    key = environ.get(SA_KEY_VAR)
    if not key:
        raise ValueError(
            f'認証情報が見つかりません。{SA_KEY_VAR} を secrets ファイル（.env の SATORU_SECRETS_ENV）に'
            '入れるか、--credentials でサービスアカウント JSON を指定してください。')
    info = json.loads(base64.b64decode(key))
    return service_account.Credentials.from_service_account_info(info, scopes=scopes)
