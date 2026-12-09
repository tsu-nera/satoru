#!/bin/bash
# データをGoogle Driveからダウンロードして解凍するスクリプト
#
# Usage:
#   ./scripts/download_data.sh <source> [date]
#
# Arguments:
#   source  : データソース (muse, selfloops, taps, all)
#   date    : ダウンロード対象日付 (latest または YYYY-MM-DD、デフォルト: latest)
#
# Examples:
#   ./scripts/download_data.sh muse latest
#   ./scripts/download_data.sh selfloops 2025-01-10
#   ./scripts/download_data.sh taps latest
#   ./scripts/download_data.sh all latest

set -e  # エラー時に停止

# プロジェクトルートに移動
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# ヘルプメッセージ
show_help() {
    echo "Usage: $0 <source> [date]"
    echo ""
    echo "Arguments:"
    echo "  source  : データソース (muse, selfloops, taps, all)"
    echo "  date    : ダウンロード対象日付 (latest または YYYY-MM-DD、デフォルト: latest)"
    echo ""
    echo "Examples:"
    echo "  $0 muse latest"
    echo "  $0 selfloops 2025-01-10"
    echo "  $0 taps latest"
    echo "  $0 all latest"
    exit 0
}

# 引数チェック
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    show_help
fi

SOURCE="$1"
DATE_OPTION="${2:-latest}"

# データソースの検証
if [ "$SOURCE" != "muse" ] && [ "$SOURCE" != "selfloops" ] && [ "$SOURCE" != "taps" ] && [ "$SOURCE" != "all" ]; then
    echo "❌ エラー: 無効なデータソース: $SOURCE"
    echo "   有効な値: muse, selfloops, taps, all"
    echo ""
    show_help
fi

# 認証鍵とフォルダ ID は fetch_from_gdrive.py が secrets ファイル（.env の SATORU_SECRETS_ENV）から読む

# miniconda環境のSSL証明書問題を回避
if [ -f "/etc/ssl/certs/ca-certificates.crt" ]; then
    export SSL_CERT_FILE="/etc/ssl/certs/ca-certificates.crt"
fi

# データダウンロード関数
download_source_data() {
    local source=$1
    local data_dir=$2

    echo ""
    echo "========================================="
    echo "${source}データをダウンロード中..."
    echo "========================================="

    mkdir -p "$data_dir"

    if [ "$DATE_OPTION" = "latest" ]; then
        echo "最新ファイルをダウンロード中..."
    else
        echo "日付指定でダウンロード中: $DATE_OPTION"
    fi
    uv run python scripts/fetch_from_gdrive.py \
        --source "$source" \
        --download "$DATE_OPTION" \
        --output "$data_dir"

    # ZIPファイルを削除
    if ls "$data_dir"/*.zip 1> /dev/null 2>&1; then
        echo "ZIPファイルを削除中..."
        rm -f "$data_dir"/*.zip
        echo "✅ ZIPファイルを削除しました"
    fi

    echo ""
    echo "✅ ${source}のダウンロードが完了しました"
    echo "データディレクトリ: $data_dir"
    echo ""
    echo "ダウンロードされたファイル:"
    ls -lh "$data_dir"/*.csv 2>/dev/null || echo "(CSVファイルなし)"

    return 0
}

# ダウンロード実行
if [ "$SOURCE" = "all" ]; then
    SOURCES="muse selfloops taps"
else
    SOURCES="$SOURCE"
fi
for s in $SOURCES; do
    download_source_data "$s" "$PROJECT_ROOT/data/$s" || true
done

echo ""
echo "========================================="
echo "✅ すべてのダウンロードが完了しました"
echo "========================================="
