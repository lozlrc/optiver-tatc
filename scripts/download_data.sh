#!/usr/bin/env bash
# Download the Optiver - Trading at the Close competition data into data/raw/.
# Requires Kaggle API credentials and accepted competition rules; see KAGGLE_HANDOFF.md.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${KAGGLE_API_TOKEN:-}" && ! -f "$HOME/.kaggle/access_token" && ! -f "$HOME/.kaggle/kaggle.json" ]]; then
    echo "error: no Kaggle API credentials found." >&2
    echo "Set KAGGLE_API_TOKEN, or save your token to ~/.kaggle/access_token." >&2
    echo "Steps are in KAGGLE_HANDOFF.md (section 1)." >&2
    exit 1
fi

mkdir -p data/raw

if ! uv run kaggle competitions download -c optiver-trading-at-the-close -p data/raw; then
    echo "error: download failed." >&2
    echo "Most likely the competition rules have not been accepted for this account." >&2
    echo "Fix: KAGGLE_HANDOFF.md (section 2), then re-run this script." >&2
    exit 1
fi

unzip -o data/raw/optiver-trading-at-the-close.zip -d data/raw
echo "done. train.csv is at data/raw/train.csv (first load converts it to parquet)."
