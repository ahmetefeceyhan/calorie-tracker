#!/usr/bin/env bash
# contracts/*.json → app/assets/contracts/ (Dart çalışma zamanında okuyabilsin diye).
#   scripts/sync_contracts.sh          kopyalar
#   scripts/sync_contracts.sh --check  yalnızca kontrol eder; fark varsa hata verir (CI)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/contracts"
dst="$root/app/assets/contracts"

if [[ "${1:-}" == "--check" ]]; then
  status=0
  for f in "$src"/*.json; do
    if ! cmp -s "$f" "$dst/$(basename "$f")"; then
      echo "FARKLI: app/assets/contracts/$(basename "$f") → scripts/sync_contracts.sh çalıştırın" >&2
      status=1
    fi
  done
  for f in "$dst"/*.json; do
    [[ -e "$f" ]] || continue
    if [[ ! -e "$src/$(basename "$f")" ]]; then
      echo "FAZLA: app/assets/contracts/$(basename "$f") contracts/ altında yok" >&2
      status=1
    fi
  done
  [[ $status -eq 0 ]] && echo "contracts senkron"
  exit $status
fi

rm -f "$dst"/*.json
cp "$src"/*.json "$dst/"
echo "contracts senkronlandı"
