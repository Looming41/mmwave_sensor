#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_NAME="mmwave-night.service"

mkdir -p "$UNIT_DIR"
install -m 0644 "$ROOT/systemd/$UNIT_NAME" "$UNIT_DIR/$UNIT_NAME"
systemctl --user daemon-reload
systemctl --user enable "$UNIT_NAME"

echo "설치 및 사용자 로그인 시 자동 시작 설정 완료 (측정은 시작하지 않았습니다)."
echo "현재 사용자 Linger 상태: $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"
echo "Linger가 no이면 재부팅 후 로그인한 뒤 세션 복구가 시작됩니다."
echo "로그인 전부터 자동 복구하려면 관리자 권한으로 다음을 한 번 실행하세요:"
echo "  sudo loginctl enable-linger $USER"
