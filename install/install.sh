#!/usr/bin/env bash
# AORYU — instalacao limpa do motor + CLI (estilo Claude/OpenCode)
# Uso:  ./install/install.sh [--prefix DIR] [--from-bin DIR]
# Copia aoryu + aoryu-engine-rs (+ aoryu-gui/aoryu-desktop se existirem)
# para UMA pasta de instalacao e roda o first-run (cria a configuracao).
set -euo pipefail
PREFIX="${AORYU_PREFIX:-$HOME/.local/aoryu}"
SRC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --from-bin) SRC="$2"; shift 2 ;;
    *) echo "opcao desconhecida: $1" >&2; exit 2 ;;
  esac
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -z "$SRC" ] && SRC="$ROOT/dist-bin"
mkdir -p "$PREFIX/bin"
echo "Instalando em: $PREFIX"
for b in aoryu aoryu-engine-rs aoryu-gui aoryu-desktop; do
  if [ -f "$SRC/$b" ]; then
    cp -f "$SRC/$b" "$PREFIX/bin/$b"
    chmod +x "$PREFIX/bin/$b"
    echo "  [ok] $b"
  elif [ -f "$ROOT/target/release/$b" ]; then
    cp -f "$ROOT/target/release/$b" "$PREFIX/bin/$b"; chmod +x "$PREFIX/bin/$b"; echo "  [ok] $b"
  else
    echo "  [--] $b (nao encontrado; compile com cargo build --release)"
  fi
done
# PATH para esta sessao e para o futuro (bash/zsh)
case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) export PATH="$PREFIX/bin:$PATH" ;;
esac
for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
  [ -f "$rc" ] || continue
  grep -q "AORYU_PREFIX\|$PREFIX/bin" "$rc" 2>/dev/null || \
    echo "export PATH=\"$PREFIX/bin:\$PATH\" # AORYU" >> "$rc"
done
# Primeira execucao: cria ~/.config/aoryu completo
"$PREFIX/bin/aoryu" install || true
echo
echo "Pronto. Rode:  aoryu --version   |   aoryu install --check   |   aoryu"
echo "Modelos: $HOME/.config/aoryu/models"
