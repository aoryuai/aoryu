# AORYU Desktop — Tauri + React (estilo OpenCode Desktop)

## O que é
- `apps/aoryu-desktop/` — shell **Tauri 2** (`src-tauri/`, `main.rs` com tray, janelas monitor/config, mDNS, autostart e comandos `daemon_status`, `ensure_daemon_cmd`, `current_dir_cmd`, `run_shell`, `list_files`, `read_workspace_file`).
- `apps/aoryu-desktop/frontend/` — **React 19 + TypeScript + Vite 6**: sidebar de sessões persistentes (localStorage + busca), chat central com streaming real (`POST /api/chat/stream`, NDJSON do daemon), composer com `/` comandos e `@` arquivos do workspace, seletores de modo/modelo/esforço, terminal lateral com shell real do sistema (abas, presets, divisor redimensionável).
- A janela principal `main` agora abre o **React local** (`WebviewUrl::App("index.html")`); monitor/config seguem como janelas externas do daemon. `frontendDist` aponta para `../dist` (sai o `empty-dist`).
- Daemon ganhou **CORS para origens locais** (`CorsLayer` em `crates/aoryu-daemon/src/lib.rs`) para o WebView/dev falarem com `127.0.0.1:8089`.

## Como rodar
```bash
# 1) daemon + engine (modelo local já configurado em ~/.config/aoryu/config.toml)
./target/release/aoryu daemon start
engine-rs/target/release/aoryu-engine-rs serve <modelo.gguf> --addr 127.0.0.1:8099

# 2) desktop (dev)
cd apps/aoryu-desktop/frontend && npm run dev        # http://localhost:1420
cd ../src-tauri && cargo tauri dev

# 3) build do app + instalador
cargo tauri build --bundles deb   # gera AORYU_0.1.0_<arch>.deb
```

## Validação feita
- `npm run typecheck` limpo; `npm run build` gera `dist/` (~245 KB JS).
- `cargo build --release` do shell Tauri OK (binário 8,2 MB) e `cargo tauri build --bundles deb` OK (`AORYU_0.1.0_arm64.deb`, 3,3 MB).
- Chat real testado: daemon → engine-rs → qwen2.5-0.5b respondeu `OK` via `/api/chat/stream`.
- Captura do layout (Chromium headless sobre o mesmo React compilado): `/home/ubuntu/tui-screens/32-tauri-react-desktop.png`. No Xvfb o WebKitGTK não compõe o WebView em modo software (artefato do ambiente), mas a janela abre e os comandos `invoke` respondem.

## Instalação limpa (estilo Claude/OpenCode)

### Motor + CLI `aoryu` (instalação limpa principal)
- Ao executar o binário pela **primeira vez**, ele cria automaticamente toda a estrutura do usuário — estilo Claude/OpenCode: `~/.config/aoryu` no Linux/macOS e `%APPDATA%\aoryu` no Windows, com `config.toml` padrão, `models/`, `sessions/`, `logs/`, `catalog/`, `skills/`, `agents/`, `plugins/`, `memory/`, `agent-runs/`, `workspace/` e `install-info.json`. Vale até para `aoryu --help`/`--version` e `aoryu-engine-rs --help`, pois o first-run roda antes do parse do clap.
- Implementação: `setup_first_run()` em `crates/aoryu-core/src/lib.rs` (CLI) e `engine_first_run()` em `engine-rs/crates/aoryu-cli/src/main.rs` (motor). Idempotente: **nunca sobrescreve** config existente.
- `aoryu install` mostra/garante a instalação; `aoryu install --check` apenas inspeciona o estado, sem criar nada.
- Instaladores de uma pasta só (binários juntos + PATH + first-run): `install/install.sh` (Linux, padrão `~/.local/aoryu/bin`) e `install/install.ps1` (Windows, padrão `%LOCALAPPDATA%\Programs\AORYU\bin`).

### Desktop Tauri
- O instalador (`AORYU_0.1.0_arm64.deb` no Linux; NSIS `.exe` no Windows via `cargo tauri build --bundles nsis`) coloca **todos os binários na pasta de instalação**: `aoryu-desktop`, `aoryu` (CLI/daemon), `aoryu-engine-rs` e `aoryu-gui` — via `bundle.externalBin` em `tauri.conf.json` (arquivos-fonte em `dist-bin/`, com cópias sufixadas pelo target triple para o Tauri resolver).
- Na **primeira abertura**, o shell roda `first_run_setup()` antes de qualquer coisa: cria `~/.config/aoryu` (Windows: `%APPDATA%\aoryu`) com `models/`, `sessions/`, `logs/`, `catalog/`, `skills/`, `agents/`, `plugins/`, `memory/`, `agent-runs/`, `workspace/`, gera o `config.toml` padrão (com `[desktop] install_dir` e caminhos dos binários) e o `install-info.json`. É idempotente: nunca sobrescreve config existente.
- O daemon é localizado primeiro ao lado do executável e depois pelo `install_dir` registrado no config — o app sobe sozinho.
- No React, a primeira abertura mostra o cartão **“Bem-vindo ao AORYU”** com os caminhos criados e o status dos binários; depois dá para reabrir pelo link “Instalação” no rodapé da sidebar.
- Pasta `install-windows/LEIA-ME.txt`: roteiro da instalação Windows. O `.exe` real é gerado no Windows com `cargo tauri build --bundles nsis` (este sandbox é Linux ARM64 e não produz binário Windows).
- Fonte dos binários do instalador: `dist-bin/` (cópias de `aoryu`, `aoryu-engine-rs`, `aoryu-gui` + sufixadas pelo target triple).
