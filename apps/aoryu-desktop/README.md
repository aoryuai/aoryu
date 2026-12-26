# AORYU Desktop

Shell desktop (Tauri v2) do AORYU, inspirado no shell desktop do **Strata**
(MIT, https://github.com/Niko1221/Strata): um portador mínimo que

1. sobe `aoryu daemon start` se `GET /health` não responder
   (binário localizado via `AORYU_BIN` > ao lado deste exe > PATH);
2. espera o daemon e abre uma janela na web clássica estilo Strata
   (`<daemon>/strata/`). A web React do AORYU fica em `<daemon>/`.

Base do daemon: `AORYU_URL` ou `http://127.0.0.1:<AORYU_DAEMON_PORT|8089>`.

## Build

```powershell
cd apps\aoryu-desktop\src-tauri
cargo build --release        # binário aoryu-desktop.exe
cargo tauri build            # instaladores (requer @tauri-apps/cli)
```

O binário `aoryu` (crates/aoryu-cli) precisa estar ao lado do executável
desktop, no PATH ou em `AORYU_BIN`. Ícones em `src-tauri/icons/` são
placeholders gerados (fundo azul sólido) — troque pela arte final do AORYU.

> O AORYU já tinha uma GUI egui (`crates/aoryu-gui`); este app é a casca
> desktop da família Strata (webview sobre a própria web). Os dois coexistem.
