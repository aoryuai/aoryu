# aoryu-web — interface web adaptada do projeto Aoryu

Os arquivos em `index.html`, `web/*.js`, `web/*.css`, `web/*.html`,
`web/locales/`, `web/fonts/` e `web/favicon.svg` foram copiados do projeto
**Aoryu** (https://github.com/Niko1221/Aoryu), distribuído sob a licença MIT
(ver `LICENSE` na raiz daquele repositório), e adaptados ao AORYU:

- Marca textual **Aoryu → AORYU** (título, cabeçalho, textos das locales e
  strings visíveis em JS). Chaves de `localStorage` internas (`aoryu.*`)
  foram mantidas de propósito para não quebrar o código copiado.
- Servida pelo daemon do AORYU em `/aoryu/` (e assets em `/aoryu/web/`).
- Os endpoints que esta UI consome (`metrics`, `v1/chat/completions`,
  `v1/images/generations`, `load`, `unload`, `config`, `settings`,
  `api/expert-heat`, `api/requests`, `v1/status`) são implementados pelo
  módulo `compat` do daemon AORYU (`crates/aoryu-daemon/src/compat.rs`),
  no mesmo formato do servidor do Aoryu, usando os providers/modelos
  configurados no AORYU (config `daemon.host`/`daemon.port`, hoje 8089).

O restante do Aoryu (engine C++/CUDA, app desktop Tauri, app host Node,
terminal Python) **não** foi copiado; ver `docs/AORYU_PORT.md` no AORYU para
o mapeamento completo do que foi portado, adaptado ou deixado de fora.
