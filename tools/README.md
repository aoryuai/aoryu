# AORYU Tools

Ferramentas de verifica??o/empacotamento do workspace AORYU.

## Uso r?pido

```powershell
# checks r?pidos do workspace (fmt, cargo check/test/clippy, web build, links, syntax)
python tools/check

# listar etapas
python tools/check --list

# s? algumas etapas
python tools/check --only cargo-check,cargo-test
python tools/check --skip web-build
```

## Etapas do `tools/check`

- `cargo-fmt` ? `cargo fmt --all -- --check`
- `cargo-check` ? `cargo check --workspace`
- `cargo-test` ? `cargo test --workspace`
- `cargo-clippy` ? `cargo clippy --workspace --all-targets -D warnings` (N/A se clippy n?o instalado)
- `web-build` ? `npm run build` em `web/`
- `docs-links` ? valida links locais em Markdown (`tools/check_links.py`)
- `tools-syntax` ? compila arquivos Python em `tools/` (`py_compile`)

## Outros scripts

- `BENCH.bat` / `bench.sh` ? status r?pido do modelo/runtime via `aoryu models status`.
- `check_links.py` ? checagem de links Markdown.
- `doc_pages.py` ? utilit?rio de p?ginas/docs.
- `release/*`, `packaging/*`, `docker/*` ? scripts de release/empacotamento (origem Strata; adaptar conforme alvo/plataforma).
- `squant/*`, `bench/*`, `research/*` ? ferramentas de pesquisa/benchmark (algumas exigem inputs/modelos espec?ficos).

## Ferramentas espec?ficas de engine Strata

Alguns scripts (`check_no_ggml.py`, `check_vendored.py`, `check_no_mmq.py`, `check_cuda_spills.py`,
`check_isa_guard.py`, `ggml_similarity.py`, `capability_table.py`) s?o espec?ficos do engine C++ da Strata.
No workspace AORYU (Rust) eles retornam `N/A` por padr?o; use `--force-strata` para for?ar execu??o.
