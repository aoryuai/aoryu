//! `aoryu launch` / `aoryu monitor` / `aoryu status --url`: o fluxo do
//! terminal do Aoryu (`aoryu launch`, `aoryu monitor`, `aoryu status
//! --url`) adaptado ao daemon AORYU.
//!
//! - `launch`: resolve modelo/provider configurados (ou `--model`), mostra/
//!   executa o plano sem telas quando `--plan`/`--yes --no-tui`, sobe o daemon
//!   se estiver fora do ar e imprime as URLs (web React em `/`, web do Aoryu
//!   adaptada em `/aoryu/`).
//! - `monitor`: painel de terminal (texto) sobre `GET /metrics` do daemon ou
//!   de um servidor Aoryu — estado, tok/s, totais, hardware e requisições
//!   recentes. `--once` um quadro; `--json` o JSON cru.

use anyhow::Result;
use serde_json::Value;

fn daemon_base() -> Result<String> {
    let cfg = crate::load_config()?;
    Ok(format!("http://{}:{}", cfg.daemon.host, cfg.daemon.port))
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .unwrap_or_default()
}

/// GET JSON tolerante: (ok, valor).
async fn get_json(base: &str, path: &str) -> (bool, Value) {
    match client()
        .get(format!("{}{path}", base.trim_end_matches('/')))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => match r.json::<Value>().await {
            Ok(v) => (true, v),
            Err(_) => (false, Value::Null),
        },
        _ => (false, Value::Null),
    }
}

pub async fn probe(base: &str) -> (bool, Value, Value) {
    let (h_ok, health) = get_json(base, "/health").await;
    let (_, status) = get_json(base, "/status").await;
    (h_ok, health, status)
}

/// `aoryu status --url URL [--json]`: lê um daemon AORYU (ou servidor Aoryu).
pub async fn cmd_status_url(url: &str, as_json: bool) -> Result<()> {
    let base = url.trim_end_matches('/');
    let (ok, _health, status) = probe(base).await;
    if !ok {
        if as_json {
            println!("{{\"error\": \"sem resposta em {base}\" }}");
        } else {
            println!("Sem resposta em {base}. Servidor fora do ar ou URL errada (tente http://127.0.0.1:8089).");
        }
        std::process::exit(1);
    }
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&status).unwrap_or_default()
        );
        return Ok(());
    }
    let (m_ok, metrics) = get_json(base, "/metrics").await;
    println!("Servidor: {base}");
    if let Some(m) = status.get("default_model").and_then(|x| x.as_str()) {
        println!("Modelo:   {m}");
    }
    if let Some(p) = status.get("default_provider").and_then(|x| x.as_str()) {
        println!("Provider: {p}");
    }
    if let Some(n) = status.get("models_in_catalog").and_then(|x| x.as_u64()) {
        println!("Catálogo: {n} modelos");
    }
    if m_ok {
        let live = metrics.get("live").cloned().unwrap_or(Value::Null);
        println!(
            "Estado:   {}",
            live.get("state").and_then(|x| x.as_str()).unwrap_or("?")
        );
        if let Some(t) = live.get("tok_s").and_then(|x| x.as_f64()) {
            println!("Veloc.:   {t:.1} tok/s");
        }
        if let Some(eng) = metrics
            .get("engine")
            .and_then(|x| x.get("model"))
            .and_then(|x| x.as_str())
        {
            println!("Servindo: {eng}");
        }
    }
    println!("Web:      {base}/        (AORYU)   {base}/aoryu/   (web do Aoryu adaptada)");
    println!("APIs:     {base}/v1/chat/completions  {base}/v1/messages  {base}/metrics");
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct LaunchOpts {
    pub plan: bool,
    pub status: bool,
    pub stop: bool,
    pub yes: bool,
    pub no_tui: bool,
    pub open: bool,
    pub family: Option<String>,
    pub model: Option<String>,
    pub port: Option<u16>,
}

/// Resolve o modelo pedido no catálogo; devolve sugestões quando não acha.
async fn resolve_model(requested: &Option<String>) -> Option<(String, String)> {
    let req = requested.clone().filter(|s| !s.trim().is_empty())?;
    let catalog = crate::load_catalog().await;
    if let Some((p, m)) = req.split_once('/') {
        if catalog
            .search(&aoryu_providers::catalog::ModelQuery {
                text: m.to_string(),
                provider: Some(p.to_string()),
                ..Default::default()
            })
            .first()
            .map(|x| x.canonical_id == req || x.id == m)
            .unwrap_or(false)
        {
            return Some((p.to_string(), m.to_string()));
        }
        return None;
    }
    let hits = catalog.search(&aoryu_providers::catalog::ModelQuery {
        text: req.clone(),
        ..Default::default()
    });
    hits.iter()
        .find(|x| x.id == req || x.canonical_id == req)
        .map(|x| (x.provider_id.clone(), x.id.clone()))
}

fn closest_models(
    requested: &str,
    catalog: &aoryu_providers::catalog::ModelCatalog,
) -> Vec<String> {
    let mut scored: Vec<(usize, String)> = catalog
        .all()
        .iter()
        .map(|m| {
            let id = if m.canonical_id.is_empty() {
                m.id.clone()
            } else {
                m.canonical_id.clone()
            };
            (
                crate::connect::closest_name(requested, &[id.as_str()])
                    .map(|_| levenshtein(requested, &id))
                    .unwrap_or(999),
                id,
            )
        })
        .filter(|(d, _)| *d < 12)
        .collect();
    scored.sort_by_key(|(d, _)| *d);
    scored.truncate(3);
    scored.into_iter().map(|(_, id)| id).collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

pub async fn cmd_launch(opts: LaunchOpts) -> Result<()> {
    let cfg = crate::load_config()?;
    let port = opts.port.unwrap_or(cfg.daemon.port);
    let base = format!("http://{}:{port}", cfg.daemon.host);

    if opts.status {
        let (ok, _h, status) = probe(&base).await;
        if !ok {
            println!("Nada servindo em {base}. Inicie com `aoryu launch`.");
            return Ok(());
        }
        println!("Servindo em {base}");
        if let Some(m) = status.get("default_model").and_then(|x| x.as_str()) {
            println!("Modelo padrão: {m}");
        }
        println!("Monitor: aoryu monitor --url {base}");
        return Ok(());
    }
    if opts.stop {
        return crate::cmd_daemon(crate::DaemonAction::Stop).await;
    }

    // Modelo pedido (opcional): resolve no catálogo; desconhecido avisa com
    // sugestões, nunca bloqueia (mesma regra do `aoryu launch`).
    let requested = opts.model.clone().or_else(|| opts.family.clone());
    let mut chosen: Option<(String, String)> = None;
    if let Some(req) = &requested {
        match resolve_model(&Some(req.clone())).await {
            Some((p, m)) => chosen = Some((p, m)),
            None => {
                let catalog = crate::load_catalog().await;
                let sug = closest_models(req, &catalog);
                println!(
                    "Modelo '{req}' não está no catálogo.{}{}",
                    if sug.is_empty() {
                        String::new()
                    } else {
                        format!(" Mais próximos: {}.", sug.join(", "))
                    },
                    if sug.is_empty() {
                        String::new()
                    } else {
                        " (seguindo com o modelo padrão configurado)".into()
                    }
                );
            }
        }
    }

    let (p_default, m_default) = if let Some((p, m)) = &chosen {
        (p.clone(), m.clone())
    } else {
        (
            cfg.models.default_provider.clone(),
            cfg.models.default_model.clone(),
        )
    };

    if opts.plan {
        println!("aoryu launch — plano (nada será alterado):");
        println!("  1. daemon em {base} (API + web; se estiver fora do ar: `aoryu daemon start`)");
        println!("  2. web AORYU:      {base}/");
        println!("  3. web do Aoryu:  {base}/aoryu/");
        println!(
            "  4. modelo:         {p_default}/{m_default}{}",
            if chosen.is_some() {
                " (pedido via --model; rode com --yes para gravar como padrão)"
            } else {
                " (padrão da config)"
            }
        );
        println!("  5. ferramentas:    aoryu connect <opencode|codex|claude-code|omp|pi|hermes|openclaw>");
        println!("  6. monitor:        aoryu monitor --url {base}");
        return Ok(());
    }

    // Execução: grava o modelo pedido como padrão quando --yes (como models use).
    if let Some((p, m)) = &chosen {
        if opts.yes && (p != &cfg.models.default_provider || m != &cfg.models.default_model) {
            let mut c2 = cfg.clone();
            c2.models.default_provider = p.clone();
            c2.models.default_model = m.clone();
            c2.save()?;
            println!("Modelo padrão atualizado: {p}/{m}");
        }
    }

    let (ok, _, _) = probe(&base).await;
    if !ok {
        println!("Subindo o daemon em {base} ...");
        let exe = std::env::current_exe()?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["daemon", "start"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        match cmd.spawn() {
            Ok(_) => {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
                let mut up = false;
                while std::time::Instant::now() < deadline {
                    if probe(&base).await.0 {
                        up = true;
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                }
                if !up {
                    println!("O daemon demorou a responder em {base}. Veja `aoryu daemon status` / `aoryu logs`.");
                }
            }
            Err(e) => println!("Não consegui iniciar o daemon ({e}). Rode `aoryu daemon start`."),
        }
    } else {
        println!("Daemon já está no ar em {base}.");
    }

    println!("\nAORYU pronto:");
    println!("  Web AORYU:        {base}/");
    println!("  Web (Aoryu):     {base}/aoryu/");
    println!("  OpenAI-compat:    {base}/v1/chat/completions");
    println!("  Anthropic-compat: {base}/v1/messages");
    println!("  Monitor web:      {base}/aoryu/web/monitor.html");
    println!("  Monitor terminal: aoryu monitor");
    println!("  Conectar apps:    aoryu connect opencode");

    if opts.open {
        open_url(&format!("{base}/aoryu/"));
    }
    let _ = opts.no_tui;
    Ok(())
}

fn open_url(url: &str) {
    #[cfg(windows)]
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

// ---------------------------------------------------------------------------
// Monitor de terminal
// ---------------------------------------------------------------------------

fn gb(bytes: f64) -> String {
    format!("{:.1} GB", bytes / 1_073_741_824.0)
}

fn render_frame(base: &str, metrics: &Value) -> String {
    let live = metrics.get("live").cloned().unwrap_or(Value::Null);
    let eng = metrics.get("engine").cloned().unwrap_or(Value::Null);
    let hw = metrics.get("hardware").cloned().unwrap_or(Value::Null);
    let tot = metrics.get("totals").cloned().unwrap_or(Value::Null);
    let state = live.get("state").and_then(|x| x.as_str()).unwrap_or("?");
    let tok_s = live.get("tok_s").and_then(|x| x.as_f64());
    let mut s = String::new();
    s.push_str(&format!("AORYU MONITOR   {base}   [{state}]\n"));
    s.push_str(&format!("{}\n", "─".repeat(72)));
    s.push_str(&format!(
        "Modelo:    {}   Provider: {}\n",
        eng.get("model")
            .and_then(|x| x.as_str())
            .unwrap_or("(padrão)"),
        eng.get("provider").and_then(|x| x.as_str()).unwrap_or("?")
    ));
    s.push_str(&format!(
        "Velocidade:{} tok/s (última requisição)\n",
        tok_s
            .map(|t| format!(" {t:.1}"))
            .unwrap_or_else(|| " —".into())
    ));
    s.push_str(&format!(
        "Totais:    {} requisições · {} tok entrada · {} tok saída · {} erros\n",
        tot.get("requests").and_then(|x| x.as_u64()).unwrap_or(0),
        tot.get("prompt_tokens")
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
        tot.get("completion_tokens")
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
        tot.get("errors").and_then(|x| x.as_u64()).unwrap_or(0)
    ));
    let gpus = hw
        .get("gpus")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(g) = gpus.first() {
        let mem_t = g.get("mem_total").and_then(|x| x.as_f64());
        let mem_u = g.get("mem_used").and_then(|x| x.as_f64());
        s.push_str(&format!(
            "GPU:       {}   VRAM: {}{}\n",
            g.get("name").and_then(|x| x.as_str()).unwrap_or("?"),
            mem_u.map(gb).unwrap_or_else(|| "?".into()),
            mem_t.map(|t| format!(" / {}", gb(t))).unwrap_or_default()
        ));
    }
    if let (Some(cpu), Some(ram_t)) = (
        hw.get("cpu_name").and_then(|x| x.as_str()),
        hw.get("ram_total").and_then(|x| x.as_f64()),
    ) {
        let ram_u = hw
            .get("ram_used")
            .and_then(|x| x.as_f64())
            .map(gb)
            .unwrap_or_else(|| "?".into());
        s.push_str(&format!("CPU/RAM:   {cpu}   RAM {ram_u} / {}\n", gb(ram_t)));
    }
    s.push_str(&format!("{}\nÚltimas requisições:\n", "─".repeat(72)));
    let reqs = metrics
        .get("requests")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();
    if reqs.is_empty() {
        s.push_str("  (nenhuma ainda — converse na web ou via /v1/chat/completions)\n");
    } else {
        for r in reqs.iter().rev().take(10) {
            s.push_str(&format!(
                "  {} {:<24} {} {}ms in={} out={} {}\n",
                r.get("time")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .get(11..19)
                    .unwrap_or(""),
                r.get("endpoint").and_then(|x| x.as_str()).unwrap_or("?"),
                r.get("model").and_then(|x| x.as_str()).unwrap_or(""),
                r.get("duration_ms").and_then(|x| x.as_u64()).unwrap_or(0),
                r.get("prompt_tokens")
                    .and_then(|x| x.as_u64())
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "—".into()),
                r.get("completion_tokens")
                    .and_then(|x| x.as_u64())
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "—".into()),
                r.get("state").and_then(|x| x.as_str()).unwrap_or(""),
            ));
        }
    }
    s
}

pub async fn cmd_monitor(
    url: Option<String>,
    once: bool,
    as_json: bool,
    interval_s: Option<u64>,
) -> Result<()> {
    let base = match url {
        Some(u) if !u.trim().is_empty() => u.trim_end_matches('/').to_string(),
        _ => daemon_base()?,
    };
    let interval = std::time::Duration::from_secs(interval_s.unwrap_or(2).max(1));
    loop {
        let (ok, metrics) = get_json(&base, "/metrics").await;
        if !ok {
            println!("Sem /metrics em {base} (daemon fora do ar?). Suba com `aoryu launch` e tente de novo.");
            return Ok(());
        }
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&metrics).unwrap_or_default()
            );
            return Ok(());
        }
        let frame = render_frame(&base, &metrics);
        if once {
            print!("{frame}");
            return Ok(());
        }
        print!("\x1b[2J\x1b[H{frame}");
        print!("(atualiza a cada {}s — Ctrl+C sai)", interval.as_secs());
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        tokio::select! {
            _ = tokio::time::sleep(interval) => {}
            _ = tokio::signal::ctrl_c() => { println!("\nmonitor encerrado."); return Ok(()); }
        }
    }
}
