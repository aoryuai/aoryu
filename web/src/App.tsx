import React, { useEffect, useRef, useState } from 'react'

type View = 'dashboard'|'chat'|'monitor'|'runs'|'sessions'|'models'|'providers'|'agents'|'team'|'memory'|'mcp'|'settings'
type ToolBlock = { name: string; detail?: string; status?: 'running'|'ok'|'err'; output?: string; summary?: string; expanded?: boolean }
type Msg = { role: 'user'|'assistant'|'system'|'thinking', content: string, tools?: ToolBlock[], thinking?: string }

const views: {id:View; label:string}[] = [
  {id:'dashboard', label:'Dashboard'},
  {id:'chat', label:'Chat / Agente'},
  {id:'monitor', label:'Monitor'},
  {id:'runs', label:'Agent Runs'},
  {id:'sessions', label:'Sessões'},
  {id:'models', label:'Modelos'},
  {id:'providers', label:'Providers'},
  {id:'agents', label:'Agentes'},
  {id:'team', label:'Time / Swarm'},
  {id:'memory', label:'Memória'},
  {id:'mcp', label:'MCP'},
  {id:'settings', label:'Config'},
]

const BASE = (import.meta as any).env?.DEV ? '/api' : ''
async function api(path: string, init?: RequestInit) {
  const r = await fetch(`${BASE}${path}`, { headers: { 'Content-Type': 'application/json', ...(init?.headers||{}) }, ...init })
  const text = await r.text()
  let data: any = null
  try { data = text ? JSON.parse(text) : null } catch { data = { raw: text } }
  if (!r.ok) throw new Error(data?.error || data?.message || `HTTP ${r.status}`)
  return data
}

function DiffLine({line}:{line:string}){
  let color = 'var(--text,#c9d7e6)'
  let bg = 'transparent'
  if (line.startsWith('+') && !line.startsWith('+++')) { color = '#7ee787'; bg = 'rgba(46,160,67,.10)' }
  else if (line.startsWith('-') && !line.startsWith('---')) { color = '#ff7b72'; bg = 'rgba(248,81,73,.10)' }
  else if (line.startsWith('@@')) { color = '#79c0ff'; bg = 'rgba(56,139,253,.10)' }
  else if (line.startsWith('diff --git') || line.startsWith('index ')) { color = '#8b949e' }
  return <div style={{fontFamily:'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize:12, whiteSpace:'pre-wrap', color, background:bg, padding:'0 6px'}}>{line}</div>
}

function MessageBody({m, showThinking}:{m:Msg, showThinking:boolean}){
  const [openTools, setOpenTools] = useState<Record<number,boolean>>({})
  const toggle = (i:number)=> setOpenTools(s=>({...s,[i]:!s[i]}))
  return <div>
    {showThinking && m.thinking && <details open style={{marginBottom:8}}>
      <summary style={{cursor:'pointer', color:'var(--muted,#8aa0b7)', fontSize:12}}>💭 pensamento ({m.thinking.length} chars)</summary>
      <pre style={{whiteSpace:'pre-wrap', margin:'6px 0 0', padding:8, background:'rgba(255,255,255,.03)', borderRadius:8, color:'var(--muted,#8aa0b7)', fontSize:12}}>{m.thinking}</pre>
    </details>}
    {m.tools && m.tools.length>0 && <div style={{marginBottom:8, display:'grid', gap:6}}>
      {m.tools.map((t,i)=>{
        const open = !!openTools[i]
        const mark = t.status==='running' ? '●' : t.status==='err' ? '✗' : '✓'
        const color = t.status==='running' ? '#79c0ff' : t.status==='err' ? '#ff7b72' : '#7ee787'
        return <div key={i} style={{border:'1px solid var(--line,rgba(255,255,255,.1))', borderRadius:8, overflow:'hidden'}}>
          <div onClick={()=>toggle(i)} style={{cursor:'pointer', padding:'6px 10px', fontSize:12, display:'flex', gap:8, alignItems:'center', background:'rgba(255,255,255,.02)'}}>
            <span style={{color}}>{open?'▾':'▸'} {mark}</span>
            <span className="kbd">{t.name}</span>
            <span className="muted" style={{flex:1, overflow:'hidden', textOverflow:'ellipsis', whiteSpace:'nowrap'}}>{t.detail || ''}</span>
            <span className="muted">{t.status==='running'?'rodando...':(t.summary||'')}</span>
          </div>
          {open && <div style={{padding:8, borderTop:'1px solid var(--line,rgba(255,255,255,.08))'}}>
            {t.output ? <div>{t.output.split('\n').slice(0,120).map((l,ix)=><DiffLine key={ix} line={l} />)}
              {t.output.split('\n').length>120 && <div className="muted" style={{fontSize:11, padding:'4px 6px'}}>… saída truncada</div>}
            </div> : <div className="muted" style={{fontSize:12}}>{t.status==='running'?'Aguardando saída...':'(sem saída)'}</div>}
          </div>}
        </div>
      })}
    </div>}
    <div style={{whiteSpace:'pre-wrap'}}>{m.content}</div>
  </div>
}

export default function App() {
  const [view, setView] = useState<View>('chat')
  const [health, setHealth] = useState<any>(null)
  const [status, setStatus] = useState<any>(null)
  const [system, setSystem] = useState<any>(null)
  const [error, setError] = useState<string>('')

  const [models, setModels] = useState<any[]>([])
  const [modelQuery, setModelQuery] = useState('qwen')
  const [providers, setProviders] = useState<any[]>([])
  const [providerQuery, setProviderQuery] = useState('')
  const [agents, setAgents] = useState<any[]>([])
  const [sessions, setSessions] = useState<any[]>([])
  const [memory, setMemory] = useState('')
  const [memoryPath, setMemoryPath] = useState('')
  const [config, setConfig] = useState<any>(null)
  const [metrics, setMetrics] = useState<any>(null)
  const [apiRequests, setApiRequests] = useState<any[]>([])
  const [runs, setRuns] = useState<any[]>([])
  const [selectedRun, setSelectedRun] = useState<any>(null)

  const [selectedModel, setSelectedModel] = useState('')
  const [selectedProvider, setSelectedProvider] = useState('')
  const [selectedAgent, setSelectedAgent] = useState('developer')
  const [mode, setMode] = useState('build')
  const [useTools, setUseTools] = useState(true)
  const [sessionId, setSessionId] = useState('')
  const [input, setInput] = useState('')
  const [msgs, setMsgs] = useState<Msg[]>([{role:'assistant', content:'AORYU pronto. Conecte um provider/modelo e envie uma mensagem.'}])
  const [busy, setBusy] = useState(false)
  const [showThinking, setShowThinking] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  async function refreshBase() {
    try {
      const [h, st, sys] = await Promise.all([api('/health'), api('/status'), api('/system')])
      setHealth(h); setStatus(st); setSystem(sys)
      setSelectedModel(m => m || st?.default_model || '')
      setSelectedProvider(p => p || st?.default_provider || '')
      setError('')
    } catch (e:any) { setError(e.message) }
  }

  async function loadSessions() {
    try { const d = await api('/sessions'); setSessions(d.sessions || []) } catch(e:any) { /* ignore */ }
  }

  async function loadRuns() {
    try { const d = await api('/agent/runs'); setRuns(d.runs || []) } catch(e:any) { /* ignore */ }
  }
  async function loadView(v: View) {
    try {
      if (v==='models') {
        const d = await api(`/models/search?q=${encodeURIComponent(modelQuery)}&tools=true`)
        setModels(d.results || d.models || [])
      }
      if (v==='providers') {
        const d = await api(`/providers/search?q=${encodeURIComponent(providerQuery)}`)
        setProviders(d.results || d.providers || [])
      }
      if (v==='agents') { const d = await api('/agents'); setAgents(d.agents || []) }
      if (v==='sessions' || v==='chat') { await loadSessions() }
      if (v==='memory') { const d = await api('/memory'); setMemory(d.content || ''); setMemoryPath(d.path || '') }
      if (v==='monitor') {
        const [m, r] = await Promise.all([api('/metrics'), api('/api/requests').catch(() => ({requests: []}))])
        setMetrics(m); setApiRequests(r.requests || [])
      }
      if (v==='runs') { await loadRuns() }
      if (v==='mcp' || v==='settings') { const d = await api('/config'); setConfig(d) }
    } catch (e:any) { setError(e.message) }
  }

  useEffect(() => { refreshBase(); loadSessions(); }, [])
  useEffect(() => { loadView(view) }, [view])
  useEffect(() => {
    if (view !== 'monitor') return
    const id = setInterval(() => loadView('monitor'), 3000)
    return () => clearInterval(id)
  }, [view])
  useEffect(() => {
    if (view !== 'runs') return
    loadRuns()
    const id = setInterval(() => loadRuns(), 2000)
    return () => clearInterval(id)
  }, [view])
  // polling de health para mostrar conexão
  useEffect(() => {
    const id = setInterval(() => { refreshBase().catch(()=>{}) }, 5000)
    return () => clearInterval(id)
  }, [])
  useEffect(() => { bottomRef.current?.scrollIntoView({behavior:'smooth'}) }, [msgs])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && (e.key === 'o' || e.key === 'O')) { e.preventDefault(); setShowThinking(v=>!v) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  async function send() {
    const text = input.trim()
    if (!text || busy) return
    setInput('')
    setMsgs(m => [...m, {role:'user', content:text}])
    setBusy(true)
    setError('')
    try {
      if (useTools) {
        let acc = ''
        let thinking = ''
        const tools: ToolBlock[] = []
        setMsgs(m => [...m, {role:'assistant', content:'', thinking:'', tools:[]}])
        const resp = await fetch(`${BASE}/agent/run/stream`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ message: text, model: selectedModel || undefined, provider: selectedProvider || undefined, agent: selectedAgent, mode, session: sessionId || undefined, tools: true, yes: true }) })
        if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`)
        const reader = resp.body.getReader()
        const dec = new TextDecoder()
        let buf = ''
        const flush = () => setMsgs(m => { const c=[...m]; c[c.length-1]={role:'assistant',content:acc || (tools.length? '' : '...'), thinking, tools:[...tools]}; return c })
        while (true) {
          const {value, done} = await reader.read()
          if (done) break
          buf += dec.decode(value, {stream:true})
          const parts = buf.split('\n\n')
          buf = parts.pop() || ''
          for (const part of parts) {
            const line = part.split('\n').find(l=>l.startsWith('data:'))
            if (!line) continue
            const data = line.slice(5).trim()
            if (!data || data === '[DONE]') continue
            try {
              const ev = JSON.parse(data)
              if (ev.type === 'thinking') { thinking += ev.text || ''; flush() }
              if (ev.type === 'text') { acc += ev.text || ''; flush() }
              if (ev.type === 'tool_start' || (ev.type === 'tool' && ev.status === 'running')) {
                tools.push({ name: ev.tool || ev.name || 'tool', detail: ev.detail || ev.args || '', status: 'running', output: '' })
                flush()
              }
              if (ev.type === 'tool_end' || (ev.type === 'tool' && ev.status && ev.status !== 'running')) {
                const name = ev.tool || ev.name || 'tool'
                const t = [...tools].reverse().find(x=>x.name===name && x.status==='running') || tools[tools.length-1]
                if (t) { t.status = ev.ok===false || ev.status==='err' ? 'err' : 'ok'; t.summary = ev.summary || ev.status || ''; t.output = ev.output || t.output || '' }
                flush()
              }
              if (ev.type === 'tool' && !ev.status) { // fallback formato antigo
                tools.push({ name: ev.tool || 'tool', detail: String(ev.event||''), status: 'ok', summary: String(ev.event||'').slice(0,120) })
                flush()
              }
              if (ev.type === 'final') { acc = ev.text || acc; flush() }
              if (ev.type === 'error') throw new Error(ev.message || ev.error || 'erro')
            } catch (e:any) { if (e?.message && !String(e.message).includes('JSON')) throw e }
          }
        }
        if (!acc && !thinking && tools.length===0) { acc = '(sem texto)'; flush() }
      } else {
        let acc = ''
        setMsgs(m => [...m, {role:'assistant', content:''}])
        const resp = await fetch(`${BASE}/chat/stream`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ message: text, model: selectedModel || undefined, provider: selectedProvider || undefined }) })
        if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`)
        const reader = resp.body.getReader()
        const dec = new TextDecoder()
        let buf = ''
        while (true) {
          const {value, done} = await reader.read()
          if (done) break
          buf += dec.decode(value, {stream:true})
          const parts = buf.split('\n\n')
          buf = parts.pop() || ''
          for (const part of parts) {
            const line = part.split('\n').find(l=>l.startsWith('data:'))
            if (!line) continue
            const data = line.slice(5).trim()
            if (!data || data === '[DONE]') continue
            try {
              const ev = JSON.parse(data)
              if (ev.type === 'text') { acc += ev.text || ''; setMsgs(m => { const c=[...m]; c[c.length-1]={role:'assistant',content:acc}; return c }) }
              if (ev.type === 'error') throw new Error(ev.message)
            } catch (e:any) { if (e?.message && !String(e.message).includes('JSON')) throw e }
          }
        }
        if (!acc) setMsgs(m => { const c=[...m]; c[c.length-1]={role:'assistant',content:'(sem texto)'}; return c })
      }
    } catch (e:any) {
      setError(e.message)
      setMsgs(m => [...m, {role:'system', content:`Erro: ${e.message}`}])
    } finally { setBusy(false); loadView('sessions') }
  }

  async function saveMemory() {
    try { await api('/memory', {method:'POST', body: JSON.stringify({text: memory})}); await loadView('memory'); setError('Memória salva.') } catch(e:any){ setError(e.message) }
  }

  async function createSession() {
    try {
      const d = await api('/sessions', {method:'POST', body: JSON.stringify({title:`Sessão ${new Date().toLocaleString()}`, provider_id: selectedProvider || undefined, model_id: selectedModel || undefined})})
      const s = d.session
      setSessionId(s.id)
      setMsgs([{role:'assistant', content:`Nova sessão criada: ${s.title}`}])
      await loadSessions()
      setView('chat')
    } catch(e:any) { setError(e.message) }
  }

  async function openSession(id: string) {
    try {
      const s = await api(`/sessions/${encodeURIComponent(id)}`)
      setSessionId(s.id)
      const hist = (s.messages || []).filter((m:any)=>m.role==='user'||m.role==='assistant').map((m:any)=>({role:m.role, content:m.content||''}))
      setMsgs(hist.length ? hist : [{role:'assistant', content:`Sessão ${s.title || s.id} carregada.`}])
      if (s.model_id) setSelectedModel(s.model_id)
      if (s.provider_id) setSelectedProvider(s.provider_id)
      setView('chat')
    } catch(e:any) { setError(e.message) }
  }

  async function deleteSession(id: string) {
    try { await api(`/sessions/${encodeURIComponent(id)}`, {method:'DELETE'}); if (sessionId===id) setSessionId(''); await loadSessions() } catch(e:any){ setError(e.message) }
  }

  const [newAgentId, setNewAgentId] = useState('')
  const [newAgentName, setNewAgentName] = useState('')
  const [newAgentPrompt, setNewAgentPrompt] = useState('')
  async function createAgent() {
    try {
      await api('/agents', {method:'POST', body: JSON.stringify({id:newAgentId, name:newAgentName, prompt:newAgentPrompt})})
      setNewAgentId(''); setNewAgentName(''); setNewAgentPrompt('')
      await loadView('agents')
      setError('Agente criado.')
    } catch(e:any){ setError(e.message) }
  }

  const [teamTask, setTeamTask] = useState('')
  const [teamAgents, setTeamAgents] = useState<string[]>([])
  const [teamCount, setTeamCount] = useState(5)
  const [teamBusy, setTeamBusy] = useState(false)
  const [teamReports, setTeamReports] = useState<any[]>([])
  const [planBusy, setPlanBusy] = useState(false)
  const [planReports, setPlanReports] = useState<any[]>([])
  const [planOrder, setPlanOrder] = useState<string[]>([])

  async function runTeam(asPlan: boolean) {
    const goal = teamTask.trim()
    if (!goal) { setError('Informe a tarefa/objetivo.'); return }
    const busySetter = asPlan ? setPlanBusy : setTeamBusy
    busySetter(true); setError('')
    if (asPlan) { setPlanReports([]); setPlanOrder([]) } else { setTeamReports([]) }
    try {
      const endpoint = asPlan ? '/agent/plan' : '/agent/team'
      const body: any = { mode, provider: selectedProvider || undefined, model: selectedModel || undefined }
      if (asPlan) { body.goal = goal } else { body.task = goal; body.agents = teamAgents; body.count = teamCount }
      const d = await api(endpoint, {method:'POST', body: JSON.stringify(body)})
      if (asPlan) { setPlanReports(d.reports || []); setPlanOrder(d.order || []) } else { setTeamReports(d.reports || []) }
    } catch(e:any) { setError(e.message) } finally { busySetter(false) }
  }

  function toggleTeamAgent(id: string) {
    setTeamAgents(prev => prev.includes(id) ? prev.filter(a=>a!==id) : [...prev, id])
  }

  const stats = [
    {label:'Engine', value: health?.status === 'ok' ? 'ONLINE' : 'OFFLINE', small: health?.version ? `v${health.version}` : ''},
    {label:'Providers', value: String(status?.providers_registered ?? '-'), small: `${status?.accounts_enabled ?? 0} contas ativas`},
    {label:'Modelos', value: String(status?.models_in_catalog ?? '-'), small: status?.default_model || 'sem default'},
    {label:'Agentes', value: String(status?.agents ?? '-'), small: system?.gpu_name || system?.cpu || 'local'},
  ]

  const offline = health?.status !== 'ok'

  return <div className="app">
    <aside className="sidebar">
      <div className="brand">
        <h1>AORYU</h1>
        <p>Blue Dragon Engine</p>
      </div>
      <nav className="nav">
        {views.map(v => <button key={v.id} className={view===v.id?'active':''} onClick={()=>setView(v.id)}>{v.label}</button>)}
      </nav>
      <div className="status-pill">
        <div><span className={`dot ${health?.status==='ok'?'ok':''}`}></span>Daemon {health?.status==='ok'?'conectado':'offline'}</div>
        <div style={{marginTop:8}} className="kbd">{status?.default_model || 'modelo não definido'}</div>
        <div style={{marginTop:10, fontSize:12}}><a href="/strata/" style={{color:'var(--accent, #6ab0ff)'}}>Web clássica (estilo Strata) →</a></div>
      </div>
    </aside>
    <main className="main">
      <div className="topbar">
        <div>
          <h2>{views.find(v=>v.id===view)?.label}</h2>
          <div className="sub">Interface web AORYU • daemon {health?.host || '127.0.0.1'}:{health?.port || 8089}</div>
        </div>
        <div className="row">
          <select value={selectedAgent} onChange={e=>setSelectedAgent(e.target.value)}>
            {['developer','architect','debugger','code-reviewer','tester','security','researcher','documentation','optimizer','master-orchestrator'].map(a=><option key={a} value={a}>{a}</option>)}
          </select>
          <select value={mode} onChange={e=>setMode(e.target.value)}>
            {['build','plan','debug','review'].map(m=><option key={m} value={m}>{m}</option>)}
          </select>
          <button className="btn secondary" onClick={()=>{refreshBase(); loadView(view)}}>Atualizar</button>
        </div>
      </div>

      {offline && <div className="card panel" style={{marginBottom:16, borderColor:'rgba(255,180,0,.45)', background:'rgba(255,180,0,.06)'}}>
        <b style={{color:'#ffcc66'}}>AORYU não está conectado ao engine.</b>
        <div className="muted" style={{marginTop:6}}>Sua conversa fica aqui enquanto reconecta. Inicie o daemon (<span className="kbd">aoryu launch</span> ou <span className="kbd">aoryu daemon</span>) e clique em Atualizar. App host: <span className="kbd">{window.location.origin}</span></div>
      </div>}
      {error && <div className="card panel" style={{marginBottom:16, borderColor:'rgba(255,122,122,.4)'}}><span style={{color:'var(--bad)'}}>{error}</span></div>}

      <div className="grid stats">
        {stats.map(s => <div key={s.label} className="card stat"><div className="label">{s.label}</div><div className="value">{s.value}</div><div className="small">{s.small}</div></div>)}
      </div>

      {view === 'dashboard' && <div className="split">
        <div className="card panel"><h3>Sistema</h3><pre>{JSON.stringify(system, null, 2)}</pre></div>
        <div className="card panel"><h3>Status</h3><pre>{JSON.stringify(status, null, 2)}</pre></div>
      </div>}

      {view === 'chat' && <div className="chat-layout">
        <div className="card sessions">
          <h3>Sessões</h3>
          <div className="row" style={{marginBottom:10}}>
            <input placeholder="session id (opcional)" value={sessionId} onChange={e=>setSessionId(e.target.value)} style={{width:'100%'}} />
          </div>
          <button className="btn secondary" style={{width:'100%', marginBottom:10}} onClick={createSession}>Nova sessão</button>
          <div className="muted" style={{fontSize:12, marginBottom:8}}>Recentes</div>
          {sessions.length===0 && <div className="muted" style={{fontSize:12}}>Nenhuma sessão ainda.</div>}
          {sessions.map((s:any)=><div key={s.id} className={`session-item ${sessionId===s.id?'active':''}`} onClick={()=>openSession(s.id)}>
            <div style={{color:'var(--text)', fontSize:13}}>{s.title || s.id}</div>
            <div style={{fontSize:11}}>{s.messages || s.message_count || 0} msgs • {(s.id||'').slice(0,8)}</div>
          </div>)}
        </div>
        <div className="card chat">
          <div className="panel" style={{borderBottom:'1px solid var(--line)', display:'flex', gap:10, flexWrap:'wrap', alignItems:'center'}}>
            <input placeholder="provider (opcional)" value={selectedProvider} onChange={e=>setSelectedProvider(e.target.value)} style={{width:180}} />
            <input placeholder="modelo" value={selectedModel} onChange={e=>setSelectedModel(e.target.value)} style={{flex:1, minWidth:260}} />
            <label className="row muted" style={{fontSize:13}}><input type="checkbox" checked={useTools} onChange={e=>setUseTools(e.target.checked)} /> agent+tools</label>
            <label className="row muted" style={{fontSize:13}} title="Ctrl+O"><input type="checkbox" checked={showThinking} onChange={e=>setShowThinking(e.target.checked)} /> pensamento (Ctrl+O)</label>
          </div>
          <div className="messages">
            {msgs.map((m,i)=><div key={i} className={`msg ${m.role==='user'?'user':'assistant'}`}>
              <div className="meta">{m.role}</div>
              <MessageBody m={m} showThinking={showThinking} />
            </div>)}
            <div ref={bottomRef} />
          </div>
          <div className="composer">
            <textarea value={input} onChange={e=>setInput(e.target.value)} placeholder="Peça algo ao AORYU... (Ctrl+Enter para enviar)" onKeyDown={e=>{ if(e.key==='Enter' && (e.ctrlKey||e.metaKey)) { e.preventDefault(); send(); } }} />
            <button className="btn" onClick={send} disabled={busy}>{busy?'Rodando...':'Enviar'}</button>
          </div>
        </div>
      </div>}

      {view === 'monitor' && <div>
        <div className="grid stats">
          <div className="card stat"><div className="label">Estado</div><div className="value">{metrics?.live?.state || '—'}</div><div className="small">{metrics?.engine?.model || ''}</div></div>
          <div className="card stat"><div className="label">Velocidade</div><div className="value">{metrics?.live?.tok_s != null ? `${Number(metrics.live.tok_s).toFixed(1)} t/s` : '—'}</div><div className="small">última requisição • {metrics?.live?.active ?? 0} ativa(s)</div></div>
          <div className="card stat"><div className="label">Requisições</div><div className="value">{metrics?.totals?.requests ?? '—'}</div><div className="small">{metrics?.totals?.errors ?? 0} erros • {metrics?.totals?.completion_tokens ?? 0} tok saída</div></div>
          <div className="card stat"><div className="label">VRAM</div><div className="value">{metrics?.hardware?.gpu_mem_total ? `${(metrics.hardware.gpu_mem_total/1073741824).toFixed(1)} GB` : '—'}</div><div className="small">{metrics?.hardware?.gpus?.[0]?.name || system?.gpu_name || ''}</div></div>
        </div>
        <div className="split">
          <div className="card panel"><h3>Hardware</h3><pre>{JSON.stringify(metrics?.hardware || {}, null, 2)}</pre></div>
          <div className="card panel"><h3>Totais (desde que o daemon subiu)</h3><pre>{JSON.stringify(metrics?.totals || {}, null, 2)}</pre>
            <div className="row" style={{marginTop:10}}>
              <button className="btn secondary" onClick={()=>loadView('monitor')}>Atualizar</button>
              <a className="btn secondary" href="/strata/web/monitor.html">Monitor detalhado (Strata) →</a>
              <a className="btn secondary" href="/strata/">Web clássica →</a>
            </div>
          </div>
        </div>
        <div className="card panel" style={{marginTop:16}}><h3>Requisições recentes</h3>
          {apiRequests.length===0 && <div className="muted" style={{fontSize:12}}>Nenhuma requisição /v1 ainda — converse aqui ou via OpenCode/Codex/Claude Code (aoryu connect).</div>}
          <div className="list">{apiRequests.slice(0,30).map((r:any)=><div key={r.id} className="list-item"><div><div className="kbd">{r.endpoint}</div><div className="muted" style={{fontSize:12}}>{String(r.time||'').slice(11,19)} • {r.model||''} • {r.provider||''}</div></div><div className="row"><div className="muted">{r.duration_ms}ms • in {r.prompt_tokens ?? '—'} • out {r.completion_tokens ?? '—'} • {r.state}</div></div></div>)}</div>
        </div>
      </div>}

      {view === 'sessions' && <div className="card panel"><div className="row" style={{justifyContent:'space-between', marginBottom:12}}><h3>Sessões</h3><button className="btn" onClick={createSession}>Nova sessão</button></div><div className="list">{sessions.map((s:any)=><div key={s.id} className="list-item"><div style={{cursor:'pointer'}} onClick={()=>openSession(s.id)}><div>{s.title || s.id}</div><div className="muted" style={{fontSize:12}}>{s.id} • {s.provider_id || ''} {s.model_id || ''}</div></div><div className="row"><div className="muted">{s.messages || s.message_count || 0} msgs</div><button className="btn secondary" onClick={()=>openSession(s.id)}>Abrir</button><button className="btn secondary" onClick={()=>deleteSession(s.id)}>Excluir</button></div></div>)}</div></div>}

      {view === 'models' && <div className="card panel">
        <h3>Modelos</h3>
        <div className="row" style={{marginBottom:12}}>
          <input placeholder="buscar modelo" value={modelQuery} onChange={e=>setModelQuery(e.target.value)} />
          <button className="btn secondary" onClick={()=>loadView('models')}>Buscar</button>
        </div>
        <div className="list">{models.slice(0,80).map((m:any,i:number)=><div key={i} className="list-item"><div><div className="kbd">{m.id}</div><div className="muted" style={{fontSize:12}}>{m.provider_id} • ctx {m.context_window || '?'} • tools {String(m.supports_tools)}</div></div><button className="btn secondary" onClick={()=>{ setSelectedModel(m.id); setSelectedProvider(m.provider_id||''); setView('chat') }}>Usar</button></div>)}</div>
      </div>}

      {view === 'providers' && <div className="card panel">
        <h3>Providers</h3>
        <div className="row" style={{marginBottom:12}}>
          <input placeholder="buscar provider" value={providerQuery} onChange={e=>setProviderQuery(e.target.value)} />
          <button className="btn secondary" onClick={()=>loadView('providers')}>Buscar</button>
        </div>
        <div className="list">{providers.slice(0,100).map((p:any)=><div key={p.id} className="list-item"><div><div>{p.name || p.id}</div><div className="muted" style={{fontSize:12}}>{p.id} • {p.status} • {p.category}</div></div><div className="kbd">{p.default_base_url || ''}</div></div>)}</div>
      </div>}

      {view === 'team' && <div>
        <div className="card panel">
          <h3>Time / Swarm de agentes</h3>
          <div className="muted" style={{fontSize:12, marginBottom:8}}>Vários agentes trabalham em paralelo no mesmo objetivo. Selecione os agentes ou deixe vazio para escolher automaticamente (até 50).</div>
          <textarea placeholder="Objetivo do time (ex: revisar segurança e propor correções)" value={teamTask} onChange={e=>setTeamTask(e.target.value)} style={{width:'100%', minHeight:90, background:'#091423', border:'1px solid var(--line)', borderRadius:12, padding:12}} />
          <div className="row" style={{marginTop:10, flexWrap:'wrap', gap:8}}>
            {agents.map((a:any)=><label key={a.id} className="kbd" style={{cursor:'pointer', padding:'4px 8px'}}><input type="checkbox" checked={teamAgents.includes(a.id)} onChange={()=>toggleTeamAgent(a.id)} /> {a.id}</label>)}
          </div>
          <div className="row" style={{marginTop:10, gap:8}}>
            <label className="muted">Máx. agentes (auto): <input type="number" min={1} max={50} value={teamCount} onChange={e=>setTeamCount(Number(e.target.value)||5)} style={{width:80}} /></label>
            <button className="btn" disabled={teamBusy || planBusy} onClick={()=>runTeam(false)}>{teamBusy?'Time rodando...':'Rodar time (paralelo)'}</button>
            <button className="btn secondary" disabled={teamBusy || planBusy} onClick={()=>runTeam(true)}>{planBusy?'Plano rodando...':'Rodar plano (dependências)'}</button>
          </div>
        </div>
        {teamReports.length > 0 && <div className="card panel" style={{marginTop:16}}>
          <h3>Resultados do time ({teamReports.length})</h3>
          {teamReports.map((r:any)=><div key={r.agent+r.index} className="card" style={{marginBottom:10}}>
            <div className="row" style={{justifyContent:'space-between'}}><div><strong>{r.name}</strong> <span className="muted">({r.agent})</span></div><div className="kbd">{r.ok?'OK':'FALHA'}</div></div>
            <div className="muted" style={{fontSize:12}}>{r.ok?`${r.steps} etapas • tools: ${(r.tool_calls||[]).join(', ')||'—'}`:r.error}</div>
            {r.summary && <pre style={{whiteSpace:'pre-wrap', marginTop:8}}>{r.summary}</pre>}
          </div>)}
        </div>}
        {planReports.length > 0 && <div className="card panel" style={{marginTop:16}}>
          <h3>Resultados do plano ({planReports.length})</h3>
          <div className="muted" style={{fontSize:12, marginBottom:8}}>Ordem: {planOrder.join(' -> ')}</div>
          {planReports.map((r:any)=><div key={r.subtask} className="card" style={{marginBottom:10}}>
            <div className="row" style={{justifyContent:'space-between'}}><div><strong>{r.subtask}</strong> <span className="muted">({r.agent})</span></div><div className="kbd">{r.ok?'OK':'FALHA'}</div></div>
            {r.summary && <pre style={{whiteSpace:'pre-wrap', marginTop:8}}>{r.summary}</pre>}
            {!r.ok && r.error && <div className="muted" style={{fontSize:12}}>{r.error}</div>}
          </div>)}
        </div>}
      </div>}

      {view === 'agents' && <div className="grid" style={{gridTemplateColumns:'1fr 1fr', gap:16}}>
        <div className="card panel"><h3>Agentes</h3><div className="list">{agents.map((a:any)=><div key={a.id} className="list-item"><div><div>{a.name} <span className="muted">({a.id})</span></div><div className="muted" style={{fontSize:12}}>{a.role || a.description || ''}</div></div><button className="btn secondary" onClick={()=>{setSelectedAgent(a.id); setView('chat')}}>Usar</button></div>)}</div></div>
        <div className="card panel"><h3>Criar agente</h3>
          <div className="grid" style={{gap:10}}>
            <input placeholder="id (ex: meu-agente)" value={newAgentId} onChange={e=>setNewAgentId(e.target.value)} />
            <input placeholder="nome" value={newAgentName} onChange={e=>setNewAgentName(e.target.value)} />
            <textarea placeholder="prompt/instruções do agente" value={newAgentPrompt} onChange={e=>setNewAgentPrompt(e.target.value)} style={{minHeight:180, background:'#091423', border:'1px solid var(--line)', borderRadius:12, padding:12}} />
            <button className="btn" onClick={createAgent}>Criar agente</button>
          </div>
        </div>
      </div>}

      {view === 'memory' && <div className="card panel">
        <h3>Memória global (MEMORY.md)</h3>
        <div className="muted" style={{fontSize:12, marginBottom:8}}>{memoryPath}</div>
        <textarea style={{width:'100%', minHeight:320, background:'#091423', border:'1px solid var(--line)', borderRadius:12, padding:12}} value={memory} onChange={e=>setMemory(e.target.value)} />
        <div className="row" style={{marginTop:10}}>
          <button className="btn" onClick={saveMemory}>Salvar/Anexar</button>
          <button className="btn secondary" onClick={()=>loadView('memory')}>Recarregar</button>
          <button className="btn secondary" onClick={async()=>{ if(!confirm('Apagar TODA a memória global?')) return; try{ await api('/memory',{method:'DELETE'}); await loadView('memory'); setError('Memória apagada.') } catch(e:any){ setError(e.message) } }}>Limpar memória</button>
        </div>
      </div>}

      {view === 'mcp' && <div className="card panel"><h3>MCP / Config</h3><pre>{JSON.stringify(config?.mcp || {servers:[]}, null, 2)}</pre><div className="muted" style={{marginTop:10}}>Configure servidores MCP em config.toml (`[mcp.servers]`). O agent loop já expõe tools MCP no modo build/debug.</div></div>}

      {view === 'runs' && <div className="card panel">
        <div className="row" style={{justifyContent:'space-between', marginBottom:12}}>
          <h3>Agent Control Center (Runs)</h3>
          <button className="btn secondary" onClick={loadRuns}>Atualizar</button>
        </div>
        <div className="muted" style={{fontSize:12, marginBottom:10}}>Inst?ncias reais de agentes (n?o .md): cada run tem estado, sess?o e eventos.</div>
        {runs.length===0 && <div className="muted">Nenhum run ainda. Rode um team: <span className="kbd">aoryu agent team "..." --agents developer,tester</span></div>}
        <div className="list">
          {runs.map((r:any)=><div key={r.run_id} className="list-item" style={{alignItems:'flex-start'}}>
            <div style={{flex:1}}>
              <div><b>{r.agent_name || r.agent_id}</b> <span className="muted">({r.agent_id})</span> <span className="kbd">{r.status}</span></div>
              <div className="muted" style={{fontSize:12}}>run: {r.run_id} ? sessao: {r.session_id || '-'}</div>
              <div className="muted" style={{fontSize:12}}>{(r.task||'').slice(0,140)}</div>
            </div>
            <div className="row">
              <button className="btn secondary" onClick={async()=>{ try{ const d=await api(`/agent/runs/${encodeURIComponent(r.run_id)}`); setSelectedRun(d) } catch(e:any){ setError(e.message) } }}>Detalhes</button>
              {['running','queued','created','waiting_tool'].includes(r.status) && <button className="btn secondary" onClick={async()=>{ try{ await api(`/agent/runs/${encodeURIComponent(r.run_id)}/cancel`, {method:'POST'}); await loadRuns() } catch(e:any){ setError(e.message) } }}>Cancelar</button>}
            </div>
          </div>)}
        </div>
        {selectedRun && <div className="card" style={{marginTop:16}}>
          <h3>Run: {selectedRun.run?.run_id}</h3>
          <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify(selectedRun.run, null, 2)}</pre>
          <h3>Eventos</h3>
          <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify(selectedRun.events || [], null, 2)}</pre>
        </div>}
      </div>}

      {view === 'settings' && <div className="card panel"><h3>Config (sanitizada)</h3><pre>{JSON.stringify(config, null, 2)}</pre></div>}
    </main>
  </div>
}
