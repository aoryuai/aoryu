import React, { useEffect, useMemo, useRef, useState } from 'react'

type View = 'dashboard'|'chat'|'sessions'|'models'|'providers'|'agents'|'memory'|'mcp'|'settings'
type Msg = { role: 'user'|'assistant'|'system', content: string }

const views: {id:View; label:string}[] = [
  {id:'dashboard', label:'Dashboard'},
  {id:'chat', label:'Chat / Agente'},
  {id:'sessions', label:'Sessões'},
  {id:'models', label:'Modelos'},
  {id:'providers', label:'Providers'},
  {id:'agents', label:'Agentes'},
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

  const [selectedModel, setSelectedModel] = useState('')
  const [selectedProvider, setSelectedProvider] = useState('')
  const [selectedAgent, setSelectedAgent] = useState('developer')
  const [mode, setMode] = useState('build')
  const [useTools, setUseTools] = useState(true)
  const [sessionId, setSessionId] = useState('')
  const [input, setInput] = useState('')
  const [msgs, setMsgs] = useState<Msg[]>([{role:'assistant', content:'AORYU pronto. Conecte um provider/modelo e envie uma mensagem.'}])
  const [busy, setBusy] = useState(false)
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
      if (v==='mcp' || v==='settings') { const d = await api('/config'); setConfig(d) }
    } catch (e:any) { setError(e.message) }
  }

  useEffect(() => { refreshBase(); loadSessions(); }, [])
  useEffect(() => { loadView(view) }, [view])
  useEffect(() => { bottomRef.current?.scrollIntoView({behavior:'smooth'}) }, [msgs])

  async function send() {
    const text = input.trim()
    if (!text || busy) return
    setInput('')
    setMsgs(m => [...m, {role:'user', content:text}])
    setBusy(true)
    setError('')
    try {
      if (useTools) {
        // SSE agent stream com eventos de tool
        let acc = ''
        let toolLog: string[] = []
        setMsgs(m => [...m, {role:'assistant', content:'(executando agente...)'}])
        const resp = await fetch(`${BASE}/agent/run/stream`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ message: text, model: selectedModel || undefined, provider: selectedProvider || undefined, agent: selectedAgent, mode, session: sessionId || undefined, tools: true, yes: true }) })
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
              if (ev.type === 'tool') { toolLog.push(String(ev.event)); setMsgs(m => { const c=[...m]; c[c.length-1]={role:'assistant',content:(toolLog.length?`[tools]\n${toolLog.join('\n')}\n\n`:'') + (acc||'...')}; return c }) }
              if (ev.type === 'final') { acc = ev.text || acc; setMsgs(m => { const c=[...m]; c[c.length-1]={role:'assistant',content:(toolLog.length?`[tools]\n${toolLog.join('\n')}\n\n`:'') + acc}; return c }) }
              if (ev.type === 'error') throw new Error(ev.message)
            } catch (e:any) { if (e?.message && !String(e.message).includes('JSON')) throw e }
          }
        }
      } else {
        // streaming chat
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
            } catch (e) { /* ignore parse */ }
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

  const stats = [
    {label:'Engine', value: health?.status === 'ok' ? 'ONLINE' : 'OFFLINE', small: health?.version ? `v${health.version}` : ''},
    {label:'Providers', value: String(status?.providers_registered ?? '-'), small: `${status?.accounts_enabled ?? 0} contas ativas`},
    {label:'Modelos', value: String(status?.models_in_catalog ?? '-'), small: status?.default_model || 'sem default'},
    {label:'Agentes', value: String(status?.agents ?? '-'), small: system?.gpu_name || system?.cpu || 'local'},
  ]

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
          <div className="panel" style={{borderBottom:'1px solid var(--line)', display:'flex', gap:10, flexWrap:'wrap'}}>
            <input placeholder="provider (opcional)" value={selectedProvider} onChange={e=>setSelectedProvider(e.target.value)} style={{width:180}} />
            <input placeholder="modelo" value={selectedModel} onChange={e=>setSelectedModel(e.target.value)} style={{flex:1, minWidth:260}} />
            <label className="row muted" style={{fontSize:13}}><input type="checkbox" checked={useTools} onChange={e=>setUseTools(e.target.checked)} /> agent+tools</label>
          </div>
          <div className="messages">
            {msgs.map((m,i)=><div key={i} className={`msg ${m.role==='user'?'user':'assistant'}`}>
              <div className="meta">{m.role}</div>{m.content}
            </div>)}
            <div ref={bottomRef} />
          </div>
          <div className="composer">
            <textarea value={input} onChange={e=>setInput(e.target.value)} placeholder="Peça algo ao AORYU... (Ctrl+Enter para enviar)" onKeyDown={e=>{ if(e.key==='Enter' && (e.ctrlKey||e.metaKey)) { e.preventDefault(); send(); } }} />
            <button className="btn" onClick={send} disabled={busy}>{busy?'Rodando...':'Enviar'}</button>
          </div>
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

      {view === 'settings' && <div className="card panel"><h3>Config (sanitizada)</h3><pre>{JSON.stringify(config, null, 2)}</pre></div>}
    </main>
  </div>
}
