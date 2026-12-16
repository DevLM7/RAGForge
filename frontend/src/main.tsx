import { useEffect, useMemo, useState, type FormEvent, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, ArrowDownToLine, ArrowRight, BookOpen, Box, Braces, ChevronRight, CircleAlert,
  Database, FileStack, FlaskConical, GitCompareArrows, Layers3, Menu, MessageSquareText,
  Moon, Network, Play, ScanSearch, Settings2, Sparkles, Sun, X,
} from 'lucide-react'
import { ApiContext, browserBuild, createClient, download, type Config, type Workspace } from './api'
import { atlas, type Rag } from './browser-storage'
import { CompareLab, ConfigEditor, Documents, Learn, PipelineFlow, Probe } from './pages'
import { RagLibrary, SavedChats } from './saved-rags'
import './style.css'

const nav = [
  ['overview', 'Overview', Activity], ['documents', 'Documents', FileStack],
  ['pipeline', 'Pipeline builder', Network], ['chunking', 'Chunking lab', Layers3],
  ['embeddings', 'Embedding visualizer', Box], ['retrieval', 'Retrieval inspector', ScanSearch],
  ['query', 'Query playground', MessageSquareText], ['evaluation', 'Evaluation lab', FlaskConical],
  ['compare', 'Pipeline comparison', GitCompareArrows], ['settings', 'Settings', Settings2],
  ['learn', 'Learning modules', BookOpen],
] as const
type Route = (typeof nav)[number][0] | 'rags' | 'atlas'
const descriptions: Record<Route, string> = {
  rags: 'Build a RAG from your own documents and come back to it whenever you need it.',
  atlas: 'Ask the Atlas sample documents a question, inspect its sources, or compare retrieval methods.',
  overview: 'Build, inspect, and evaluate retrieval-augmented generation from one workspace.',
  documents: 'Manage the source material that feeds your retrieval index.',
  pipeline: 'Configure each stage of the pipeline and export a reproducible setup.',
  chunking: 'See how the active strategy splits text and preserves character offsets.',
  embeddings: 'Project actual embeddings onto their first two principal components.',
  retrieval: 'Inspect ranked chunks, source metadata, and individual scoring signals.',
  query: 'Ask your indexed documents a question and trace the supporting citations.',
  evaluation: 'Measure retrieval and answer quality on the judged Atlas dataset.',
  compare: 'Run multiple pipeline configurations on identical documents and questions.',
  settings: 'Choose providers and tune runtime limits for this local workspace.',
  learn: 'Work through 18 hands-on modules from first principles to deployment.',
}

function readRoute(): Route {
  const name = location.hash.slice(1)
  if (browserBuild && name === 'atlas') return 'atlas'
  return nav.find(item => item[0] === name)?.[0] ?? (browserBuild ? 'rags' : 'overview')
}

function readRag(): Rag | undefined {
  if (browserBuild) {
    if (readRoute() === 'atlas') return atlas
    const remembered = sessionStorage.getItem('ragforge-active')
    if (remembered) return JSON.parse(remembered)
  }
}

function App() {
  const [route, setRoute] = useState<Route>(readRoute)
  const [rag, setRag] = useState<Rag | undefined>(readRag)
  const client = useMemo(() => createClient(rag?.id), [rag?.id])
  const {api, getText} = client
  const [theme, setTheme] = useState(localStorage.getItem('ragforge-theme') ?? 'dark')
  const [workspace, setWorkspace] = useState<Workspace>()
  const [draft, setDraft] = useState<Config>()
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [pending, setPending] = useState(0)
  const busy = pending > 0
  const [menu, setMenu] = useState(false)
  const needsWorkspace = !browserBuild || (route !== 'rags' && route !== 'learn')

  useEffect(() => {
    function hashChanged() {
      const next = readRoute()
      if (next === 'atlas') selectRag(atlas)
      setRoute(next); setMenu(false); setNotice(''); setError('')
    }
    window.addEventListener('hashchange', hashChanged)
    return () => window.removeEventListener('hashchange', hashChanged)
  }, [rag])
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('ragforge-theme', theme) }, [theme])
  useEffect(() => {
    if (!browserBuild) return
    if (rag) sessionStorage.setItem('ragforge-active', JSON.stringify(rag))
    else sessionStorage.removeItem('ragforge-active')
  }, [rag])
  useEffect(() => {
    if (!needsWorkspace || workspace || (browserBuild && !rag)) return
    let current = true
    void api<Workspace>('/workspace').then(next => {
      if (current) { setWorkspace(next); setDraft(next.config) }
    }).catch(e => { if (current) setError(String(e.message)) })
    return () => { current = false }
  }, [client, needsWorkspace, rag, workspace])

  async function refresh(resetDraft = false) {
    const next = await api<Workspace>('/workspace')
    setWorkspace(next)
    if (resetDraft) setDraft(next.config)
  }
  async function run(action: () => Promise<unknown>, success = '') {
    setPending(count => count + 1); setError(''); setNotice('')
    try { await action(); setNotice(success) }
    catch (err) { setError(err instanceof Error ? err.message : String(err)) }
    finally { setPending(count => count - 1) }
  }
  function selectRag(next: Rag | undefined) {
    if (rag?.id === next?.id) return
    setWorkspace(undefined)
    setDraft(undefined)
    setRag(next)
  }
  function openRag(next: Rag, destination: 'documents' | 'query') {
    selectRag(next)
    setMenu(false)
    location.hash = destination
  }
  function apply(event: FormEvent) {
    event.preventDefault()
    if (draft) void run(async () => { await api('/config', draft, 'PUT'); await refresh(true) }, 'Pipeline configuration applied.')
  }
  const loadDemo = () => run(async () => { await api('/demo', {}); await refresh() }, 'Atlas sample documents indexed.')
  const exportFile = (kind: 'python' | 'yaml') => run(async () => {
    download(kind === 'python' ? 'pipeline.py' : 'ragforge.yaml', await getText('/export/' + kind))
  }, 'Active configuration downloaded.')
  const ownRag = rag && rag.id !== atlas.id ? rag : undefined
  const title = route === 'rags' ? 'My RAGs' : route === 'atlas' ? 'Atlas demo' : route === 'query' && ownRag ? 'Chat' : nav.find(item => item[0] === route)?.[1]
  let content: ReactNode = <div className="panel">{browserBuild ? 'Starting the browser runtime. The first load may take a minute.' : 'Connecting to RAGForge…'}</div>
  if (route === 'rags') content = <RagLibrary busy={busy} run={run} open={openRag} onDelete={id => {
    if (id === rag?.id) selectRag(undefined)
  }}/>
  else if (route === 'learn') content = <Learn run={run} />
  else if (browserBuild && !rag) content = <section className="panel">
    <h2>Choose a RAG</h2><a className="text-link" href="#rags">Open My RAGs <ArrowRight size={15}/></a>
  </section>
  else if (workspace && draft) {
    if (route === 'overview' || route === 'atlas') content = <Overview workspace={workspace} loadDemo={loadDemo} busy={busy} />
    if (route === 'documents') content = <Documents workspace={workspace} busy={busy} run={run} refresh={refresh} loadDemo={loadDemo} />
    if (route === 'pipeline' || route === 'settings') content = <>
      {route === 'pipeline' && <PipelineFlow config={draft} theme={theme} />}
      {workspace.public_demo ? <section className="panel"><h2>Atlas pipeline</h2>
        <p>The public workspace uses a fixed pipeline. <a className="text-link" href="#compare">Compare retrieval methods</a> on the same Atlas documents.</p>
      </section> : <form onSubmit={apply} className="panel grid gap-5">
        <div className="section-head"><div><h2>{route === 'pipeline' ? 'Stage configuration' : 'Workspace configuration'}</h2><p>Applying changes rebuilds the active index from the stored documents.</p></div></div>
        <ConfigEditor config={draft} onChange={setDraft} />
        <div className="actions"><button className="button primary" disabled={busy} type="submit">Apply configuration</button>
          <button className="button" disabled={busy} type="button" onClick={() => setDraft(workspace.config)}>Reset changes</button></div>
      </form>}
      <div className="panel flex flex-wrap items-center justify-between gap-3"><div><h2>Export active pipeline</h2><p>Download the last applied configuration.</p></div>
        <div className="actions"><button className="button" disabled={busy} onClick={() => exportFile('yaml')}><ArrowDownToLine size={16} /> YAML</button>
        <button className="button" disabled={busy} onClick={() => exportFile('python')}><Braces size={16} /> Python</button></div></div>
    </>
    if (route === 'compare') content = <CompareLab busy={busy} run={run} active={workspace.config} publicDemo={workspace.public_demo} />
    if (route === 'query' && ownRag) {
      content = <SavedChats key={ownRag.id} rag={ownRag} hasDocuments={workspace.chunks > 0} run={run} busy={busy} />
    } else if (route === 'chunking' || route === 'embeddings' || route === 'retrieval' || route === 'query' || route === 'evaluation') {
      content = <Probe key={route} mode={route} workspace={workspace} run={run} busy={busy} />
    }
  }

  return <ApiContext.Provider value={client}><div className="shell">
    {menu && <button className="backdrop" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={'sidebar' + (menu ? ' sidebar-open' : '')}>
      <a className="logo" href={browserBuild ? '#rags' : '#overview'} aria-label="RAGForge home"><span className="logo-icon"><Layers3 size={21} /></span><span>RAG<span className="logo-accent">Forge</span><small>RETRIEVAL WORKSPACE</small></span></a>
      <nav aria-label="Main navigation">
        {browserBuild && <>{([
          ['rags', 'My RAGs', Database], ['atlas', 'Atlas demo', Play], ['learn', 'Learning modules', BookOpen],
        ] as const).map(([id, label, Icon]) => <a key={id} href={'#' + id} className={route === id ? 'nav-link selected' : 'nav-link'} aria-current={route === id ? 'page' : undefined}><Icon size={17}/>{label}</a>)}</>}
        {nav.map(([id, label, Icon], index) => (browserBuild && (!rag || id === 'learn')) || (id === 'settings' && workspace?.public_demo) ? null : <div key={id}>
          {(index === 0 || index === 7 || index === 9) && <div className="nav-group">{index === 0 ? 'WORKSPACE' : index === 7 ? 'EXPERIMENTS' : 'RESOURCES'}</div>}
          <a href={'#' + id} className={route === id ? 'nav-link selected' : 'nav-link'} aria-current={route === id ? 'page' : undefined}><Icon size={17} />{id === 'query' && ownRag ? 'Chat' : label}</a>
        </div>)}
      </nav>
      <div className="sidebar-foot"><span className="status-dot" /> {browserBuild ? 'Browser workspace' : workspace?.public_demo ? 'Public Atlas demo' : 'Local workspace'}</div>
    </aside>
    <div className="main-column">
      <header className="topbar">
        <button className="icon-button mobile-menu" aria-label={menu ? 'Close navigation' : 'Open navigation'} onClick={() => setMenu(!menu)}>{menu ? <X size={20} /> : <Menu size={20} />}</button>
        <div className="breadcrumbs"><span>{!needsWorkspace || route === 'atlas' ? 'RAGForge' : rag?.name ?? 'Workspace'}</span><ChevronRight size={14} /><strong>{title}</strong></div>
        <div className="top-controls">
          {workspace && route !== 'rags' && <span className="mode-tag"><span className="status-dot" />{workspace.demo ? 'Atlas demo loaded' : ownRag ? 'Offline extractive' : workspace.config.generation.provider === 'mock' ? 'Offline mock' : workspace.config.generation.provider}</span>}
          <button className="icon-button" aria-label={theme === 'dark' ? 'Use light theme' : 'Use dark theme'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</button>
        </div>
      </header>
      <main className="workspace">
        {route !== 'overview' && route !== 'atlas' && <div className="page-title"><h1>{title}</h1><p>{route === 'query' && ownRag ? 'Start or resume a conversation with ' + ownRag.name + '.' : descriptions[route]}</p></div>}
        {error && <div role="alert" className="alert"><CircleAlert size={18} /><span>{error}</span>{!workspace && needsWorkspace && route !== 'learn' && <button className="button" onClick={() => run(() => refresh(true))}>Retry connection</button>}</div>}
        {notice && <div role="status" className="notice">{notice}</div>}
        {content}
      </main>
    </div>
  </div></ApiContext.Provider>
}

function Overview({ workspace, loadDemo, busy }: { workspace: Workspace; loadDemo: () => void; busy: boolean }) {
  const cfg = workspace.config
  const stats = [
    { label: 'Indexed documents', value: workspace.documents.length.toString(), icon: FileStack, foot: 'Sources in this workspace' },
    { label: 'Indexed chunks', value: workspace.chunks.toString(), icon: Layers3, foot: 'Available for retrieval' },
    { label: 'Retrieval strategy', value: cfg.retrieval.method === 'bm25' ? 'BM25' : cfg.retrieval.method, icon: ScanSearch, foot: 'Top ' + cfg.retrieval.top_k + ' passages per query' },
    { label: 'Generation provider', value: cfg.generation.provider === 'mock' ? 'Offline mock' : cfg.generation.provider, icon: Sparkles, foot: cfg.generation.model || 'Deterministic, extractive answers' },
  ]
  return <>
    <section className="hero">
      <div className="hero-copy">
        <div className="hero-kicker"><span className="status-dot" /> LOCAL-FIRST RAG PLAYGROUND</div>
        <h1>{browserBuild && workspace.public_demo ? 'Atlas demo' : 'Retrieval workspace'}</h1>
        <p>{workspace.public_demo ? descriptions.atlas : descriptions.overview}</p>
        <div className="actions">
          {browserBuild && !workspace.public_demo && !workspace.documents.length
            ? <a className="button primary" href="#documents"><FileStack size={16}/> Upload documents</a>
            : <a className="button primary" href="#query"><Play size={16} /> {browserBuild && !workspace.public_demo ? 'Open chat' : 'Open playground'}</a>}
          {!browserBuild && !workspace.public_demo && <button className="button" disabled={busy} onClick={loadDemo}><Database size={16} /> {workspace.demo ? 'Reload Atlas demo' : 'Load Atlas demo'}</button>}
        </div>
      </div>
      <div className="hero-art" aria-hidden="true"><div className="hero-ring ring-outer" /><div className="hero-ring ring-inner" /><div className="hero-edge edge-one" /><div className="hero-edge edge-two" />
        <div className="hero-node node-a"><FileStack /></div><div className="hero-node node-b"><Database /></div><div className="hero-node node-c"><Sparkles /></div>
      </div>
    </section>
    <div className="stat-grid">{stats.map(({label, value, icon: Icon, foot}) => <article key={label} className="stat panel">
      <div className="stat-label"><Icon size={16} />{label}</div><strong>{value}</strong><p>{foot}</p>
    </article>)}</div>
    <section className="panel">
      <div className="section-head"><div><h2>Active pipeline</h2><p>Follow a document from ingestion to a cited response.</p></div><a className="text-link" href="#pipeline">{workspace.public_demo ? 'Inspect pipeline' : 'Configure'} <ArrowRight size={15}/></a></div>
      <div className="stages">{[
        ['Load', cfg.loader.allow_urls ? 'Files & HTTPS' : 'Files', FileStack], ['Chunk', cfg.chunking.strategy, Layers3], ['Embed', cfg.embedding.provider, Box],
        ['Index', cfg.store.backend, Database], ['Retrieve', cfg.retrieval.method, ScanSearch], ['Generate', cfg.generation.provider, Sparkles],
      ].map(([name, value, Icon]) => { const StageIcon = Icon as typeof Box; return <div key={String(name)} className="stage"><StageIcon size={19} /><strong>{String(name)}</strong><span>{String(value)}</span></div> })}</div>
    </section>
    <section className="panel">
      <div className="section-head"><div><h2>Indexed sources</h2><p>{workspace.documents.length ? 'Documents available to the active pipeline.' : browserBuild ? 'Upload documents to start retrieving evidence.' : 'Add documents or load the Atlas demo to start retrieving evidence.'}</p></div><a className="text-link" href="#documents">{workspace.public_demo ? 'View documents' : 'Manage documents'} <ArrowRight size={15}/></a></div>
      {workspace.documents.length > 0 && <div className="source-list">{workspace.documents.slice(0, 4).map(doc => <div key={doc.id}><FileStack size={16}/><span>{doc.source}{doc.page ? ' · page ' + doc.page : ''}</span><small>{doc.chunks} {doc.chunks === 1 ? 'chunk' : 'chunks'}</small></div>)}</div>}
    </section>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
