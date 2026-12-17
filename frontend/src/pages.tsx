import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { Background, Controls, MarkerType, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { ArrowDownToLine, ArrowRight, Database, FilePlus2, Play, Trash2 } from 'lucide-react'
import {
  browserBuild, csv, download, useApi, type Answer, type Chunk, type Comparison, type Config,
  type Evaluation, type Lesson, type Metadata, type Projection, type Retrieved, type Turn, type Workspace,
} from './api'

export type Run = (action: () => Promise<unknown>, success?: string) => Promise<void>
const number = (value: number, places = 2) => Number(value.toFixed(places)).toLocaleString('en-US')
const sampleText = 'The Ridge observatory measures rainfall with a tipping bucket rain gauge. Each tip represents 0.2 millimeters of rain.\n\nThe Juniper ferry connects North Pier and Maple Quay. Passengers may bring bicycles when space is available.'
const sampleQuestion = 'What percentage charge is reserved for emergency lighting?'

export function Documents({ workspace, busy, run, refresh, loadDemo }: {
  workspace: Workspace; busy: boolean; run: Run; refresh: () => Promise<void>; loadDemo: () => void
}) {
  const {api, upload} = useApi()
  const [files, setFiles] = useState<File[]>([])
  const [topic, setTopic] = useState('')
  const [url, setUrl] = useState('')
  const [inputKey, setInputKey] = useState(0)
  function submit(event: FormEvent) {
    event.preventDefault()
    void run(async () => {
      try {
        for (const file of files) {
          if (file.size > workspace.config.loader.max_bytes) {
            throw new Error(file.name + ' exceeds the per-file upload limit.')
          }
          await upload(file, topic)
        }
      }
      finally { await refresh() }
      setFiles([]); setInputKey(key => key + 1)
    }, 'Upload processed. Duplicate content is skipped.')
  }
  return <>
    {!workspace.public_demo && <div className="two-grid">
      <form className="panel grid gap-4" onSubmit={submit}>
        <div><h2>Upload documents</h2>
          <p>TXT, Markdown, PDF, CSV, JSON, DOCX, and HTML. Up to {number(workspace.config.loader.max_bytes / 1048576)} MiB per file and {workspace.config.loader.max_pages} pages per PDF.</p>
          <a className="text-link" href="#settings">Edit upload limits <ArrowRight size={15}/></a>
        </div>
        <label className="field">Files<input key={inputKey} type="file" multiple accept=".txt,.md,.markdown,.pdf,.csv,.json,.docx,.html,.htm" onChange={event => setFiles(Array.from(event.target.files ?? []))} /></label>
        <label className="field">Topic metadata<input value={topic} maxLength={80} placeholder="Optional" onChange={e => setTopic(e.target.value)} /></label>
        <div><button className="button primary" disabled={!files.length || busy}><FilePlus2 size={16}/> {browserBuild ? 'Upload and index' : 'Upload files'}</button></div>
      </form>
      {browserBuild ? <div className="panel grid gap-4 content-start">
        <div><h2>Ask your documents</h2><p>After you upload files, open a chat to ask questions and see citations from this RAG.</p></div>
        <div><a href="#query" className="button">Open chat <ArrowRight size={16}/></a></div>
      </div> : <div className="panel grid gap-4 content-start">
        <div><h2>Atlas demonstration</h2><p>Load six fictional source documents about science, energy, and community services.</p></div>
        <div><button className="button" disabled={busy} onClick={loadDemo}><Database size={16} /> Load Atlas demo</button></div>
        {workspace.config.loader.allow_urls && <form onSubmit={e => { e.preventDefault(); void run(async () => { await api('/url', {url}); await refresh(); setUrl('') }, 'Web page indexed.') }} className="grid gap-3">
          <label className="field">Public HTTPS page<input type="url" value={url} onChange={e => setUrl(e.target.value)} required /></label><div><button className="button" disabled={busy}>Index page</button></div>
        </form>}
      </div>}
    </div>}
    <section className="panel"><div className="section-head"><div><h2>Indexed documents</h2><p>{workspace.documents.length} sources · {workspace.chunks} chunks</p></div></div>
      {workspace.documents.length ? <div className="table-scroll"><table><thead><tr><th>Source</th><th>Page</th><th>Topic</th><th>Chunks</th><th>Characters</th>{!workspace.public_demo && <th><span className="sr-only">Actions</span></th>}</tr></thead>
        <tbody>{workspace.documents.map(doc => <tr key={doc.id}>
          <td>{doc.source}</td><td>{doc.page ?? '—'}</td><td>{String(doc.metadata.topic ?? '—')}</td><td>{doc.chunks}</td><td>{doc.characters}</td>
          {!workspace.public_demo && <td><button className="icon-button danger" aria-label={'Delete ' + doc.source + (doc.page ? ' page ' + doc.page : '')} disabled={busy}
            onClick={() => { if (window.confirm('Delete ' + doc.source + ' from the index?')) void run(async () => { await api('/documents/' + doc.id, undefined, 'DELETE'); await refresh() }, 'Document deleted.') }}><Trash2 size={17}/></button></td>}
        </tr>)}</tbody>
      </table></div> : <p className="empty">No documents indexed.</p>}
    </section>
  </>
}

export function PipelineFlow({ config, theme }: { config: Config; theme: string }) {
  const stages = [
    ['Load', 'Files' + (config.loader.allow_urls ? ' / HTTPS' : '')], ['Preprocess', config.preprocessing],
    ['Chunk', config.chunking.strategy], ['Embed', config.embedding.provider], ['Index', config.store.backend],
    ['Retrieve', config.retrieval.method], ['Rerank', config.retrieval.reranker], ['Prompt', config.generation.prompt_style],
    ['Generate', config.generation.provider],
  ]
  const nodes = stages.map(([label, value], i) => ({
    id: String(i), position: {x: (i % 3) * 218, y: Math.floor(i / 3) * 100},
    data: {label: <><strong>{label}</strong><span>{value}</span></>},
    draggable: false, selectable: false,
  }))
  const edges = stages.slice(1).map((_, i) => ({
    id: 'edge' + i, source: String(i), target: String(i + 1),
    markerEnd: { type: MarkerType.ArrowClosed }, animated: true,
  }))
  return <section className="panel"><div className="section-head"><div><h2>Pipeline graph</h2><p>Pan or zoom to inspect the configured stages.</p></div></div>
    <div className="flow"><ReactFlow nodes={nodes} edges={edges} colorMode={theme === 'light' ? 'light' : 'dark'} fitView minZoom={0.3} maxZoom={1.6} nodesConnectable={false} fitViewOptions={{padding: 0.15}}><Background gap={19}/><Controls /></ReactFlow></div>
  </section>
}

function Select({ label, value, options, change }: {label: string; value: string; options: string[]; change: (value: string) => void}) {
  return <label className="field">{label}<select value={value} onChange={e => change(e.target.value)}>{options.map(option => <option key={option}>{option}</option>)}</select></label>
}
function Numeric({ label, value, change, min, max, step = 1 }: { label: string; value: number; change: (value: number) => void; min: number; max: number; step?: number }) {
  return <label className="field">{label}<input type="number" min={min} max={max} step={step} value={value} required onChange={e => change(Number(e.target.value))}/></label>
}

export function ConfigEditor({ config, onChange }: { config: Config; onChange: (value: Config) => void }) {
  function stage<K extends keyof Config>(section: K, update: Partial<Config[K]>) {
    onChange({...config, [section]: {...(config[section] as object), ...update}})
  }
  return <div className="configuration">
    <fieldset><legend>Loading & preprocessing</legend><div className="field-grid">
      <Numeric label="File limit (bytes)" value={config.loader.max_bytes} min={1024} max={33554432} change={max_bytes => stage('loader', {max_bytes})}/>
      <Numeric label="PDF page limit" value={config.loader.max_pages} min={1} max={500} change={max_pages => stage('loader', {max_pages})}/>
      <Numeric label="Extracted characters" value={config.loader.max_chars} min={100} max={2000000} change={max_chars => stage('loader', {max_chars})}/>
      <Select label="Preprocessor" value={config.preprocessing} options={['clean', 'identity']} change={preprocessing => onChange({...config, preprocessing: preprocessing as Config['preprocessing']})}/>
      {!browserBuild && <label className="checkbox"><input type="checkbox" checked={config.loader.ocr} onChange={e => stage('loader', {ocr:e.target.checked})}/> Enable OCR if allowed by server</label>}
    </div></fieldset>
    <fieldset><legend>Chunking & embeddings</legend><div className="field-grid">
      <Select label="Chunking strategy" value={config.chunking.strategy} options={['fixed','token','sliding','recursive','semantic']} change={strategy => stage('chunking', {strategy: strategy as Config['chunking']['strategy'], overlap: strategy === 'fixed' ? 0 : config.chunking.overlap})}/>
      <Numeric label="Chunk size" value={config.chunking.size} min={1} max={4000} change={size => stage('chunking', {size, overlap: Math.max(0, Math.min(config.chunking.overlap, size - 1))})}/>
      {config.chunking.strategy !== 'fixed' && <Numeric label="Chunk overlap" value={config.chunking.overlap} min={0} max={config.chunking.size - 1} change={overlap => stage('chunking', {overlap})}/>}
      {config.chunking.strategy === 'semantic' && <Numeric label="Semantic boundary threshold" value={config.chunking.threshold} min={-1} max={1} step={0.01} change={threshold => stage('chunking', {threshold})}/>}
      {!browserBuild && <Select label="Embedding provider" value={config.embedding.provider} options={['hash','sentence-transformers','openai','compatible','ollama']} change={provider => stage('embedding', {provider: provider as Config['embedding']['provider'], model:''})}/>}
      {config.embedding.provider === 'hash' ? <Numeric label="Hash dimensions" value={config.embedding.dimensions} min={8} max={8192} change={dimensions => stage('embedding', {dimensions})}/>
        : <label className="field">Embedding model<input value={config.embedding.model} onChange={e => stage('embedding', {model:e.target.value})} placeholder="Provider default" maxLength={200}/></label>}
    </div></fieldset>
    <fieldset><legend>Storage, retrieval & ranking</legend><div className="field-grid">
      {!browserBuild && <Select label="Vector store" value={config.store.backend} options={['numpy','faiss','chroma','qdrant']} change={backend => stage('store', {backend: backend as Config['store']['backend']})}/>}
      <Select label="Similarity metric" value={config.store.metric} options={['cosine','dot','euclidean']} change={metric => stage('store', {metric: metric as Config['store']['metric']})}/>
      <Select label="Retrieval method" value={config.retrieval.method} options={['dense','bm25','hybrid']} change={method => stage('retrieval', {method: method as Config['retrieval']['method']})}/>
      <Numeric label="Top K" value={config.retrieval.top_k} min={1} max={50} change={top_k => stage('retrieval', {top_k, candidates: Math.max(top_k, config.retrieval.candidates)})}/>
      <Numeric label="Reranker candidates" value={config.retrieval.candidates} min={config.retrieval.top_k} max={100} change={candidates => stage('retrieval', {candidates})}/>
      <Select label="Reranker" value={config.retrieval.reranker} options={browserBuild ? ['none','overlap'] : ['none','overlap','cross-encoder']} change={reranker => stage('retrieval', {reranker: reranker as Config['retrieval']['reranker']})}/>
      {config.retrieval.reranker === 'cross-encoder' && <label className="field">Cross-encoder model<input value={config.retrieval.reranker_model} onChange={e => stage('retrieval', {reranker_model:e.target.value})} required/></label>}
    </div></fieldset>
    <fieldset><legend>Prompt & generation</legend><div className="field-grid">
      <Select label="Prompt style" value={config.generation.prompt_style} options={['concise','detailed']} change={prompt_style => stage('generation', {prompt_style: prompt_style as Config['generation']['prompt_style']})}/>
      {!browserBuild && <Select label="Answer provider" value={config.generation.provider} options={['mock','extractive','ollama','openai','gemini','anthropic','compatible']} change={provider => stage('generation', {provider: provider as Config['generation']['provider'], model:''})}/>}
      {!['mock', 'extractive'].includes(config.generation.provider) && <label className="field">Generation model<input required value={config.generation.model} onChange={e => stage('generation', {model:e.target.value})} maxLength={200}/></label>}
      <Numeric label="Temperature" value={config.generation.temperature} min={0} max={1} step={0.1} change={temperature => stage('generation', {temperature})}/>
      <Numeric label="Context budget" value={config.generation.context_tokens} min={32} max={32000} change={context_tokens => stage('generation', {context_tokens})}/>
      <Numeric label="Max output tokens" value={config.generation.max_tokens} min={1} max={8192} change={max_tokens => stage('generation', {max_tokens})}/>
      <Numeric label="History turns" value={config.generation.history_turns} min={0} max={10} change={history_turns => stage('generation', {history_turns})}/>
    </div></fieldset>
  </div>
}

export function Probe({ mode, workspace, run, busy }: {
  mode: 'chunking' | 'embeddings' | 'retrieval' | 'query' | 'evaluation'; workspace: Workspace; run: Run; busy: boolean
}) {
  const {api} = useApi()
  const [input, setInput] = useState(mode === 'chunking' ? sampleText : mode === 'embeddings' ?
    'rain gauge\nrainfall measurements\nsolar battery\nenergy storage\nrepair tool library' : '')
  const [topic, setTopic] = useState('')
  const [history, setHistory] = useState<Turn[]>([])
  const [chunks, setChunks] = useState<Chunk[]>()
  const [vectors, setVectors] = useState<Projection>()
  const [results, setResults] = useState<Retrieved[]>()
  const [answer, setAnswer] = useState<Answer>()
  const [evaluation, setEvaluation] = useState<Evaluation>()
  const [useHistory, setUseHistory] = useState(false)
  const active = workspace.config
  const textMode = mode === 'chunking' || mode === 'embeddings'
  const label = mode === 'chunking' ? 'Text to split' : mode === 'embeddings' ? 'One example per line' : 'Question'
  const action = { chunking:'Preview chunks', embeddings:'Project embeddings', retrieval:'Retrieve chunks', query:'Run query', evaluation:'Run Atlas evaluation' }[mode]
  function submit(event: FormEvent) {
    event.preventDefault()
    void run(async () => {
      if (mode === 'chunking') setChunks(await api('/chunks', {text:input}))
      else if (mode === 'embeddings') setVectors(await api('/embeddings', {text:input}))
      else if (mode === 'evaluation') setEvaluation(await api('/evaluate', {}))
      else {
        const metadata: Metadata | null = topic.trim() ? {topic:topic.trim()} : null
        if (mode === 'retrieval') setResults(await api('/retrieve', {question:input, metadata}))
        else {
          const next = await api<Answer>('/query', {question:input, metadata, history: useHistory ? history : []})
          setAnswer(next)
          setHistory(old => [...old, {question:input, answer:next.answer.slice(0, 8000)}].slice(-10))
        }
      }
    })
  }
  return <>
    <form className="panel grid gap-4" onSubmit={submit}>
      <div className="section-head"><div><h2>{action}</h2><p>{mode === 'evaluation' ? 'Uses the bundled documents and relevance judgments in a separate index.' :
        textMode ? 'Uses the active pipeline configuration.' : active.generation.provider === 'mock' && mode === 'query'
          ? 'Offline mock generation quotes a retrieved passage.' : 'Searches your active workspace index.'}</p></div><a className="text-link" href="#pipeline">Pipeline settings <ArrowRight size={15}/></a></div>
      {mode !== 'evaluation' && <label className="field">{label}<textarea value={input} onChange={e => setInput(e.target.value)} maxLength={textMode ? 12000 : 2000} rows={textMode ? 6 : 3} required placeholder={sampleQuestion}/></label>}
      {!textMode && mode !== 'evaluation' && <>
        <label className="field">Filter by topic<input value={topic} onChange={e => setTopic(e.target.value)} placeholder="Optional exact match, e.g. energy" maxLength={80}/></label>
        {mode === 'query' && <label className="checkbox"><input type="checkbox" checked={useHistory} onChange={e => setUseHistory(e.target.checked)}/> Use conversation history ({history.length} {history.length === 1 ? 'turn' : 'turns'})</label>}
      </>}
      <div className="actions"><button className="button primary" disabled={busy}><Play size={16}/>{busy ? 'Working…' : action}</button>
        {!textMode && mode !== 'evaluation' && <button className="button" type="button" onClick={() => setInput(sampleQuestion)}>Use sample question</button>}
        {mode === 'query' && history.length > 0 && <button className="button" type="button" onClick={() => setHistory([])}>Clear history</button>}
      </div>
    </form>
    {chunks && <section className="panel"><h2>{chunks.length} preview chunks</h2><div className="result-list">{chunks.map(chunk => <article key={chunk.id} className="result"><small>Characters {chunk.start}–{chunk.end}</small><p>{chunk.text}</p></article>)}</div></section>}
    {vectors && <Scatter projection={vectors}/>}
    {answer && <AnswerPanel answer={answer}/>}
    {(results || answer) && <Rankings rows={results ?? answer?.retrieved ?? []}/>}
    {evaluation && <EvaluationPanel evaluation={evaluation}/>}
  </>
}

function Scatter({ projection }: { projection: Projection }) {
  const maxX = Math.max(...projection.points.map(point => Math.abs(point.x)), 0.01)
  const maxY = Math.max(...projection.points.map(point => Math.abs(point.y)), 0.01)
  const [focus, setFocus] = useState(0)
  return <section className="panel">
    <div className="section-head"><div><h2>Embedding projection</h2><p>{projection.dimension} dimensions · {number(100 * projection.variance, 1)}% variance in the first two components · {projection.provider}</p></div></div>
    <svg className="scatter" viewBox="0 0 600 270" aria-label="PCA projection with individually selectable points">
      <path d="M35 135H565 M300 15V255" stroke="var(--border)" strokeDasharray="5 6"/>
      {projection.points.map((point, i) => <circle key={i} cx={300 + point.x/maxX*245} cy={135 - point.y/maxY*100} r={i === focus ? 11 : 7} fill={i === focus ? 'var(--accent)' : 'var(--teal)'}
        tabIndex={0} role="button" aria-label={point.label} onFocus={() => setFocus(i)} onClick={() => setFocus(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') setFocus(i) }}><title>{point.label}</title></circle>)}
    </svg>
    <p>{projection.points[focus]?.label}</p>
  </section>
}

export function AnswerPanel({ answer }: { answer: Answer }) {
  const provider = answer.provider === 'browser-qa' ? 'Local QA model' : answer.provider === 'mock' ? 'Offline mock' : answer.provider === 'extractive' ? 'Document evidence' : answer.provider
  return <section className="panel"><div className="section-head"><div><h2>Answer</h2><p>{provider} · {number(answer.total_ms)} ms total · {number(answer.retrieval_ms)} ms retrieval · {number(answer.generation_ms)} ms generation</p></div></div>
    <p className="answer">{answer.answer}</p>
    {(answer.usage || answer.estimated_input_tokens > 0) && <p>{answer.usage ? 'Provider tokens · ' + (answer.usage.input_tokens ?? '—') + ' input / ' + (answer.usage.output_tokens ?? '—') + ' output' : 'Prompt budget estimate · ' + answer.estimated_input_tokens + ' UTF-8 bytes'}</p>}
    {answer.sources.length > 0 && <div className="result-list">{answer.sources.map(source => <details className="result" key={source.label}><summary>[{source.label}] {source.source}{source.page ? ' · page '+source.page : ''}</summary><p>{source.excerpt}</p></details>)}</div>}
  </section>
}

export function Rankings({ rows }: { rows: Retrieved[] }) {
  return <section className="panel"><div className="section-head"><div><h2>Retrieved chunks</h2><p>{rows.length} {rows.length === 1 ? 'result' : 'results'} ranked by the active scoring pipeline.</p></div></div>
    {!rows.length && <p className="empty">No matching chunks were retrieved.</p>}
    <div className="result-list">{rows.map(row => <article className="result" key={row.chunk.id}>
      <div className="result-head"><strong>#{row.rank} · {row.chunk.source}</strong><span>{number(row.score, 5)}</span></div>
      <small>{row.chunk.page ? 'Page '+row.chunk.page+' · ' : ''}Characters {row.chunk.start}–{row.chunk.end}</small>
      <p>{row.chunk.text}</p>
      <div className="chips">{Object.entries(row.scores).map(([key, value]) => <span key={key}>{key} {number(value, 5)}</span>)}
      {Object.entries(row.chunk.metadata).map(([key, value]) => <span key={key}>{key}: {String(value)}</span>)}</div>
    </article>)}</div>
  </section>
}

const metricLabels: Record<string,string> = {
  precision:'Precision', recall:'Recall', hit_rate:'Hit rate', mrr:'MRR', ndcg:'nDCG', retrieval_ms:'Retrieval (ms)',
  generation_ms:'Generation (ms)', total_ms:'End-to-end (ms)', reference_term_coverage:'Answer term coverage',
  faithfulness_term_overlap:'Evidence term overlap', citation_label_integrity:'Citation label integrity', citation_correctness:'Citation relevance',
}
function EvaluationPanel({ evaluation }: { evaluation: Evaluation }) {
  return <section className="panel"><div className="section-head"><div><h2>Atlas results</h2><p>{evaluation.questions} questions · top {evaluation.top_k} · indexing {number(evaluation.indexing_ms)} ms</p></div><div className="actions">
    <button className="button" onClick={() => download('evaluation.json', JSON.stringify(evaluation, null, 2), 'application/json')}><ArrowDownToLine size={16}/> JSON</button>
    <button className="button" onClick={() => download('evaluation.csv', csv(evaluation.rows), 'text/csv')}><ArrowDownToLine size={16}/> CSV</button>
  </div></div>
  <div className="metric-grid">{Object.entries(evaluation.summary).map(([metric, value]) => <div className="result" key={metric}><small>{metricLabels[metric] ?? metric}</small><strong>{number(value, 3)}</strong>{!metric.endsWith('_ms') && <meter min={0} max={1} value={value} aria-label={metricLabels[metric] ?? metric}/>}</div>)}</div>
  <div className="result-list">{evaluation.rows.map((row, i) => <details key={i} className="result"><summary>{row.question}</summary><p>{row.answer}</p><small>Reference · {row.reference}</small></details>)}</div>
  </section>
}

export function CompareLab({ active, run, busy, publicDemo }: {
  active: Config; run: Run; busy: boolean; publicDemo?: boolean
}) {
  const {api} = useApi()
  const [configs, setConfigs] = useState<Config[]>([active, {...active, retrieval:{...active.retrieval, method:active.retrieval.method === 'bm25' ? 'dense' : 'bm25'}}])
  const [questions, setQuestions] = useState('')
  const [results, setResults] = useState<Comparison[]>()
  function updateConfig(index: number, next: Config) {
    setConfigs(configs.map((item, i) => i === index ? next : item))
  }
  return <>
    <form className="panel grid gap-4" onSubmit={e => {e.preventDefault(); void run(async () => setResults(await api('/compare', {configs, questions:questions.split('\n').map(s => s.trim()).filter(Boolean)})))}}>
      <div className="section-head"><div><h2>Comparison configurations</h2><p>Leave questions empty to use the judged Atlas benchmark. Custom questions use your workspace documents.</p></div></div>
      {configs.map((cfg, i) => publicDemo
        ? <Select key={i} label={'Pipeline ' + (i + 1) + ' retrieval method'} value={cfg.retrieval.method}
            options={['dense', 'bm25', 'hybrid']} change={method => updateConfig(i, {...cfg, retrieval: {...cfg.retrieval, method: method as Config['retrieval']['method']}})} />
        : <details className="result" key={i}><summary>Pipeline {i+1} · {cfg.retrieval.method} · {cfg.chunking.strategy} · {cfg.embedding.provider}</summary><ConfigEditor config={cfg} onChange={next => updateConfig(i, next)}/></details>)}
      <label className="field">Custom questions<textarea rows={3} maxLength={12000} value={questions} onChange={e => setQuestions(e.target.value)} placeholder="Optional, one question per line" /></label>
      <div className="actions"><button className="button primary" disabled={busy}><Play size={16}/> Compare pipelines</button><button type="button" className="button" disabled={configs.length >= 4} onClick={() => setConfigs([...configs, active])}>Add pipeline</button>
      <button type="button" className="button" disabled={configs.length <= 2} onClick={() => setConfigs(configs.slice(0, -1))}>Remove last</button></div>
    </form>
    {results && <section className="panel">
      <div className="section-head"><h2>Comparison results</h2><button className="button" onClick={() => download('comparison.json', JSON.stringify(results, null, 2), 'application/json')}><ArrowDownToLine size={16}/> JSON</button></div>
      <div className="table-scroll"><table><thead><tr><th>Pipeline</th><th>Chunks</th><th>Indexing (ms)</th><th>Recall</th><th>nDCG</th><th>Retrieval (ms)</th></tr></thead>
        <tbody>{results.map(row => <tr key={row.pipeline}><td>{row.pipeline}</td><td>{row.chunks}</td><td>{number(row.indexing_ms)}</td><td>{row.summary ? number(row.summary.recall, 3) : '—'}</td><td>{row.summary ? number(row.summary.ndcg, 3) : '—'}</td><td>{row.summary ? number(row.summary.retrieval_ms, 3) : '—'}</td></tr>)}</tbody>
      </table></div>
      {results.flatMap(row => (row.answers ?? []).map((answer, i) => <details className="result" key={row.pipeline+'-'+i}><summary>Pipeline {row.pipeline} · question {i + 1}</summary><AnswerPanel answer={answer}/></details>))}
    </section>}
  </>
}

function prose(markdown: string): ReactNode[] {
  return markdown.replaceAll('\r\n', '\n').split(/\n\n+/).map((part, i) => {
    if (/^# /.test(part)) return <h2 key={i}>{part.slice(2)}</h2>
    if (/^## /.test(part)) return <h3 key={i}>{part.slice(3)}</h3>
    if (part.startsWith('```')) return <pre key={i}>{part.split('\n').slice(1,-1).join('\n')}</pre>
    if (part.startsWith('- ')) return <ul key={i}>{part.split('\n').map((line, j) => <li key={j}>{inline(line.slice(2))}</li>)}</ul>
    return <p key={i}>{inline(part)}</p>
  })
}
function inline(text: string): ReactNode[] {
  return text.split(/(\[[^\]]+\]\(https:\/\/[^)]+\)|`[^`]+`)/).map((span, i) => {
    const link = /^\[([^\]]+)\]\((https:\/\/[^)]+)\)$/.exec(span)
    if (link) return <a key={i} href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>
    if (span.startsWith('`') && span.endsWith('`')) return <code key={i}>{span.slice(1,-1)}</code>
    return span
  })
}
export function Learn({ run }: { run: Run }) {
  const {api, getText} = useApi()
  const [lessons, setLessons] = useState<Lesson[]>()
  const [loading, setLoading] = useState(true)
  const [selection, setSelection] = useState<Lesson>()
  const [content, setContent] = useState('')
  async function loadLessons() {
    setLoading(true)
    await run(async () => setLessons(browserBuild ? (await import('./browser-lessons')).lessons : await api('/learn')))
    setLoading(false)
  }
  useEffect(() => { void loadLessons() }, [])
  async function getAsset(lesson: Lesson, file: string) {
    return browserBuild
      ? (await import('./browser-lessons')).getLessonAsset(lesson.slug, file)
      : getText('/learn/' + lesson.slug + '/' + file)
  }
  function open(lesson: Lesson, file = 'README.md') {
    void run(async () => { setContent(await getAsset(lesson, file)); setSelection(lesson) })
  }
  return <div className="learn-layout"><section className="panel lesson-list">
    <h2>Curriculum</h2>{lessons?.map(lesson => <button key={lesson.slug} className={selection?.slug === lesson.slug ? 'lesson selected' : 'lesson'} onClick={() => open(lesson)}>{lesson.title}<ArrowRight size={15}/></button>)}
    {loading && <p>Loading lessons…</p>}
    {lessons?.length === 0 && <p>No curriculum files were found.</p>}
    {!loading && !lessons && <button className="button" onClick={() => void loadLessons()}>Retry loading lessons</button>}
  </section><article className="panel lesson-body">
    {selection ? <><div className="actions">
      <button className="button" onClick={() => open(selection)}>Lesson</button>
      <button className="button" onClick={() => open(selection, 'solutions.md')}>Solutions</button>
      {['example.py','lesson.ipynb'].map(file => <button className="button" key={file} onClick={() => run(async () => download(file, await getAsset(selection, file)))}><ArrowDownToLine size={15}/>{file === 'example.py' ? 'Python' : 'Notebook'}</button>)}
    </div>{prose(content)}</> : <div><h2>Choose a lesson</h2><p>Work through each example locally or open the companion notebook in Jupyter.</p></div>}
  </article></div>
}
