import { useEffect, useState, type FormEvent } from 'react'
import { ArrowRight, Database, MessageSquareText, Plus, Send, Trash2 } from 'lucide-react'
import { useApi, type Answer } from './api'
import {
  createRag, deleteChat, deleteRag, listChats, listRags, saveTurn, type Chat, type Rag,
} from './browser-storage'
import { AnswerPanel, Rankings, type Run } from './pages'
import { newerBrowserBuild } from './browser-version'

const questionDraftKey = 'ragforge-update-question'

export function RagLibrary({ open, onDelete, busy, run }: {
  open: (rag: Rag, destination: 'documents' | 'query') => void
  onDelete: (id: string) => void
  busy: boolean
  run: Run
}) {
  const [rags, setRags] = useState<Rag[]>()
  const [name, setName] = useState('')
  const refresh = async () => setRags(await listRags())
  useEffect(() => { void run(refresh) }, [])

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => open(await createRag(name.trim()), 'documents'))
  }

  return <>
    <form className="panel grid gap-4" onSubmit={submit}>
      <div><h2>New RAG</h2><p>Create a workspace, then upload the documents you want it to answer from.</p></div>
      <div className="library-form">
        <label className="field">RAG name<input value={name} onChange={e => setName(e.target.value)} placeholder="e.g. Biology notes" maxLength={80} required /></label>
        <button className="button primary" disabled={busy || !name.trim()}><Plus size={16}/> Create RAG</button>
      </div>
    </form>
    <section className="panel">
      <div className="section-head"><div><h2>Saved RAGs</h2><p>Documents, pipeline settings, and chats are saved in this browser on this device.</p></div></div>
      {rags?.length === 0 && <p className="empty">Your saved RAGs will appear here.</p>}
      <ul className="saved-list">
        {rags?.map(rag => <li key={rag.id}>
          <button className="saved-item" disabled={busy} onClick={() => open(rag, 'query')}><Database size={16}/><span>{rag.name}</span><ArrowRight size={15}/></button>
          <button className="icon-button danger" disabled={busy} aria-label={'Delete RAG ' + rag.name} onClick={() => {
            if (window.confirm('Delete “' + rag.name + '”, its indexed documents, and all its chats?')) {
              void run(async () => { await deleteRag(rag.id); onDelete(rag.id); await refresh() })
            }
          }}><Trash2 size={16}/></button>
        </li>)}
      </ul>
    </section>
    <section className="panel flex flex-wrap items-center justify-between gap-3">
      <div><h2>Atlas demo</h2><p>Explore a sample RAG with six fictional documents.</p></div>
      <a className="button" href="#atlas">Open Atlas demo <ArrowRight size={16}/></a>
    </section>
  </>
}

export function SavedChats({ rag, hasDocuments, busy, run }: {
  rag: Rag; hasDocuments: boolean; busy: boolean; run: Run
}) {
  const {api} = useApi()
  const [chats, setChats] = useState<Chat[]>()
  const [selected, setSelected] = useState<string>()
  const [question, setQuestion] = useState('')
  const [checkingBuild, setCheckingBuild] = useState(false)
  const working = busy || checkingBuild
  const chat = chats?.find(item => item.id === selected)

  useEffect(() => {
    let mounted = true
    void run(async () => {
      const saved = await listChats(rag.id)
      if (!mounted) return
      setChats(saved)
      const pending = sessionStorage.getItem(questionDraftKey)
      const draft = pending ? JSON.parse(pending) as {ragId: string; chatId?: string; question: string} : undefined
      if (draft?.ragId === rag.id) {
        setSelected(saved.find(item => item.id === draft.chatId)?.id)
        setQuestion(draft.question)
        sessionStorage.removeItem(questionDraftKey)
      } else setSelected(saved[0]?.id)
    })
    return () => { mounted = false }
  }, [rag.id])

  function open(id?: string) {
    setSelected(id)
    setQuestion('')
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || !hasDocuments || !chats || working) return
    const target = new URL(location.href)
    setCheckingBuild(true)
    const update = await newerBrowserBuild()
    setCheckingBuild(false)
    if (location.href !== target.href) return
    if (update) {
      if (target.searchParams.get('build') === update) {
        void run(async () => { throw new Error('A playground update is available. Reload this tab before sending the question.') })
        return
      }
      sessionStorage.setItem(questionDraftKey, JSON.stringify({ragId: rag.id, chatId: selected, question}))
      target.searchParams.set('build', update)
      location.replace(target)
      return
    }
    void run(async () => {
      const history = (chat?.turns ?? []).slice(-10).map(turn => ({
        question: turn.question, answer: turn.response.answer.slice(0, 8000),
      }))
      const response = await api<Answer>('/query', {question: text, history})
      const saved = await saveTurn(rag.id, chat, {question: text, response})
      setChats([saved, ...chats.filter(item => item.id !== saved.id)])
      open(saved.id)
    }, 'Chat saved.')
  }

  return <div className="chat-layout">
    <section className="panel chat-history" aria-labelledby="saved-chats">
      <div className="section-head"><h2 id="saved-chats">Saved chats</h2>
        <button className="button" disabled={working || !chats} onClick={() => open()}><Plus size={16}/> New chat</button>
      </div>
      {chats?.length === 0 && <p>Your chats will appear here after your first question.</p>}
      {!chats && <button className="button" disabled={busy} onClick={() => void run(async () => setChats(await listChats(rag.id)))}>Load saved chats</button>}
      <ul className="saved-list">
        {chats?.map(item => {
          const title = item.turns[0].question
          return <li key={item.id}>
            <button className="saved-item" title={title} aria-pressed={item.id === selected} disabled={working}
              onClick={() => open(item.id)}><MessageSquareText size={16}/><span>{title}</span></button>
            <button className="icon-button danger" aria-label={'Delete chat: ' + title} disabled={working} onClick={() => {
              if (window.confirm('Delete this saved chat?')) void run(async () => {
                await deleteChat(item.id)
                setChats(chats.filter(other => other.id !== item.id))
                if (item.id === selected) open()
              })
            }}><Trash2 size={15}/></button>
          </li>
        })}
      </ul>
    </section>
    <section className="chat-thread" aria-label="Conversation">
      <div className="chat-turns">
        {chat?.turns.map((turn, index) => <article className="chat-turn" key={index}>
          <div className="chat-question"><small>You</small><p>{turn.question}</p></div>
          {turn.response.provider === 'mock' && <p>Saved from the earlier demo answerer. Ask again to check the evidence.</p>}
          <AnswerPanel answer={turn.response}/>
          {turn.response.retrieved.length > 0 && <details className="result"><summary>Inspect retrieved chunks</summary><Rankings rows={turn.response.retrieved}/></details>}
        </article>)}
      </div>
      <form className="panel grid gap-4" onSubmit={submit}>
        <div><h2>{chat ? 'Continue chat' : 'New chat'}</h2>
          {hasDocuments ? <p>The first model answer downloads about 100 MB. Your documents stay in this browser.</p>
            : <p><a className="text-link" href="#documents">Upload documents</a> to start asking questions.</p>}
        </div>
        <label className="field">Question<textarea required disabled={!hasDocuments || working || !chats} rows={3} maxLength={2000}
          value={question} onChange={e => setQuestion(e.target.value)} placeholder="Ask a question about your documents" /></label>
        <div><button className="button primary" disabled={working || !chats || !hasDocuments || !question.trim()}><Send size={16}/> {checkingBuild ? 'Checking for updates…' : busy ? 'Working…' : 'Send question'}</button></div>
      </form>
    </section>
  </div>
}
