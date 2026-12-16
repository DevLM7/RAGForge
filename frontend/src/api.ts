import { createContext, useContext } from 'react'

export type Metadata = Record<string, string | number | boolean | null>
export interface Config {
  loader: { max_bytes: number; max_files: number; max_chars: number; max_pages: number; ocr: boolean; allow_urls: boolean; url_hosts: string[] }
  preprocessing: 'clean' | 'identity'
  chunking: { strategy: 'fixed' | 'token' | 'sliding' | 'recursive' | 'semantic'; size: number; overlap: number; threshold: number }
  embedding: { provider: 'hash' | 'sentence-transformers' | 'openai' | 'compatible' | 'ollama'; model: string; dimensions: number; batch_size: number; cache_size: number }
  store: { backend: 'numpy' | 'faiss' | 'chroma' | 'qdrant'; metric: 'cosine' | 'dot' | 'euclidean'; path: string | null }
  retrieval: { method: 'dense' | 'bm25' | 'hybrid'; top_k: number; candidates: number; rrf_k: number; reranker: 'none' | 'overlap' | 'cross-encoder'; reranker_model: string; min_dense_score: number }
  generation: { provider: 'mock' | 'extractive' | 'ollama' | 'openai' | 'gemini' | 'anthropic' | 'compatible'; model: string; temperature: number; max_tokens: number; context_tokens: number; timeout: number; retries: number; history_turns: number; prompt_style: 'concise' | 'detailed' }
}
export interface DocumentRow { id: string; source: string; page: number | null; characters: number; metadata: Metadata; chunks: number }
export interface Workspace { documents: DocumentRow[]; chunks: number; config: Config; demo: boolean; public_demo?: boolean }
export interface Chunk { id: string; source: string; page: number | null; text: string; start: number; end: number; metadata: Metadata }
export interface Retrieved { chunk: Chunk; score: number; scores: Record<string, number>; rank: number }
export interface Citation { label: string; source: string; page: number | null; excerpt: string; chunk_id: string }
export interface Turn { question: string; answer: string }
export interface Answer {
  answer: string; sources: Citation[]; retrieved: Retrieved[]; provider: string; insufficient: boolean
  retrieval_ms: number; generation_ms: number; total_ms: number; estimated_input_tokens: number
  usage: { input_tokens: number | null; output_tokens: number | null } | null
}
export interface Evaluation { top_k: number; questions: number; summary: Record<string, number>; rows: Record<string, string | number>[]; indexing_ms: number }
export interface Comparison extends Partial<Evaluation> { pipeline: number; chunks: number; indexing_ms: number; answers?: Answer[] }
export interface Projection { provider: string; dimension: number; variance: number; points: { label: string; x: number; y: number }[] }
export interface Lesson { slug: string; title: string }

const headers = { 'X-RAGForge-Client': 'playground' }
export const browserBuild = import.meta.env.VITE_RAGFORGE_BROWSER === '1'

async function request(ragId: string | undefined, path: string, init: RequestInit = {}) {
  const options = { ...init, headers: { ...headers, ...init.headers } }
  const response = browserBuild
    ? await (await import('./browser-api')).browserRequest(ragId, '/api' + path, options)
    : await fetch('/api' + path, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    const message = Array.isArray(data.detail)
      ? data.detail.map((item: {loc: string[]; message: string}) => item.loc.slice(1).join('.') + ' ' + item.message).join('. ')
      : data.detail
    throw new Error(message || 'Request failed (' + response.status + ').')
  }
  return response
}
export function createClient(ragId?: string) {
  return {
    async api<T>(path: string, body?: unknown, method = body === undefined ? 'GET' : 'POST'): Promise<T> {
      const response = await request(ragId, path, {
        method, ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
      })
      return response.json()
    },
    upload(file: File, topic: string) {
      const params = new URLSearchParams({ name: file.name, topic })
      return request(ragId, '/documents?' + params, { method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' } })
    },
    async getText(path: string) { return (await request(ragId, path)).text() },
  }
}

export const ApiContext = createContext(createClient())
export const useApi = () => useContext(ApiContext)

export function download(name: string, content: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
export function csv(rows: Record<string, string | number>[]) {
  const keys = Object.keys(rows[0] ?? {})
  const cell = (value: string | number) => {
    const text = String(value ?? '')
    return '"' + ((typeof value === 'string' && /^\s*[=+@-]/.test(text) ? "'" : '') + text).replaceAll('"', '""') + '"'
  }
  return [keys.map(cell).join(','), ...rows.map(row => keys.map(key => cell(row[key])).join(','))].join('\n')
}
