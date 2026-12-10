type BrowserReply = {
  id: number
  status?: number
  headers?: Record<string, string>
  body?: string
  error?: string
}

let worker: Worker | undefined
let nextId = 0
const pending = new Map<number, {
  resolve: (response: Response) => void
  reject: (error: Error) => void
}>()

function startWorker(): Worker {
  const engine = new Worker(new URL('./browser-worker.js', import.meta.url), {type: 'module'})
  engine.onmessage = ({data}: MessageEvent<BrowserReply>) => {
    const request = pending.get(data.id)
    if (!request) return
    pending.delete(data.id)
    if (data.error) request.reject(new Error(data.error))
    else request.resolve(new Response(data.body, {status: data.status, headers: data.headers}))
  }
  engine.onerror = () => {
    for (const request of pending.values()) request.reject(new Error('Could not start the Atlas demo. Try again.'))
    pending.clear()
    engine.terminate()
    worker = undefined
  }
  return engine
}

export function browserRequest(path: string, init: RequestInit): Promise<Response> {
  if (init.body != null && typeof init.body !== 'string') {
    return Promise.reject(new Error('File uploads are unavailable in the public Atlas demo.'))
  }
  const engine = worker ??= startWorker()
  const id = ++nextId
  return new Promise((resolve, reject) => {
    pending.set(id, {resolve, reject})
    engine.postMessage({
      id, path, method: init.method ?? 'GET', body: init.body ?? null,
      headers: Object.fromEntries(new Headers(init.headers).entries()),
    })
  })
}
