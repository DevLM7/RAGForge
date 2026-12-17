import { atlas, BrowserStorageError, readIndex, saveIndex } from './browser-storage'

const runtimeUrl = new URL('../runtime/', self.location.href).href
const snapshotPath = '/ragforge-workspace.json'
let engine
let active
let queue = Promise.resolve()

async function start() {
  const { loadPyodide } = await import(/* @vite-ignore */ runtimeUrl + 'pyodide.mjs')
  const python = await loadPyodide({indexURL: runtimeUrl})
  await python.loadPackage(['numpy', 'pyyaml', 'fastapi', 'httpx'])
  const build = import.meta.env.VITE_RAGFORGE_BUILD
  const archiveName = build ? 'ragforge-browser-' + build + '.zip' : 'ragforge-browser.zip'
  const archive = await fetch(new URL('../' + archiveName, self.location.href))
  if (!archive.ok) throw new Error('Could not load the RAGForge application archive')
  python.unpackArchive(await archive.arrayBuffer(), 'zip')
  await python.runPythonAsync(`
import json
import sys
from pathlib import Path

import anyio.to_thread
import httpx

# Sync FastAPI routes can run directly inside this dedicated single-threaded worker.
async def run_inline(function, *args, **options):
    return function(*args)

anyio.to_thread.run_sync = run_inline
sys.path.insert(0, "src")
from ragforge.api import create_app

def activate_workspace(is_demo):
    global app
    app = create_app(
        state_path=None if is_demo else Path("/ragforge-workspace.json"),
        public_demo=is_demo,
        browser_workspace=not is_demo,
    )

async def request_in_browser(method, path, headers, body):
    if not isinstance(body, str):
        body = body.to_bytes()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        response = await client.request(method, path, headers=json.loads(headers), content=body)
    return json.dumps({
        "status": response.status_code,
        "headers": dict(response.headers),
        "body": response.text,
    })
`)
  return {
    python,
    activate: python.globals.get('activate_workspace'),
    request: python.globals.get('request_in_browser'),
  }
}

self.onmessage = ({data}) => {
  queue = queue.then(async () => {
    try {
      engine ??= start().catch(error => { engine = undefined; throw error })
      const {python, activate, request} = await engine
      const ragId = data.ragId ?? atlas.id
      const demo = ragId === atlas.id
      const knownRevision = active?.id === ragId ? active.revision : undefined
      const {revision, snapshot} = demo ? {revision: 0} : await readIndex(ragId, knownRevision)
      if (revision !== knownRevision) {
        active = undefined
        if (python.FS.analyzePath(snapshotPath).exists) python.FS.unlink(snapshotPath)
        if (snapshot !== undefined) python.FS.writeFile(snapshotPath, snapshot)
        activate(demo)
        active = {id: ragId, revision}
      }

      const url = new URL(data.path, 'http://localhost')
      let body = data.body
      if (body instanceof Blob) {
        if (body.size > 33_554_432) throw new BrowserStorageError('The file exceeds the upload limit.')
        const extension = url.searchParams.get('name')?.split('.').at(-1)?.toLowerCase()
        if (extension === 'pdf') await python.loadPackage('pypdf')
        if (extension === 'docx') await python.loadPackage('python-docx')
        body = new Uint8Array(await body.arrayBuffer())
      }
      const readWithModel = !demo && data.method === 'POST' && url.pathname === '/api/query'
      const path = readWithModel ? '/api/reader-context' : data.path
      const reply = JSON.parse(await request(data.method, path, JSON.stringify(data.headers), body))
      if (readWithModel && reply.status < 300) {
        try {
          const { readAnswer } = await import('./browser-reader')
          reply.body = JSON.stringify(await readAnswer(JSON.parse(body).question, JSON.parse(reply.body)))
        } catch (error) {
          console.error('RAGForge document model:', error)
          throw new BrowserStorageError('The document model could not load or run. Please retry your question.')
        }
      }
      const writesIndex = data.method === 'PUT' || data.method === 'DELETE'
        || (data.method === 'POST' && ['/api/documents', '/api/demo'].includes(url.pathname))
      if (!demo && writesIndex && reply.status < 300) {
        active = undefined
        const savedRevision = await saveIndex(ragId, revision, python.FS.readFile(snapshotPath, {encoding: 'utf8'}))
        active = {id: ragId, revision: savedRevision}
      }
      self.postMessage({id: data.id, ...reply})
    } catch (error) {
      if (!(error instanceof BrowserStorageError)) console.error('RAGForge worker:', error)
      self.postMessage({id: data.id, error: error instanceof BrowserStorageError
        ? error.message
        : 'RAGForge could not complete the request. Try again.'})
    }
  })
}
