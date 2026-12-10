const runtimeUrl = new URL('../runtime/', self.location.href).href
let engine
let queue = Promise.resolve()

async function start() {
  const { loadPyodide } = await import(/* @vite-ignore */ runtimeUrl + 'pyodide.mjs')
  const python = await loadPyodide({indexURL: runtimeUrl})
  await python.loadPackage(['numpy', 'pyyaml', 'fastapi', 'httpx'])
  const archive = await fetch(new URL('../ragforge-browser.zip', self.location.href))
  if (!archive.ok) throw new Error('Could not load the Atlas application archive')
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

app = create_app(public_demo=True, docs_root=Path("docs/learn"))

async def request_in_browser(method, path, headers, body):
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
  return python.globals.get('request_in_browser')
}

self.onmessage = ({data}) => {
  queue = queue.then(async () => {
    try {
      engine ??= start().catch(error => { engine = undefined; throw error })
      const request = await engine
      const payload = await request(data.method, data.path, JSON.stringify(data.headers), data.body)
      self.postMessage({id: data.id, ...JSON.parse(payload)})
    } catch (error) {
      console.error('Atlas worker:', error)
      self.postMessage({id: data.id, error: 'The Atlas demo could not complete the request. Try again.'})
    }
  })
}
