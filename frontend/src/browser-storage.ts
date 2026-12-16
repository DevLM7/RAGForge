import type { Answer } from './api'

export const atlas = { id: 'atlas', name: 'Atlas demo' }
export type Rag = { id: string; name: string }
type RagRecord = Rag & { revision: number }
export type ChatTurn = { question: string; response: Answer }
export type Chat = { id: string; ragId: string; updated: number; turns: ChatTurn[] }

export class BrowserStorageError extends Error {}

let database: Promise<IDBDatabase> | undefined

function result<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

function openDatabase() {
  return database ??= (async () => {
    const request = indexedDB.open('ragforge', 1)
    request.onupgradeneeded = () => {
      const db = request.result
      db.createObjectStore('rags', {keyPath: 'id'})
      db.createObjectStore('indexes')
      db.createObjectStore('chats', {keyPath: 'id'}).createIndex('ragId', 'ragId')
    }
    const db = await result(request)
    db.onversionchange = () => { db.close(); database = undefined }
    return db
  })().catch(error => { database = undefined; throw error })
}

async function transact<T>(
  stores: string[],
  mode: IDBTransactionMode,
  operation: (transaction: IDBTransaction) => Promise<T>,
): Promise<T> {
  try {
    const tx = (await openDatabase()).transaction(stores, mode)
    const done = new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve()
      tx.onabort = () => reject(tx.error)
    })
    const [value] = await Promise.all([operation(tx), done])
    return value
  } catch (error) {
    if (error instanceof BrowserStorageError) throw error
    const message = error instanceof DOMException && error.name === 'QuotaExceededError'
      ? 'Browser storage is full. Delete a saved RAG or chat to make room.'
      : 'Browser storage is unavailable. Check your browser’s site settings and try again.'
    throw new BrowserStorageError(message)
  }
}

export function listRags() {
  return transact(['rags'], 'readonly', async tx => {
    const rows: RagRecord[] = await result(tx.objectStore('rags').getAll())
    return rows.map(({id, name}) => ({id, name}))
  })
}

export async function createRag(name: string): Promise<Rag> {
  const rag = {id: crypto.randomUUID(), name}
  await transact(['rags'], 'readwrite', async tx => {
    await result(tx.objectStore('rags').add({...rag, revision: 0}))
  })
  return rag
}

export function deleteRag(id: string) {
  return transact(['rags', 'indexes', 'chats'], 'readwrite', async tx => {
    const chats = tx.objectStore('chats')
    const keys = await result(chats.index('ragId').getAllKeys(id))
    await Promise.all([
      result(tx.objectStore('rags').delete(id)),
      result(tx.objectStore('indexes').delete(id)),
      ...keys.map(key => result(chats.delete(key))),
    ])
  })
}

export function readIndex(id: string, knownRevision: number | undefined) {
  return transact(['rags', 'indexes'], 'readonly', async tx => {
    const rag: RagRecord | undefined = await result(tx.objectStore('rags').get(id))
    if (!rag) throw new BrowserStorageError('This saved RAG is no longer available.')
    const revision = rag.revision
    const snapshot: string | undefined = revision !== knownRevision && revision > 0
      ? await result(tx.objectStore('indexes').get(id))
      : undefined
    if (revision !== knownRevision && revision > 0 && snapshot === undefined) {
      throw new BrowserStorageError('The saved index could not be read.')
    }
    return {revision, snapshot}
  })
}

export function saveIndex(id: string, revision: number, snapshot: string) {
  return transact(['rags', 'indexes'], 'readwrite', async tx => {
    const rags = tx.objectStore('rags')
    const rag: RagRecord | undefined = await result(rags.get(id))
    if (!rag) throw new BrowserStorageError('This saved RAG is no longer available.')
    if (rag.revision !== revision) {
      throw new BrowserStorageError('This RAG changed in another tab. Try the action again.')
    }
    await Promise.all([
      result(rags.put({...rag, revision: revision + 1})),
      result(tx.objectStore('indexes').put(snapshot, id)),
    ])
    return revision + 1
  })
}

export function listChats(ragId: string) {
  return transact(['chats'], 'readonly', async tx => {
    const chats: Chat[] = await result(tx.objectStore('chats').index('ragId').getAll(ragId))
    return chats.sort((a, b) => b.updated - a.updated)
  })
}

export function saveTurn(ragId: string, chat: Chat | undefined, turn: ChatTurn) {
  return transact(['rags', 'chats'], 'readwrite', async tx => {
    if (!await result(tx.objectStore('rags').getKey(ragId))) {
      throw new BrowserStorageError('This saved RAG is no longer available.')
    }
    const chats = tx.objectStore('chats')
    if (chat) {
      const stored: Chat | undefined = await result(chats.get(chat.id))
      if (!stored || stored.turns.length !== chat.turns.length) {
        throw new BrowserStorageError('This chat changed in another tab. Reopen it and try again.')
      }
    }
    const next: Chat = {
      id: chat?.id ?? crypto.randomUUID(), ragId, updated: Date.now(),
      turns: [...(chat?.turns ?? []), turn],
    }
    await result(chats.put(next))
    return next
  })
}

export function deleteChat(id: string) {
  return transact(['chats'], 'readwrite', async tx => {
    await result(tx.objectStore('chats').delete(id))
  })
}
