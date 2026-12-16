import type { Lesson } from './api'

const readmes = import.meta.glob<string>('../../docs/learn/[0-9][0-9]-*/README.md', {
  eager: true, query: '?raw', import: 'default',
})
const assets = import.meta.glob<string>('../../docs/learn/[0-9][0-9]-*/{solutions.md,example.py,lesson.ipynb}', {
  query: '?raw', import: 'default',
})

export const lessons: Lesson[] = Object.keys(readmes).sort().map(path => ({
  slug: path.split('/').at(-2)!,
  title: readmes[path].split(/\r?\n/, 1)[0].replace(/^#\s+/, ''),
}))

export async function getLessonAsset(slug: string, file: string): Promise<string> {
  const path = '../../docs/learn/' + slug + '/' + file
  if (file === 'README.md' && readmes[path]) return readmes[path]
  const load = assets[path]
  if (!load) throw new Error('Lesson file not found.')
  return load()
}
