export async function newerBrowserBuild(): Promise<string | undefined> {
  const build = import.meta.env.VITE_RAGFORGE_BUILD
  if (!build) return

  const base = new URL(import.meta.env.BASE_URL, location.origin)
  const manifest = new URL('version.txt', base)
  manifest.searchParams.set('check', String(Date.now()))
  try {
    const response = await fetch(manifest, {cache: 'no-store', signal: AbortSignal.timeout(1800)})
    if (!response.ok) return
    const latest = (await response.text()).trim()
    if (/^[a-f\d]{40}$/.test(latest) && latest !== build) return latest
  } catch {
    // A saved RAG can answer while the site is offline.
  }
}
