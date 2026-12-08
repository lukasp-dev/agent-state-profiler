import { useEffect, useState } from 'react'
import { SiteData } from '../data'

/** A run's self-contained HTML view (graph_view / resource_view), decrypted and shown in an iframe. */
export default function HtmlView({ site, path, title }: { site: SiteData; path: string; title: string }) {
  const [url, setUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let made: string | null = null
    let live = true
    site.bytes(path)
      .then((b) => {
        made = URL.createObjectURL(new Blob([b], { type: 'text/html' }))
        if (live) setUrl(made)
      })
      .catch((e) => live && setError(String(e.message ?? e)))
    return () => { live = false; if (made) URL.revokeObjectURL(made) }
  }, [site, path])
  if (error) return <p className="empty">Could not load this view: {error}</p>
  if (!url) return <p className="empty">Decrypting…</p>
  return <iframe title={title} src={url} />
}
