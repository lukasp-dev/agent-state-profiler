import { useEffect, useState } from 'react'
import { SiteData } from '../data'

export default function ReportView({ site, path }: { site: SiteData; path: string }) {
  const [text, setText] = useState<string | null>(null)
  useEffect(() => {
    site.text(path).then(setText).catch((e) => setText(`Could not load report.md: ${e.message ?? e}`))
  }, [site, path])
  return <div className="page"><div className="wrap"><pre>{text ?? 'Decrypting…'}</pre></div></div>
}
