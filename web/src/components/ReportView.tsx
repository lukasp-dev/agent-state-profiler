import { useEffect, useRef, useState, PointerEvent } from 'react'
import { SiteData } from '../data'

/** report.md as written: lines are not wrapped (its tables and JSON need their columns), the
 *  box scrolls both ways, and it can be dragged with the pointer to scroll. */
export default function ReportView({ site, path }: { site: SiteData; path: string }) {
  const [text, setText] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  useEffect(() => {
    site.text(path).then(setText).catch((e) => setText(`Could not load report.md: ${e.message ?? e}`))
  }, [site, path])
  function down(e: PointerEvent<HTMLDivElement>) {
    const el = box.current
    if (!el || e.button !== 0) return
    drag.current = { x: e.clientX, y: e.clientY, left: el.scrollLeft, top: el.scrollTop }
    el.setPointerCapture(e.pointerId)
    el.classList.add('dragging')
  }
  function move(e: PointerEvent<HTMLDivElement>) {
    const el = box.current, d = drag.current
    if (!el || !d) return
    el.scrollLeft = d.left - (e.clientX - d.x)
    el.scrollTop = d.top - (e.clientY - d.y)
  }
  function up(e: PointerEvent<HTMLDivElement>) {
    const el = box.current
    if (el && drag.current) { el.releasePointerCapture(e.pointerId); el.classList.remove('dragging') }
    drag.current = null
  }
  return (
    <div className="page report">
      <div className="scroll" ref={box} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        <pre>{text ?? 'Decrypting…'}</pre>
      </div>
    </div>
  )
}
