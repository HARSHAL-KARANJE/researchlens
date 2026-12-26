import { useEffect, useState } from 'react'
import { api } from '../api'

export interface PdfTarget {
  documentId: string
  filename: string
  page: number
  quote?: string
}

// The browser's own PDF viewer, opened at the cited page (#page=N), from an authorised blob
export default function PdfViewer({ target, onClose }: { target: PdfTarget; onClose: () => void }) {
  const [url, setUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let objectUrl: string | null = null
    api
      .fileUrl(target.documentId)
      .then((u) => {
        objectUrl = u
        setUrl(u)
      })
      .catch((e: Error) => setError(e.message))
    return () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [target.documentId])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal pdf" role="dialog" aria-label={`${target.filename}, page ${target.page}`} onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <strong>{target.filename}</strong>
          <span className="muted">page {target.page}</span>
          <button className="ghost" onClick={onClose} aria-label="Close">✕</button>
        </div>
        {target.quote && <blockquote className="quote">“{target.quote}”</blockquote>}
        {error && <p className="error">{error}</p>}
        {!url && !error && <p className="muted pad">Loading PDF…</p>}
        {url && <iframe title={target.filename} src={`${url}#page=${target.page}`} />}
      </div>
    </div>
  )
}
