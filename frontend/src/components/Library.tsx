import { Fragment, useEffect, useRef, useState } from 'react'
import { api, type Doc, type Job } from '../api'
import type { PdfTarget } from './PdfViewer'
import Workflow from './Workflow'

const STATUS_LABEL: Record<string, string> = {
  queued: 'Queued', processing: 'Processing', ready: 'Ready', failed: 'Failed', deleting: 'Deleting',
}

function size(bytes: number) {
  return bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`
}

export default function Library({ docs, reload, onOpenPdf }: {
  docs: Doc[]
  reload: () => Promise<void>
  onOpenPdf: (t: PdfTarget) => void
}) {
  const [uploading, setUploading] = useState<string[]>([])
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [jobs, setJobs] = useState<Record<string, Job | null>>({})
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  // The last job of every document, once per change of status (its workflow trace)
  const states = docs.map((d) => `${d.id}:${d.status}:${d.indexed_at ?? ''}`).join(',')
  useEffect(() => {
    if (!states) return
    let stop = false
    const ids = states.split(',').map((s) => s.split(':')[0])
    void Promise.all(ids.map(async (id) => [id, await api.latestJob(id).catch(() => null)] as const)).then((entries) => {
      if (!stop) setJobs((prev) => ({ ...prev, ...Object.fromEntries(entries) }))
    })
    return () => {
      stop = true
    }
  }, [states])

  // Progress of documents still being processed
  const busy = docs.filter((d) => d.status === 'queued' || d.status === 'processing').map((d) => d.id).join(',')
  useEffect(() => {
    if (!busy) return
    let stop = false
    const load = async () => {
      const entries = await Promise.all(busy.split(',').map(async (id) => [id, await api.latestJob(id).catch(() => null)] as const))
      if (!stop) setJobs((prev) => ({ ...prev, ...Object.fromEntries(entries) }))
    }
    void load()
    const timer = window.setInterval(load, 1500)
    return () => {
      stop = true
      window.clearInterval(timer)
    }
  }, [busy])

  async function uploadFiles(files: FileList | File[]) {
    setError(null)
    setNotice(null)
    for (const file of Array.from(files)) {
      setUploading((u) => [...u, file.name])
      try {
        const result = await api.upload(file)
        if (result.duplicate) setNotice(`${file.name} is already in your library as ${result.document.filename}.`)
      } catch (e) {
        setError(`${file.name}: ${e instanceof Error ? e.message : 'upload failed'}`)
      } finally {
        setUploading((u) => u.filter((n) => n !== file.name))
        await reload()
      }
    }
  }

  async function remove(doc: Doc) {
    if (!window.confirm(`Delete ${doc.filename}? Its search index and stored file are removed.`)) return
    try {
      await api.deleteDocument(doc.id)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed')
    }
    await reload()
  }

  async function reindex(doc: Doc) {
    try {
      await api.reindex(doc.id)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Reindex failed')
    }
    await reload()
  }

  return (
    <section className="page">
      <div
        className={dragging ? 'dropzone active' : 'dropzone'}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void uploadFiles(e.dataTransfer.files)
        }}
      >
        <p>
          <strong>Drop PDFs here</strong> or{' '}
          <button className="link" onClick={() => input.current?.click()}>choose files</button>
        </p>
        <p className="muted">Each file is processed in the background: parsing, OCR if scanned, chunking, embedding, indexing.</p>
        <input
          ref={input}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files) void uploadFiles(e.target.files)
            e.target.value = ''
          }}
        />
        {uploading.length > 0 && <p className="muted">Uploading {uploading.join(', ')}…</p>}
      </div>
      {notice && <p className="notice">{notice}</p>}
      {error && <p className="error" role="alert">{error}</p>}

      {docs.length === 0 ? (
        <p className="empty">No documents yet. Upload a research paper to start.</p>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Document</th>
              <th>Pages</th>
              <th>Chunks</th>
              <th>Size</th>
              <th>Status</th>
              <th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {docs.map((doc) => {
              const job = jobs[doc.id]
              const active = doc.status === 'queued' || doc.status === 'processing'
              const steps = job?.trace ?? []
              return (
                <Fragment key={doc.id}>
                <tr className={steps.length || active ? 'has-workflow' : ''}>
                  <td className="filename">{doc.filename}</td>
                  <td>{doc.page_count ?? '–'}</td>
                  <td>{doc.status === 'ready' ? doc.chunk_count : '–'}</td>
                  <td>{size(doc.size_bytes)}</td>
                  <td>
                    <span className={`badge ${doc.status}`}>{STATUS_LABEL[doc.status] ?? doc.status}</span>
                    {active && job && (
                      <div className="progress" title={job.stage ?? ''}>
                        <div style={{ width: `${job.progress}%` }} />
                        <span>{job.stage ?? 'waiting'} · {job.progress}%{job.attempts > 1 ? ` · attempt ${job.attempts}` : ''}</span>
                      </div>
                    )}
                    {doc.status === 'failed' && doc.error && <div className="error small">{doc.error}</div>}
                  </td>
                  <td className="actions">
                    <button className="ghost" onClick={() => onOpenPdf({ documentId: doc.id, filename: doc.filename, page: 1 })}>Open</button>
                    <button className="ghost" disabled={active} onClick={() => reindex(doc)}>Reindex</button>
                    <button className="ghost danger" disabled={doc.status === 'deleting'} onClick={() => remove(doc)}>Delete</button>
                  </td>
                </tr>
                {(steps.length > 0 || active) && (
                  <tr className="workflow-row">
                    <td colSpan={6}>
                      <Workflow
                        steps={steps}
                        live={active}
                        liveTitle="Processing"
                        doneTitle={doc.status === 'failed' ? 'Failed: where it stopped' : 'Indexed: what this document went through'}
                        totalMs={steps.find((s) => s.id === 'ready')?.ms ?? null}
                      />
                    </td>
                  </tr>
                )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      )}
    </section>
  )
}
