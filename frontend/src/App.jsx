import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";

const KINDS = ["text", "pdf", "image", "audio", "video"];
const KIND_COLOR = {
  text: "var(--c-1)", pdf: "var(--c-4)", image: "var(--c-2)", audio: "var(--c-3)", video: "var(--c-5)",
};
const EXAMPLES = [
  "a tree under a sunny blue sky",
  "colorful food stalls in shipping containers",
  "a dog swimming",
  "someone reading a story aloud",
  "birds singing",
  "surfing a wave",
  "telework policy lessons learned",
  "an old invoice for revolvers",
];
const BATCH_FILES = 8;
const BATCH_BYTES = 100_000_000;

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const mb = (n) => (n / 1e6).toFixed(n > 1e7 ? 0 : 1);

function Snippet({ text }) {
  // The backend marks matched words as «word»; render them as highlights.
  return (
    <>
      {text.split(/(«[^»]*»)/).map((part, i) =>
        part.startsWith("«") ? <mark key={i}>{part.slice(1, -1)}</mark> : <span key={i}>{part}</span>
      )}
    </>
  );
}

function Histogram({ trace }) {
  const { zs, z_gate } = trace;
  if (!zs.length) return <div className="muted small">Keyword-only search: no vectors were scored.</div>;
  const min = Math.min(...zs, -0.5), max = Math.max(...zs, z_gate + 0.5);
  const bins = Math.min(28, Math.max(8, Math.ceil(zs.length / 2)));
  const span = max - min;
  const counts = new Array(bins).fill(0);
  zs.forEach((z) => counts[Math.min(bins - 1, Math.floor(((z - min) / span) * bins))]++);
  const top = Math.max(...counts);
  const W = 400, H = 90;
  const x = (v) => ((v - min) / span) * W;
  return (
    <svg viewBox={`0 0 ${W} ${H + 18}`} className="hist" role="img" aria-label="Distribution of z-scores">
      {counts.map((n, i) => {
        const h = (n / top) * H;
        const center = min + ((i + 0.5) / bins) * span;
        return <rect key={i} x={(i * W) / bins + 1} y={H - h} width={W / bins - 2} height={h} rx="2"
          fill={center >= z_gate ? "var(--accent)" : "var(--surface3)"} />;
      })}
      <line x1={x(0)} x2={x(0)} y1="0" y2={H} stroke="var(--muted)" strokeDasharray="3 3" />
      <line x1={x(z_gate)} x2={x(z_gate)} y1="0" y2={H} stroke="var(--warn)" />
      <text x="0" y={H + 13} className="axis">z {min.toFixed(1)}</text>
      <text x={W} y={H + 13} className="axis" textAnchor="end">z {max.toFixed(1)}</text>
      <text x={x(0)} y={H + 13} className="axis" textAnchor="middle">avg</text>
    </svg>
  );
}

/* ---- viewing originals: an enlarged viewer for every kind of file, plus a link to open it in its own tab ------- */

// `target`: {id, name, kind, at?, page?}. Text files show their contents; everything else uses the browser's own player.
function Viewer({ target, onClose }) {
  const { id, name, kind, at = 0, page } = target;
  const src = api.rawUrl(id);
  const ref = useRef(null);
  const [text, setText] = useState(null);
  const seek = () => { if (ref.current && at) ref.current.currentTime = at; };
  const openUrl = kind === "pdf" && page ? `${src}#page=${page}` : src;

  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    if (kind !== "text") return;
    fetch(src).then((r) => r.text()).then(setText).catch(() => setText("Couldn't load this file."));
  }, [kind, src]);

  return (
    <div className="viewer-back" onClick={onClose}>
      <div className="viewer" onClick={(e) => e.stopPropagation()}>
        <header>
          <b title={name}>{name}</b>
          <span className="spacer" />
          <a className="btn ghost sm" href={openUrl} target="_blank" rel="noopener noreferrer">Open in new tab ↗</a>
          <a className="btn ghost sm" href={`${src}?download=1`}>Download</a>
          <button className="btn sm" onClick={onClose}>Close</button>
        </header>
        <div className="viewer-body">
          {kind === "image" && <img src={src} alt={name} />}
          {kind === "video" && <video ref={ref} src={src} controls autoPlay onLoadedMetadata={seek} />}
          {kind === "audio" && <audio ref={ref} src={src} controls autoPlay onLoadedMetadata={seek} />}
          {kind === "pdf" && <iframe title={name} src={openUrl} />}
          {kind === "text" && <pre>{text ?? "Loading…"}</pre>}
        </div>
      </div>
    </div>
  );
}

/* ---- result previews, one per kind of file ------------------------------------------------------------------- */

function Media({ hit, onView }) {
  const src = api.rawUrl(hit.file_id);
  const at = hit.loc ?? 0;
  const view = (extra = {}) => onView({ id: hit.file_id, name: hit.file, kind: hit.kind, ...extra });
  const stop = (e) => e.stopPropagation();
  const openPage = hit.kind === "pdf" && hit.loc ? `${src}#page=${hit.loc}` : src;
  const thumb = hit.has_thumb ? api.thumbUrl(hit.segment_id) : null;
  const [broken, setBroken] = useState(false);

  let preview = null;
  if (hit.kind === "image" && !broken)
    preview = (
      <button className="thumbbtn" onClick={() => view()} title="Enlarge">
        <img className="preview" src={src} alt={hit.file} loading="lazy" onError={() => setBroken(true)} />
      </button>
    );
  else if (hit.kind === "video")
    preview = (
      <button className="thumbbtn" onClick={() => view({ at })} title="Play from this moment">
        {thumb
          ? <img className="preview" src={thumb} alt="matched video frame" loading="lazy" />
          : <video className="preview" src={`${src}#t=${at || 0.1}`} preload="metadata" muted playsInline tabIndex={-1} style={{ pointerEvents: "none" }} />}
        <span className="play">▶ {clock(at)}</span>
      </button>
    );
  else if (hit.kind === "audio")
    preview = (
      <>
        <audio className="player" src={src} controls preload="metadata"
          onLoadedMetadata={(e) => { if (at) e.currentTarget.currentTime = at; }} />
        {hit.segment_kind === "audio" && <div className="small muted">Best match: {clock(hit.loc)}–{clock(hit.loc_end)}</div>}
      </>
    );
  else if (hit.kind === "pdf")
    preview = (
      <button className="thumbbtn" onClick={() => view({ page: hit.loc })} title="Open the PDF here">
        {thumb && <img className="preview" src={thumb} alt={`${hit.file} page ${hit.loc}`} loading="lazy" />}
        <span className="play">{hit.loc ? `▤ page ${hit.loc}` : "▤ open PDF"}</span>
      </button>
    );
  else if (hit.kind === "text")
    preview = <button className="link small" onClick={() => view()}>View file</button>;

  return (
    <div onClick={stop}>
      {preview}
      <div className="small muted openrow">
        {broken && <span className="err">This image can't be shown inline. </span>}
        <a href={openPage} target="_blank" rel="noopener noreferrer">
          {hit.kind === "pdf" && hit.loc ? `open PDF at page ${hit.loc}` : `open ${hit.kind}`} ↗
        </a>
      </div>
    </div>
  );
}

function Hit({ hit, rank, zGate, onView }) {
  const [open, setOpen] = useState(false);
  const zTone = hit.z == null ? "" : hit.z >= zGate ? "hi" : "md";
  const where = { chunk: `chunk ${hit.loc}`, page: `page ${hit.loc}`, page_image: `page ${hit.loc}`, frame: `frame @ ${hit.loc != null ? clock(hit.loc) : ""}`, audio: hit.loc != null ? `@ ${clock(hit.loc)}` : "", image: "", name: "name match" }[hit.segment_kind];
  const text = hit.snippet ? <Snippet text={hit.snippet} /> : hit.segment_kind === "chunk" || hit.segment_kind === "page" ? hit.excerpt : null;
  return (
    <article className="hit" onClick={() => hit.text && setOpen(!open)}>
      <header>
        <span className="rank mono">{rank}</span>
        <span className="kind" style={{ color: KIND_COLOR[hit.kind], borderColor: KIND_COLOR[hit.kind] }}>{hit.kind}</span>
        <h3>{hit.file}</h3>
        <span className="mono dim small">{where}</span>
        <span className="spacer" />
        {hit.z != null && <span className={`badge ${zTone}`} title="standard deviations above this query's average">z {hit.z.toFixed(2)}</span>}
        {hit.cosine != null && <span className="badge md" title="cosine similarity = dot product of unit vectors">cos {hit.cosine.toFixed(3)}</span>}
        {hit.keyword_rank != null && <span className="badge hi" title="rank among files that contain the query's words">kw #{hit.keyword_rank}</span>}
      </header>
      {text && <p>{text}</p>}
      <Media hit={hit} onView={onView} />
      {open && <pre className="chunk">{hit.text}</pre>}
      <footer className="mono small dim">
        fused score {hit.score.toFixed(2)} = max(z,0) + 2·coverage^1.5 &nbsp;·&nbsp; word coverage {Math.round(hit.coverage * 100)}%
      </footer>
    </article>
  );
}

/* ---- file list ----------------------------------------------------------------------------------------------- */

function FileRow({ f, onRemove, onView }) {
  const p = f.progress;
  const pct = p && p.total ? Math.min(100, Math.round((p.done / p.total) * 100)) : 0;
  return (
    <li className={`file ${f.status}`}>
      <div className="line">
        <span className="swatch" style={{ background: KIND_COLOR[f.kind] }} />
        <button className="fname linkname" title={`Open ${f.name}`} onClick={() => onView({ id: f.id, name: f.name, kind: f.kind })}>{f.name}</button>
        {f.sample && <span className="badge md" title="A bundled demo file: always available, can't be deleted">sample</span>}
        <span className="mono dim small">
          {f.status === "ready" && `${f.segments - 1} vec`}
          {f.status === "queued" && "queued"}
          {f.status === "indexing" && (p ? `${p.step}${p.total ? ` ${p.done}/${p.total}` : ""}` : "indexing")}
          {f.status === "error" && "failed"}
        </span>
        {f.sample
          ? <span className="lock" title="Sample files can't be deleted">🔒</span>
          : <button className="x" title="Remove from index" onClick={() => onRemove(f.id)}>×</button>}
      </div>
      {f.status === "indexing" && <div className="track"><div className="track-fill" style={{ width: `${pct}%` }} /></div>}
      {f.status === "error" && <div className="small err">{f.error}</div>}
    </li>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [files, setFiles] = useState([]);
  const [query, setQuery] = useState("");
  const [queryFile, setQueryFile] = useState(null);   // a File used as the query
  const [mode, setMode] = useState("hybrid");
  const [zGate, setZGate] = useState(2.0);
  const [kinds, setKinds] = useState([]);
  const [result, setResult] = useState(null);
  const [upload, setUpload] = useState(null);         // {done, total, skipped:[]}
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [viewing, setViewing] = useState(null);       // the file open in the enlarged viewer
  const pick = useRef(null), pickFolder = useRef(null), pickQuery = useRef(null);

  const refresh = useCallback(async () => {
    const [h, f] = await Promise.all([api.health(), api.files()]);
    setHealth(h);
    setFiles(f);
    setStarting(false);
  }, []);

  // Poll: fast while files are being indexed (progress bars), slow otherwise. Also covers the backend still starting.
  const active = starting || upload || files.some((f) => f.status === "queued" || f.status === "indexing");
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try { await refresh(); } catch { /* backend not up yet */ }
      if (alive) timer = setTimeout(tick, active ? 1000 : 5000);
    };
    let timer = setTimeout(tick, 0);
    return () => { alive = false; clearTimeout(timer); };
  }, [refresh, active]);

  const guard = async (fn) => {
    setError("");
    try { return await fn(); } catch (e) { setError(e.message); }
  };

  const doSearch = useCallback(async (q, m, z, k, qf) => {
    if (!qf && !q.trim()) return;
    await guard(async () => {
      if (qf) setResult({ ...(await api.searchFile(qf, z)), q: "", file: qf });
      else setResult({ ...(await api.search({ query: q, mode: m, z_gate: z, kinds: k.length ? k : null })), q });
    });
  }, []);

  // Re-run when the knobs move, so you can see what they do.
  useEffect(() => {
    if (result) doSearch(result.q, mode, zGate, kinds, result.file);
    // eslint-disable-next-line
  }, [mode, zGate, kinds]);

  // Results go stale as files finish indexing: refresh the current search when the number of searchable rows changes.
  const rows = health?.vectors;
  useEffect(() => {
    if (result) doSearch(result.q, mode, zGate, kinds, result.file);
    // eslint-disable-next-line
  }, [rows]);

  /* ---- uploading: files, a folder, or a dropped mix, sent in batches --------------------------------------- */
  const usable = (f) => {
    const name = f.webkitRelativePath || f.name;
    if (name.split("/").some((p) => p.startsWith("."))) return false;
    const ext = name.slice(name.lastIndexOf(".")).toLowerCase();
    return !health || health.extensions.includes(ext);
  };

  const sendFiles = async (all) => {
    const picked = all.filter(usable);
    const ignored = all.length - picked.length;
    if (!picked.length) { setError(`Nothing to index: ${ignored} file(s) have unsupported types.`); return; }
    const batches = [];
    let cur = [], bytes = 0;
    for (const f of picked) {
      if (cur.length && (cur.length >= BATCH_FILES || bytes + f.size > BATCH_BYTES)) { batches.push(cur); cur = []; bytes = 0; }
      cur.push(f); bytes += f.size;
    }
    if (cur.length) batches.push(cur);
    setUpload({ done: 0, total: picked.length, skipped: [], ignored });
    let done = 0, skipped = [];
    for (const b of batches) {
      await guard(async () => { const r = await api.upload(b); skipped = skipped.concat(r.skipped); });
      done += b.length;
      setUpload({ done, total: picked.length, skipped, ignored });
    }
    await guard(refresh);
    setTimeout(() => setUpload(null), skipped.length || ignored ? 8000 : 800);
  };

  const onDrop = async (e) => {
    e.preventDefault();
    setDragging(false);
    // Dropped folders: walk the entries so their files come along.
    const out = [];
    const walk = async (entry, path) => {
      if (entry.isFile) {
        const file = await new Promise((res) => entry.file(res));
        Object.defineProperty(file, "webkitRelativePath", { value: path + file.name });
        out.push(file);
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        let batch;
        do {
          batch = await new Promise((res) => reader.readEntries(res));
          for (const child of batch) await walk(child, `${path}${entry.name}/`);
        } while (batch.length);
      }
    };
    const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
    if (entries.length) for (const en of entries) await walk(en, "");
    else out.push(...e.dataTransfer.files);
    // a top-level file got an empty relative path: keep its plain name
    sendFiles(out);
  };

  const remove = (id) => guard(async () => { await api.remove(id); await refresh(); });
  const mine = files.filter((f) => !f.sample);
  const clearAll = () => {
    if (!mine.length) return;
    if (!window.confirm(`Delete your ${mine.length} uploaded file(s), their stored copies and their vectors? The sample files stay. This can't be undone.`)) return;
    setResult(null);
    return guard(async () => { await api.removeAll(); await refresh(); });
  };
  const empty = health && health.vectors === 0;
  const pending = files.filter((f) => f.status === "queued" || f.status === "indexing").length;
  const toggleKind = (k) => setKinds((cur) => (cur.includes(k) ? cur.filter((x) => x !== k) : [...cur, k]));

  return (
    <section
      className="screen active"
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setDragging(false); }}
      onDrop={onDrop}
    >
      {viewing && <Viewer target={viewing} onClose={() => setViewing(null)} />}
      {dragging && <div className="dropveil">Drop files, a folder or a .zip to index them</div>}
      <div className="madeby">Made by Ankan</div>
      <div className="topbar">
        <div className="brand">
          <span className="wordmark" aria-label="Rummage">{[..."Rummage"].map((c, i) => <span key={i}>{c}</span>)}</span>
        </div>
        <div className="brand mono">{health ? `${health.model} · ${health.device}` : "connecting…"}</div>
      </div>

      <div className="split wide">
        <div className="main">
          <div className="eyebrow">Multimodal search, no vector database</div>
          <h1 className="h1">Describe it. <em>Find it.</em></h1>

          {starting && (
            <div className="flagbar">Backend is starting. The first run downloads the model (several GB), so this can take a few minutes…</div>
          )}
          {health && !health.ffmpeg && (
            <div className="flagbar">ffmpeg isn't installed on the server, so audio and video files can't be read.</div>
          )}

          <form className="searchbar" onSubmit={(e) => { e.preventDefault(); setQueryFile(null); doSearch(query, mode, zGate, kinds, null); }}>
            <input value={query} onChange={(e) => setQuery(e.target.value)} disabled={empty || !health}
              placeholder={empty ? "Index some files first →" : "Describe what you're looking for…"} />
            <button className="btn" disabled={empty || !query.trim()}>Search</button>
            <button type="button" className="btn ghost" disabled={empty} onClick={() => pickQuery.current.click()}
              title="Use a picture, a sound, a video or a document as the query">Search with a file</button>
            <input ref={pickQuery} type="file" hidden accept={health?.extensions.filter((e) => e !== ".zip").join(",")}
              onChange={(e) => { const f = e.target.files[0]; e.target.value = ""; if (f) { setQueryFile(f); setQuery(""); doSearch("", mode, zGate, kinds, f); } }} />
          </form>

          {result?.file && (
            <div className="small muted" style={{ marginTop: ".7rem" }}>
              Searching by file: <span className="mono">{result.file.name}</span> ·{" "}
              <button className="link" onClick={() => { setResult(null); setQueryFile(null); }}>clear</button>
            </div>
          )}

          <div className="controls">
            <div className="seg" title={queryFile ? "A file query is always meaning-only" : ""}>
              {["hybrid", "meaning", "keywords"].map((m) => (
                <button key={m} className={mode === m ? "on" : ""} onClick={() => setMode(m)} type="button" disabled={!!result?.file}>{m}</button>
              ))}
            </div>
            <label className="gate mono small" title="A file counts as a meaning match only if its best piece scores at least this many standard deviations above the average for this query.">
              z-gate {zGate.toFixed(1)}
              <input type="range" min="0" max="4" step="0.1" value={zGate} onChange={(e) => setZGate(+e.target.value)} />
            </label>
          </div>

          <div className="chips">
            {KINDS.map((k) => (
              <button key={k} className={`chip kindchip ${kinds.includes(k) ? "on" : ""}`} onClick={() => toggleKind(k)}
                style={{ "--k": KIND_COLOR[k] }}>{k}</button>
            ))}
            <span className="chipsep" />
            {EXAMPLES.map((ex) => (
              <button key={ex} className="chip" disabled={empty} onClick={() => { setQuery(ex); setQueryFile(null); doSearch(ex, mode, zGate, kinds, null); }}>{ex}</button>
            ))}
          </div>

          {error && <div className="flagbar err">{error}</div>}

          {result && (
            <div className="results">
              {result.hits.length === 0 ? (
                <div className="nothing">
                  <b>Nothing stands out.</b> No piece of any file beat the z-gate{pending ? " (some files are still being indexed)" : ""}.
                  An honest "no result" instead of the least-bad guess.
                </div>
              ) : (
                result.hits.map((h, i) => <Hit key={h.file_id} hit={h} rank={i + 1} zGate={result.trace.z_gate} onView={setViewing} />)
              )}
            </div>
          )}
        </div>

        <aside className="side-pane">
          <div className="side-scroll">
            <section className="sec">
              <div className="eyebrow">1 · Index</div>
              <div className={`drop ${dragging ? "over" : ""}`} onClick={() => pick.current.click()}>
                <b>Drop anything here</b>
                <span className="small muted">images · audio · video · PDF · text · a folder · a .zip{health && ` (up to ${health.max_upload_mb} MB each)`}</span>
              </div>
              <input ref={pick} type="file" multiple hidden accept={health?.extensions.join(",")}
                onChange={(e) => { const fl = [...e.target.files]; e.target.value = ""; sendFiles(fl); }} />
              <input ref={pickFolder} type="file" multiple hidden webkitdirectory=""
                onChange={(e) => { const fl = [...e.target.files]; e.target.value = ""; sendFiles(fl); }} />
              <div className="row" style={{ marginTop: ".7rem" }}>
                <button className="btn ghost" onClick={() => pickFolder.current.click()}>Choose a folder</button>
                <button className="btn danger" disabled={!mine.length} onClick={clearAll} title="Samples are kept">Delete my files</button>
              </div>
              {upload && (
                <div className="small muted" style={{ marginTop: ".7rem" }}>
                  Uploading {upload.done}/{upload.total}…
                  {upload.ignored > 0 && <div>{upload.ignored} file(s) skipped: unsupported type.</div>}
                  {upload.skipped.slice(0, 5).map((s, i) => <div key={i} className="err">{s.name}: {s.reason}</div>)}
                </div>
              )}
              {pending > 0 && <div className="small muted" style={{ marginTop: ".7rem" }}>Indexing {pending} file(s) in the background. You can search what's ready meanwhile.</div>}
              <ul className="files">
                {files.map((f) => <FileRow key={f.id} f={f} onRemove={remove} onView={setViewing} />)}
                {files.length === 0 && <li className="dim small">Starting up… the sample files will appear here.</li>}
              </ul>
            </section>

            <section className="sec">
              <div className="eyebrow">2 · The matrix in RAM</div>
              {health && (
                <div className="stats mono">
                  <div><b>{health.vectors}</b><small>rows (vectors)</small></div>
                  <div><b>{health.dimension}</b><small>columns</small></div>
                  <div><b>{health.matrix_dtype}</b><small>dtype</small></div>
                  <div><b>{health.matrix_bytes < 1e6 ? `${(health.matrix_bytes / 1024).toFixed(1)} KB` : `${mb(health.matrix_bytes)} MB`}</b><small>memory</small></div>
                </div>
              )}
              {health && (
                <div className="mix small mono">
                  {Object.entries(health.by_modality).map(([m, n]) => <span key={m}>{m} {n}</span>)}
                </div>
              )}
              <p className="muted small">
                One row per piece: a text chunk, a PDF page, an image, a video frame, a 30 s audio window. Text, pictures and sound share one
                768-dimensional space, so a text query is a dot product against every row, whatever it came from.
              </p>
            </section>

            <section className="sec">
              <div className="eyebrow">3 · Last search, under the hood</div>
              {result ? (
                <>
                  <Histogram trace={result.trace} />
                  <div className="legend small muted">
                    <span><i style={{ background: "var(--accent)" }} />above gate</span>
                    <span><i style={{ background: "var(--muted)" }} />query average</span>
                    <span><i style={{ background: "var(--warn)" }} />gate (z = {result.trace.z_gate.toFixed(1)})</span>
                  </div>
                  <div className="stats mono">
                    <div><b>{result.trace.rows_scanned}</b><small>rows scored</small></div>
                    <div><b>{result.trace.meaning_ms} ms</b><small>dot products</small></div>
                    <div><b>{result.trace.words_ms} ms</b><small>keywords (FTS5)</small></div>
                    <div><b>{result.trace.std.toFixed(3)}</b><small>σ of cosines</small></div>
                  </div>
                  {Object.keys(result.trace.modality_means).length > 0 && (
                    <p className="small muted">Average cosine per kind of vector (subtracted before ranking):{" "}
                      <span className="mono">{Object.entries(result.trace.modality_means).map(([m, v]) => `${m} ${v.toFixed(2)}`).join(" · ")}</span></p>
                  )}
                  {result.trace.terms.length > 0 && (
                    <p className="small muted">Keyword terms: <span className="mono">{result.trace.terms.join(", ")}</span></p>
                  )}
                  {result.trace.kind_hints.length > 0 && (
                    <p className="small muted">The query names a kind of file, so these get a small boost: <span className="mono">{result.trace.kind_hints.join(", ")}</span></p>
                  )}
                </>
              ) : (
                <p className="muted small">Run a search to see every score the query produced.</p>
              )}
            </section>
          </div>
        </aside>
      </div>
    </section>
  );
}
