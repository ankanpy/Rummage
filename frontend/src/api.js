async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${res.status} ${res.statusText}`);
  }
  return res.json();
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request("/api/health"),
  files: () => request("/api/files"),
  // `files` are File objects; a folder pick sends each file's relative path as its name.
  upload: (files) => {
    const form = new FormData();
    for (const f of files) form.append("files", f, f.webkitRelativePath || f.name);
    return request("/api/upload", { method: "POST", body: form });
  },
  removeAll: () => request("/api/files", { method: "DELETE" }),
  remove: (id) => request(`/api/files/${id}`, { method: "DELETE" }),
  search: (body) => request("/api/search", json(body)),
  searchFile: (file, zGate) => {
    const form = new FormData();
    form.append("file", file);
    form.append("z_gate", String(zGate));
    return request("/api/search/file", { method: "POST", body: form });
  },
  rawUrl: (id) => `/api/files/${id}/raw`,
  thumbUrl: (segmentId) => `/api/segments/${segmentId}/thumb`,
};
