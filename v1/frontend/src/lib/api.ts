export function apiUrl(path: string) {
  return 'api' + path;
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), {
    ...init,
    headers: { ...(init?.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}), ...init?.headers },
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : Array.isArray(data.detail) ? data.detail.map((d: { msg: string }) => d.msg).join('. ') : `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

export function uploadMedia(data: FormData, progress: (value: number) => void): Promise<{ id: string }> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', apiUrl('/recordings'));
    request.upload.onprogress = e => { if (e.lengthComputable) progress(e.loaded / e.total * 100); };
    request.onload = () => {
      let body;
      try { body = JSON.parse(request.responseText); } catch { reject(new Error('The server returned an unreadable response.')); return; }
      if (request.status >= 200 && request.status < 300) resolve(body);
      else reject(new Error(typeof body.detail === 'string' ? body.detail : `Upload failed (${request.status}).`));
    };
    request.onerror = () => reject(new Error('Could not reach the local server. Check that FastAPI is running.'));
    request.send(data);
  });
}

export async function exportMedia(id: string, format: string, target?: string) {
  const response = await fetch(apiUrl(`/recordings/${id}/export`), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ format, target: target || null }) });
  if (!response.ok) {
    const error = await response.json(); throw new Error(error.detail || 'Export failed');
  }
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = `resonance-${id.slice(0, 8)}.${format}`; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function time(seconds: number) {
  const value = Math.max(0, Math.floor(seconds));
  return value >= 3600 ? `${Math.floor(value / 3600)}:${String(Math.floor(value / 60) % 60).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}` : `${Math.floor(value / 60)}:${String(value % 60).padStart(2, '0')}`;
}

