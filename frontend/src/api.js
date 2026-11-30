export async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data.error) msg = data.error;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function apiUpload(path, file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(path, { method: 'POST', body: formData });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Upload failed (${res.status})`);
  }
  return data;
}

/**
 * Exports any Recharts SVG inside a container element as a crisp PNG file.
 */
export function exportContainerChartPng(containerEl, filename = 'greenpulse-chart.png', title = '') {
  if (!containerEl) return false;
  const svg = containerEl.querySelector('svg.recharts-surface') || containerEl.querySelector('svg');
  if (!svg) return false;

  const rect = svg.getBoundingClientRect();
  const width = Math.max(rect.width || 800, 640);
  const height = Math.max(rect.height || 340, 280);
  const headerH = title ? 42 : 16;

  const cloned = svg.cloneNode(true);
  cloned.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  cloned.setAttribute('width', String(width));
  cloned.setAttribute('height', String(height));

  const svgStr = new XMLSerializer().serializeToString(cloned);
  const blob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);

  const img = new Image();
  img.onload = () => {
    const scale = 2;
    const canvas = document.createElement('canvas');
    canvas.width = width * scale;
    canvas.height = (height + headerH) * scale;
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height + headerH);

    if (title) {
      ctx.fillStyle = '#0f172a';
      ctx.font = '600 13px Inter, system-ui, sans-serif';
      ctx.fillText(`GREENPULSE · ${title}`, 16, 26);
    }

    ctx.drawImage(img, 0, headerH, width, height);
    URL.revokeObjectURL(url);

    const a = document.createElement('a');
    a.download = filename;
    a.href = canvas.toDataURL('image/png');
    a.click();
  };
  img.src = url;
  return true;
}
