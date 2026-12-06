export type DesktopViewer = 'pymol' | 'chimerax';
export type DesktopViewerMode = 'structure' | 'trajectory';

export const desktopViewerNames: Record<DesktopViewer, string> = {
  pymol: 'PyMOL',
  chimerax: 'UCSF ChimeraX',
};

export interface DesktopViewerStatus {
  available: boolean;
  message: string;
}

export async function requestViewerResponse(url: string, init?: RequestInit) {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail: string | undefined;
    try {
      const payload = await response.json() as { detail?: unknown };
      if (typeof payload.detail === 'string') detail = payload.detail;
    } catch {
      // Reverse proxies may return an HTML error page.
    }
    throw new Error(detail ?? `Studio request failed (HTTP ${response.status}).`);
  }
  return response;
}

export async function getDesktopViewerStatus(signal: AbortSignal) {
  const response = await requestViewerResponse('/api/native-viewers', { signal });
  const status = await response.json() as Partial<Record<DesktopViewer, DesktopViewerStatus>>;
  return status;
}

export async function launchDesktopViewer(sessionId: string, viewer: DesktopViewer, mode: DesktopViewerMode) {
  const response = await requestViewerResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/native-viewers/${viewer}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    },
  );
  return await response.json() as { message: string };
}

function download(blob: Blob, filename: string) {
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export async function downloadDesktopReplay(sessionId: string) {
  const response = await requestViewerResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/native-viewers/snapshot?mode=trajectory`,
  );
  download(await response.blob(), 'biology-mm-trajectory.zip');
}

export async function downloadDesktopViewerScript(sessionId: string, viewer: DesktopViewer, mode: DesktopViewerMode) {
  const response = await requestViewerResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/native-viewers/${viewer}/script?mode=${mode}`,
  );
  download(await response.blob(), `biology-mm-${viewer}-${mode}.py`);
}
