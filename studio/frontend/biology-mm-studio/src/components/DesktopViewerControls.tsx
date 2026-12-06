import { useEffect, useState } from 'react';
import {
  desktopViewerNames, downloadDesktopReplay, downloadDesktopViewerScript, getDesktopViewerStatus, launchDesktopViewer,
  type DesktopViewer, type DesktopViewerMode, type DesktopViewerStatus,
} from '../desktop-viewers.js';

export function DesktopViewerControls({ sessionId, live, busy, sessionBusy, onBusy, stopRun }: {
  sessionId: string | null;
  live: boolean;
  busy: boolean;
  sessionBusy: boolean;
  onBusy: (busy: boolean) => void;
  stopRun: () => void;
}) {
  const [viewer, setViewer] = useState<DesktopViewer | null>(null);
  const [statuses, setStatuses] = useState<Partial<Record<DesktopViewer, DesktopViewerStatus>>>({});
  const [checking, setChecking] = useState(false);
  const [message, setMessage] = useState('');
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!viewer) return;
    const abort = new AbortController();
    setChecking(true);
    void getDesktopViewerStatus(abort.signal).then((next) => {
      if (!abort.signal.aborted) setStatuses(next);
    }).catch(() => {
      if (!abort.signal.aborted) setStatuses({});
    }).finally(() => {
      if (!abort.signal.aborted) setChecking(false);
    });
    return () => abort.abort();
  }, [viewer]);

  useEffect(() => {
    setMessage('');
    setFailed(false);
  }, [sessionId, viewer]);

  async function perform(action: () => Promise<string>) {
    onBusy(true);
    setMessage('');
    setFailed(false);
    try {
      setMessage(await action());
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'The desktop viewer request failed.');
      setFailed(true);
    } finally {
      onBusy(false);
    }
  }

  function downloadScript(mode: DesktopViewerMode) {
    if (!sessionId || !viewer) return;
    void perform(async () => {
      await downloadDesktopViewerScript(sessionId, viewer, mode);
      return `Run the script inside ${desktopViewerNames[viewer]} while this Studio session is open.`;
    });
  }

  const status = viewer ? statuses[viewer] : undefined;
  return (
    <div className="bmm-desktop">
      <div className="bmm-view-choices" aria-label="Molecular viewers">
        <button type="button" aria-pressed={!viewer} className={!viewer ? 'bmm-selected' : ''}
          disabled={busy} onClick={() => setViewer(null)}>Mol* <span>Browser</span></button>
        {(Object.keys(desktopViewerNames) as DesktopViewer[]).map((name) => (
          <button type="button" key={name} aria-pressed={viewer === name} aria-controls="bmm-desktop-options"
            className={viewer === name ? 'bmm-selected' : ''} disabled={busy} onClick={() => setViewer(viewer === name ? null : name)}>
            {desktopViewerNames[name]}
          </button>
        ))}
      </div>
      {viewer && <section className="bmm-desktop-options" id="bmm-desktop-options" aria-label={`${desktopViewerNames[viewer]} options`}>
        <div>
          <h3>{desktopViewerNames[viewer]} desktop viewer</h3>
          <p>{checking ? 'Checking local availability…' : status?.message ?? 'Desktop launch is unavailable from this Studio server.'}</p>
          {live && <p>Pause the live run before exporting a trajectory.</p>}
        </div>
        <div className="bmm-desktop-actions">
          <button type="button" disabled={busy || sessionBusy || !sessionId || !status?.available || checking}
            onClick={() => { if (sessionId) void perform(async () => (await launchDesktopViewer(sessionId, viewer, 'structure')).message); }}>
            Open structure
          </button>
          <button type="button" disabled={busy || sessionBusy || !sessionId || !status?.available || checking || live}
            onClick={() => { if (sessionId) void perform(async () => (await launchDesktopViewer(sessionId, viewer, 'trajectory')).message); }}>
            Open trajectory
          </button>
          <button type="button" disabled={busy || sessionBusy || !sessionId || live}
            onClick={() => {
              if (sessionId) void perform(async () => {
                await downloadDesktopReplay(sessionId);
                return 'Trajectory ZIP prepared with topology.pdb and trajectory.dcd.';
              });
            }}>Download trajectory ZIP</button>
          <button type="button" disabled={busy || sessionBusy || !sessionId || checking || !status}
            onClick={() => downloadScript('structure')}>Download structure script</button>
          <button type="button" disabled={busy || sessionBusy || !sessionId || checking || !status}
            onClick={() => downloadScript('trajectory')}>Download trajectory script</button>
          {live && <button type="button" onClick={stopRun}>Pause run</button>}
        </div>
        <p role={failed ? 'alert' : 'status'} className={failed ? 'bmm-danger-text' : ''}>
          {busy ? 'Preparing molecular data…' : message}
        </p>
      </section>}
    </div>
  );
}
