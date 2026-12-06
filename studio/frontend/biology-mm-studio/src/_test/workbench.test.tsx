// @vitest-environment jsdom
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DesktopViewerControls } from '../components/DesktopViewerControls.js';
import { TrajectoryTransport } from '../components/TrajectoryTransport.js';
import type { BiologyMmStudioStore, StudioStoreState } from '../studio-store.js';

let container: HTMLDivElement;
let root: Root;

function button(name: string) {
  const found = Array.from(container.querySelectorAll<HTMLButtonElement>('button'))
    .find((element) => (element.getAttribute('aria-label') ?? element.textContent) === name);
  if (!found) throw new Error(`Missing button ${name}`);
  return found;
}

beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

it('opens a selected native viewer only when Studio reports that viewer available', async () => {
  const fetch = vi.fn(async (url: string) => {
    if (url === '/api/native-viewers') {
      return Response.json({
        pymol: { available: true, message: 'PyMOL is available locally.' },
        chimerax: { available: false, message: 'ChimeraX is unavailable.' },
      });
    }
    return Response.json({ message: 'Started PyMOL. The viewer will request a trajectory snapshot from Studio.' });
  });
  vi.stubGlobal('fetch', fetch);
  await act(() => root.render(
    <DesktopViewerControls sessionId="session/1" live={false} busy={false} sessionBusy={false}
      onBusy={() => {}} stopRun={() => {}} />,
  ));

  await act(() => button('PyMOL').click());
  expect(button('Open trajectory').disabled).toBe(false);
  await act(() => button('Open trajectory').click());
  expect(fetch).toHaveBeenCalledWith('/api/sessions/session%2F1/native-viewers/pymol', expect.objectContaining({
    method: 'POST',
    body: JSON.stringify({ mode: 'trajectory' }),
  }));
  expect(container.textContent).toContain('Started PyMOL.');
  await act(() => button('UCSF ChimeraX').click());
  expect(button('Open structure').disabled).toBe(true);
  expect(button('Download structure script').disabled).toBe(false);
  expect(button('Download trajectory script').disabled).toBe(false);
  expect(button('Download trajectory ZIP').disabled).toBe(false);
});

it('seeks actual retained steps and stops recorded replay when the backend rejects a seek', async () => {
  const scrub = vi.fn(async () => false);
  const store = { scrub, setPlaying: vi.fn() } as unknown as BiologyMmStudioStore;
  const state = {
    sessionId: 'session-1',
    isPlaying: false,
    frameStats: { wsConnected: true },
    metrics: { step: 28, time_ps: 0.056, history_steps: [3, 11, 28] },
  } as StudioStoreState;
  await act(() => root.render(<TrajectoryTransport store={store} state={state} suspended={false} />));
  const range = container.querySelector('input[type="range"]');
  expect(range?.getAttribute('aria-valuetext')).toBe('Step 28');
  await act(() => button('Play recorded trajectory').click());
  expect(scrub).toHaveBeenCalledTimes(1);
  expect(scrub).toHaveBeenCalledWith(3);
  expect(button('Play recorded trajectory').disabled).toBe(false);
});
