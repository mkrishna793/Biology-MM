import {
  Component,
  useCallback,
  useState,
  useSyncExternalStore,
  type ChangeEvent,
  type ErrorInfo,
  type ReactNode,
} from 'react';
import { MolstarViewport } from './components/MolstarViewport.js';
import { DesktopViewerControls } from './components/DesktopViewerControls.js';
import { TrajectoryTransport } from './components/TrajectoryTransport.js';
import { WorkbenchEditor } from './components/WorkbenchEditor.js';
import type { BiologyMmStudioStore, StudioStoreState } from './studio-store.js';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class StudioErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  override state: ErrorBoundaryState = {
    hasError: false,
    message: '',
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error.message || 'Unexpected rendering error in Biology-MM Studio.',
    };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('[Biology-MM Studio] Uncaught UI error:', error, info);
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, message: '' });
  };

  override render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="bmm-studio-root" role="alert">
          <div className="bmm-error-banner">
            <span>Studio Error: {this.state.message}</span>
            <button type="button" onClick={this.handleReset}>
              Recover Studio
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const subscribeWithoutStore = () => () => {};
const emptySnapshot = () => null;

function SessionFacts({ state }: { state: StudioStoreState | null }) {
  const metrics = state?.metrics;
  if (!metrics) return null;
  const presetUnits = state?.presets.find((preset) => preset.id === state.activePresetId)?.units;
  const energyUnit = (metrics.energy_unit === 'reduced' ? 'reduced units' : metrics.energy_unit) ?? (presetUnits === 'md' ? 'kJ/mol' : presetUnits === 'reduced' ? 'reduced units' : null);

  return (
    <dl className="bmm-session-facts" aria-label="Simulation metrics">
      <div><dt>Atoms</dt><dd>{metrics.n_atoms.toLocaleString()}</dd></div>
      <div>
        <dt>Engine</dt>
        <dd>{metrics.force_model ? `${metrics.force_model.backend} · ${metrics.force_model.platform}` : metrics.backend || '—'}</dd>
      </div>
      {metrics.force_model && <div><dt>Nonbonded</dt><dd>{metrics.force_model.nonbonded_method}</dd></div>}
      {metrics.force_model?.kind === 'authored_amber' && metrics.force_model.initial_velocities && (
        <div><dt>Initial velocities</dt><dd>{metrics.force_model.initial_velocities === 'restart' ? 'Restart file' : 'Thermal draw'}</dd></div>
      )}
      {energyUnit && Number.isFinite(metrics.potential_energy) &&
        <div><dt>Potential energy</dt><dd>{metrics.potential_energy.toLocaleString(undefined, { maximumFractionDigits: 2 })} {energyUnit}</dd></div>}
    </dl>
  );
}

function Workbench() {
  const [store, setStore] = useState<BiologyMmStudioStore | null>(null);
  const [desktopBusy, setDesktopBusy] = useState(false);
  const handleStoreReady = useCallback((next: BiologyMmStudioStore | null) => setStore(next), []);
  const state = useSyncExternalStore(
    store?.subscribe ?? subscribeWithoutStore,
    store?.getSnapshot ?? emptySnapshot,
    store?.getSnapshot ?? emptySnapshot,
  );
  const engineBusy = Boolean(state?.isLoading || state?.isBusy || state?.codeRunning);
  const connection = state?.frameStats.wsConnected ? 'Stream connected' :
    state?.isLoading ? 'Connecting' : state?.capabilities ? 'Engine available' : 'Engine disconnected';

  function openStructure(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = '';
    if (files.length && store) void store.uploadStructureFile(files[0], undefined, files.slice(1));
  }

  return (
    <div className="bmm-studio-root bmm-workbench">
      <header className="bmm-workbench-header">
        <div className="bmm-brand">
          <span className="bmm-brand-mark" aria-hidden="true">B</span>
          <h1>Biology-MM <span>Studio</span></h1>
        </div>
        <div className="bmm-header-tools">
          <span className="bmm-connection" data-connected={Boolean(state?.frameStats.wsConnected)}>
            <span aria-hidden="true" />{connection}
          </span>
          <label className="bmm-upload" data-disabled={!state?.capabilities || engineBusy || desktopBusy}>
            <input type="file" multiple accept=".pdb,.ent,.cif,.mmcif,.gro,.xyz,.data,.prmtop,.parm7,.inpcrd,.rst7,.psf,.json,.crd"
              aria-label="Open structure files" disabled={!state?.capabilities || engineBusy || desktopBusy}
              onChange={openStructure} />
            Open structure
          </label>
        </div>
      </header>
      {state?.error && (
        <div className="bmm-workbench-error" role="alert">
          <span>{state.error}</span>
          <button type="button" onClick={() => store?.clearError()} aria-label="Dismiss engine error">×</button>
        </div>
      )}
      <main className="bmm-workbench-content">
        <section className="bmm-visualization" aria-label="Molecular structure workbench">
          <div className="bmm-viewport-heading">
            <div className="bmm-structure-title">
              <span>Structure</span>
              <h2 title={state?.sessionTitle}>{state?.sessionId ? state.sessionTitle : 'Molecular viewport'}</h2>
            </div>
            <DesktopViewerControls sessionId={state?.sessionId ?? null} live={Boolean(state?.isPlaying)}
              busy={desktopBusy} sessionBusy={engineBusy} onBusy={setDesktopBusy} stopRun={() => store?.setPlaying(false)} />
          </div>
          <div className="bmm-canvas-region">
            <MolstarViewport onStoreReady={handleStoreReady} />
          </div>
          <SessionFacts state={state} />
          <TrajectoryTransport store={store} state={state} suspended={desktopBusy} />
        </section>
        <WorkbenchEditor store={store} state={state} />
      </main>
    </div>
  );
}

export function App() {
  return <StudioErrorBoundary><Workbench /></StudioErrorBoundary>;
}

export default App;
