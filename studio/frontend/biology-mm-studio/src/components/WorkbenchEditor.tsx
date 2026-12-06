import { useRef, useState, type KeyboardEvent } from 'react';
import type { BiologyMmStudioStore, StudioStoreState } from '../studio-store.js';

export function WorkbenchEditor({ store, state }: {
  store: BiologyMmStudioStore | null;
  state: StudioStoreState | null;
}) {
  const [draft, setDraft] = useState('');
  const lineNumbers = useRef<HTMLDivElement>(null);
  const code = state?.codeText ?? draft;
  const result = state?.codeRunResult;
  const canRun = Boolean(store && state?.capabilities && !state.isBusy && !state.isPlaying && !state.codeRunning && code.trim());
  const setCode = (value: string) => store ? store.setCodeText(value) : setDraft(value);

  function handleKeys(event: KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      event.preventDefault();
      if (canRun) void store?.runCode();
    }
  }

  return (
    <aside className={`bmm-editor${state?.wideCodeEditorOpen ? ' bmm-editor-expanded' : ''}`} aria-label="Simulation model editor"
      onKeyDown={(event) => { if (event.key === 'Escape') store?.setWideCodeEditorOpen(false); }}>
      <div className="bmm-panel-heading">
        <div>
          <h2>Model editor</h2>
          <p>Run trusted Python on the local Studio engine.</p>
        </div>
        <button type="button" className="bmm-editor-expand" disabled={!store} aria-expanded={Boolean(state?.wideCodeEditorOpen)}
          onClick={() => store?.setWideCodeEditorOpen(!state?.wideCodeEditorOpen)}>
          {state?.wideCodeEditorOpen ? 'Dock editor' : 'Expand'}
        </button>
      </div>
      <div className="bmm-editor-actions">
        <select aria-label="Python model template" value="" disabled={!state?.presets.length}
          onChange={(event) => {
            const selected = state?.presets.find((preset) => preset.id === event.target.value);
            if (selected) setCode(selected.code_template);
          }}>
          <option value="">Load template</option>
          {state?.presets.map((preset) => <option key={preset.id} value={preset.id}>{preset.title}</option>)}
        </select>
        <button type="button" disabled={!state?.sessionId || state.metrics?.force_model?.kind === 'authored_amber'} onClick={() => store?.insertActiveStructureSnippet()}>
          Use active structure
        </button>
      </div>
      <div className="bmm-code">
        <div className="bmm-code-gutter" ref={lineNumbers} aria-hidden="true">
          {code.split('\n').map((_, index) => <div key={index}>{index + 1}</div>)}
        </div>
        <textarea aria-label="Python model source" value={code} spellCheck={false} autoCapitalize="off"
          autoComplete="off" wrap="off" placeholder="# Write a model or load a template"
          onChange={(event) => setCode(event.target.value)} onKeyDown={handleKeys}
          onScroll={(event) => { if (lineNumbers.current) lineNumbers.current.scrollTop = event.currentTarget.scrollTop; }} />
      </div>
      <div className="bmm-run-bar">
        <button type="button" className="bmm-primary" disabled={!canRun} onClick={() => void store?.runCode()}>
          {state?.codeRunning ? 'Running model…' : 'Run model'}
        </button>
        <kbd>Ctrl / ⌘ + Enter</kbd>
      </div>
      <section className="bmm-console" aria-label="Python execution output" aria-live="polite">
        <div className="bmm-console-heading">
          <h3>Output</h3>
          {state?.codeRunning ? <span>Running</span> : result && (
            <span className={result.ok ? 'bmm-success-text' : 'bmm-danger-text'}>
              {result.ok ? 'Completed' : 'Failed'} · {result.elapsed_ms.toFixed(0)} ms
            </span>
          )}
        </div>
        {result?.stdout && <pre>{result.stdout}</pre>}
        {result?.stderr && <pre className="bmm-danger-text">{result.stderr}</pre>}
        {result?.error && result.error !== result.stderr && <pre className="bmm-danger-text">{result.error}</pre>}
        {!result && <p>Output and errors appear here.</p>}
        {result && !result.stdout && !result.stderr && !result.error && <p>No console output.</p>}
      </section>
    </aside>
  );
}
