import { useEffect, useMemo, useRef, useState } from 'react';
import type { BiologyMmStudioStore, StudioStoreState } from '../studio-store.js';

export function TrajectoryTransport({ store, state, suspended }: {
  store: BiologyMmStudioStore | null;
  state: StudioStoreState | null;
  suspended: boolean;
}) {
  const history = state?.metrics?.history_steps;
  const steps = useMemo(() => Array.from(new Set(history ?? [])).sort((a, b) => a - b), [history]);
  const currentStep = state?.metrics?.step;
  const activeIndex = Math.max(0, steps.findLastIndex((step) => step <= (currentStep ?? -1)));
  const pointerSeeking = useRef(false);
  const [draftIndex, setDraftIndex] = useState<number | null>(null);
  const [seeking, setSeeking] = useState(false);
  const [replaying, setReplaying] = useState(false);
  const sliderIndex = Math.min(draftIndex ?? activeIndex, Math.max(0, steps.length - 1));
  const nextStep = steps[activeIndex + 1];
  const connected = Boolean(state?.sessionId && state.frameStats.wsConnected);
  const locked = !connected || suspended || state?.isBusy || state?.isLoading || state?.codeRunning || seeking;
  const live = Boolean(state?.isPlaying);

  useEffect(() => {
    setReplaying(false);
    setDraftIndex(null);
  }, [state?.sessionId]);

  useEffect(() => {
    if (!replaying || locked || live || !store) return;
    if (nextStep === undefined) {
      setReplaying(false);
      return;
    }

    const timer = window.setTimeout(() => {
      setSeeking(true);
      void store.scrub(nextStep).then((ok) => {
        if (!ok) setReplaying(false);
      }).finally(() => setSeeking(false));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [replaying, locked, live, store, nextStep]);

  async function seek(index: number) {
    if (!store || locked || steps[index] === undefined) return false;
    setReplaying(false);
    setSeeking(true);
    try {
      return await store.scrub(steps[index]);
    } finally {
      setSeeking(false);
      setDraftIndex(null);
    }
  }

  return (
    <section className="bmm-timeline" aria-label="Trajectory transport">
      <div className="bmm-timeline-title">
        <div>
          <h2>Trajectory</h2>
          <span>{steps.length ? `${steps.length.toLocaleString()} retained frames` : 'No recorded frames'}</span>
        </div>
        <span className="bmm-timeline-position">
          Step <strong>{currentStep?.toLocaleString() ?? '—'}</strong>
          <span className="bmm-time-separator" aria-hidden="true"> / </span>
          {state?.metrics ? `${state.metrics.time_ps.toFixed(3)} ps` : '— ps'}
        </span>
      </div>
      <div className="bmm-transport">
        <div className="bmm-replay-buttons">
          <button type="button" title="First retained frame" aria-label="First retained frame"
            disabled={locked || !activeIndex} onClick={() => void seek(0)}>│◀</button>
          <button type="button" className={replaying ? 'bmm-selected' : ''} disabled={locked || steps.length < 2}
            aria-label={replaying ? 'Pause trajectory replay' : 'Play recorded trajectory'}
            onClick={() => {
              if (replaying) {
                setReplaying(false);
                return;
              }
              store?.setPlaying(false);
              if (nextStep === undefined) {
                void seek(0).then(setReplaying);
              } else {
                setReplaying(true);
              }
            }}>{replaying ? 'Ⅱ' : '▶'}</button>
          <button type="button" title="Last retained frame" aria-label="Last retained frame"
            disabled={locked || nextStep === undefined} onClick={() => void seek(steps.length - 1)}>▶│</button>
        </div>
        <div className="bmm-range">
          <input type="range" min={0} max={Math.max(0, steps.length - 1)} step={1} value={sliderIndex}
            aria-label="Retained trajectory frame" aria-valuetext={steps.length ? `Step ${steps[sliderIndex]}` : undefined}
            disabled={locked || steps.length < 2}
            onChange={(event) => {
              const index = Number(event.currentTarget.value);
              if (pointerSeeking.current) setDraftIndex(index);
              else void seek(index);
            }}
            onPointerDown={(event) => {
              pointerSeeking.current = true;
              event.currentTarget.setPointerCapture(event.pointerId);
            }}
            onPointerUp={(event) => {
              pointerSeeking.current = false;
              if (draftIndex !== null) void seek(Number(event.currentTarget.value));
            }}
            onPointerCancel={() => { pointerSeeking.current = false; setDraftIndex(null); }}
            onBlur={() => setDraftIndex(null)} />
          <div className="bmm-range-labels">
            <span>{steps[0]?.toLocaleString() ?? '—'}</span>
            {draftIndex !== null && <output>Step {steps[sliderIndex]?.toLocaleString()}</output>}
            <span>{steps.at(-1)?.toLocaleString() ?? '—'}</span>
          </div>
        </div>
        <button type="button" disabled={locked || live || replaying} onClick={() => void store?.step()}>
          Step
        </button>
        <button type="button" className="bmm-primary" disabled={locked || replaying}
          onClick={() => store?.setPlaying(!live)}>{live ? 'Pause run' : 'Run live'}</button>
      </div>
    </section>
  );
}
