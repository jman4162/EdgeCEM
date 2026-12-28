import { useCallback, useState } from 'react';
import { Stage } from './stage';

/** A stage on a canvas for as long as the canvas is on the page. `error` says why there is none. */
export function useStage() {
  const [stage, setStage] = useState<Stage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canvas = useCallback((element: HTMLCanvasElement | null) => {
    if (!element) return;
    let made: Stage;
    try {
      made = new Stage(element);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    setStage(made);
    return () => {
      made.dispose();
      setStage(null);
    };
  }, []);
  return { canvas, stage, error };
}
