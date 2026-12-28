import type { Labels } from '../data/types';
import { sentence } from './format';

/** What limits a result. It is part of every view, and there is no way to close it. */
export function Trust({ of }: { of: Labels }) {
  const good = of.status === 'ok';
  return (
    <div className={good ? 'trust' : 'trust suspect'} role={good ? undefined : 'alert'}>
      <svg viewBox="0 0 20 20" aria-hidden="true">
        {good ? (
          <path d="M4 10.5l4 4 8-9" fill="none" strokeWidth="2.4" />
        ) : (
          <path d="M10 2.5L18.5 17h-17zM10 8v4.5M10 14v1.2" fill="none" strokeWidth="2" />
        )}
      </svg>
      <p>{sentence(of.label)}.</p>
    </div>
  );
}
