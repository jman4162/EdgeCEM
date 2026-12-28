import { Component, StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { LocalApp } from './app/LocalApp';
import { load } from './data/decode';
import type { Payload } from './data/types';
import { opening, useChoices } from './store';
import './style.css';

function Problem({ text }: { text: string }) {
  return (
    <div className="failure" role="alert">
      <h1>This page cannot show its data</h1>
      <p>{text}</p>
    </div>
  );
}

/** A view that breaks must say so, not leave an old or empty picture. */
class Guard extends Component<{ children: ReactNode }, { text: string | null }> {
  override state = { text: null as string | null };
  static getDerivedStateFromError(error: unknown) {
    return { text: error instanceof Error ? error.message : String(error) };
  }
  override render() {
    return this.state.text === null ? this.props.children : <Problem text={this.state.text} />;
  }
}

async function start(): Promise<void> {
  const root = createRoot(document.getElementById('root') ?? document.body);
  try {
    const slot = document.getElementById('edgecem-payload');
    const payload = JSON.parse(slot?.textContent ?? 'null') as Payload | null;
    if (!payload) {
      throw new Error('It was built without any. Use "edgecem report" to make a page for a run.');
    }
    if (payload.kind === 'edgecem-app') {
      root.render(
        <StrictMode>
          <Guard>
            <LocalApp />
          </Guard>
        </StrictMode>,
      );
      return;
    }
    const loaded = await load(payload);
    slot?.remove(); // megabytes of text that nothing needs any more
    if (loaded.run) useChoices.getState().set(opening(loaded.run.view.scan));
    document.title = loaded.run ? `${loaded.run.name}, EdgeCEM` : 'Build a radome';
    root.render(
      <StrictMode>
        <Guard>
          <App {...loaded} />
        </Guard>
      </StrictMode>,
    );
  } catch (error) {
    root.render(<Problem text={error instanceof Error ? error.message : String(error)} />);
  }
}

void start();
