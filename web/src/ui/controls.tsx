import { useId, type ReactNode } from 'react';

interface ChoiceProps<T extends string | number> {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  hideLabel?: boolean;
}

/** A row of buttons of which one is on. Arrow keys move between them, as in any radio group. */
export function Choice<T extends string | number>(props: ChoiceProps<T>) {
  const name = useId();
  return (
    <fieldset className="choice">
      <legend className={props.hideLabel ? 'unseen' : undefined}>{props.label}</legend>
      <div className="choice-row">
        {props.options.map((o) => (
          <label key={o.value} className={o.value === props.value ? 'on' : undefined}>
            <input
              type="radio"
              name={name}
              checked={o.value === props.value}
              onChange={() => props.onChange(o.value)}
            />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  text: string;
  onChange: (value: number) => void;
  marks?: number[];
}

export function Slider(props: SliderProps) {
  const id = useId();
  return (
    <div className="slider">
      <label htmlFor={id}>{props.label}</label>
      <output htmlFor={id}>{props.text}</output>
      <input
        id={id}
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        aria-valuetext={props.text}
        list={props.marks ? `${id}-marks` : undefined}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
      {props.marks && (
        <datalist id={`${id}-marks`}>
          {props.marks.map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
      )}
    </div>
  );
}

export function PlayButton({ playing, onChange }: { playing: boolean; onChange: () => void }) {
  return (
    <button type="button" className="play" onClick={onChange} aria-pressed={playing}>
      <svg viewBox="0 0 16 16" aria-hidden="true">
        {playing ? <path d="M4 3h3v10H4zM9 3h3v10H9z" /> : <path d="M4 2.5v11l9-5.5z" />}
      </svg>
      {playing ? 'Pause the wave' : 'Play the wave'}
    </button>
  );
}

export function Readout({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="readout">
      <dt>{name}</dt>
      <dd>{children}</dd>
    </div>
  );
}
