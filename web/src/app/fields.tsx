/** Fields that hold what a person types until it makes sense, and say so when it does not. */

import { useEffect, useId, useState } from 'react';
import { parse, parseList, show } from './design';
import { fault as report } from './state';

interface TextProps {
  label: string;
  /** What a screen reader says, where the label alone could be one of many. */
  name?: string;
  /** What to show when nobody is typing. */
  shown: string;
  /** Takes the text, or returns what is wrong with it. */
  take: (text: string) => string | null;
  unit?: string;
  wide?: boolean;
  /** Not part of the design, so that wrong text here is no reason to refuse to solve it. */
  aside?: boolean;
}

export function TextField({ label, name, shown, take, unit, wide, aside }: TextProps) {
  const id = useId();
  const [typed, setTyped] = useState<{ text: string; fault: string | null; over: string } | null>(
    null,
  );
  // wrong text belongs to the value it was typed over, and goes when that is changed elsewhere
  const draft = typed && (typed.fault === null || typed.over === shown) ? typed : null;
  const fault = draft?.fault ?? null;
  useEffect(() => {
    if (aside) return;
    report(id, fault !== null);
    return () => report(id, false);
  }, [id, fault, aside]);
  return (
    <div className={wide ? 'field wide' : 'field'}>
      <label htmlFor={id}>{label}</label>
      <span className="box">
        <input
          id={id}
          aria-label={name}
          type="text"
          inputMode={wide ? undefined : 'decimal'}
          autoComplete="off"
          spellCheck={false}
          value={draft?.text ?? shown}
          aria-invalid={fault !== null}
          aria-describedby={fault ? `${id}-fault` : undefined}
          onChange={(e) => {
            const text = e.target.value;
            setTyped({ text, fault: take(text), over: shown });
          }}
          onBlur={() => {
            // keep wrong text on screen with its reason; right text gets its tidy form
            if (fault === null) setTyped(null);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') setTyped(null);
          }}
        />
        {unit && <span className="unit">{unit}</span>}
      </span>
      {fault && (
        <span className="fault" id={`${id}-fault`}>
          {fault}
        </span>
      )}
    </div>
  );
}

interface NumberProps {
  label: string;
  name?: string;
  value: number;
  /** How much one shown unit is in the stored unit. */
  scale?: number;
  unit?: string;
  least?: number;
  above?: number;
  whole?: boolean;
  aside?: boolean;
  onChange: (value: number) => void;
}

export function NumberField(props: NumberProps) {
  const { value, scale = 1, least, above, whole, onChange } = props;
  return (
    <TextField
      label={props.label}
      shown={show(value / scale)}
      unit={props.unit}
      name={props.name}
      aside={props.aside}
      take={(text) => {
        const typed = parse(text);
        if (typed === null) return 'Type a number';
        if (whole && !Number.isInteger(typed)) return 'Type a whole number';
        if (least !== undefined && typed < least) return `At least ${least}`;
        if (above !== undefined && typed <= above) return `More than ${above}`;
        // rounding to 12 digits keeps 1.5 mm from becoming 0.0015000000000000002 m
        onChange(+(typed * scale).toPrecision(12));
        return null;
      }}
    />
  );
}

export function ListField(props: {
  label: string;
  values: number[];
  scale?: number;
  unit: string;
  check: (value: number) => string | null;
  onChange: (values: number[]) => void;
}) {
  const { scale = 1 } = props;
  return (
    <TextField
      wide
      label={props.label}
      shown={props.values.map((v) => show(v / scale)).join(', ')}
      unit={props.unit}
      take={(text) => {
        const typed = parseList(text);
        if (!typed) return 'Type numbers with commas between them';
        const fault = typed.map(props.check).find((f) => f !== null);
        if (fault) return fault;
        if (new Set(typed).size < typed.length) return 'The same number is there twice';
        props.onChange(typed.map((v) => +(v * scale).toPrecision(12)));
        return null;
      }}
    />
  );
}
