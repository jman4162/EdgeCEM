/** The design challenge. It is scored on solver results at every angle. */

import { useState } from 'react';
import type { Design, Explore } from '../data/types';
import { fixed, mm } from '../ui/format';
import { GOAL } from './lessons';
import { percent } from './model';

type Verdict = 'won' | 'weak' | 'thin' | 'unsure';

export function score(design: Design): { worst: number; angle: number; verdict: Verdict } {
  let angle = 0;
  design.loss_db.forEach((loss, i) => {
    if (loss > (design.loss_db[angle] ?? -Infinity)) angle = i;
  });
  const worst = percent(design.loss_db[angle] ?? NaN);
  const verdict =
    design.thickness_m < GOAL.least_m - 1e-9
      ? 'thin'
      : design.status !== 'ok'
        ? 'unsure'
        : worst >= GOAL.percent
          ? 'won'
          : 'weak';
  return { worst, angle, verdict };
}

const VERDICTS: Record<Verdict, string> = {
  won: 'It works in every direction. That is a flying radome.',
  weak: 'Not yet. Somewhere the wall holds back too much of the beam.',
  thin: 'Too thin for the rule of the game.',
  unsure:
    'Walls like this one gave our solver trouble in tests. It cannot vouch for the number, so this one cannot win.',
};

export function Challenge({ data, design }: { data: Explore; design: Design }) {
  const [tests, setTests] = useState<Design[]>([]);
  const last = tests[0];
  const result = last && score(last);
  return (
    <div className="challenge">
      <button
        type="button"
        className="main"
        onClick={() => setTests((old) => [design, ...old.filter((d) => d !== design)])}
      >
        Test this design
      </button>
      {result && (
        <p className={`verdict ${result.verdict}`} role="status">
          <strong>
            {`${name(last)}: ${fixed(result.worst, 0, '%')} at worst, ${data.steer_deg[result.angle] ?? 0}\u00b0 from straight ahead.`}
          </strong>{' '}
          {VERDICTS[result.verdict]}
        </p>
      )}
      {tests.length > 1 && (
        <table>
          <thead>
            <tr>
              <th scope="col">Tested</th>
              <th scope="col">Weakest beam</th>
              <th scope="col">Result</th>
            </tr>
          </thead>
          <tbody>
            {tests.map((d) => {
              const s = score(d);
              return (
                <tr key={name(d)}>
                  <th scope="row">{name(d)}</th>
                  <td>{fixed(s.worst, 0, '%')}</td>
                  <td>
                    {
                      { won: 'Works', weak: 'Too weak', thin: 'Too thin', unsure: 'Not sure' }[
                        s.verdict
                      ]
                    }
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}

const name = (d: Design): string =>
  `${d.construction === 'solid' ? 'Solid' : 'Sandwich'}, ${mm(d.thickness_m)}`;
