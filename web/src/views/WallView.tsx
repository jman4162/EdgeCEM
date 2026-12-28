/** The flat wall by itself: how much gets through at every angle and frequency. */

import { useMemo, useState } from 'react';
import type { View } from '../data/types';
import { useChoices } from '../store';
import { Heat } from '../ui/Heat';
import type { WallLayer } from '../data/types';
import { Plot } from '../ui/Plot';
import { fixed, frequency, length } from '../ui/format';

export function WallView({ view }: { view: View }) {
  const { theme } = useChoices();
  const wall = view.wall;
  const [chosen, choose] = useState({ x: 0, y: view.frequencies[0]?.frequency_hz ?? 0 });
  const row = useMemo(() => {
    if (!wall) return null;
    const n = wall.incidence_deg.data.length;
    const f = wall.frequency_hz.data;
    let j = 0;
    for (let k = 1; k < f.length; k++) {
      if (Math.abs((f[k] ?? 0) - chosen.y) < Math.abs((f[j] ?? 0) - chosen.y)) j = k;
    }
    const cut = (z: ArrayLike<number>) =>
      Float64Array.from({ length: n }, (_, i) => z[j * n + i] ?? NaN);
    return { te: cut(wall.loss_te_db.data), tm: cut(wall.loss_tm_db.data) };
  }, [wall, chosen.y]);
  const radome = view.meshes.radome;
  if (!wall || !radome || !row) return <p className="note">This run has no radome.</p>;
  const top = 6;
  const maps = [
    ['Across the plane of incidence (TE)', wall.loss_te_db.data],
    ['In the plane of incidence (TM)', wall.loss_tm_db.data],
  ] as const;
  return (
    <div className="page">
      <h2>Loss of the flat wall</h2>
      <p>
        This is exact for an endless flat wall. A curved radome behaves like this wall only where
        its radius is large against the wavelength. Lines mark the frequencies that were solved.
      </p>
      <Layers layers={radome.layers} />
      <div className="pair">
        {maps.map(([title, z]) => (
          <Heat
            key={title}
            title={title}
            x={wall.incidence_deg.data}
            y={wall.frequency_hz.data}
            z={z}
            top={top}
            unit="dB"
            xLabel="Angle of arrival (0° is straight on)"
            yLabel="Frequency"
            yText={frequency}
            yMarks={view.frequencies.map((f) => f.frequency_hz)}
            theme={theme}
            chosen={chosen}
            onChoose={(x, y) => choose({ x, y })}
          />
        ))}
      </div>
      <Plot
        title={`Loss at ${frequency(chosen.y)}`}
        yLabel="dB"
        yUnit="dB"
        xLabel="Angle of arrival (0° is straight on)"
        x={wall.incidence_deg.data}
        series={[
          { name: 'TE', colour: 'var(--series-1)', y: row.te },
          { name: 'TM', colour: 'var(--series-2)', y: row.tm, dashed: true },
        ]}
        mark={{ x: chosen.x, name: 'chosen' }}
        yRange={[0, Math.max(2, Math.min(12, Math.max(row.te[75] ?? 0, row.tm[75] ?? 0) * 1.1))]}
      />
    </div>
  );
}

function Layers({ layers }: { layers: WallLayer[] }) {
  return (
    <div className="table">
      <table className="layers">
        <thead>
          <tr>
            <th scope="col">Layer, from the antenna outward</th>
            <th scope="col">Thickness</th>
            <th scope="col">Permittivity</th>
            <th scope="col">Loss tangent</th>
          </tr>
        </thead>
        <tbody>
          {layers.map((x, i) => (
            <tr key={i}>
              <th scope="row">
                <i className={x.eps_r < 2 ? 'swatch foam' : 'swatch dense'} />
                {i + 1} {x.material?.replaceAll('_', ' ')}
              </th>
              <td>{length(x.thickness_m)}</td>
              <td>{fixed(x.eps_r, 2)}</td>
              <td>{fixed(x.loss_tangent, 4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
