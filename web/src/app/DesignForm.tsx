/** Everything that can be changed about a design. Each change goes to the planner at once. */

import { wavelength } from '../physics/steer';
import { Choice } from '../ui/controls';
import { frequency } from '../ui/format';
import {
  type Layer,
  metres,
  type Platform,
  PRESETS,
  type Problem,
  type Radome,
  replatform,
  reshape,
  show,
  tidy,
} from './design';
import { ListField, NumberField, TextField } from './fields';
import { edit, useApp } from './state';

const UNITS = { mm: 'mm', in: 'in', wavelength: '\u03bb' };

export function DesignForm({ problem }: { problem: Problem }) {
  const { unit } = useApp();
  const scale = metres(unit, problem);
  const { array, scan } = problem;
  const setArray = (change: Partial<Problem['array']>): void =>
    edit({ ...problem, array: { ...array, ...change } });
  const beams = scan ?? { theta_deg: [0, 30, 60], phi_deg: [0, 90] };
  const long = { scale, unit: UNITS[unit] };
  return (
    <form className="form" onSubmit={(e) => e.preventDefault()}>
      <Choice
        label="Lengths in"
        value={unit}
        options={[
          { value: 'mm', label: 'mm' },
          { value: 'in', label: 'inches' },
          { value: 'wavelength', label: 'wavelengths' },
        ]}
        onChange={(value) => useApp.setState({ unit: value })}
      />

      <section>
        <h3>Antenna</h3>
        <ListField
          label="Frequencies"
          values={problem.frequencies_hz}
          scale={1e9}
          unit="GHz"
          check={(f) => (f > 0 ? null : 'More than 0')}
          onChange={(frequencies_hz) => edit({ ...problem, frequencies_hz })}
        />
        <Choice
          label="Element"
          value={array.element.type}
          options={[
            { value: 'dipole', label: 'Dipole' },
            { value: 'vivaldi', label: 'Metal Vivaldi' },
          ]}
          onChange={(type) => setArray({ element: { type } })}
        />
        <div className="fields">
          <NumberField
            label="Elements along x"
            value={array.nx}
            whole
            least={1}
            onChange={(nx) => setArray({ nx })}
          />
          <NumberField
            label="Elements along y"
            value={array.ny}
            whole
            least={1}
            onChange={(ny) => setArray({ ny })}
          />
          <NumberField
            label="Spacing in x"
            value={array.dx_m}
            {...long}
            above={0}
            onChange={(dx_m) => setArray({ dx_m })}
          />
          <NumberField
            label="Spacing in y"
            value={array.dy_m}
            {...long}
            above={0}
            onChange={(dy_m) => setArray({ dy_m })}
          />
          <NumberField
            label="Feed impedance"
            value={array.z0_ohm ?? 50}
            unit={'\u03a9'}
            above={0}
            onChange={(z0_ohm) => setArray({ z0_ohm })}
          />
          {array.element.type === 'dipole' && array.ground_spacing_m !== undefined && (
            <NumberField
              label="Ground plane below"
              value={array.ground_spacing_m}
              {...long}
              above={0}
              onChange={(ground_spacing_m) => setArray({ ground_spacing_m })}
            />
          )}
        </div>
        {array.element.type === 'dipole' && (
          <label className="check">
            <input
              type="checkbox"
              checked={array.ground_spacing_m !== undefined}
              onChange={(e) => {
                const rest = { ...array };
                delete rest.ground_spacing_m;
                const quarter = wavelength(Math.max(...problem.frequencies_hz)) / 4;
                edit({
                  ...problem,
                  array: e.target.checked
                    ? { ...rest, ground_spacing_m: +quarter.toFixed(5) }
                    : rest,
                });
              }}
            />
            Ground plane
          </label>
        )}
      </section>

      <RadomePart problem={problem} />
      <PlatformPart problem={problem} />

      <section>
        <h3>Beams and accuracy</h3>
        <ListField
          label="Beam angles from straight ahead"
          values={beams.theta_deg}
          unit={'\u00b0'}
          check={(t) => (Math.abs(t) <= 90 ? null : 'Between \u221290 and 90')}
          onChange={(theta_deg) => edit({ ...problem, scan: { ...beams, theta_deg } })}
        />
        <ListField
          label="Scan planes (0 is along x)"
          values={beams.phi_deg}
          unit={'\u00b0'}
          check={() => null}
          onChange={(phi_deg) => edit({ ...problem, scan: { ...beams, phi_deg } })}
        />
        <NumberField
          label="Largest error to accept"
          value={problem.accuracy_db ?? 1.5}
          unit="dB"
          above={0}
          onChange={(accuracy_db) => edit({ ...problem, accuracy_db })}
        />
      </section>
    </form>
  );
}

function RadomePart({ problem }: { problem: Problem }) {
  const { unit } = useApp();
  const radome = problem.radome ?? null;
  const long = { scale: metres(unit, problem), unit: UNITS[unit] };
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  const set = (change: Partial<Radome>): void => {
    if (radome) edit({ ...problem, radome: { ...radome, ...change } });
  };
  return (
    <section>
      <h3>Radome</h3>
      <Choice
        label="Shape"
        value={radome?.shape ?? 'none'}
        options={[
          { value: 'none', label: 'None' },
          { value: 'dome', label: 'Dome' },
          { value: 'ogive', label: 'Nose cone' },
          { value: 'flat', label: 'Flat' },
        ]}
        onChange={(shape) => edit(reshape(problem, shape))}
      />
      {radome && (
        <>
          <div className="fields">
            {radome.shape !== 'flat' && (
              <NumberField
                label="Radius"
                value={radome.radius_m ?? 0}
                {...long}
                above={0}
                onChange={(radius_m) => set({ radius_m })}
              />
            )}
            {radome.shape === 'ogive' && (
              <NumberField
                label="Length"
                value={radome.length_m ?? 0}
                {...long}
                above={0}
                onChange={(length_m) => set({ length_m })}
              />
            )}
            {radome.shape === 'flat' && (
              <>
                <NumberField
                  label="Height"
                  value={radome.height_m ?? 0}
                  {...long}
                  above={0}
                  onChange={(height_m) => set({ height_m })}
                />
                <NumberField
                  label="Size in x"
                  value={radome.size_x_m ?? 0}
                  {...long}
                  above={0}
                  onChange={(size_x_m) => set({ size_x_m })}
                />
                <NumberField
                  label="Size in y"
                  value={radome.size_y_m ?? 0}
                  {...long}
                  above={0}
                  onChange={(size_y_m) => set({ size_y_m })}
                />
              </>
            )}
            {radome.shape !== 'flat' && (
              <NumberField
                label="Raise by"
                value={radome.offset_z_m ?? 0}
                {...long}
                onChange={(offset_z_m) => set({ offset_z_m })}
              />
            )}
          </div>
          <div className="presets">
            <span>Start from</span>
            {PRESETS.map((p) => (
              <button
                key={p.name}
                type="button"
                className="plain"
                onClick={() => set({ layers: p.layers(lam).map(tidy) })}
              >
                {p.name}
              </button>
            ))}
          </div>
          <div className="edit-layers">
            <p className="note">Layers of the wall, from the antenna outward</p>
            {radome.layers.map((x, i) => (
              <LayerFields
                key={`${radome.layers.length}-${i}`}
                layer={x}
                n={i + 1}
                long={long}
                only={radome.layers.length === 1}
                onChange={(next) =>
                  set({ layers: radome.layers.map((y, k) => (k === i ? next : y)) })
                }
                onRemove={() => set({ layers: radome.layers.filter((_, k) => k !== i) })}
              />
            ))}
          </div>
          <button
            type="button"
            className="plain"
            onClick={() => {
              const last = radome.layers[radome.layers.length - 1];
              if (last) set({ layers: [...radome.layers, { ...last }] });
            }}
          >
            Add a layer outside
          </button>
        </>
      )}
    </section>
  );
}

interface LayerProps {
  layer: Layer;
  n: number;
  long: { scale: number; unit: string };
  only: boolean;
  onChange: (layer: Layer) => void;
  onRemove: () => void;
}

const OWN = '';

function LayerFields({ layer, n, long, only, onChange, onRemove }: LayerProps) {
  const { materials, wall, wallOf, wallError, problem } = useApp();
  const known = materials.find((m) => m.name === layer.material);
  // the chart of an earlier design may have another material in this place
  const last = wallOf === problem ? wall?.rows[wall.rows.length - 1] : undefined;
  const now = last?.layers[n - 1];
  // without a chart, because the material does not reach this frequency, take its middle
  const own = now ?? (wallOf === problem && wallError ? known?.at_middle : undefined);
  const choose = (name: string): void => {
    const { thickness_m } = layer;
    if (name !== OWN) onChange({ thickness_m, material: name });
    else if (own)
      onChange({
        thickness_m,
        eps_r: +own.eps_r.toFixed(3),
        loss_tangent: +own.loss_tangent.toPrecision(3),
      });
  };
  return (
    <fieldset className="layer">
      <legend className="unseen">Layer {n}</legend>
      <span className="pick">
        <span aria-hidden="true">{n}</span>
        <select
          aria-label={`Material of layer ${n}`}
          value={layer.material ?? OWN}
          onChange={(e) => choose(e.target.value)}
        >
          <option value={OWN} disabled={layer.material !== undefined && !own}>
            Own values
          </option>
          {layer.material && !known && <option value={layer.material}>{layer.material}</option>}
          {materials.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name.replaceAll('_', ' ')}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="icon"
          aria-label={`Remove layer ${n}`}
          disabled={only}
          onClick={onRemove}
        >
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <path d="M4 4l8 8M12 4l-8 8" />
          </svg>
        </button>
      </span>
      <div className="three">
        <NumberField
          label="Thickness"
          name={`Thickness of layer ${n}`}
          value={layer.thickness_m}
          {...long}
          above={0}
          onChange={(thickness_m) => onChange({ ...layer, thickness_m })}
        />
        {layer.material === undefined ? (
          <>
            <NumberField
              label="Permittivity"
              name={`Permittivity of layer ${n}`}
              value={layer.eps_r ?? 1}
              least={1}
              onChange={(eps_r) => onChange({ ...layer, eps_r })}
            />
            <NumberField
              label="Loss tangent"
              name={`Loss tangent of layer ${n}`}
              value={layer.loss_tangent ?? 0}
              least={0}
              onChange={(loss_tangent) => onChange({ ...layer, loss_tangent })}
            />
          </>
        ) : (
          <p className="note values">
            {now &&
              last &&
              `${now.eps_r.toFixed(3)}, loss tangent ${show(+now.loss_tangent.toPrecision(3))} at ${frequency(last.frequency_hz)}. `}
            {known &&
              `Measured from ${show(+(known.low_hz / 1e9).toPrecision(4))} to ${show(+(known.high_hz / 1e9).toPrecision(4))} GHz.`}
          </p>
        )}
      </div>
      {known && (
        <details className="note">
          <summary>Where the values come from</summary>
          {known.source}. {known.note}
        </details>
      )}
    </fieldset>
  );
}

function PlatformPart({ problem }: { problem: Problem }) {
  const { unit } = useApp();
  const platform = problem.platform ?? null;
  const long = { scale: metres(unit, problem), unit: UNITS[unit] };
  const set = (change: Partial<Platform>): void => {
    if (platform) edit({ ...problem, platform: { ...platform, ...change } });
  };
  const place = platform?.center_m ?? [0, 0, 0];
  const size = platform?.size_m ?? [0, 0, 0];
  const swap = (v: readonly number[], i: number, x: number): [number, number, number] =>
    [0, 1, 2].map((k) => (k === i ? x : (v[k] ?? 0))) as [number, number, number];
  const axes = ['x', 'y', 'z'] as const;
  return (
    <section>
      <h3>What it is mounted on</h3>
      <Choice
        label="Shape"
        value={platform?.shape ?? 'none'}
        options={[
          { value: 'none', label: 'Nothing' },
          { value: 'cylinder', label: 'Fuselage' },
          { value: 'box', label: 'Box' },
          { value: 'plate', label: 'Plate' },
          { value: 'sphere', label: 'Sphere' },
          { value: 'file', label: 'CAD file' },
        ]}
        onChange={(shape) => edit(replatform(problem, shape))}
      />
      {platform && (
        <>
          {platform.shape === 'file' && (
            <TextField
              wide
              label="File in the workspace (STEP, IGES, BREP, STL or MSH)"
              shown={platform.path ?? ''}
              take={(path) => {
                if (!path.trim()) return 'Type a file name';
                set({ path: path.trim() });
                return null;
              }}
            />
          )}
          {platform.shape === 'file' && !/\.(step|stp|iges|igs)$/i.test(platform.path ?? '') && (
            <Choice
              label="Unit of the numbers in the file, which STL, BREP and MSH do not state"
              value={platform.unit ?? 'm'}
              options={(['mm', 'cm', 'm', 'in', 'ft'] as const).map((u) => ({
                value: u,
                label: u,
              }))}
              onChange={(u) => set({ unit: u })}
            />
          )}
          <div className="fields">
            {(platform.shape === 'cylinder' || platform.shape === 'sphere') && (
              <NumberField
                label="Radius"
                value={platform.radius_m ?? 0}
                {...long}
                above={0}
                onChange={(radius_m) => set({ radius_m })}
              />
            )}
            {platform.shape === 'cylinder' && (
              <NumberField
                label="Length"
                value={platform.length_m ?? 0}
                {...long}
                above={0}
                onChange={(length_m) => set({ length_m })}
              />
            )}
            {(platform.shape === 'box' || platform.shape === 'plate') &&
              axes
                .slice(0, platform.shape === 'box' ? 3 : 2)
                .map((a, i) => (
                  <NumberField
                    key={a}
                    label={`Size in ${a}`}
                    value={size[i] ?? 0}
                    {...long}
                    above={0}
                    onChange={(x) => set({ size_m: swap(size, i, x) })}
                  />
                ))}
          </div>
          <div className="fields">
            {axes.map((a, i) => (
              <NumberField
                key={a}
                label={`Centre in ${a}`}
                value={place[i] ?? 0}
                {...long}
                onChange={(x) => set({ center_m: swap(place, i, x) })}
              />
            ))}
          </div>
        </>
      )}
    </section>
  );
}
