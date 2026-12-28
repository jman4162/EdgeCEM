/** The shapes of what Python writes; see src/edgecem/bundle.py and src/edgecem/report.py. */

import type { NdArray } from './decode';

export interface Labels {
  status: string;
  label: string;
  expected_error_db: number;
  approximate: boolean;
  failed_checks: string[];
}

export interface MeshData {
  vertices: NdArray;
  triangles: NdArray;
  tags: NdArray;
  regions: string[];
}

export interface WallLayer {
  thickness_m: number;
  eps_r: number;
  loss_tangent: number;
  material?: string | null;
}

export interface RadomeMesh extends MeshData {
  thickness_m: number;
  layers: WallLayer[];
}

export interface Cut {
  phi_deg: number;
  theta_deg: NdArray;
  f_theta: NdArray;
  f_phi: NdArray;
}

export interface Pattern {
  theta: NdArray;
  phi: NdArray;
  positions: NdArray;
  s: NdArray;
  f_theta: NdArray;
  f_phi: NdArray;
  cuts: Cut[];
}

/** Fields of groups of elements, from which any beam in the plane can be added up. */
export interface Plane {
  phi_deg: number;
  /** The only beam it holds, if the antenna is turned and not steered. */
  theta_deg?: number;
  case: Case;
  a: NdArray;
  b: NdArray;
  /** Distance of each group along the plane and above it, in metres. */
  offsets: NdArray;
  n_ports: number;
  margin_m: number;
  components: string[];
  /** (groups, components, rows, columns), complex. */
  basis: NdArray;
  /** Only the first half of the groups is stored; see `unfold` in decode.ts. */
  mirrored?: boolean;
}

export type Case = 'covered' | 'bare';

export interface WallMap {
  theta_deg: number;
  phi_deg: number;
  incidence_deg: NdArray;
  power_density: NdArray;
  loss_db: NdArray;
  phase_deg: NdArray;
}

export interface FrequencyData {
  frequency_hz: number;
  patterns: Partial<Record<Case, Pattern>>;
  planes: Plane[];
  wall_maps: WallMap[];
}

export interface WallResponse {
  incidence_deg: NdArray;
  frequency_hz: NdArray;
  /** (frequencies, angles), in decibels. */
  loss_te_db: NdArray;
  loss_tm_db: NdArray;
}

/** One position of an antenna on a gimbal, and the port that stands for it. */
export interface Position {
  theta_deg: number;
  phi_deg: number;
  port: number;
}

export interface View extends Labels {
  scan: { theta_deg: number[]; phi_deg: number[] };
  /** Only for an antenna on a gimbal: every beam there is. An array has any beam in between. */
  beams?: Position[];
  notes: string[];
  software: Record<string, string>;
  problem_sha256: string;
  meshes: { array: MeshData; radome?: RadomeMesh | null; platform?: MeshData | null };
  wall?: WallResponse | null;
  frequencies: FrequencyData[];
}

export interface ScanRow {
  theta_deg: number;
  realized_gain_dbi: number;
  peak_realized_gain_dbi: number;
  beam_theta_deg: number | null;
  accepted_fraction: number;
  median_active_vswr: number | null;
  worst_active_vswr: number | null;
  blind: boolean;
}

export interface EffectRow {
  theta_deg: number;
  insertion_loss_db: number | null;
  loss_at_command_db: number | null;
  boresight_error_deg: number | null;
  sidelobe_bare_db: number | null;
  sidelobe_covered_db: number | null;
  worst_vswr_bare: number | null;
  worst_vswr_covered: number | null;
  /** How far the null of the monopulse difference beams moves, for apertures. */
  null_shift_deg?: number | null;
  null_shift_across_deg?: number | null;
  null_shift_error_deg?: number | null;
}

export interface Domain {
  domain: string;
  solver: string;
  measured_error_db: number;
  evidence: string;
  approximations: string[];
  pointing?: string;
}

export interface Summary {
  status: string;
  plan: {
    accuracy_goal_db: number;
    notes: string[];
    chosen: { unknowns: number; memory_gb: number; precision: string };
    domains: Domain[];
    couplings: string[];
  };
  results: {
    frequency_hz: number;
    failed_checks: string[];
    warnings: string[];
    power_balance: (number | null)[];
    scans: { phi_deg: number; scan: ScanRow[] }[];
    radome_effect?: {
      phi_deg: number;
      scan: EffectRow[];
      boresight_error_reliable: boolean;
      pointing_note?: string;
    }[];
  }[];
}

export interface Run {
  name: string;
  view: View;
  summary: Summary;
  problem: Record<string, unknown>;
}

export type Shape = 'dome' | 'nose';
export type Construction = 'solid' | 'sandwich';

/** One radome solved in advance for Explore mode, by scripts/build_gallery.py. */
export interface Design extends Labels {
  shape: Shape;
  construction: Construction;
  /** The thickness that the slider changes, in metres: the whole wall, or only the foam. */
  thickness_m: number;
  layers: WallLayer[];
  plane: Plane;
  /** Drop in peak gain caused by the radome, for each angle in `steer_deg`. */
  loss_db: number[];
}

export interface Drawn {
  radius_m: number;
  length_m?: number;
  /** Middle of the wall from the rim to the tip, and its outward normals, as (s, z) pairs. */
  outline: NdArray;
  normals: NdArray;
  /** The field of the array alone, in the same window. */
  bare: Plane;
}

export interface Explore {
  frequency_hz: number;
  software: Record<string, string>;
  source: string;
  array: {
    nx: number;
    ny: number;
    spacing_m: number;
    ground_spacing_m: number;
    bounds_m: [number[], number[]];
  };
  materials: {
    glass: { eps_r: number; loss_tangent: number };
    foam: { eps_r: number; loss_tangent: number };
    skin_m: number;
  };
  steer_deg: number[];
  shapes: Record<Shape, Drawn>;
  designs: Design[];
}

export interface Payload {
  kind: string;
  version: number;
  run: unknown;
  explore: unknown;
  blobs: { run?: string; explore?: string };
}
