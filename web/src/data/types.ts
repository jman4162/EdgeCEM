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

export interface View extends Labels {
  notes: string[];
  software: Record<string, string>;
  problem_sha256: string;
  meshes: { array: MeshData; radome?: RadomeMesh; platform?: MeshData };
  wall?: WallResponse;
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

/** One radome solved in advance for Explore mode. */
export interface Design extends Labels {
  id: string;
  shape: 'dome' | 'nose' | 'none';
  construction: 'none' | 'solid' | 'sandwich';
  /** The thickness that the slider changes, in metres: the wall, or the foam. */
  thickness_m: number;
  layers: WallLayer[];
  /** Inside the range where the solver was checked. */
  checked: boolean;
  why_not: string[];
  outline: { inner: NdArray; outer: NdArray; between: NdArray[] };
  plane: Plane;
  /** Peak gain against steering angle, minus the array without a radome, in decibels. */
  strength: { theta_deg: number[]; loss_db: number[]; bend_deg: (number | null)[] };
}

export interface Explore {
  frequency_hz: number;
  software: Record<string, string>;
  array: { width_m: number; spacing_m: number; elements: number };
  materials: Record<string, { name: string; eps_r: number; loss_tangent: number }>;
  designs: Design[];
}

export interface Payload {
  kind: string;
  version: number;
  run: unknown;
  explore: unknown;
  blobs: { run?: string; explore?: string };
}
