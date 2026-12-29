/** Everything drawn with WebGL: one camera, and one panel for each case that is compared. */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Case } from '../data/types';
import { lut, rgb, type Ramp, type Theme } from '../physics/colour';
import type { Profile, Surface, Vec3 } from '../physics/section';
import { ribbon } from '../physics/section';
import type { Snapshot } from '../physics/steer';
import { GLASS_FRAGMENT, GLASS_VERTEX, SLICE_FRAGMENT, SLICE_VERTEX } from './shaders';
import { pixels } from './texture';

const LAYER: Record<Case, number> = { covered: 1, bare: 2 };
const TINTS = {
  light: { page: '#eef1ef', blank: '#d3d9d5', glass: '#4d6259', metal: '#b9873f', body: '#7c8b84' },
  dark: { page: '#141b19', blank: '#2b3733', glass: '#cfe0d6', metal: '#e0ad62', body: '#60716a' },
};
/** Wall layers by how dense they are: foam is pale, glass fibre is amber. */
const DENSE = { light: '#c98a22', dark: '#eab04e' };
const FOAM = { light: '#f0dfae', dark: '#7a6a3e' };

export interface Window2d {
  a: ArrayLike<number>;
  b: ArrayLike<number>;
}
export interface Layer {
  inner: number;
  outer: number;
  eps_r: number;
}
export interface WallColours {
  values: ArrayLike<number>;
  low: number;
  high: number;
  ramp: Ramp;
  /** Triangles that carry too little power for their colour to mean anything. */
  faint?: (triangle: number) => boolean;
}

export class NoWebGl extends Error {}

export class Stage {
  /** Where in a cycle the wave is, from 0 to 1. */
  phase = 0;
  onFrame: ((phase: number) => void) | null = null;

  private speed = 0;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(30, 1, 0.1, 500);
  private readonly controls: OrbitControls;
  private readonly world = new THREE.Group(); // in wavelengths
  private readonly observer: ResizeObserver;
  private readonly slices = new Map<
    Case,
    { mesh: THREE.Mesh; data: Float32Array; place: string }
  >();
  private readonly named = new Map<string, THREE.Object3D>();
  private readonly disposables = new Map<string, { dispose: () => void }[]>();
  private theme: Theme = 'light';
  private cases: Case[] = ['bare'];
  private frame = { centre: new THREE.Vector3(), width: 6, height: 6 };
  private across = new THREE.Vector3(0, 1, 0);
  private along = new THREE.Vector3(1, 0, 0);
  private size = { width: 1, height: 1 };
  private stacked = false;
  private last = performance.now();
  private dirty = true;

  constructor(private readonly canvas: HTMLCanvasElement) {
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    } catch (error) {
      throw new NoWebGl('This browser cannot draw 3D pictures (WebGL2 is missing).', {
        cause: error,
      });
    }
    this.renderer.setScissorTest(true);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.addEventListener('change', () => (this.dirty = true));
    this.scene.add(this.world);
    const sky = new THREE.HemisphereLight('#ffffff', '#8c9a92', 2.2);
    const sun = new THREE.DirectionalLight('#ffffff', 1.8);
    sun.position.set(-3, -5, 8);
    for (const light of [sky, sun]) {
      light.layers.enableAll();
      this.scene.add(light);
    }
    this.observer = new ResizeObserver(() => this.resize());
    if (canvas.parentElement) this.observer.observe(canvas.parentElement);
    this.resize();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  setTheme(theme: Theme): void {
    this.theme = theme;
    this.scene.background = null;
    this.dirty = true;
  }

  /** Cycles per second on screen; 0 holds the wave still. */
  setSpeed(speed: number): void {
    this.speed = speed;
  }

  /** Which cases have a panel. The first is on the left, or on top when the canvas is tall. */
  setCases(cases: Case[]): void {
    this.cases = cases;
    this.resize();
  }

  /** Scale of the world, the direction of the slice, and what the camera has to hold. */
  setFrame(wavelength: number, phiDeg: number, window: Window2d): void {
    const phi = (phiDeg * Math.PI) / 180;
    this.world.scale.setScalar(1 / wavelength);
    this.along.set(Math.cos(phi), Math.sin(phi), 0);
    this.across.set(-Math.sin(phi), Math.cos(phi), 0);
    const ends = (x: ArrayLike<number>): [number, number] => [
      (x[0] ?? 0) / wavelength,
      (x[x.length - 1] ?? 0) / wavelength,
    ];
    const [a0, a1] = ends(window.a);
    const [b0, b1] = ends(window.b);
    this.frame = {
      centre: this.along
        .clone()
        .multiplyScalar((a0 + a1) / 2)
        .add(new THREE.Vector3(0, 0, (b0 + b1) / 2)),
      width: a1 - a0,
      height: b1 - b0,
    };
  }

  /** Look at the slice from the front, or a little from the side and above. */
  look(yawDeg = 24, pitchDeg = 14): void {
    const [yaw, pitch] = [(yawDeg * Math.PI) / 180, (pitchDeg * Math.PI) / 180];
    const direction = this.across
      .clone()
      .multiplyScalar(-Math.cos(yaw) * Math.cos(pitch))
      .addScaledVector(this.along, -Math.sin(yaw) * Math.cos(pitch))
      .add(new THREE.Vector3(0, 0, Math.sin(pitch)));
    const half = Math.tan((this.camera.fov * Math.PI) / 360);
    const { width, height } = this.frame;
    const far = Math.max(height / (2 * half), width / (2 * half * this.camera.aspect));
    this.controls.target.copy(this.frame.centre);
    this.camera.position.copy(this.frame.centre).addScaledVector(direction, 1.12 * far);
    this.controls.update();
    this.dirty = true;
  }

  /** The field of one case. `top` is the value at the end of the colour ramp. */
  setSlice(
    name: Case,
    window: Window2d,
    field: Snapshot,
    look: { top: number; strength: boolean; contrast: number },
  ): void {
    let slice = this.slices.get(name);
    const old = slice?.mesh.material as THREE.ShaderMaterial | undefined;
    const known = old?.uniforms.field?.value as THREE.DataTexture | undefined;
    const ends = [window.a, window.b].flatMap((x) => [x[0], x[x.length - 1]]);
    const place = [...this.along.toArray(), ...ends].join();
    const fits =
      slice?.place === place &&
      known?.image.width === field.columns &&
      known.image.height === field.rows;
    if (!slice || !fits) {
      this.dropSlice(name);
      const data = pixels(field);
      const texture = new THREE.DataTexture(
        data,
        field.columns,
        field.rows,
        THREE.RGBAFormat,
        THREE.FloatType,
      );
      const material = new THREE.ShaderMaterial({
        vertexShader: SLICE_VERTEX,
        fragmentShader: SLICE_FRAGMENT,
        side: THREE.DoubleSide,
        uniforms: {
          field: { value: texture },
          ramp: { value: null },
          turn: { value: new THREE.Vector2(1, 0) },
          top: { value: 1 },
          contrast: { value: 1 },
          strength: { value: false },
          blank: { value: new THREE.Vector3() },
        },
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      const mesh = new THREE.Mesh(this.quad(window), material);
      mesh.layers.set(LAYER[name]);
      this.world.add(mesh);
      slice = { mesh, data, place };
      this.slices.set(name, slice);
    } else {
      pixels(field, slice.data);
    }
    const { uniforms } = slice.mesh.material as THREE.ShaderMaterial;
    const { field: texture, ramp, top, contrast, strength, blank } = uniforms;
    if (!texture || !ramp || !top || !contrast || !strength || !blank) return;
    (texture.value as THREE.DataTexture).needsUpdate = true;
    (ramp.value as THREE.Texture | null)?.dispose();
    ramp.value = this.ramp(look.strength ? 'amount' : 'wave');
    top.value = look.top;
    contrast.value = look.contrast;
    strength.value = look.strength;
    const grey = rgb(TINTS[this.theme].blank);
    (blank.value as THREE.Vector3).set(grey[0] / 255, grey[1] / 255, grey[2] / 255);
    slice.mesh.visible = true;
    this.dirty = true;
  }

  hideSlices(): void {
    for (const { mesh } of this.slices.values()) mesh.visible = false;
    this.dirty = true;
  }

  dropSlice(name: Case): void {
    const slice = this.slices.get(name);
    if (!slice) return;
    const material = slice.mesh.material as THREE.ShaderMaterial;
    (material.uniforms.field?.value as THREE.Texture | undefined)?.dispose();
    (material.uniforms.ramp?.value as THREE.Texture | null)?.dispose();
    material.dispose();
    slice.mesh.geometry.dispose();
    this.world.remove(slice.mesh);
    this.slices.delete(name);
  }

  /** The antenna or the platform, solid and shaded. */
  setSolid(name: string, surface: Surface, kind: 'metal' | 'body'): void {
    const geometry = shell(surface).toNonIndexed();
    geometry.computeVertexNormals();
    const material = new THREE.MeshStandardMaterial({
      color: TINTS[this.theme][kind],
      roughness: kind === 'metal' ? 0.35 : 0.7,
      metalness: kind === 'metal' ? 0.5 : 0.1,
      side: THREE.DoubleSide,
      flatShading: true,
    });
    this.put(name, new THREE.Mesh(geometry, material), [geometry, material]);
  }

  /** The radome as clear glass, with its layers in full where the slice cuts it. */
  setRadome(surface: Surface, cut: Profile[], layers: Layer[]): void {
    const geometry = shell(surface);
    geometry.computeVertexNormals();
    const tint = rgb(TINTS[this.theme].glass);
    const glass = new THREE.ShaderMaterial({
      vertexShader: GLASS_VERTEX,
      fragmentShader: GLASS_FRAGMENT,
      side: THREE.DoubleSide,
      transparent: true,
      depthWrite: false,
      uniforms: {
        tint: { value: new THREE.Vector3(tint[0] / 255, tint[1] / 255, tint[2] / 255) },
        density: { value: 0.75 },
      },
    });
    const group = new THREE.Group();
    const own: { dispose: () => void }[] = [geometry, glass];
    group.add(new THREE.Mesh(geometry, glass));
    for (const layer of layers) {
      const colour = (layer.eps_r < 2 ? FOAM : DENSE)[this.theme];
      const material = new THREE.MeshBasicMaterial({ color: colour, side: THREE.DoubleSide });
      own.push(material);
      for (const line of cut) {
        const strip = this.onSlice(ribbon(line, layer.inner, layer.outer));
        own.push(strip);
        group.add(new THREE.Mesh(strip, material));
      }
    }
    this.put('radome', group, own, 'covered');
  }

  /** The whole radome in colours that stand for a value on each triangle. */
  setWallColours(surface: Surface, colours: WallColours | null): void {
    this.drop('wall');
    const radome = this.named.get('radome');
    if (radome) radome.visible = colours === null;
    this.dirty = true;
    if (!colours) return;
    const geometry = shell(surface).toNonIndexed();
    const table = lut(colours.ramp, this.theme);
    const faint = rgb(TINTS[this.theme].blank);
    const paint = new Float32Array(3 * geometry.getAttribute('position').count);
    const colour = new THREE.Color();
    for (let t = 0; t < colours.values.length; t++) {
      const share = ((colours.values[t] ?? 0) - colours.low) / (colours.high - colours.low || 1);
      const k = 4 * Math.round(255 * Math.min(Math.max(share, 0), 1));
      const c = colours.faint?.(t) ? faint : [table[k] ?? 0, table[k + 1] ?? 0, table[k + 2] ?? 0];
      colour.setRGB((c[0] ?? 0) / 255, (c[1] ?? 0) / 255, (c[2] ?? 0) / 255, THREE.SRGBColorSpace);
      for (let v = 0; v < 3; v++) colour.toArray(paint, 9 * t + 3 * v);
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(paint, 3));
    const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    this.put('wall', new THREE.Mesh(geometry, material), [geometry, material], 'covered');
  }

  /** A line from the antenna in the commanded direction, with a grip at its end. */
  setBeam(thetaDeg: number | null, wavelength: number, length: number): void {
    this.drop('beam');
    this.dirty = true;
    if (thetaDeg === null) return;
    const t = (thetaDeg * Math.PI) / 180;
    const tip: Vec3 = [
      this.along.x * Math.sin(t) * length,
      this.along.y * Math.sin(t) * length,
      Math.cos(t) * length,
    ];
    const colour = this.theme === 'light' ? '#17211d' : '#f2f6f3';
    const lift = this.across.clone().multiplyScalar(-0.01 * wavelength);
    const geometry = new THREE.BufferGeometry().setFromPoints([
      lift.clone(),
      new THREE.Vector3(...tip).add(lift),
    ]);
    const line = new THREE.LineDashedMaterial({
      color: colour,
      dashSize: 0.12 * wavelength,
      gapSize: 0.1 * wavelength,
    });
    const path = new THREE.Line(geometry, line);
    path.computeLineDistances();
    const ball = new THREE.SphereGeometry(0.13 * wavelength, 24, 16);
    const paint = new THREE.MeshBasicMaterial({ color: colour });
    const grip = new THREE.Mesh(ball, paint);
    grip.position.set(...tip);
    const group = new THREE.Group();
    group.add(path, grip);
    this.put('beam', group, [geometry, line, ball, paint]);
  }

  /** Any surface made elsewhere, such as a radiation pattern. */
  setCustom(name: string, geometry: THREE.BufferGeometry, only?: Case): void {
    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.6,
      side: THREE.DoubleSide,
    });
    this.put(name, new THREE.Mesh(geometry, material), [geometry, material], only);
  }

  drop(name: string): void {
    const object = this.named.get(name);
    if (object) this.world.remove(object);
    this.disposables.get(name)?.forEach((d) => d.dispose());
    this.named.delete(name);
    this.disposables.delete(name);
    this.dirty = true;
  }

  /** Whether dragging turns the view; when off, a drag can steer the beam instead. */
  setTurning(on: boolean): void {
    this.controls.enableRotate = on;
    this.controls.enablePan = on;
  }

  /** The point of the slice plane under the pointer, in metres along it and above it. */
  pick(clientX: number, clientY: number): { s: number; z: number } | null {
    const box = this.canvas.getBoundingClientRect();
    const [x, y] = [clientX - box.left, clientY - box.top];
    const panel = this.panels().find(
      (p) => x >= p.x && x <= p.x + p.width && y >= p.top && y <= p.top + p.height,
    );
    if (!panel) return null;
    const ray = new THREE.Raycaster();
    ray.setFromCamera(
      new THREE.Vector2(
        (2 * (x - panel.x)) / panel.width - 1,
        1 - (2 * (y - panel.top)) / panel.height,
      ),
      this.camera,
    );
    const hit = ray.ray.intersectPlane(
      new THREE.Plane(this.across.clone(), 0),
      new THREE.Vector3(),
    );
    if (!hit) return null;
    const scale = this.world.scale.x;
    return { s: hit.dot(this.along) / scale, z: hit.z / scale };
  }

  dispose(): void {
    this.observer.disconnect();
    this.renderer.setAnimationLoop(null);
    for (const name of [...this.named.keys()]) this.drop(name);
    for (const name of [...this.slices.keys()]) this.dropSlice(name);
    this.controls.dispose();
    this.renderer.dispose();
  }

  private put(
    name: string,
    object: THREE.Object3D,
    own: { dispose: () => void }[],
    only?: Case,
  ): void {
    this.drop(name);
    object.traverse((o) => {
      if (only) o.layers.set(LAYER[only]);
      else o.layers.enableAll();
    });
    this.named.set(name, object);
    this.disposables.set(name, own);
    this.world.add(object);
    this.dirty = true;
  }

  private quad(window: Window2d): THREE.BufferGeometry {
    const reach = (x: ArrayLike<number>): [number, number] => {
      const [first, second, end] = [x[0] ?? 0, x[1] ?? 0, x[x.length - 1] ?? 0];
      return [first - (second - first) / 2, end + (second - first) / 2];
    };
    const [a0, a1] = reach(window.a);
    const [b0, b1] = reach(window.b);
    const geometry = this.onSlice(Float32Array.of(a0, b0, a1, b0, a1, b1, a0, b0, a1, b1, a0, b1));
    const uv = Float32Array.of(0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1);
    geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    return geometry;
  }

  private onSlice(flat: Float32Array): THREE.BufferGeometry {
    const out = new Float32Array((flat.length / 2) * 3);
    for (let i = 0; i < flat.length / 2; i++) {
      const s = flat[2 * i] ?? 0;
      out.set([s * this.along.x, s * this.along.y, flat[2 * i + 1] ?? 0], 3 * i);
    }
    return new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(out, 3));
  }

  private ramp(name: Ramp): THREE.DataTexture {
    const texture = new THREE.DataTexture(lut(name, this.theme), 256, 1);
    texture.needsUpdate = true;
    return texture;
  }

  private panels(): { name: Case; x: number; top: number; width: number; height: number }[] {
    const { width, height } = this.size;
    const n = this.cases.length;
    const [w, h] = this.stacked ? [width, height / n] : [width / n, height];
    return this.cases.map((name, i) => ({
      name,
      x: this.stacked ? 0 : i * w,
      top: this.stacked ? i * h : 0,
      width: w,
      height: h,
    }));
  }

  private resize(): void {
    const parent = this.canvas.parentElement;
    const [width, height] = [parent?.clientWidth ?? 1, parent?.clientHeight ?? 1];
    if (width < 1 || height < 1) return;
    this.size = { width, height };
    this.stacked = this.cases.length > 1 && height > width;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    const panel = this.panels()[0];
    const before = this.camera.aspect;
    if (panel) this.camera.aspect = panel.width / panel.height;
    this.camera.updateProjectionMatrix();
    // keep the direction of view, and stand as far off as the new shape of the panel needs
    const need = (aspect: number): number => Math.max(this.frame.height, this.frame.width / aspect);
    const offset = this.camera.position.clone().sub(this.controls.target);
    offset.multiplyScalar(need(this.camera.aspect) / need(before));
    this.camera.position.copy(this.controls.target).add(offset);
    this.dirty = true;
  }

  private tick(): void {
    const now = performance.now();
    const step = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.controls.update();
    if (this.speed > 0) {
      this.phase = (this.phase + step * this.speed) % 1;
      this.dirty = true;
    }
    this.onFrame?.(this.phase);
    if (!this.dirty) return;
    this.dirty = false;
    const angle = 2 * Math.PI * this.phase;
    for (const { mesh } of this.slices.values()) {
      const turn = (mesh.material as THREE.ShaderMaterial).uniforms.turn;
      (turn?.value as THREE.Vector2 | undefined)?.set(Math.cos(angle), Math.sin(angle));
    }
    this.renderer.setClearColor(TINTS[this.theme].page);
    for (const p of this.panels()) {
      const bottom = this.size.height - p.top - p.height;
      this.renderer.setViewport(p.x, bottom, p.width, p.height);
      this.renderer.setScissor(p.x, bottom, p.width, p.height);
      this.camera.layers.set(0);
      this.camera.layers.enable(LAYER[p.name]);
      this.renderer.render(this.scene, this.camera);
    }
  }
}

function shell(surface: Surface): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    'position',
    new THREE.BufferAttribute(Float32Array.from(surface.vertices), 3),
  );
  geometry.setIndex(new THREE.BufferAttribute(Uint32Array.from(surface.triangles), 1));
  return geometry;
}
