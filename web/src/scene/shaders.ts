/** The two materials that three.js does not have. Colours pass through as they are, in sRGB. */

export const SLICE_VERTEX = /* glsl */ `
varying vec2 place;
void main() {
  place = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

/**
 * Cells without a trustworthy field are never coloured by one: the nearest cell decides whether
 * anything is drawn, and hidden neighbours carry no weight in the average.
 */
export const SLICE_FRAGMENT = /* glsl */ `
precision highp float;
uniform highp sampler2D field;
uniform sampler2D ramp;
uniform vec2 turn;      // cosine and sine of omega t
uniform float top;      // field at the end of the ramp
uniform float contrast; // below 1 lifts weak waves
uniform bool strength;  // decibels below top, instead of the wave at this instant
uniform vec3 blank;
varying vec2 place;

void main() {
  ivec2 size = textureSize(field, 0);
  ivec2 last = size - 1;
  ivec2 here = clamp(ivec2(floor(place * vec2(size))), ivec2(0), last);
  if (texelFetch(field, here, 0).a < 0.5) {
    gl_FragColor = vec4(blank, 1.0);
    return;
  }
  vec2 p = place * vec2(size) - 0.5;
  ivec2 corner = ivec2(floor(p));
  vec2 f = p - vec2(corner);
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  for (int i = 0; i < 4; i++) {
    ivec2 d = ivec2(i & 1, i >> 1);
    vec4 cell = texelFetch(field, clamp(corner + d, ivec2(0), last), 0);
    float w = cell.a * (d.x == 1 ? f.x : 1.0 - f.x) * (d.y == 1 ? f.y : 1.0 - f.y);
    sum += w * cell.rgb;
    weight += w;
  }
  sum /= max(weight, 1e-6);
  float t;
  if (strength) {
    t = clamp(1.0 + 20.0 * log(max(sum.b / top, 1e-6)) / log(10.0) / 40.0, 0.0, 1.0);
  } else {
    float now = clamp((sum.r * turn.x - sum.g * turn.y) / top, -1.0, 1.0);
    t = 0.5 + 0.5 * sign(now) * pow(abs(now), contrast);
  }
  gl_FragColor = vec4(texture2D(ramp, vec2((t * 255.0 + 0.5) / 256.0, 0.5)).rgb, 1.0);
}`;

/** A clear shell that is densest where it is seen edge on, so the wave shows through it. */
export const GLASS_VERTEX = /* glsl */ `
varying vec3 facing;
varying vec3 toEye;
void main() {
  vec4 p = modelViewMatrix * vec4(position, 1.0);
  facing = normalMatrix * normal;
  toEye = -p.xyz;
  gl_Position = projectionMatrix * p;
}`;

export const GLASS_FRAGMENT = /* glsl */ `
precision highp float;
uniform vec3 tint;
uniform float density;
varying vec3 facing;
varying vec3 toEye;
void main() {
  float edge = 1.0 - abs(dot(normalize(facing), normalize(toEye)));
  gl_FragColor = vec4(tint, density * (0.12 + 0.88 * edge * edge * edge));
}`;
