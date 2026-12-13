/**
 * Shell, glow and particle shaders are adapted from "Audio Visualizer with THREEJS" by
 * Filip Zrnzevic (https://codepen.io/filipz/pen/yyyRgry), MIT licence (see NOTICE.md).
 * The acoustic-field and wavefront shaders are original to this project.
 */

const SNOISE = /* glsl */ `
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x*34.0)+1.0)*x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }
float snoise(vec3 v) {
  const vec2 C = vec2(1.0/6.0, 1.0/3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i  = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod289(i);
  vec4 p = permute(permute(permute(
            i.z + vec4(0.0, i1.z, i2.z, 1.0))
          + i.y + vec4(0.0, i1.y, i2.y, 1.0))
          + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ *ns.x + ns.yyyy;
  vec4 y = y_ *ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0)*2.0 + 1.0;
  vec4 s1 = floor(b1)*2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m*m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}`;

/** Wireframe shell around the prototype. Deforms with the signal; the board inside never does. */
export const shellVert = /* glsl */ `
uniform float time; uniform float audioLevel; uniform float uBass; uniform float uHigh;
varying vec3 vNormal; varying vec3 vViewPos;
${SNOISE}
void main() {
  vNormal = normalize(normalMatrix * normal);
  float slowTime = time * 0.3;
  vec3 pos = position;
  // 0.3 = calm ambient breathing; everything above it is driven by measured audio.
  float noise = snoise(vec3(position.x * 0.5, position.y * 0.5, position.z * 0.5 + slowTime));
  pos += normal * noise * 0.2 * (0.3 + audioLevel * 1.4 + uBass * 0.8);
  pos += normal * snoise(position * 2.6 + vec3(0.0, time * 1.4, 0.0)) * 0.09 * uHigh;
  vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
  vViewPos = -mvPos.xyz;
  gl_Position = projectionMatrix * mvPos;
}`;
export const shellFrag = /* glsl */ `
uniform float time; uniform vec3 color; uniform float audioLevel;
varying vec3 vNormal; varying vec3 vViewPos;
void main() {
  vec3 viewDirection = normalize(vViewPos);
  float fresnel = 1.0 - max(0.0, dot(viewDirection, normalize(vNormal)));
  fresnel = pow(fresnel, 2.0 + audioLevel * 2.0);
  float pulse = 0.8 + 0.2 * sin(time * 2.0);
  vec3 finalColor = color * fresnel * pulse * (1.0 + audioLevel * 0.8);
  float alpha = fresnel * (0.7 - audioLevel * 0.3);
  gl_FragColor = vec4(finalColor, alpha);
}`;

export const glowVert = /* glsl */ `
varying vec3 vNormal; varying vec3 vViewPos; uniform float audioLevel;
void main() {
  vNormal = normalize(normalMatrix * normal);
  vec3 pos = position * (1.0 + audioLevel * 0.2);
  vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
  vViewPos = -mvPos.xyz;
  gl_Position = projectionMatrix * mvPos;
}`;
export const glowFrag = /* glsl */ `
varying vec3 vNormal; varying vec3 vViewPos;
uniform vec3 color; uniform float time; uniform float audioLevel;
void main() {
  vec3 viewDirection = normalize(vViewPos);
  // Back faces: abs() keeps this a rim halo instead of a filled disc that would hide the prototype.
  float fresnel = 1.0 - abs(dot(viewDirection, normalize(vNormal)));
  fresnel = pow(fresnel, 2.2 + audioLevel * 1.5);
  float pulse = 0.5 + 0.5 * sin(time * 2.0);
  float audioFactor = 1.0 + audioLevel * 1.6;
  vec3 finalColor = color * fresnel * (0.8 + 0.2 * pulse) * audioFactor;
  float alpha = min(0.75, fresnel * (0.45 * audioFactor) * (1.0 - audioLevel * 0.2));
  gl_FragColor = vec4(finalColor, alpha);
}`;

export const particleVert = /* glsl */ `
attribute float size; varying vec3 vColor; uniform float time; uniform float uBoost;
void main() {
  vColor = color;
  vec3 pos = position;
  pos.x += sin(time * 0.1 + position.z * 0.2) * 0.05;
  pos.y += cos(time * 0.1 + position.x * 0.2) * 0.05;
  pos.z += sin(time * 0.1 + position.y * 0.2) * 0.05;
  vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
  gl_PointSize = size * uBoost * (300.0 / -mvPosition.z);
  gl_Position = projectionMatrix * mvPosition;
}`;
export const particleFrag = /* glsl */ `
varying vec3 vColor;
void main() {
  float r = distance(gl_PointCoord, vec2(0.5, 0.5));
  if (r > 0.5) discard;
  float glow = pow(1.0 - (r * 2.0), 2.0);
  gl_FragColor = vec4(vColor, glow);
}`;

const POLAR = /* glsl */ `
uniform float uRin; uniform float uRout; uniform float uDir; uniform float uSpread;
float angDist(vec2 p) { float a = atan(p.x, -p.y); return abs(atan(sin(a - uDir), cos(a - uDir))); }
float radial(vec2 p) { return clamp((length(p) - uRin) / (uRout - uRin), 0.0, 1.0); }
`;

/** Polar wireframe floor: radius = frequency (low near the array), height = measured energy. */
export const fieldVert = /* glsl */ `
uniform sampler2D uSpec; uniform float uTime; uniform float uLevel; uniform float uDirStrength;
varying float vH; varying float vSector; varying float vRn;
${POLAR}
void main() {
  vec3 p = position;
  float rn = radial(p.xz);
  float r = length(p.xz);
  float a = atan(p.x, -p.z);
  float s = texture2D(uSpec, vec2(rn * 0.94 + 0.03, 0.5)).r;
  float sector = exp(-pow(angDist(p.xz) / uSpread, 2.0)) * uDirStrength;
  float h = s * (0.7 + 0.3 * sin(a * 9.0 + uTime * 0.7)) * 0.85 * (1.0 + sector * 1.3);
  h += sin(r * 7.0 + uTime * 4.0) * uLevel * 0.07;
  float ambient = sin(a * 3.0 + uTime * 0.2) * sin(r * 1.3 - uTime * 0.15) * 0.025;
  p.y += h * smoothstep(0.0, 0.12, rn) + ambient;
  vH = h; vSector = sector; vRn = rn;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;
export const fieldFrag = /* glsl */ `
uniform vec3 uBase; uniform vec3 uEvent; uniform float uLevel;
varying float vH; varying float vSector; varying float vRn;
void main() {
  vec3 c = mix(uBase, uEvent, clamp(vSector, 0.0, 1.0));
  float a = (0.10 + vH * 1.6 + vSector * 0.28 + uLevel * 0.06) * (1.0 - smoothstep(0.55, 1.0, vRn)) * smoothstep(0.0, 0.08, vRn);
  gl_FragColor = vec4(c * a, a);
}`;

/** Sector illumination, inward-travelling wavefronts, transient burst and uncertainty edges. */
export const waveVert = /* glsl */ `
varying vec2 vP;
void main() { vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const waveFrag = /* glsl */ `
uniform vec3 uColor; uniform float uStrength; uniform float uBands; uniform float uPhase; uniform float uSharp;
uniform float uGate; uniform float uWave; uniform float uImpact; uniform float uUnc;
varying vec2 vP;
${POLAR}
void main() {
  float rn = radial(vP);
  float d = angDist(vP);
  float sector = exp(-pow(d / uSpread, 2.0));
  float edgeFade = smoothstep(0.0, 0.1, rn) * (1.0 - smoothstep(0.92, 1.0, rn));
  float fill = sector * 0.16 * (0.35 + 0.65 * rn);
  float w = fract(rn * uBands + uPhase);
  float waves = exp(-pow((w - 0.5) / uSharp, 2.0)) * sector * (0.3 + 0.7 * rn) * uGate * uWave;
  float imp = 0.0;
  if (uImpact >= 0.0) {
    imp = exp(-pow((rn - (1.0 - uImpact)) / 0.06, 2.0)) * exp(-pow(d / (uSpread * 1.7), 2.0)) * (1.0 - uImpact) * 1.8;
  }
  float edge = 0.0;
  if (uUnc > 0.0) edge = (1.0 - smoothstep(0.0, 0.012, abs(d - uUnc))) * 0.45;
  float a = (fill + waves + imp + edge) * edgeFade * uStrength;
  gl_FragColor = vec4(uColor * a, a);
}`;
