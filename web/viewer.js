import * as THREE from './three.module.js'

const { Vector3, Quaternion, Matrix4 } = THREE
const clamp = (n, min, max) => Math.max(min, Math.min(max, n))
const white = [255, 255, 255]
const colors = { sugar: [255, 220, 0], mn9: [34, 255, 105], pos: [255, 52, 52], neg: [40, 120, 255] }
const textureWidth = 512

// Categorical atlas colors. Homologous left/right surfaces share a hue.
const regionPalette = {
  AL: '#49e5c4', AME: '#ec84ca', AMMC: '#bca0ff', AOTU: '#ff8e64', ATL: '#75baff',
  AVLP: '#ff7d94', BU: '#70e7f6', CAN: '#8cd071', CRE: '#fea785', EB: '#f985c5',
  EPA: '#69d9b9', FB: '#98b3ff', FLA: '#d8ed7d', GA: '#d287fc', GNG: '#5dd6ff',
  GOR: '#ffa879', IB: '#b69be9', ICL: '#6cc58c', IPS: '#f980ac', LA: '#79c3f8',
  LAL: '#d5aeff', LH: '#dce778', LO: '#b28af4', LOP: '#f99ba8', MB_CA: '#72e4b1',
  MB_ML: '#e57add', MB_PED: '#7c93ff', MB_VL: '#ff9e57', ME: '#42d6cd', NO: '#ccee95',
  OCG: '#f48db3', PB: '#e7bf74', PLP: '#78b3ff', PRW: '#b5cf66', PVLP: '#c991f4',
  SAD: '#fe877c', SCL: '#6de0df', SIP: '#ef86b1', SLP: '#8c9dff', SMP: '#ffac80',
  SPS: '#73bcbb', VES: '#deb571', WED: '#8fd7fc',
}
const regionGold = '#ffbd3b'
function regionView({ mode, layers, region, colorRegions }) {
  const visible = mode === 'anatomy' && layers.regions
  return { focus: visible ? region : null, colored: visible && colorRegions }
}

async function load(name) {
  const res = await fetch('/atlas/' + name)
  if (!res.ok) throw Error(`3D 데이터 ${name} · HTTP ${res.status}`)
  return name.endsWith('.json') ? res.json() : new Float32Array(await res.arrayBuffer())
}

function geometry(xyz) {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(xyz, 3))
  return g
}

// Weld each mesh separately so adjacent regions retain their own surface normals.
function surface(data, parts, palette) {
  const xyz = [], kinds = [], indices = [], tints = []
  for (const { start, count, name } of parts) {
    const seen = new Map()
    const kind = /wing/i.test(name) ? 1 : /eye/i.test(name) ? 2 : /head/i.test(name) ? 3 : 0
    const tint = palette && parseInt(palette[name].slice(1), 16)
    for (let i = start * 3, end = i + count * 3; i < end; i += 3) {
      const x = data[i], y = data[i + 1], z = data[i + 2]
      // Integer packing at 0.05 μm resolution, with 17, 17 and 19 bits.
      const key = (Math.round(x * 20) * 131072 + Math.round(y * 20)) * 524288 + Math.round(z * 20)
      let idx = seen.get(key)
      if (idx === undefined) {
        idx = xyz.length / 3
        seen.set(key, idx)
        xyz.push(x, y, z)
        kinds.push(kind)
        if (palette) tints.push(tint >> 16, (tint >> 8) & 255, tint & 255)
      }
      indices.push(idx)
    }
  }
  const g = geometry(new Float32Array(xyz))
  g.setAttribute('kind', new THREE.Float32BufferAttribute(kinds, 1))
  if (palette) g.setAttribute('tint', new THREE.Uint8BufferAttribute(tints, 3, true))
  g.setIndex(indices)
  g.computeVertexNormals()
  return g
}

function activityColors({ nodes }, { atlas, lookup }) {
  return nodes.map(({ id, role }) => {
    const sign = atlas.signs[lookup.get(id)]
    return colors[role] || (sign === '+' ? colors.pos : sign === '-' ? colors.neg : white)
  })
}

function setActivity(state) {
  const { run, elapsed, ids, hues, signals } = state
  if (!run) return
  const events = run.events
  const end = Math.floor(elapsed)
  const tail = 30 / run.dtMs
  // Only the latest observed spike contributes. External stimuli never enter this pass.
  let lo = 0, hi = events.length
  while (lo < hi) {
    const m = (lo + hi) >> 1
    if (events[m][0] < end) lo = m + 1
    else hi = m
  }
  for (let i = lo - 1; i >= 0; i--) {
    const [t, index] = events[i]
    if (t < end - tail) break
    const at = ids[index] * 4
    if (signals[at + 3]) continue
    signals.set(hues[index], at)
    signals[at + 3] = Math.max(1, Math.round(255 * (1 - (end - 1 - t) / tail) ** 1.25))
  }
}

function setWeights({ learning, task, step, ids, signals }) {
  if (!learning) return
  const series = learning[task]
  // Keep the exposure fixed across steps, preserving the sign of each fitted coefficient.
  const abs = series.flat().map(Math.abs).sort((a, b) => a - b)
  const scale = abs[Math.floor(abs.length * 0.98)] || abs[abs.length - 1] || 1
  series[step].forEach((weight, i) => {
    const at = ids[i] * 4
    if (weight > 0) signals.set(white, at)
    signals[at + 3] = weight === 0 ? 0 : Math.max(1, Math.round(255 * Math.min(1, Math.abs(weight / scale) ** 0.65)))
  })
}

// Screen blending preserves luminous thin structures without hard clipping at crossings.
const screen = {
  transparent: true,
  blending: THREE.CustomBlending,
  blendSrc: THREE.OneMinusDstColorFactor,
  blendDst: THREE.OneFactor,
  blendEquation: THREE.AddEquation,
}
const surfaceVertex = `
  attribute float kind;
  #ifdef REGIONS
    attribute vec3 tint;
    varying vec3 regionTint;
  #endif
  varying float part;
  varying vec3 n;
  varying float depth;
  void main(){
    #ifdef REGIONS
      regionTint = tint;
    #endif
    part = kind;
    n = normalMatrix * normal;
    depth = (modelMatrix * vec4(position,1.)).z;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
  }`
const surfaceFragment = `
  varying vec3 n;
  varying float part,depth;
  uniform float contrast,solo;
  #ifdef REGIONS
    varying vec3 regionTint;
    uniform float colorRegions;
  #endif
  #ifdef FOCUSED_REGION
    uniform vec3 gold;
  #endif
  void main(){
    vec3 N = normalize(n);
    if(N.z < 0.) N = -N;
    float rim = 1.-abs(N.z);
    float edge = pow(rim,3.);
    float key = max(0.,dot(N,vec3(-.48,.75,.45)));
    float fill = max(0.,dot(N,vec3(.93,.1,.35)));
    float glint = pow(max(0.,dot(N,vec3(-.31,.51,.802))),12.);
    float a;
    #ifdef BODY
      a = .051 + .174*key + .073*fill + .42*edge + .108*glint;
      if(part == 1.) a *= .65;
      if(part == 2.) a *= .7;
      if(part == 3.) a *= .61;
    #elif defined(SHELL)
      a = .009 + .032*key + .052*rim + .74*edge + .034*glint;
      a += solo*(.109*key + .079*glint + .033*fill);
      a *= contrast;
    #elif defined(FOCUSED_REGION)
      a = .39 + .42*key + .16*fill + .20*rim + .29*edge;
      gl_FragColor = vec4(gold*a + vec3(1.,.92,.64)*(.13*glint+.2*edge),1.);
      return;
    #else
      if(colorRegions > 0.){
        a = .28 + .32*key + .12*fill + .19*rim + .22*edge;
        gl_FragColor = vec4((regionTint*a + vec3(.09*glint+.14*edge))*colorRegions,1.);
        return;
      }
      a = .022 + .105*key + .029*fill + .087*glint + .099*rim + .43*edge;
      a *= contrast*(.76+.36*smoothstep(-125.,130.,depth));
    #endif
    gl_FragColor = vec4(vec3(.88,.934,1.) * a,1.);
  }`

const signalVertex = `
  attribute float slot;
  uniform sampler2D signals;
  uniform vec2 dim;
  uniform float selected, hovered;
  uniform float mode, px, density, contrast;
  varying vec4 ink;
  void main(){
    vec4 p = modelViewMatrix * vec4(position,1.);
    gl_Position = projectionMatrix * p;
    float depth = (modelMatrix * vec4(position,1.)).z;
    float nearSide = smoothstep(-170.,170.,depth);
    #ifdef DUST
      gl_PointSize = max(1.,px * (.99 + 1.1*nearSide));
      ink = vec4(vec3(.84,.914,1.),(.086+.405*nearSide*nearSide)*density*contrast);
    #else
      vec2 uv = (vec2(mod(slot,dim.x),floor(slot/dim.x))+.5)/dim;
      #ifdef TRACES
        vec4 s = mode == 2. ? texture2D(signals,uv) : vec4(0.);
      #else
        vec4 s = texture2D(signals,uv);
      #endif
      bool picked = slot == selected;
      bool hover = slot == hovered;
      bool dimmer = mode == 2. && s.r == 0. && s.a > 0.;
      bool motor = mode == 1. && s.g > .99 && s.r < .2;
      float power = dimmer ? 0. : s.a;
      #ifdef TRACES
        float fade = dimmer ? 1.-s.a*.96 : 1.;
        // Alpha composite depth-shaded ink. Even dense bundles keep their fine structure.
        vec3 silver = vec3(.83,.915,1.)*(.15+.51*nearSide*nearSide)*contrast;
        ink = vec4(silver,(.065+.25*nearSide*nearSide)*density*fade);
      #elif defined(HIGHLIGHTS)
        if(!picked && !hover && power == 0.) { gl_Position = vec4(2.,2.,2.,1.); return; }
        ink = vec4(s.rgb*(.46+.54*power),pow(power,.86)*.67);
        if(mode == 2.) ink = vec4(vec3(.24+.42*power),power*.4);
        if(motor) ink = vec4(s.rgb,sqrt(power));
        if(picked || hover) {
          ink.rgb = dimmer ? vec3(.025) : (mode == 1. && power > 0. ? s.rgb : vec3(1.));
          ink.a = picked ? .97 : .70;
        }
      #elif defined(GLOW)
        if(power == 0.) { gl_Position = vec4(2.,2.,2.,1.); return; }
        ink = vec4(vec3(.19*power),1.);
      #elif defined(HALO)
        if(power == 0.) { gl_Position = vec4(2.,2.,2.,1.); return; }
        gl_PointSize = px * (motor ? 43. : 10.+power*19.);
        ink = vec4(s.rgb,(motor ? .87 : .44)*power);
      #else
        gl_PointSize = px * (mode == 0. ? 2.15 : 2.9);
        ink = vec4(vec3(.84,.91,1.),mode == 0. ? .46*min(1.,density) : .55);
        if(dimmer) {
          ink.rgb = vec3(.14-.135*s.a);
          ink.a = .85+.15*s.a;
          gl_PointSize = px * (3.6+s.a*2.3);
        }
        if(power > 0.){
          gl_PointSize = px*(3.3+(mode == 2. ? 2.9 : 4.15)*sqrt(power));
          ink = vec4(s.rgb,.32+.68*pow(power,.45));
          if(motor) {
            gl_PointSize = px*(7.+4.*sqrt(power));
            ink.a = .77+.23*power;
          }
        }
        if(hover || picked) {
          if(power == 0. && !dimmer) ink.rgb = vec3(1.);
          gl_PointSize = max(px*5.,gl_PointSize);
          ink.a = 1.;
        }
      #endif
    #endif
  }`

const signalFragment = `
  varying vec4 ink;
  void main(){
    float a = ink.a;
    #if !defined(TRACES) && !defined(HIGHLIGHTS) && !defined(GLOW)
      vec2 p = gl_PointCoord*2.-1.;
      float r = dot(p,p);
      #ifdef HALO
        a *= (exp(-5.*r)*.48 + exp(-23.*r)*.52);
      #elif defined(DUST)
        a *= 1.-smoothstep(.02,1.,r);
      #else
        a *= 1.-smoothstep(.43,1.,r);
      #endif
    #endif
    #if defined(DUST) || defined(HALO)
      gl_FragColor = vec4(ink.rgb*a,1.);
    #else
      gl_FragColor = vec4(ink.rgb,a);
    #endif
  }`

// The blur samples only highlighted branches and points, so silver anatomy never blooms.
function bloomPass(renderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false })
  const blurred = target.clone()
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 2)
  const uniforms = { source: { value: null }, stride: { value: new THREE.Vector2() } }
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms, ...screen, depthWrite: false, depthTest: false,
    vertexShader: `
      varying vec2 v;
      void main(){ v = uv; gl_Position = vec4(position.xy,0.,1.); }`,
    fragmentShader: `
      uniform sampler2D source;
      uniform vec2 stride;
      varying vec2 v;
      void main(){
        vec3 sum = texture2D(source,v).rgb*.227027;
        sum += (texture2D(source,v+stride*1.384615).rgb+texture2D(source,v-stride*1.384615).rgb)*.316216;
        sum += (texture2D(source,v+stride*3.230769).rgb+texture2D(source,v-stride*3.230769).rgb)*.070270;
        gl_FragColor = vec4(sum,1.);
      }`,
  }))
  return (draw, w, h) => {
    const x = Math.ceil(w * .5), y = Math.ceil(h * .5)
    target.setSize(x, y)
    blurred.setSize(x, y)
    renderer.setRenderTarget(target)
    renderer.clear()
    draw()
    renderer.setRenderTarget(blurred)
    renderer.clear()
    uniforms.source.value = target.texture
    uniforms.stride.value.set(1 / x, 0)
    renderer.render(quad, camera)
    renderer.setRenderTarget(null)
    uniforms.source.value = blurred.texture
    uniforms.stride.value.set(0, 1 / y)
    renderer.render(quad, camera)
  }
}

function webgl(canvas, context, data, state) {
  const { atlas, body, regionMesh, shell, fibers, points, lookup } = data
  const renderer = new THREE.WebGLRenderer({ canvas, context, antialias: true, alpha: false })
  renderer.autoClear = false
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 40000)
  camera.position.z = 20000
  const dim = new THREE.Vector2(textureWidth, state.signals.length / (4 * textureWidth))
  const signalTexture = new THREE.DataTexture(state.signals, dim.x, dim.y)
  signalTexture.needsUpdate = true
  const uniforms = {
    signals: { value: signalTexture }, dim: { value: dim },
    selected: { value: -1 }, hovered: { value: -1 }, mode: { value: 0 },
    px: { value: 1 }, density: { value: 1 }, contrast: { value: 1 }, solo: { value: 0 },
    colorRegions: { value: 0 }, gold: { value: new THREE.Color(regionGold).convertLinearToSRGB() },
    dashed: { value: 0 },
  }
  const material = (name, extra) => new THREE.ShaderMaterial({
    uniforms, defines: { [name]: 1 }, vertexShader: signalVertex, fragmentShader: signalFragment,
    depthTest: false, depthWrite: false, transparent: true, ...extra,
  })
  function shellMesh(g, name) {
    const shader = new THREE.ShaderMaterial({
      uniforms, defines: { [name]: 1 }, vertexShader: surfaceVertex, fragmentShader: surfaceFragment,
      side: THREE.DoubleSide, ...screen, depthWrite: false, depthFunc: THREE.EqualDepth,
    })
    shader.forceSinglePass = true
    const depth = shader.clone()
    depth.transparent = false
    depth.blending = THREE.NoBlending
    depth.depthWrite = true
    depth.depthFunc = THREE.LessEqualDepth
    depth.colorWrite = false
    return [new THREE.Mesh(g, depth), new THREE.Mesh(g, shader)]
  }
  const outer = shellMesh(surface(shell, [{ start: 0, count: shell.length / 3, name: '' }]), 'SHELL')
  const neuropils = shellMesh(regionMesh.geometry, 'REGIONS')
  const focusedRegion = shellMesh(regionMesh.geometry, 'FOCUSED_REGION')
  const fly = shellMesh(surface(body, atlas.body), 'BODY')
  const background = new THREE.Points(geometry(points), material('DUST', screen))
  const fiberGeometry = geometry(fibers)
  const slots = new Float32Array(fibers.length / 3)
  for (const f of atlas.fibers) slots.fill(lookup.get(f.id), f.start, f.start + f.count)
  fiberGeometry.setAttribute('slot', new THREE.BufferAttribute(slots, 1))
  const traces = new THREE.LineSegments(fiberGeometry, material('TRACES'))
  // Reuse the large position buffer, but submit only highlighted ranges for extra passes.
  const ranges = new Map(atlas.fibers.map(f => [lookup.get(f.id), f]))
  const activeGeometry = new THREE.BufferGeometry()
  activeGeometry.setAttribute('position', fiberGeometry.attributes.position)
  activeGeometry.setAttribute('slot', fiberGeometry.attributes.slot)
  const accents = new THREE.LineSegments(activeGeometry, [material('HIGHLIGHTS')])
  const glow = new THREE.LineSegments(activeGeometry, [
    material('GLOW', { ...screen, blendEquation: THREE.MaxEquation }),
  ])
  accents.frustumCulled = glow.frustumCulled = false
  const pins = new THREE.Points(new THREE.BufferGeometry(), material('PINS'))
  const halos = new THREE.Points(pins.geometry, material('HALO', screen))
  const ring = new THREE.Points(geometry(new Float32Array(3)), new THREE.ShaderMaterial({
    uniforms, depthTest: false, depthWrite: false, transparent: true,
    vertexShader: `
      uniform float px,dashed;
      void main(){
        gl_PointSize = (22.+10.*dashed)*px;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: `
      uniform float dashed;
      void main(){
        vec2 p = gl_PointCoord-.5;
        float d = abs(length(p)-.405);
        if(dashed > 0.){
          if(d > .065 || cos(10.*atan(p.y,p.x)) < -.12) discard;
          gl_FragColor = vec4(vec3(1.-smoothstep(.013,.037,d)),1.-smoothstep(.039,.065,d));
          return;
        }
        gl_FragColor = vec4(1.,1.,1.,1.-smoothstep(.015,.061,d));
      }`,
  }))
  ring.frustumCulled = false
  const bloom = bloomPass(renderer)
  const draw = obj => {
    obj.quaternion.copy(state.rotation)
    obj.position.copy(state.center).applyQuaternion(state.rotation).negate()
    renderer.render(obj, camera)
  }
  function drawSurface(pair) {
    renderer.clearDepth()
    draw(pair[0])
    draw(pair[1])
  }
  function drawRing(slot, dashed) {
    const position = ring.geometry.attributes.position
    position.array.set(points.subarray(slot * 3, slot * 3 + 3))
    position.needsUpdate = true
    uniforms.dashed.value = +dashed
    draw(ring)
  }
  let lastIds, drawOrder, version = -1
  return () => {
    const { width, height, dpi, scale, ids, layers, mode, selected, hovered } = state
    const w = Math.round(width * dpi), h = Math.round(height * dpi)
    if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false)
    camera.right = width / (2 * scale)
    camera.left = -camera.right
    camera.top = height / (2 * scale)
    camera.bottom = -camera.top
    camera.updateProjectionMatrix()
    if (version !== state.version) {
      signalTexture.needsUpdate = true
      version = state.version
    }
    if (ids !== lastIds) {
      pins.geometry.dispose()
      // Draw sugar and MN9 last, keeping visible landmarks over dense overlapping fibers.
      if (mode === 'activity') {
        const roles = state.run?.nodes ?? []
        const rank = new Map(ids.map((slot, i) =>
          [slot, slot === state.silenced ? 3 : roles[i].role === 'mn9' ? 2 : roles[i].role === 'sugar' ? 1 : 0]))
        // Break ties independently of ID order, hemisphere and output sign.
        const key = n => Math.imul(n, 0x9e3779b1) >>> 0
        drawOrder = [...ids].sort((a, b) => rank.get(a) - rank.get(b) || key(a) - key(b))
      } else drawOrder = ids
      const positions = new Float32Array(ids.length * 3)
      drawOrder.forEach((slot, n) => positions.set(points.subarray(slot * 3, slot * 3 + 3), n * 3))
      pins.geometry = halos.geometry = geometry(positions)
      pins.geometry.setAttribute('slot', new THREE.Float32BufferAttribute(drawOrder, 1))
      lastIds = ids
    }
    const { focus, colored } = regionView(state)
    const contrast = mode === 'anatomy' ? (selected >= 0 ? .62 : 1) : .52
    const px = dpi * clamp(scale ** .22, .7, 1.7)
    uniforms.px.value = px
    uniforms.density.value = clamp(scale ** 1.24, .055, 1.65)
    uniforms.contrast.value = focus ? .44 : colored ? .69 * contrast : contrast
    uniforms.colorRegions.value = colored ? (focus ? .33 : .96) : 0
    uniforms.solo.value = +(!layers.regions && !layers.fibers)
    uniforms.selected.value = selected
    uniforms.hovered.value = hovered
    uniforms.mode.value = mode === 'anatomy' ? 0 : mode === 'activity' ? 1 : 2
    renderer.clear()
    if (layers.body) drawSurface(fly)
    if (layers.regions && !colored) drawSurface(neuropils)
    if (layers.shell) drawSurface(outer)
    draw(background)
    if (layers.fibers) draw(traces)
    if (colored) drawSurface(neuropils)
    if (focus) {
      // A separate depth pass exposes the whole selected ROI, including deep structures.
      regionMesh.geometry.setDrawRange(focus.start, focus.count)
      drawSurface(focusedRegion)
      regionMesh.geometry.setDrawRange(0, Infinity)
    }
    if (!ids.length && state.silenced < 0) return
    activeGeometry.clearGroups()
    if (layers.fibers) {
      for (const slot of drawOrder) {
        const at = slot * 4
        const positive = state.signals[at + 3] && state.signals[at]
        if (!positive && slot !== selected && slot !== hovered) continue
        const f = ranges.get(slot)
        if (f) activeGeometry.addGroup(f.start, f.count, 0)
      }
    }
    const hasAccents = activeGeometry.groups.length > 0
    if (mode === 'learning') {
      uniforms.px.value = px / (2 * dpi)
      bloom(() => {
        if (hasAccents) draw(glow)
        draw(halos)
      }, width, height)
      uniforms.px.value = px
    }
    if (mode === 'activity') draw(halos)
    if (hasAccents) draw(accents)
    draw(pins)
    if (selected >= 0) drawRing(selected, false)
    if (mode === 'activity' && state.silenced >= 0) drawRing(state.silenced, true)
  }
}

// Project with the same orthographic transform on the CPU for picking and Canvas 2D.
function projection({ width, height, rotation, center, scale }) {
  const m = new Matrix4().makeRotationFromQuaternion(rotation).elements
  for (let i = 0; i <= 8; i += 4) {
    m[i] *= scale
    m[i + 1] *= -scale
  }
  m[12] = width / 2 - m[0] * center.x - m[4] * center.y - m[8] * center.z
  m[13] = height / 2 - m[1] * center.x - m[5] * center.y - m[9] * center.z
  return m
}

function projectX(m, a, i) {
  return m[0] * a[i] + m[4] * a[i + 1] + m[8] * a[i + 2] + m[12]
}
function projectY(m, a, i) {
  return m[1] * a[i] + m[5] * a[i + 1] + m[9] * a[i + 2] + m[13]
}

// Local bounds let us skip most of the hundreds of thousands of segments per pointer move.
function fiberBlocks({ atlas, fibers, lookup }) {
  const blocks = new Map()
  for (const { id, start, count } of atlas.fibers) {
    const batch = []
    for (let from = start * 3; from < (start + count) * 3; from += 192) {
      const to = Math.min((start + count) * 3, from + 192)
      const box = new THREE.Box3().setFromArray(fibers.subarray(from, to))
      const center = box.getCenter(new Vector3())
      batch.push({ from, to, center: center.toArray(), radius: center.distanceTo(box.min) })
    }
    blocks.set(lookup.get(id), batch)
  }
  return blocks
}

function pickAt(state, data, blocks, x, y, touch) {
  const m = projection(state)
  const { points, fibers } = data
  let best = Infinity, hit = -1
  const radius = touch ? 15 : 7
  for (const slot of state.ids) {
    const weight = state.signals[slot * 4 + 3] / 255
    const d = Math.hypot(projectX(m, points, slot * 3) - x, projectY(m, points, slot * 3) - y)
    const cost = d - weight * 3 - 2
    if (d <= radius && cost < best) {
      best = cost
      hit = slot
    }
    if (!state.layers.fibers) continue
    const groups = blocks.get(slot)
    if (!groups) continue
    for (const group of groups) {
      const limit = group.radius * state.scale + radius
      if (Math.abs(projectX(m, group.center, 0) - x) > limit ||
          Math.abs(projectY(m, group.center, 0) - y) > limit) continue
      for (let i = group.from; i < group.to; i += 6) {
        const ax = projectX(m, fibers, i) - x
        const ay = projectY(m, fibers, i) - y
        const dx = projectX(m, fibers, i + 3) - x - ax
        const dy = projectY(m, fibers, i + 3) - y - ay
        const t = clamp(-(ax * dx + ay * dy) / (dx * dx + dy * dy || 1), 0, 1)
        const x0 = ax + dx * t, y0 = ay + dy * t
        const d2 = x0 * x0 + y0 * y0
        if (d2 > radius * radius * .41) continue
        const dist = Math.sqrt(d2)
        const score = dist - weight * 2.2
        if (dist < radius * .64 && score < best) {
          best = score
          hit = slot
        }
      }
    }
  }
  return hit
}

// Cast the orthographic click into atlas space. Welding retains the original triangle
// order, so the hit face maps directly back to the vertex ranges in atlas.regions.
function pickRegion(state, data, x, y) {
  if (!state.layers.regions) return null
  const inverse = state.rotation.clone().invert()
  const origin = new Vector3((x - state.width / 2) / state.scale, (state.height / 2 - y) / state.scale, 20000)
  origin.applyQuaternion(inverse).add(state.center)
  const direction = new Vector3(0, 0, -1).applyQuaternion(inverse)
  const ray = new THREE.Raycaster(origin, direction, 1, 40000)
  const hit = ray.intersectObject(data.regionMesh, false)[0]
  if (!hit) return null
  const i = hit.faceIndex * 3
  return data.atlas.regions.find(r => r.start <= i && i < r.start + r.count) ?? null
}

function fallback(canvas, data, state) {
  const ctx = canvas.getContext('2d', { alpha: false })
  const { points, fibers, atlas, lookup, shell, regions, body } = data
  const splits = new Map(atlas.fibers.map(f => [lookup.get(f.id), f]))
  // Keep a representative subset of actual mesh edges for the outer and inner surfaces.
  function wireframe(a, max) {
    const stride = Math.ceil(a.length / 9 / max) || 1
    const b = new Float32Array(Math.ceil(a.length / (9 * stride)) * 6)
    for (let i = 0, k = 0; i < a.length; i += stride * 9, k += 6) {
      b.set(a.subarray(i, i + 6), k)
    }
    return b
  }
  const hull = wireframe(shell, 45000), lobes = wireframe(regions, 45000), fly = wireframe(body, 55000)
  return () => {
    const { width, height, dpi, scale, layers, ids, mode, selected, hovered, signals } = state
    const m = projection(state)
    const w = Math.round(width * dpi), h = Math.round(height * dpi)
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0)
    ctx.globalAlpha = 1
    ctx.fillStyle = 'black'
    ctx.fillRect(0, 0, width, height)
    ctx.globalCompositeOperation = 'screen'
    const { focus, colored } = regionView(state)
    const contrast = focus ? .4 : colored ? .66 : mode === 'anatomy' ? 1 : .5
    const density = clamp(scale, .08, 1.24)
    function strokes(a, opacity, stride = 1, begin = 0, end = a.length, color = '#c2d4e6') {
      ctx.strokeStyle = color
      ctx.globalAlpha = Math.min(1, opacity)
      ctx.beginPath()
      for (let i = begin; i < end; i += 6 * stride) {
        ctx.moveTo(projectX(m, a, i), projectY(m, a, i))
        ctx.lineTo(projectX(m, a, i + 3), projectY(m, a, i + 3))
        if ((i - begin) % (stride * 3072) === 3066 * stride) {
          ctx.stroke()
          ctx.beginPath()
        }
      }
      ctx.stroke()
    }
    ctx.lineWidth = .75
    if (layers.body) strokes(fly, .115)
    if (layers.shell) strokes(hull, .128 * density * contrast)
    if (layers.regions) strokes(lobes, .112 * density * contrast)
    if (layers.fibers) strokes(fibers, .15 * density * contrast, Math.ceil(fibers.length / 550000))
    ctx.fillStyle = '#e3edff'
    ctx.globalAlpha = .34 * density * contrast
    const r = clamp(scale * .62, .3, 1.3)
    for (let i = 0; i < points.length; i += 3) {
      ctx.fillRect(projectX(m, points, i) - r, projectY(m, points, i) - r, 2 * r, 2 * r)
    }
    function fillRegion({ start, count }, color, opacity) {
      ctx.fillStyle = color
      ctx.globalAlpha = opacity
      ctx.beginPath()
      for (let i = start * 3, end = i + count * 3; i < end; i += 9) {
        const ax = projectX(m, regions, i), ay = projectY(m, regions, i)
        const bx = projectX(m, regions, i + 3), by = projectY(m, regions, i + 3)
        const cx = projectX(m, regions, i + 6), cy = projectY(m, regions, i + 6)
        // Consistent winding fills a projected region once, even where multiple faces overlap.
        if ((bx - ax) * (cy - ay) <= (cx - ax) * (by - ay)) continue
        ctx.moveTo(ax, ay)
        ctx.lineTo(bx, by)
        ctx.lineTo(cx, cy)
        ctx.closePath()
      }
      ctx.fill()
    }
    if (colored) {
      for (const region of atlas.regions) {
        if (region !== focus) fillRegion(region, data.regionColors[region.name], focus ? .11 : .37)
      }
    }
    if (focus) fillRegion(focus, regionGold, .79)
    ctx.globalCompositeOperation = 'source-over'
    for (const slot of ids) {
      const power = signals[slot * 4 + 3] / 255
      const dim = mode === 'learning' && power > 0 && !signals[slot * 4]
      const color = power ? `rgb(${signals.subarray(slot * 4, slot * 4 + 3).join(',')})` : '#ffffff'
      const highlight = selected === slot || hovered === slot
      const x = projectX(m, points, slot * 3), y = projectY(m, points, slot * 3)
      const split = splits.get(slot)
      const strength = highlight ? 1 : dim ? .38 * power : .86 * power
      if (layers.fibers && split && strength) {
        if (mode === 'learning' && !dim && power) {
          ctx.lineWidth = 5
          strokes(fibers, .14 * power, 1, split.start * 3, (split.start + split.count) * 3, color)
        }
        ctx.lineWidth = 1
        strokes(fibers, strength, 1, split.start * 3, (split.start + split.count) * 3, color)
      }
      if (power && !dim) {
        const glow = ctx.createRadialGradient(x, y, 0, x, y, 14)
        glow.addColorStop(0, color)
        glow.addColorStop(1, 'transparent')
        ctx.globalAlpha = .75 * power
        ctx.fillStyle = glow
        ctx.fillRect(x - 14, y - 14, 28, 28)
      }
      ctx.globalAlpha = .5 + .5 * strength
      ctx.fillStyle = color
      ctx.beginPath()
      ctx.arc(x, y, 1.15 + 2 * strength, 0, 2 * Math.PI)
      ctx.fill()
      if (slot === selected) {
        ctx.strokeStyle = 'white'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.arc(x, y, 9, 0, 2 * Math.PI)
        ctx.stroke()
      }
    }
    if (mode === 'activity' && state.silenced >= 0) {
      const i = state.silenced * 3
      ctx.save()
      ctx.globalAlpha = 1
      ctx.setLineDash([4, 4])
      ctx.beginPath()
      ctx.arc(projectX(m, points, i), projectY(m, points, i), 13, 0, 2 * Math.PI)
      ctx.strokeStyle = 'black'
      ctx.lineWidth = 3.5
      ctx.stroke()
      ctx.strokeStyle = 'white'
      ctx.lineWidth = 1.75
      ctx.stroke()
      ctx.restore()
    }
  }
}

function frame(data, body) {
  const orientation = new Quaternion()
  if (body) orientation.setFromEuler(new THREE.Euler(.22, -1.13, -.07, 'ZXY'))
  const bound = new THREE.Box3()
  const p = new Vector3()
  const xyz = body ? data.body : data.shell
  for (let i = 0; i < xyz.length; i += 3) bound.expandByPoint(p.fromArray(xyz, i).applyQuaternion(orientation))
  const size = bound.getSize(new Vector3())
  const center = bound.getCenter(new Vector3()).applyQuaternion(orientation.clone().invert())
  return { orientation, size, center }
}

function controls(canvas, state, data, draw, { onSelect, onHover, onViewChange, onRegion }) {
  const blocks = fiberBlocks(data)
  const brain = frame(data, false), animal = frame(data, true)
  const pointers = new Map()
  const spin = new THREE.Vector2()
  const target = { rotation: new Quaternion(), center: new Vector3(), zoom: 1 }
  let raf = 0, previous = 0, hover = null, moved = false, fit = 1
  let lastMove = 0, lastReported = -1
  const idAt = slot => data.atlas.ids[slot] ?? null
  const pickingRegions = () => state.mode === 'anatomy' && state.regionPicking
  const track = (x, y) => {
    const rect = canvas.getBoundingClientRect()
    return [x - rect.left, y - rect.top]
  }
  const rotate = (dx, dy) => {
    const q = new Quaternion().setFromEuler(new THREE.Euler(dy, dx, 0, 'YXZ'))
    target.rotation.premultiply(q).normalize()
  }
  const updateHover = () => {
    const { clientX, clientY } = hover
    const slot = pickAt(state, data, blocks, ...track(clientX, clientY), false)
    state.hovered = slot
    canvas.style.cursor = slot < 0 ? 'grab' : 'pointer'
    onHover?.(idAt(slot), clientX, clientY)
    hover = null
  }
  function tick(time) {
    raf = 0
    const dt = clamp(time - previous, 1, 40)
    previous = time
    if (!pointers.size && spin.lengthSq() > 1e-9) {
      rotate(spin.x * dt, spin.y * dt)
      spin.multiplyScalar(Math.exp(-dt / 205))
    }
    const rate = pointers.size ? 1 : 1 - Math.exp(-dt / 66)
    state.rotation.slerp(target.rotation, rate)
    state.center.lerp(target.center, rate)
    state.zoom = THREE.MathUtils.lerp(state.zoom, target.zoom, rate)
    const moving = state.rotation.angleTo(target.rotation) > .0002 ||
      state.center.distanceTo(target.center) > .02 || Math.abs(target.zoom - state.zoom) > .0001
    if (!moving) {
      state.rotation.copy(target.rotation)
      state.center.copy(target.center)
      state.zoom = target.zoom
    }
    state.scale = fit * state.zoom
    if (hover) updateHover()
    if (lastReported !== state.zoom) {
      lastReported = state.zoom
      onViewChange?.(state.zoom)
    }
    if (state.width && state.height) draw()
    if (moving || (!pointers.size && spin.lengthSq() > 1e-9)) request()
  }
  function request() {
    if (!raf) raf = requestAnimationFrame(tick)
  }
  function clearHover() {
    hover = null
    if (state.hovered >= 0) {
      state.hovered = -1
      onHover?.(null, 0, 0)
      request()
    }
    canvas.style.cursor = pointers.size ? 'grabbing' : pickingRegions() ? 'crosshair' : 'grab'
  }
  function resize() {
    const rect = canvas.getBoundingClientRect()
    state.width = rect.width
    state.height = rect.height
    state.dpi = Math.min(window.devicePixelRatio || 1, 2)
    const size = (state.layers.body ? animal : brain).size
    fit = Math.max(.001, Math.min(state.width * .935 / size.x, state.height * .886 / size.y))
    request()
  }
  function reset(immediate = false) {
    clearHover()
    spin.set(0, 0)
    const view = state.layers.body ? animal : brain
    target.center.copy(view.center)
    target.rotation.copy(view.orientation)
    target.zoom = 1
    if (immediate) {
      state.rotation.copy(target.rotation)
      state.center.copy(target.center)
      state.zoom = 1
    }
    resize()
  }
  function zoomBy(factor, point) {
    if (!Number.isFinite(factor) || factor <= 0) return
    const next = clamp(target.zoom * factor, .3, state.layers.body ? 35 : 12)
    if (point) {
      const offset = new Vector3(point[0] - state.width / 2, state.height / 2 - point[1], 0)
      offset.multiplyScalar((1 / target.zoom - 1 / next) / fit)
      target.center.add(offset.applyQuaternion(target.rotation.clone().invert()))
    }
    target.zoom = next
    clearHover()
    request()
  }
  function focus(id) {
    const slot = data.lookup.get(id)
    if (slot === undefined) return
    clearHover()
    spin.set(0, 0)
    target.center.fromArray(data.points, slot * 3)
    target.zoom = state.layers.body ? 13 : 2.65
    request()
  }
  canvas.style.touchAction = 'none'
  canvas.addEventListener('wheel', event => {
    event.preventDefault()
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? state.height : 1)
    zoomBy(Math.exp(-clamp(delta, -180, 180) * (event.ctrlKey ? .012 : .0018)), track(event.clientX, event.clientY))
  }, { passive: false })
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0) return
    canvas.setPointerCapture(event.pointerId)
    const [x, y] = track(event.clientX, event.clientY)
    pointers.set(event.pointerId, { x, y, startX: x, startY: y })
    moved = pointers.size > 1
    spin.set(0, 0)
    lastMove = event.timeStamp
    clearHover()
  })
  canvas.addEventListener('pointermove', event => {
    const entry = pointers.get(event.pointerId)
    if (!entry) {
      if (event.pointerType !== 'touch' && !pointers.size && !pickingRegions()) {
        hover = event
        request()
      }
      return
    }
    const [x, y] = track(event.clientX, event.clientY)
    if (!moved && Math.hypot(x - entry.startX, y - entry.startY) < 4) return
    moved = true
    if (pointers.size === 1) {
      const step = Math.PI / Math.max(270, Math.min(state.width, state.height))
      const dx = (x - entry.x) * step, dy = (y - entry.y) * step
      rotate(dx, dy)
      const dt = Math.max(8, event.timeStamp - lastMove)
      spin.lerp(new THREE.Vector2(dx / dt, dy / dt), .53).clampLength(0, .003)
      lastMove = event.timeStamp
    } else {
      const other = [...pointers.values()].find(p => p !== entry)
      const prev = Math.hypot(entry.x - other.x, entry.y - other.y)
      const next = Math.hypot(x - other.x, y - other.y)
      if (prev > 4) zoomBy(next / prev, [(x + other.x) / 2, (y + other.y) / 2])
    }
    Object.assign(entry, { x, y })
    request()
  })
  function release(event) {
    if (!pointers.delete(event.pointerId)) return
    if (event.timeStamp - lastMove > 85 || event.type !== 'pointerup') spin.set(0, 0)
    if (!moved && event.type === 'pointerup') {
      const point = track(event.clientX, event.clientY)
      if (pickingRegions()) {
        state.region = pickRegion(state, data, ...point)
        onRegion?.(state.region?.name ?? null)
      } else {
        const slot = pickAt(state, data, blocks, ...point, event.pointerType === 'touch')
        state.selected = slot
        onSelect?.(idAt(slot))
      }
    }
    clearHover()
    request()
  }
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(name, release)
  canvas.addEventListener('pointerleave', clearHover)
  new ResizeObserver(resize).observe(canvas)
  reset(true)
  return { focus, zoomBy, reset, request, clearHover }
}

export async function createViewer(canvas, callbacks = {}) {
  const [atlas, shell, regions, body, points, fibers] = await Promise.all(
    ['atlas.json', 'brain.bin', 'regions.bin', 'body.bin', 'points.bin', 'fibers.bin'].map(load),
  )
  if (points.length !== atlas.ids.length * 3) throw Error('참조점과 뉴런 ID 수가 다릅니다.')
  const lookup = new Map(atlas.ids.map((id, i) => [id, i]))
  if (atlas.version !== '630' || lookup.size !== atlas.ids.length ||
      atlas.signs?.length !== lookup.size || atlas.fibers.some(f => !lookup.has(f.id))) {
    throw Error('v630 지도와 뉴런 ID 또는 출력 부호가 일치하지 않습니다.')
  }
  const regionColors = Object.freeze(Object.fromEntries(atlas.regions.map(({ name }) =>
    [name, regionPalette[name.replace(/_[LR]$/, '')] ?? '#b6c4d3'])))
  const regionMesh = new THREE.Mesh(surface(regions, atlas.regions, regionColors),
    new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }))
  const data = { atlas, lookup, shell, regions, body, points, fibers, regionColors, regionMesh }
  const state = {
    mode: 'anatomy', layers: { body: false, shell: true, regions: true, fibers: true },
    elapsed: 10000, ids: [], selected: -1, hovered: -1, version: 0,
    region: null, colorRegions: false, regionPicking: false, silenced: -1,
    rotation: new Quaternion(), center: new Vector3(), zoom: 1, scale: 1,
    signals: new Uint8Array(Math.ceil(atlas.ids.length / textureWidth) * textureWidth * 4),
  }
  const context = canvas.getContext('webgl2', { antialias: true, alpha: false })
  const draw = context ? webgl(canvas, context, data, state) : fallback(canvas, data, state)
  const view = controls(canvas, state, data, draw, callbacks)
  function updateSignals() {
    state.signals.fill(0)
    if (state.mode === 'activity') setActivity(state)
    if (state.mode === 'learning') setWeights(state)
    state.version++
    view.request()
  }
  function candidates() {
    const items = state.mode === 'activity' ? state.run?.nodes
      : state.mode === 'learning' ? state.learning?.ids : atlas.fibers
    state.ids = (items || []).map(item => lookup.get(item.id ?? item))
    if (!state.ids.includes(state.selected)) state.selected = -1
    view.clearHover()
    updateSignals()
  }
  candidates()
  return {
    atlas, regionColors,
    hasId: id => lookup.has(id),
    setRegion(name) {
      state.region = atlas.regions.find(r => r.name === name) ?? null
      view.request()
    },
    setRegionColors(enabled) {
      state.colorRegions = Boolean(enabled)
      view.request()
    },
    setRegionPicking(enabled) {
      state.regionPicking = Boolean(enabled)
      view.clearHover()
    },
    setRun(run) {
      state.run = run
      state.silenced = lookup.get(run?.silenced) ?? -1
      state.hues = run ? activityColors(run, data) : []
      if (state.mode === 'activity') candidates()
    },
    setMode(mode) {
      if (mode === state.mode) return
      state.mode = mode
      candidates()
    },
    setLayers(layers) {
      const switchView = state.layers.body !== layers.body
      state.layers = { ...layers }
      if (switchView) view.reset(true)
      else view.request()
    },
    setLearning(learning, task, step) {
      Object.assign(state, { learning, task, step })
      if (state.mode === 'learning') candidates()
    },
    seek(elapsed) {
      if (state.elapsed === elapsed) return
      state.elapsed = elapsed
      if (state.mode === 'activity') updateSignals()
    },
    select(id) {
      const slot = lookup.get(id)
      state.selected = state.ids.includes(slot) ? slot : -1
      view.request()
    },
    zoomBy(factor) { view.zoomBy(factor) },
    reset() { view.reset() },
    focus: view.focus,
  }
}
