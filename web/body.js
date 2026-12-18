import * as THREE from './three.module.js'

const byId = id => document.getElementById(id)
const clamp = (value, min, max) => Math.min(max, Math.max(min, value))
const labels = { closed: '단맛 되먹임', cut: 'MN9 전달 차단', blank: '무자극' }
const gold = '#ffd675'
const mint = '#76efcb'
const format = new Intl.NumberFormat('ko-KR', { maximumFractionDigits: 2 })
const value = number => format.format(number)
const forelegs = [0, 3] // LF, LM, LH, RF, RM, RH

// All positions are in millimetres, Z up. Color is for display only. Use the
// initial orientation to attach the pigment to each segment in mesh space.
function eyeSurface() {
  const tile = document.createElement('canvas')
  tile.width = 128
  tile.height = 224
  const ctx = tile.getContext('2d')
  ctx.fillStyle = '#83120a'
  ctx.fillRect(0, 0, tile.width, tile.height)
  for (let row = 0; row <= 2; row++) {
    for (let col = 0; col <= 1; col++) {
      const x = col * 128 + (row % 2) * 64, y = row * 112
      const glint = ctx.createRadialGradient(x - 15, y - 16, 2, x, y, 67)
      glint.addColorStop(0, '#ff7552')
      glint.addColorStop(.24, '#ee4421')
      glint.addColorStop(.78, '#ce2413')
      glint.addColorStop(1, '#951510')
      ctx.beginPath()
      ctx.arc(x, y, 63, 0, Math.PI * 2)
      ctx.fillStyle = glint
      ctx.fill()
    }
  }
  const texture = new THREE.CanvasTexture(tile)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping
  return texture
}

function makeFly(meshes, pose) {
  const eye = new THREE.MeshStandardMaterial({ map: eyeSurface(), roughness: .32 })
  const wing = new THREE.MeshPhysicalMaterial({
    color: 0xc0ced7, transparent: true, opacity: .28, depthWrite: false,
    roughness: .31, iridescence: .48, side: THREE.DoubleSide, forceSinglePass: true,
  })
  const shell = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .49 })
  return meshes.map(({ name, vertices, indices }, i) => {
    const geo = new THREE.BufferGeometry()
    const pos = new THREE.Float32BufferAttribute(vertices, 3)
    geo.setAttribute('position', pos)
    geo.setIndex(indices)
    geo.computeVertexNormals()
    const q = new THREE.Quaternion().fromArray(pose, i * 7 + 3).normalize()
    const v = new THREE.Vector3()
    const part = /wing/i.test(name) ? wing : /eye/i.test(name) ? eye : shell
    if (part === eye) {
      const uv = []
      for (let j = 0; j < pos.count; j++) {
        v.fromBufferAttribute(pos, j).applyQuaternion(q)
        uv.push(26 * (v.x + .24), 15 * (v.z + .28))
      }
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
    } else if (part === shell) {
      const abdomen = /A1A2|A[3-6]/i.test(name)
      const face = /head|pedicel|rostrum/i.test(name)
      const pigment = /tarsus|arista|funiculus/i.test(name) ? 0x9b5a2c :
        /tibia|femur|coxa|haltere/i.test(name) ? 0xd99850 : face ? 0xd18b45 : 0xa26031
      const dark = new THREE.Color(0x43261a)
      const light = new THREE.Color(abdomen ? 0xe19948 : pigment)
      const c = new THREE.Color()
      const colors = []
      for (let j = 0; j < pos.count; j++) {
        v.fromBufferAttribute(pos, j).applyQuaternion(q)
        if (abdomen) {
          const band = v.x + .22 * v.z + (/A6/i.test(name) ? .01 : .045)
          c.copy(dark).lerp(light, THREE.MathUtils.smoothstep(band, -.018, .027))
        } else {
          c.copy(light)
          if (/thorax/i.test(name)) c.lerp(dark, .6 * Math.exp(-34 * v.y ** 2))
        }
        colors.push(c.r, c.g, c.b)
      }
      geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
    }
    const mesh = new THREE.Mesh(geo, part)
    mesh.name = name
    mesh.castShadow = mesh.receiveShadow = part !== wing
    return mesh
  })
}

// Draw the surface in world coordinates. Grid spacing is one millimetre.
// The patch is defined by the recording, independently of the input gate.
function makeFloor(patch) {
  const floor = new THREE.ShaderMaterial({
    uniforms: {
      sugar: { value: new THREE.Vector3(patch.x, patch.y, patch.r) },
      origin: { value: new THREE.Vector2() },
      radius: { value: 4 },
    },
    vertexShader: `
      varying vec2 world;
      void main() {
        world = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec2 world;
      uniform vec3 sugar;
      uniform vec2 origin;
      uniform float radius;
      void main() {
        vec2 px = max(fwidth(world), vec2(.0001));
        vec2 cell = abs(fract(world + .5) - .5) / px;
        float grid = 1. - smoothstep(.0, 1., min(cell.x, cell.y));
        float tick = 1. - smoothstep(.8, 1.7, length(cell));
        float shade = 1. - smoothstep(.12, 1.1, length(world - origin) / radius);
        vec3 color = vec3(.082, .088, .099) + .114 * grid + .14 * tick;
        float edge = length(world - sugar.xy) - sugar.z;
        float width = max(fwidth(edge), .0005);
        float mask = 1. - smoothstep(-width, width, edge);
        vec2 grain = floor(world * 150.);
        float seed = fract(sin(dot(grain, vec2(12.9898, 78.233))) * 43758.5453);
        float sparkle = smoothstep(.91, 1., seed) * (1. - smoothstep(.004, .021, width));
        float rim = 1. - smoothstep(0., width * 1.6, abs(edge));
        color += vec3(1., .646, .12) * mask * (.16 + .14 * sparkle + .16 * exp(-abs(edge) * 16.));
        color = mix(color, vec3(1., .82, .42), rim);
        gl_FragColor = vec4(color * shade, 1.);
      }`,
  })
  return new THREE.Mesh(new THREE.PlaneGeometry(40, 24), floor)
}

function pathExtent(data) {
  const { x, y, r } = data.patch
  const limits = new THREE.Box2(new THREE.Vector2(x - r, y - r), new THREE.Vector2(x + r, y + r))
  for (const { frames } of data.runs) {
    for (const frame of frames) limits.expandByPoint(new THREE.Vector2(...frame.xyz))
  }
  return {
    center: limits.getCenter(new THREE.Vector2()),
    span: limits.getSize(new THREE.Vector2()),
  }
}

function createArena(data) {
  const canvas = byId('scene')
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(30, 1, .02, 160)
  camera.up.set(0, 0, 1)
  const { center, span } = pathExtent(data)
  const floor = makeFloor(data.patch)
  const shadow = new THREE.Mesh(floor.geometry, new THREE.ShadowMaterial({ opacity: .78, depthWrite: false }))
  shadow.position.z = .001
  shadow.receiveShadow = true
  shadow.renderOrder = -2
  const fly = makeFly(data.meshes, data.runs[0].frames[0].pose)
  const thorax = fly.find(mesh => /thorax/i.test(mesh.name))
  const belly = fly.find(mesh => /A4/i.test(mesh.name))
  const sun = new THREE.DirectionalLight(0xfff1dc, 2.65)
  sun.castShadow = true
  sun.shadow.mapSize.set(1024, 1024)
  sun.shadow.bias = -.00024
  sun.shadow.normalBias = .004
  Object.assign(sun.shadow.camera, { left: -3.4, right: 3.4, top: 3.4, bottom: -3.4, near: .1, far: 18 })
  sun.shadow.camera.updateProjectionMatrix()
  const rim = new THREE.DirectionalLight(0xc7e1ff, 3.25)
  rim.position.set(-3, 3, 2)
  const ambient = new THREE.HemisphereLight(0xfff6ea, 0xb1a79d, 1.34)
  ambient.position.set(0, 0, 1)
  scene.add(floor, shadow, ...fly, sun, sun.target, rim, ambient)

  const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: .87 }))
  trail.renderOrder = -1
  const contacts = forelegs.map(() => new THREE.Mesh(
    new THREE.RingGeometry(.084, .099, 40),
    new THREE.MeshBasicMaterial({ color: 0xffffff }),
  ))
  scene.add(trail, ...contacts)

  let frames, index = 0, mode = 'follow', zoom, azimuth, elevation
  const target = new THREE.Vector3()
  const lamp = new THREE.Vector3(4, -5, 7)
  const cameraRay = new THREE.Vector3()

  function draw() {
    if (!frames) return
    const overview = mode === 'overview'
    const { xyz } = frames[index]
    target.fromArray(xyz)
    sun.target.position.copy(target)
    sun.position.copy(target).add(lamp)
    if (overview) {
      target.set(center.x, center.y, .45)
    } else {
      if (thorax) target.copy(thorax.position)
      if (belly) target.lerp(belly.position, .27)
      target.z *= .55
    }
    const height = overview ? Math.max(span.y + 5.6, (span.x + 6) / camera.aspect) :
      Math.max(3.55, 5.2 / camera.aspect)
    const distance = height / (2 * Math.tan(Math.PI / 12) * zoom)
    cameraRay.set(Math.sin(azimuth) * Math.cos(elevation), -Math.cos(azimuth) * Math.cos(elevation), Math.sin(elevation))
    camera.position.copy(target).addScaledVector(cameraRay, distance)
    camera.lookAt(target)
    const { origin, radius } = floor.material.uniforms
    origin.value.set(target.x, target.y)
    radius.value = Math.max(4.8, height / zoom * .96, height * camera.aspect / zoom * .64)
    renderer.render(scene, camera)
  }

  function frame(next, at) {
    if (next !== frames) {
      frames = next
      trail.geometry.dispose()
      trail.geometry = new THREE.BufferGeometry().setFromPoints(frames.map(({ xyz }) => new THREE.Vector3(xyz[0], xyz[1], .008)))
    }
    index = at
    const { pose, feet, contact } = frames[index]
    fly.forEach((mesh, i) => {
      mesh.position.fromArray(pose, i * 7)
      mesh.quaternion.fromArray(pose, i * 7 + 3).normalize()
    })
    contacts.forEach((ring, i) => {
      const leg = forelegs[i]
      ring.visible = Boolean(contact[leg])
      ring.position.set(feet[leg][0], feet[leg][1], .012)
    })
    trail.geometry.setDrawRange(0, at + 1)
    draw()
  }

  function reset(view = mode) {
    mode = view
    zoom = 1
    azimuth = view === 'follow' ? .49 : 0
    elevation = view === 'follow' ? .40 : Math.PI / 2 - .001
    for (const button of document.querySelectorAll('[data-view]')) {
      button.setAttribute('aria-pressed', button.dataset.view === mode)
    }
    byId('map').hidden = mode === 'overview'
    draw()
  }
  function orbit(dx, dy) {
    azimuth -= dx * .008
    elevation = clamp(elevation + dy * .008, .045, Math.PI / 2 - .001)
    draw()
  }
  function scale(factor) {
    zoom = clamp(zoom * factor, .32, mode === 'overview' ? 8 : 4.5)
    draw()
  }
  const pointers = new Map()
  function pinch() {
    const [a, b] = pointers.values()
    return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
  }
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pointers.size >= 2) return
    pointers.set(event.pointerId, event)
    canvas.setPointerCapture(event.pointerId)
  })
  canvas.addEventListener('pointermove', event => {
    const last = pointers.get(event.pointerId)
    if (!last) return
    const before = pointers.size === 2 ? pinch() : null
    pointers.set(event.pointerId, event)
    if (before) scale(pinch() / before)
    else orbit(event.clientX - last.clientX, event.clientY - last.clientY)
  })
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, event => pointers.delete(event.pointerId))
  }
  canvas.addEventListener('wheel', event => {
    event.preventDefault()
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 180 : 1)
    scale(Math.exp(-clamp(delta, -180, 180) * .002))
  }, { passive: false })
  canvas.addEventListener('dblclick', () => reset())
  canvas.addEventListener('keydown', event => {
    const offsets = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, 12], ArrowDown: [0, -12] }
    if (event.key in offsets) {
      event.preventDefault()
      orbit(...offsets[event.key])
    }
  })
  byId('reset').onclick = () => reset()
  byId('in').onclick = () => scale(1.2)
  byId('out').onclick = () => scale(1 / 1.2)
  for (const button of document.querySelectorAll('[data-view]')) button.onclick = () => reset(button.dataset.view)
  reset()
  new ResizeObserver(() => {
    const { clientWidth: width, clientHeight: height } = canvas
    if (!width || !height) return
    camera.aspect = width / height
    camera.updateProjectionMatrix()
    renderer.setSize(width, height, false)
    draw()
  }).observe(canvas)
  return frame
}

function sizeCanvas(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight
  const ratio = Math.min(devicePixelRatio, 2)
  if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio)
  if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio)
  const ctx = canvas.getContext('2d')
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, w, h)
  return { ctx, w, h }
}

function createMap(data) {
  const canvas = byId('map')
  const { center, span } = pathExtent(data)
  const { patch } = data
  let frames, at
  function draw() {
    if (!frames || canvas.hidden) return
    const { ctx, w, h } = sizeCanvas(canvas)
    if (w <= 12 || h <= 10) return
    const k = Math.min((w - 12) / span.x, (h - 10) / span.y)
    const x = a => (a - center.x) * k + w / 2
    const y = b => (center.y - b) * k + h / 2
    function disc(a, b, r, color, stroke) {
      ctx.beginPath()
      ctx.arc(x(a), y(b), r, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
      ctx.strokeStyle = stroke
      ctx.stroke()
    }
    ctx.lineWidth = 1
    ctx.strokeStyle = '#ffffff23'
    for (let i = 0; i < w; i += k) {
      ctx.beginPath()
      ctx.moveTo(i, 0)
      ctx.lineTo(i, h)
      ctx.stroke()
    }
    for (let i = 0; i < h; i += k) {
      ctx.beginPath()
      ctx.moveTo(0, i)
      ctx.lineTo(w, i)
      ctx.stroke()
    }
    disc(patch.x, patch.y, patch.r * k, '#ffd67538', gold)
    ctx.beginPath()
    for (let i = 0; i <= at; i++) ctx.lineTo(x(frames[i].xyz[0]), y(frames[i].xyz[1]))
    ctx.lineWidth = 1.5
    ctx.strokeStyle = '#fff'
    ctx.stroke()
    const [a, b] = frames[at].xyz
    disc(a, b, 3.6, '#fff', '#111')
  }
  new ResizeObserver(draw).observe(canvas)
  return (next, index) => {
    frames = next
    at = index
    draw()
  }
}

// Each column ending at t represents the interval (t - dt, t]. The two
// contact lanes show measurements at t, not the controller's input gate.
function createChart({ runs, durationMs, dtMs }) {
  const series = [['pulses', gold], ['spikes', '#eee'], ['mn9', mint], ['drive', '#c7d3e3']]
  const peaks = series.map(([key]) => Math.max(1, ...runs.flatMap(run => run.frames.map(f => f[key]))))
  const chart = byId('chart')
  let frames
  for (let i = 0; i <= 4; i++) {
    const tick = document.createElement('span')
    tick.textContent = value(i * durationMs / 4) + (i === 4 ? ' ms' : '')
    tick.style.left = i * 25 + '%'
    byId('ticks').append(tick)
  }
  function draw() {
    if (!frames) return
    const { ctx, w, h } = sizeCanvas(chart)
    const lane = h / 5, step = dtMs * w / durationMs
    ctx.fillStyle = '#151618'
    for (let i = 0; i < 5; i++) ctx.fillRect(0, i * lane + 2, w, lane - 4)
    ctx.fillStyle = '#323335'
    for (let i = 1; i < 4; i++) ctx.fillRect(Math.floor(i * w / 4), 0, 1, h)
    for (const f of frames) {
      const right = f.ms * w / durationMs
      ctx.fillStyle = '#fff'
      forelegs.forEach((foot, i) => {
        if (f.contact[foot]) ctx.fillRect(right - step / 2, i * lane / 2 + 3, step + .2, lane / 2 - 5)
      })
      if (!f.ms) continue
      if (f.taste) {
        ctx.fillStyle = '#ffd67538'
        ctx.fillRect(right - step, lane + 2, step, lane - 4)
      }
      series.forEach(([key, color], i) => {
        const height = (lane - 7) * f[key] / peaks[i]
        const bottom = (i + 2) * lane - 2
        ctx.fillStyle = color
        if (key === 'drive') {
          ctx.globalAlpha = .24
          ctx.fillRect(right - step, bottom - height, step, height)
          ctx.globalAlpha = 1
          ctx.fillRect(right - step, bottom - height, step + .15, 1.6)
        } else if (height) {
          ctx.fillRect(right - step, bottom - height, Math.max(step * .78, step - 1.2), height)
        }
      })
    }
  }
  new ResizeObserver(draw).observe(chart)
  return next => {
    frames = next
    draw()
  }
}

function describe({ seed, patch, summary, dtMs, durationMs }) {
  byId('record').textContent = `단일 시행 · 시드 ${seed}`
  byId('duration').textContent = value(durationMs)
  byId('interval').textContent = `${dtMs} ms 구간`
  byId('rule').textContent = `반지름 ${value(patch.r)} mm의 당 영역에 한쪽 앞다리 끝이라도 닿으면 다음 ${dtMs} ms 동안 단맛 입력을 켭니다. 보행 구동값은 직전 40 ms 동안의 MN9 발화 한 번당 1에서 0.15씩 낮추며, 최솟값은 0.25입니다.`
  byId('how').textContent = `흰 고리는 해당 시점에 땅에 닿은 앞다리 끝입니다. 격자 한 칸은 1 mm입니다. 단맛 입력, 펄스 수, 발화 수와 구동값은 선택 시점 직전 ${dtMs} ms 구간의 값입니다. 외부 펄스 행의 금빛 배경은 단맛 입력이 켜진 구간입니다.`
  const rows = summary.filter(row => row.seed === seed)
  byId('comparison').hidden = !rows.length
  byId('summary-title').textContent = `시드 ${seed} · ${value(durationMs)} ms 전체 기록`
  byId('summary').replaceChildren()
  for (const row of rows) {
    const tr = document.createElement('tr')
    for (const cell of [labels[row.id], value(row.tasteMs) + ' ms', value(row.mn9) + '회', row.distanceMm.toFixed(2) + ' mm']) {
      const td = document.createElement('td')
      td.textContent = cell
      tr.append(td)
    }
    byId('summary').append(tr)
  }
}

function player(data) {
  const { dtMs, durationMs, runs } = data
  const scene = createArena(data)
  const map = createMap(data)
  const chart = createChart(data)
  const seek = byId('seek')
  seek.step = dtMs
  seek.max = durationMs
  let frames, at = -1, elapsed = 0, last = 0, playing = false, animation
  function render() {
    const index = Math.round(elapsed / dtMs)
    if (at === index) return
    at = index
    const f = frames[at]
    scene(frames, at)
    map(frames, at)
    seek.value = f.ms
    byId('cursor').style.left = f.ms / durationMs * 100 + '%'
    byId('time').textContent = value(f.ms)
    byId('lf').classList.toggle('on', !!f.contact[0])
    byId('rf').classList.toggle('on', !!f.contact[3])
    byId('gate').classList.toggle('on', f.taste)
    byId('taste').textContent = f.taste ? '켜짐' : '꺼짐'
    for (const key of ['pulses', 'spikes', 'mn9']) byId(key).textContent = value(f[key])
    byId('drive').textContent = f.drive.toFixed(2)
  }
  function select(id) {
    frames = runs.find(run => run.id === id).frames
    for (const button of document.querySelectorAll('[data-run]')) button.setAttribute('aria-pressed', id === button.dataset.run)
    chart(frames)
    at = -1
    render()
  }
  function tick(now) {
    if (!playing) return
    elapsed += Math.max(0, now - last) * Number(byId('speed').value)
    last = now
    if (elapsed >= durationMs) {
      if (byId('repeat').getAttribute('aria-pressed') === 'true') elapsed %= durationMs
      else {
        elapsed = durationMs
        play(false)
      }
    }
    render()
    if (playing) animation = requestAnimationFrame(tick)
  }
  function play(active) {
    playing = active
    cancelAnimationFrame(animation)
    byId('play-icon').setAttribute('href', active ? '#pause' : '#start')
    const action = active ? '일시 정지' : '재생'
    byId('play').setAttribute('aria-label', action)
    byId('play').title = action + ' (Space)'
    if (active) {
      if (elapsed >= durationMs) elapsed = 0
      last = performance.now()
      animation = requestAnimationFrame(tick)
    }
  }
  function jump(ms) {
    play(false)
    elapsed = clamp(ms, 0, durationMs)
    render()
  }
  for (const button of document.querySelectorAll('[data-run]')) button.onclick = () => select(button.dataset.run)
  seek.onpointerdown = () => play(false)
  seek.oninput = () => jump(seek.valueAsNumber)
  byId('play').onclick = () => play(!playing)
  byId('rewind').onclick = () => jump(0)
  byId('repeat').onclick = event => {
    const button = event.currentTarget
    button.setAttribute('aria-pressed', button.getAttribute('aria-pressed') !== 'true')
  }
  document.addEventListener('keydown', event => {
    if (event.defaultPrevented || byId('details').open || event.ctrlKey || event.metaKey || event.altKey) return
    if (event.target.matches('input, select') || (event.code === 'Space' && event.target.matches('button'))) return
    if (event.code === 'Space') play(!playing)
    else if (event.key === 'ArrowLeft') jump(frames[at].ms - dtMs)
    else if (event.key === 'ArrowRight') jump(frames[at].ms + dtMs)
    else if (event.key === '0') byId('reset').click()
    else if (event.key === '+' || event.key === '=') byId('in').click()
    else if (event.key === '-') byId('out').click()
    else return
    event.preventDefault()
  })
  document.addEventListener('visibilitychange', () => { last = performance.now() })
  byId('about').onclick = () => {
    play(false)
    byId('details').showModal()
  }
  describe(data)
  select('closed')
  play(!matchMedia('(prefers-reduced-motion: reduce)').matches)
}

async function load() {
  byId('status').textContent = '몸체와 신경 기록을 불러오는 중…'
  byId('retry').hidden = true
  try {
    const response = await fetch('/api/body')
    if (!response.ok) throw Error(`보행 기록을 불러오지 못했습니다 (HTTP ${response.status}).`)
    const data = await response.json()
    if (data.version !== 1 || !data.meshes.length || !(data.dtMs > 0 && data.durationMs > 0) ||
        !Object.keys(labels).every(id => {
          const frames = data.runs.find(run => run.id === id)?.frames
          return frames?.length === data.durationMs / data.dtMs + 1 &&
            frames.every((f, i) => f.ms === i * data.dtMs && f.pose.length === data.meshes.length * 7)
        })) throw Error('몸체와 신경 기록의 시간축 또는 형식을 확인하세요.')
    player(data)
    byId('notice').hidden = true
    document.body.classList.add('ready')
  } catch (error) {
    console.error(error)
    byId('status').textContent = /webgl/i.test(error.message) ?
      'WebGL을 시작할 수 없습니다. 브라우저의 그래픽 가속 설정을 확인하세요.' : error.message
    byId('retry').hidden = false
  }
}

byId('retry').onclick = load
load()
