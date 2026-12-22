/* 3D 实景视图。依赖 three.min.js (r128)，其余全部程序化生成，不加载任何外部贴图或模型。
 *
 * 画面组成：天空穹顶（渐变、太阳/月亮、云、星）+ 水面着色器（多层波浪法线、菲涅尔反射、
 * 太阳高光、近岸浅水与浪花、云影）+ 起伏地形的岛屿（树、灯塔）+ 合并网格的船模
 * （集装箱船 / 油轮 / 散货船，夜间有航行灯和舷窗灯）+ 白色尾浪 + 目的地光柱。
 * 浅色主题是白天，深色主题是夜晚。
 */
(function () {
  "use strict";
  const S = 0.01;                      // 1 个场景单位 = 100 米
  const ACTIVE = 0, SUCCESS = 1;
  const lin = (hex) => new THREE.Color(hex).convertSRGBToLinear();
  const fl = (x) => (Number.isInteger(x) ? x + ".0" : String(x));   // GLSL 的浮点字面量必须带小数点

  const ENV = {
    day: {
      top: "#2a78d2", horizon: "#cfe4f4", sun: "#fff1d2", sunDir: [-0.52, 0.5, -0.69], sunPower: 1.0,
      deep: "#0a4a78", shallow: "#35c2c4", cloud: "#ffffff", hemi: 0.75, dir: 2.1, exposure: 0.95, night: 0,
    },
    night: {
      top: "#050b1a", horizon: "#1b3352", sun: "#c9dcff", sunDir: [-0.45, 0.42, -0.79], sunPower: 0.7,
      deep: "#062238", shallow: "#12566a", cloud: "#2a3a52", hemi: 0.5, dir: 0.7, exposure: 1.15, night: 1,
    },
  };

  const GLSL_NOISE = `
    float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
    float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y); }
    float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }
  `;
  const GLSL_SKY = `
    uniform vec3 uTop, uHorizon, uSunDir, uSunCol; uniform float uNight, uTime;
    vec3 skyColor(vec3 d){
      vec3 c = mix(uHorizon, uTop, pow(max(d.y, 0.0), 0.45));
      float s = max(dot(d, uSunDir), 0.0);
      return c + uSunCol * (pow(s, 10.0) * 0.16 + pow(s, 160.0) * 0.55);
    }
  `;

  /* JS 侧的二维值噪声（地形用） */
  function makeNoise(seed) {
    const h = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7 + seed * 13.37) * 43758.5453; return s - Math.floor(s); };
    const n = (x, y) => {
      const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
      const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
      return (h(xi, yi) * (1 - u) + h(xi + 1, yi) * u) * (1 - v) + (h(xi, yi + 1) * (1 - u) + h(xi + 1, yi + 1) * u) * v;
    };
    return (x, y) => 0.55 * n(x, y) + 0.3 * n(x * 2.1 + 5, y * 2.1 + 9) + 0.15 * n(x * 4.3 + 1, y * 4.3 + 3);
  }
  function rng(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  /* 把若干带颜色的小零件合并成一个网格（一次绘制调用） */
  function Builder() {
    const pos = [], nor = [], colr = [], m = new THREE.Matrix4();
    function add(geo, color, x, y, z, ry) {
      const g = geo.index ? geo.toNonIndexed() : geo;
      m.makeRotationY(ry || 0); m.setPosition(x || 0, y || 0, z || 0); g.applyMatrix4(m);
      if (!g.attributes.normal) g.computeVertexNormals();
      const p = g.attributes.position.array, n = g.attributes.normal.array;
      for (let i = 0; i < p.length; i += 3) { pos.push(p[i], p[i + 1], p[i + 2]); nor.push(n[i], n[i + 1], n[i + 2]); colr.push(color.r, color.g, color.b); }
      if (g !== geo) g.dispose(); geo.dispose();
    }
    return {
      box: (w, h, d, x, y, z, c, ry) => add(new THREE.BoxGeometry(w, h, d), c, x, y, z, ry),
      cyl: (rt, rb, h, x, y, z, c, seg) => add(new THREE.CylinderGeometry(rt, rb, h, seg || 10), c, x, y, z),
      cone: (r, h, x, y, z, c, seg) => add(new THREE.ConeGeometry(r, h, seg || 7), c, x, y, z),
      geo: add,
      build() {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
        g.setAttribute("color", new THREE.Float32BufferAttribute(colr, 3));
        return g;
      },
    };
  }

  function badgeTexture(text, bg, fg, ring) {
    const c = document.createElement("canvas"); c.width = c.height = 128;
    const g = c.getContext("2d");
    g.beginPath(); g.arc(64, 64, 54, 0, 7); g.fillStyle = bg; g.fill();
    g.lineWidth = 8; g.strokeStyle = ring; g.stroke();
    g.font = "800 " + (text.length > 1 ? 56 : 68) + "px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    if (fg === "#ffffff") { g.lineWidth = 6; g.strokeStyle = "rgba(0,0,0,.35)"; g.strokeText(text, 64, 69); }
    g.fillStyle = fg; g.fillText(text, 64, 69);
    const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; return t;
  }
  function glowTexture() {
    const c = document.createElement("canvas"); c.width = c.height = 64;
    const g = c.getContext("2d"), grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grd.addColorStop(0, "rgba(255,255,255,1)"); grd.addColorStop(0.25, "rgba(255,255,255,.55)"); grd.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grd; g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }

  /* 水面起伏（顶点位移和船的浮动共用同一组波） */
  const SWELL = [[0.8, 0.6, 0.55, 0.9, 0.05], [-0.4, 0.9, 0.9, 1.2, 0.035], [0.9, -0.3, 1.7, 1.6, 0.02]];
  function swell(x, z, t) {
    let h = 0, gx = 0, gz = 0;
    for (const [dx, dz, k, sp, amp] of SWELL) {
      const ph = (x * dx + z * dz) * k + t * sp;
      h += amp * Math.sin(ph); gx += amp * k * Math.cos(ph) * dx; gz += amp * k * Math.cos(ph) * dz;
    }
    return { h, gx, gz };
  }

  function create(host, D, col) {
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch (e) { return null; }
    if (!renderer.getContext()) return null;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.5, 5000);
    scene.fog = new THREE.FogExp2(0xffffff, 0.002);
    const hemi = new THREE.HemisphereLight(0xffffff, 0x224466, 0.7);
    const sun = new THREE.DirectionalLight(0xffffff, 2);
    scene.add(hemi, sun);
    const glowTex = glowTexture();

    // ---------- 天空 ----------
    const skyU = {
      uTop: { value: new THREE.Color() }, uHorizon: { value: new THREE.Color() }, uSunDir: { value: new THREE.Vector3(0, 1, 0) },
      uSunCol: { value: new THREE.Color() }, uCloud: { value: new THREE.Color() }, uNight: { value: 0 }, uTime: { value: 0 },
    };
    const sky = new THREE.Mesh(new THREE.SphereGeometry(2400, 32, 16), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false, uniforms: skyU,
      vertexShader: `varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: GLSL_SKY + GLSL_NOISE + `
        uniform vec3 uCloud; varying vec3 vDir;
        void main(){
          vec3 d = normalize(vDir);
          vec3 c = skyColor(d);
          float s = max(dot(d, uSunDir), 0.0);
          c += uSunCol * smoothstep(0.9992, 0.9996, s) * mix(6.0, 1.6, uNight);          // 日面 / 月面
          if (uNight > 0.5) {                                                              // 星星
            vec2 g = d.xz / (abs(d.y) + 0.35) * 60.0; vec2 id = floor(g);
            float st = step(0.985, hash(id)) * smoothstep(0.45, 0.0, length(fract(g) - 0.5));
            c += vec3(0.9, 0.95, 1.0) * st * smoothstep(0.02, 0.3, d.y) * (0.6 + 0.4 * sin(uTime * 2.0 + hash(id) * 40.0));
          }
          vec2 uv = d.xz / (d.y + 0.18) * 1.1 + uTime * 0.006;                             // 云
          float cl = smoothstep(0.48, 0.82, fbm(uv)) * smoothstep(0.03, 0.22, d.y);
          c = mix(c, uCloud + uSunCol * 0.12, cl * 0.85);
          gl_FragColor = vec4(c, 1.0);
          #include <tonemapping_fragment>
          #include <encodings_fragment>
        }`,
    }));
    sky.frustumCulled = false; sky.renderOrder = -10; scene.add(sky);

    // ---------- 水面 ----------
    const MAXI = 40;
    const waterU = Object.assign({
      uDeep: { value: new THREE.Color() }, uShallow: { value: new THREE.Color() }, uFog: { value: 0.002 },
      uHalf: { value: 30 }, uSunPower: { value: 1 }, uIslN: { value: 0 },
      uIsl: { value: Array.from({ length: MAXI }, () => new THREE.Vector3(1e5, 1e5, 0)) },
    }, skyU);
    const seaGeo = new THREE.PlaneGeometry(6000, 6000, 1, 1); seaGeo.rotateX(-Math.PI / 2);
    const sea = new THREE.Mesh(seaGeo, new THREE.ShaderMaterial({
      uniforms: waterU, fog: false,
      vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: GLSL_SKY + GLSL_NOISE + `
        #define MAXI ${MAXI}
        uniform vec3 uDeep, uShallow; uniform float uFog, uHalf, uSunPower; uniform int uIslN; uniform vec3 uIsl[MAXI];
        varying vec3 vW;
        void main(){
          vec2 p = vW.xz; vec3 toCam = cameraPosition - vW; float dist = length(toCam); vec3 V = toCam / dist;
          // 法线：解析的多层正弦波 + 噪声细纹；高频成分随距离淡出，避免远处闪烁
          vec2 g = vec2(0.0);
          ` + [[0.8, 0.6, 0.55, 0.9, 0.05], [-0.4, 0.9, 0.9, 1.2, 0.035], [0.9, -0.3, 1.7, 1.6, 0.02],
               [0.94, 0.33, 2.3, 1.9, 0.03], [-0.51, 0.86, 3.6, 2.4, 0.02], [0.29, -0.96, 5.3, 3.0, 0.013], [-0.98, -0.2, 8.1, 3.8, 0.008]]
            .map((w) => w.map(fl)).map(([dx, dz, k, sp, a]) => `g += ${a} * ${k} * cos(dot(p, vec2(${dx}, ${dz})) * ${k} + uTime * ${sp}) * vec2(${dx}, ${dz}) * clamp(1.0 - dist * ${k} * 0.0022, 0.0, 1.0);`).join("\n          ") + `
          float det = 1.0 / (1.0 + dist * 0.03), e = 0.09;
          vec2 q = p * 1.9 + vec2(uTime * 0.22, uTime * 0.15);
          float n0 = fbm(q);
          g += vec2(fbm(q + vec2(e, 0.0)) - n0, fbm(q + vec2(0.0, e)) - n0) / e * 0.3 * det;
          vec3 n = normalize(vec3(-g.x, 1.0, -g.y));

          // 离最近岛岸的距离 -> 浅水颜色与浪花
          float d = 1e5;
          for (int i = 0; i < MAXI; i++) { if (i >= uIslN) break; d = min(d, length(p - uIsl[i].xy) - uIsl[i].z); }
          float shallow = 1.0 - smoothstep(-0.2, 2.2, d);
          float surf = d + 0.1 * sin(uTime * 1.1 + d * 5.0) + (noise(p * 2.3 + uTime * 0.3) - 0.5) * 0.35;
          float foam = (1.0 - smoothstep(0.0, 0.3, surf)) * step(-0.6, d);
          foam += (1.0 - smoothstep(0.0, 0.12, abs(surf - 0.75))) * 0.35 * shallow;

          float shade = 1.0 - 0.3 * smoothstep(0.52, 0.8, fbm(p * 0.012 + uTime * 0.006));   // 云影
          vec3 body = mix(uDeep, uShallow, shallow * 0.85);
          body *= (0.55 + 0.45 * max(dot(n, uSunDir), 0.0)) * shade;
          vec3 R = reflect(-V, n); R.y = abs(R.y);
          float fres = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
          float sd = max(dot(R, uSunDir), 0.0);
          vec3 spec = uSunCol * (pow(sd, 420.0) * 9.0 + pow(sd, 48.0) * 0.35) * uSunPower * shade;
          vec3 c = mix(body, skyColor(R), fres * 0.9) + spec + vec3(foam) * mix(0.9, 0.35, uNight);
          float outside = max(step(uHalf, abs(p.x)), step(uHalf, abs(p.y)));               // 可航海域之外略微压暗
          c *= 1.0 - 0.22 * outside;
          float f = 1.0 - exp(-dist * dist * uFog * uFog);
          gl_FragColor = vec4(mix(c, uHorizon, f), 1.0);
          #include <tonemapping_fragment>
          #include <encodings_fragment>
        }`,
    }));
    sea.frustumCulled = false; scene.add(sea);

    const dyn = new THREE.Group(); scene.add(dyn);
    let cur = null, W = 60, half = 30, env = ENV.day, ships = [], goals = [], links = [], beams = [], distSprite = null, distText = "";
    const P = (x, y, h) => new THREE.Vector3(x * S - half, h || 0, half - y * S);   // 东 -> +x，北 -> -z
    const PX = (x) => x * S - half, PZ = (y) => half - y * S;

    function clearDyn() {
      dyn.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) { if (o.material.map && o.material.map !== glowTex) o.material.map.dispose(); o.material.dispose(); }
      });
      while (dyn.children.length) dyn.remove(dyn.children[0]);
      ships = []; goals = []; links = []; beams = []; distSprite = null; distText = "";
    }
    const flat = (c, opacity) => new THREE.MeshBasicMaterial({ color: lin(c), transparent: true, opacity, depthWrite: false, toneMapped: false, side: THREE.DoubleSide });
    const glow = (c, size) => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: new THREE.Color(c), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, toneMapped: false }));
      s.scale.set(size, size, 1); return s;
    };
    /* 自下而上变淡的发光体（光柱、灯塔光束） */
    const beamMat = (c, strength) => new THREE.ShaderMaterial({
      uniforms: { uCol: { value: new THREE.Color(c) }, uStr: { value: strength } },
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false,
      vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `uniform vec3 uCol; uniform float uStr; varying vec2 vUv; void main(){ gl_FragColor = vec4(uCol, pow(1.0 - vUv.y, 1.6) * uStr); }`,
    });

    // ---------- 岛屿 ----------
    function buildIslands(list) {
      const land = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0, flatShading: true });
      const sand = lin("#ead9a4"), grassA = lin("#79b356"), grassB = lin("#3f7f3a"), rock = lin("#8d8778");
      const trees = [];
      list.forEach(([ix, iy, r], idx) => {
        const seed = 31 + idx * 101 + Math.round(ix * 0.37 + iy * 0.11), rnd = rng(seed), nz = makeNoise(seed);
        const R = r * S, hMax = R * (0.3 + 0.22 * rnd()), ph1 = rnd() * 6.28, ph2 = rnd() * 6.28;
        const rimR = (th) => R * (0.94 + 0.04 * Math.sin(3 * th + ph1) + 0.02 * Math.sin(5 * th + ph2));
        const height = (rho, th) => {
          if (rho > 0.88) return 0.17 - 0.5 * (rho - 0.88) / 0.12;                         // 沙滩斜入水中
          const t = 1 - rho / 0.88, n = 0.55 + 0.9 * nz(Math.cos(th) * rho * 2.4 + 3, Math.sin(th) * rho * 2.4 + 7);
          return 0.17 + hMax * Math.pow(t, 1.3) * n;
        };
        const NR = 16, NS = 44, pos = [0, height(0, 0), 0], colr = [], index = [];
        const tint = (y) => {
          const f = (y - 0.22) / hMax, j = 0.9 + 0.2 * rnd();
          const c = y < 0.24 ? sand.clone() : (f > 0.78 && hMax > 0.9 ? rock.clone() : grassA.clone().lerp(grassB, Math.min(Math.max(f * 1.3, 0), 1)));
          return c.multiplyScalar(j);
        };
        let c0 = tint(pos[1]); colr.push(c0.r, c0.g, c0.b);
        for (let a = 1; a <= NR; a++) for (let b = 0; b < NS; b++) {
          const rho = a / NR, th = (b / NS) * Math.PI * 2, rr = rho * rimR(th), y = height(rho, th);
          pos.push(rr * Math.cos(th), y, rr * Math.sin(th));
          c0 = tint(y); colr.push(c0.r, c0.g, c0.b);
        }
        for (let b = 0; b < NS; b++) index.push(0, 1 + (b + 1) % NS, 1 + b);
        for (let a = 1; a < NR; a++) for (let b = 0; b < NS; b++) {
          const i0 = 1 + (a - 1) * NS + b, i1 = 1 + (a - 1) * NS + (b + 1) % NS, j0 = i0 + NS, j1 = i1 + NS;
          index.push(i0, i1, j0, i1, j1, j0);
        }
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        geo.setAttribute("color", new THREE.Float32BufferAttribute(colr, 3));
        geo.setIndex(index); geo.computeVertexNormals();
        const mesh = new THREE.Mesh(geo, land); mesh.position.copy(P(ix, iy, 0)); dyn.add(mesh);
        // 树
        const nTree = Math.min(60, Math.round(R * R * 4));
        for (let k = 0; k < nTree; k++) {
          const rho = 0.12 + 0.68 * Math.sqrt(rnd()), th = rnd() * 6.28, y = height(rho, th), f = (y - 0.22) / hMax;
          if (y < 0.28 || (f > 0.75 && hMax > 0.9)) continue;
          const rr = rho * rimR(th);
          trees.push([mesh.position.x + rr * Math.cos(th), y - 0.03, mesh.position.z + rr * Math.sin(th), 0.55 + rnd() * 0.6, rnd() * 6.28]);
        }
        // 大岛上有灯塔
        if (R >= 3.0) {
          const top = height(0, 0), b = Builder(), white = lin("#f2f2ee"), red = lin("#c8382f"), dark = lin("#2b3540");
          b.cyl(0.13, 0.2, 1.5, 0, 0.75, 0, white, 12); b.cyl(0.165, 0.185, 0.32, 0, 0.62, 0, red, 12);
          b.cyl(0.22, 0.22, 0.06, 0, 1.52, 0, dark, 12); b.cyl(0.1, 0.1, 0.22, 0, 1.66, 0, lin("#ffe9a8"), 8); b.cone(0.17, 0.2, 0, 1.87, 0, red, 8);
          const lh = new THREE.Mesh(b.build(), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, flatShading: true }));
          lh.position.set(mesh.position.x, top - 0.05, mesh.position.z); dyn.add(lh);
          const lamp = glow("#ffe2a0", env.night ? 2.6 : 0.9); lamp.position.set(lh.position.x, top + 1.62, lh.position.z); dyn.add(lamp);
          if (env.night) {
            const cone = new THREE.CylinderGeometry(1.5, 0.06, 16, 14, 1, true); cone.rotateZ(Math.PI / 2); cone.translate(-8, 0, 0);
            const beam = new THREE.Group();
            beam.add(new THREE.Mesh(cone, beamMat("#ffe9b0", 0.2)));
            const back = new THREE.Mesh(cone.clone().rotateY(Math.PI), beamMat("#ffe9b0", 0.2)); beam.add(back);
            beam.position.copy(lamp.position); beam.userData.phase = rnd() * 6.28; dyn.add(beam); beams.push(beam);
          }
        }
      });
      if (trees.length) {
        const b = Builder();
        b.cyl(0.035, 0.05, 0.22, 0, 0.11, 0, lin("#6b4a2f"), 5);
        b.cone(0.2, 0.42, 0, 0.4, 0, lin("#2f7a3c"), 6); b.cone(0.14, 0.34, 0, 0.66, 0, lin("#3f9248"), 6);
        const inst = new THREE.InstancedMesh(b.build(), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, flatShading: true }), trees.length);
        const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), sc = new THREE.Vector3(), tp = new THREE.Vector3();
        trees.forEach(([x, y, z, s, ry], k) => { q.setFromAxisAngle(up, ry); sc.set(s, s * (0.9 + 0.3 * Math.sin(k)), s); tp.set(x, y, z); m.compose(tp, q, sc); inst.setMatrixAt(k, m); });
        dyn.add(inst);
      }
    }

    // ---------- 船模 ----------
    const CARGO = ["#b5443b", "#2d6fb0", "#3d9a63", "#d98a2b", "#8a8f98", "#e6e2d6", "#5b4b8a", "#c2b23a"].map(lin);
    function shipGeometry(i, hullColor) {
      const b = Builder(), rnd = rng(77 + i * 131), type = i % 3;
      const L = 3.1, B = 0.92, white = lin("#eef0f2"), dark = lin("#27313c"), deckC = lin(type === 1 ? "#8b3d33" : "#5d6670");
      const outline = (k) => {                       // 俯视轮廓：尖船首、圆船尾
        const s = new THREE.Shape();
        s.moveTo(L / 2, 0); s.quadraticCurveTo(L * 0.33, B / 2 * k, L * 0.12, B / 2 * k);
        s.lineTo(-L * 0.42, B / 2 * k); s.quadraticCurveTo(-L / 2, B / 2 * k, -L / 2, B * 0.3 * k);
        s.lineTo(-L / 2, -B * 0.3 * k); s.quadraticCurveTo(-L / 2, -B / 2 * k, -L * 0.42, -B / 2 * k);
        s.lineTo(L * 0.12, -B / 2 * k); s.quadraticCurveTo(L * 0.33, -B / 2 * k, L / 2, 0);
        return s;
      };
      const slab = (k, y0, h, c) => { const g = new THREE.ExtrudeGeometry(outline(k), { depth: h, bevelEnabled: false, curveSegments: 5 }); g.rotateX(-Math.PI / 2); b.geo(g, c, 0, y0, 0); };
      slab(0.93, -0.22, 0.3, lin("#7c2b25"));        // 水线以下的红色船底
      slab(1.0, 0.08, 0.36, hullColor);              // 船体（身份色）
      slab(0.9, 0.44, 0.03, deckC);                  // 甲板
      b.box(0.5, 0.1, 0.5, L * 0.36, 0.5, 0, hullColor);                                   // 船首楼
      // 船尾的驾驶楼、烟囱、桅杆
      const bx = -L * 0.36;
      b.box(0.5, 0.5, 0.74, bx, 0.71, 0, white); b.box(0.42, 0.2, 0.86, bx + 0.03, 1.05, 0, white);
      b.box(0.3, 0.1, 0.5, bx + 0.03, 1.2, 0, white);
      b.cyl(0.1, 0.13, 0.42, bx - 0.28, 0.9, 0, dark, 8); b.cyl(0.135, 0.135, 0.1, bx - 0.28, 0.98, 0, hullColor, 8);
      b.cyl(0.015, 0.02, 0.55, bx + 0.05, 1.5, 0, dark, 5); b.box(0.02, 0.02, 0.3, bx + 0.05, 1.6, 0, dark);
      b.cyl(0.015, 0.015, 0.4, L * 0.4, 0.75, 0, dark, 5);
      if (type === 0) {                              // 集装箱船
        for (let row = 0; row < 6; row++) for (let side = -1; side <= 1; side++) {
          const hgt = 1 + Math.floor(rnd() * 3);
          for (let k = 0; k < hgt; k++) b.box(0.3, 0.17, 0.25, -0.62 + row * 0.33, 0.56 + k * 0.18, side * 0.27, CARGO[Math.floor(rnd() * CARGO.length)]);
        }
      } else if (type === 1) {                       // 油轮
        b.box(1.9, 0.05, 0.08, 0.18, 0.52, 0, lin("#c9ced3"));
        for (let k = 0; k < 5; k++) { b.cyl(0.14, 0.14, 0.1, -0.55 + k * 0.38, 0.52, 0.22, lin("#d9dde0"), 10); b.cyl(0.14, 0.14, 0.1, -0.55 + k * 0.38, 0.52, -0.22, lin("#d9dde0"), 10); }
        b.box(0.05, 0.3, 0.05, 0.2, 0.62, 0, dark); b.box(0.5, 0.04, 0.04, 0.2, 0.76, 0, dark);
      } else {                                       // 散货船
        for (let k = 0; k < 4; k++) b.box(0.4, 0.09, 0.62, -0.52 + k * 0.47, 0.52, 0, lin("#b8763a"));
        for (let k = 0; k < 2; k++) { const x = -0.28 + k * 0.94; b.box(0.07, 0.5, 0.07, x, 0.72, 0, lin("#e0b93a")); b.box(0.5, 0.05, 0.05, x + 0.2, 0.95, 0, lin("#e0b93a")); }
      }
      return b.build();
    }

    function addShip(i, color) {
      const g = new THREE.Group(); g.rotation.order = "YXZ";
      const hull = new THREE.Mesh(shipGeometry(i, lin(color)), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0.05, flatShading: true }));
      const bx = -3.1 * 0.36;
      const win = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.08, 0.88), new THREE.MeshBasicMaterial({ color: env.night ? new THREE.Color("#ffd98a") : lin("#1d2c3c"), toneMapped: !env.night }));
      win.position.set(bx + 0.04, 1.06, 0); g.add(hull, win);
      if (env.night) {
        const mast = glow("#ffffff", 0.7); mast.position.set(bx + 0.05, 1.8, 0);
        const port = glow("#ff3b30", 0.7); port.position.set(bx + 0.1, 1.05, -0.5);
        const stbd = glow("#2fe36b", 0.7); stbd.position.set(bx + 0.1, 1.05, 0.5);       // 本地 +z 是右舷
        const deckLight = glow("#ffe1a6", 1.7); deckLight.material.opacity = 0.6; deckLight.position.set(0.2, 0.9, 0);
        g.add(mast, port, stbd, deckLight);
      }
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: badgeTexture(String(i + 1), color, "#ffffff", "#ffffff"), depthTest: false, toneMapped: false }));
      label.renderOrder = 6;
      const cross = new THREE.Sprite(new THREE.SpriteMaterial({ map: badgeTexture("✕", col("--bad"), "#ffffff", "#ffffff"), depthTest: false, toneMapped: false }));
      cross.renderOrder = 7; cross.visible = false;
      const sr = (D.safeDist / 2) * S, ringMat = flat("#ffffff", 0.35);
      const ring = new THREE.Mesh(new THREE.RingGeometry(sr - 0.07, sr, 64), ringMat); ring.rotation.x = -Math.PI / 2;
      // 航迹：只画最近走过的一段，越往后越细越淡（整条航线都画出来的话，船一多就成了一团乱线）
      const NT = 40, pos = new Float32Array(NT * 6), tage = new Float32Array(NT * 2), idx = [];
      for (let k = 0; k < NT; k++) tage[2 * k] = tage[2 * k + 1] = k / (NT - 1);
      for (let k = 0; k < NT - 1; k++) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
      const tg = new THREE.BufferGeometry(); tg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      tg.setAttribute("aAge", new THREE.BufferAttribute(tage, 1)); tg.setIndex(idx);
      const trailMat = new THREE.ShaderMaterial({
        uniforms: { uColor: { value: lin(color) }, uOpacity: { value: 0.9 } }, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
        vertexShader: `attribute float aAge; varying float vAge;
          void main(){ vAge = aAge; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: `uniform vec3 uColor; uniform float uOpacity; varying float vAge;
          void main(){
            gl_FragColor = vec4(uColor, uOpacity * pow(1.0 - vAge, 1.5));
            #include <encodings_fragment>
          }`,
      });
      const trail = new THREE.Mesh(tg, trailMat); trail.frustumCulled = false;
      // 到达 / 出事时的扩散光环
      const fxMat = flat(color, 0), fx = new THREE.Mesh(new THREE.RingGeometry(0.8, 1, 56), fxMat); fx.rotation.x = -Math.PI / 2; fx.visible = false;
      const fx2 = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 56), fxMat); fx2.rotation.x = -Math.PI / 2; fx2.visible = false;
      // 尾浪（白色泡沫带，越往后越宽越淡）
      const NW = 34, wpos = new Float32Array(NW * 6), wage = new Float32Array(NW * 2), wside = new Float32Array(NW * 2), widx = [];
      for (let k = 0; k < NW; k++) { wage[2 * k] = wage[2 * k + 1] = k / (NW - 1); wside[2 * k] = -1; wside[2 * k + 1] = 1; }
      for (let k = 0; k < NW - 1; k++) widx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
      const wg = new THREE.BufferGeometry();
      wg.setAttribute("position", new THREE.BufferAttribute(wpos, 3)); wg.setAttribute("aAge", new THREE.BufferAttribute(wage, 1));
      wg.setAttribute("aSide", new THREE.BufferAttribute(wside, 1)); wg.setIndex(widx);
      const wake = new THREE.Mesh(wg, new THREE.ShaderMaterial({
        uniforms: { uTime: skyU.uTime, uBright: { value: env.night ? 0.45 : 1.0 } }, transparent: true, depthWrite: false, side: THREE.DoubleSide,
        vertexShader: `attribute float aAge, aSide; varying float vAge, vSide; varying vec2 vP;
          void main(){ vAge = aAge; vSide = aSide; vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: GLSL_NOISE + `uniform float uTime, uBright; varying float vAge, vSide; varying vec2 vP;
          void main(){
            float edge = smoothstep(1.0, 0.75, abs(vSide));
            float arms = mix(1.0, 0.45 + 0.55 * smoothstep(0.25, 0.9, abs(vSide)), smoothstep(0.05, 0.4, vAge));   // 后段呈 V 形
            float a = pow(1.0 - vAge, 1.4) * edge * arms * (0.5 + 0.5 * noise(vP * 7.0 + uTime * 0.6));
            gl_FragColor = vec4(vec3(uBright), a * 0.9);
            #include <tonemapping_fragment>
            #include <encodings_fragment>
          }`,
      }));
      wake.frustumCulled = false;
      dyn.add(g, label, cross, ring, trail, wake, fx, fx2);
      ships.push({ g, label, cross, ring, ringMat, trail, trailMat, pos, NT, wake, wpos, NW, fx, fx2, fxMat, color: lin(color), fxT0: -1e9, fxKind: 0 });
    }

    function addGoal(i, gx, gy, color) {
      const gr = Math.max(D.goalRadius * S, 1.2), g = new THREE.Group();
      g.position.copy(P(gx, gy, 0));
      const ring = new THREE.Mesh(new THREE.RingGeometry(gr * 0.84, gr, 48), flat(color, 0.95)); ring.rotation.x = -Math.PI / 2; ring.position.y = 0.15;
      const discMat = flat(color, 0.2), disc = new THREE.Mesh(new THREE.CircleGeometry(gr * 0.84, 48), discMat); disc.rotation.x = -Math.PI / 2; disc.position.y = 0.14;
      const pg = new THREE.CylinderGeometry(0.14, 0.42, 11, 20, 1, true); pg.translate(0, 5.5, 0);
      const pillarMat = beamMat(color, env.night ? 0.75 : 0.42), pillar = new THREE.Mesh(pg, pillarMat);
      const num = badgeTexture(String(i + 1), col("--panel"), col("--ink"), color), done = badgeTexture("✓", color, "#ffffff", "#ffffff");
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: num, depthTest: false, toneMapped: false })); label.renderOrder = 5;
      g.add(ring, disc, pillar, label); dyn.add(g);
      goals.push({ discMat, pillarMat, label, num, done, state: -1, base: env.night ? 0.75 : 0.42, pos: g.position, r: gr });
    }

    function buildBorder() {
      const n = Math.round(W / 5), b = Builder(), red = lin("#d8402f"), white = lin("#f3f3f0");
      b.cyl(0.16, 0.2, 0.22, 0, 0.1, 0, red, 8); b.cone(0.16, 0.34, 0, 0.38, 0, white, 8);
      const inst = new THREE.InstancedMesh(b.build(), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, flatShading: true }), n * 4);
      const m = new THREE.Matrix4();
      for (let k = 0; k < n; k++) {
        const u = -half + (W * k) / n;
        m.makeScale(1.6, 1.6, 1.6);
        m.setPosition(u, 0, -half); inst.setMatrixAt(k * 4, m); m.setPosition(half, 0, u); inst.setMatrixAt(k * 4 + 1, m);
        m.setPosition(-u, 0, half); inst.setMatrixAt(k * 4 + 2, m); m.setPosition(-half, 0, -u); inst.setMatrixAt(k * 4 + 3, m);
      }
      dyn.add(inst);
      for (let k = 0; k < 4; k++) {
        const bar = new THREE.Mesh(new THREE.PlaneGeometry(W, 0.09), flat("#ffffff", 0.45)); bar.rotation.order = "YXZ"; bar.rotation.x = -Math.PI / 2;
        bar.rotation.y = k % 2 ? Math.PI / 2 : 0;
        bar.position.set(k === 1 ? half : k === 3 ? -half : 0, 0.13, k === 0 ? -half : k === 2 ? half : 0);
        dyn.add(bar);
      }
    }

    function applyEnv() {
      env = col("color-scheme") === "dark" ? ENV.night : ENV.day;
      const sd = new THREE.Vector3(...env.sunDir).normalize();
      skyU.uTop.value.copy(lin(env.top)); skyU.uHorizon.value.copy(lin(env.horizon)); skyU.uSunCol.value.copy(lin(env.sun));
      skyU.uCloud.value.copy(lin(env.cloud)); skyU.uSunDir.value.copy(sd); skyU.uNight.value = env.night;
      waterU.uDeep.value.copy(lin(env.deep)); waterU.uShallow.value.copy(lin(env.shallow)); waterU.uSunPower.value = env.sunPower;
      waterU.uHalf.value = half; waterU.uFog.value = 0.0036 * 60 / W;
      scene.fog.color.copy(lin(env.horizon)); scene.fog.density = 0.0026 * 60 / W;
      hemi.color.copy(lin(env.horizon)); hemi.groundColor.copy(lin(env.deep)); hemi.intensity = env.hemi;
      sun.color.copy(lin(env.sun)); sun.intensity = env.dir; sun.position.copy(sd).multiplyScalar(100);
      renderer.toneMappingExposure = env.exposure;
    }

    /* sc: 场景数据；maxFrames: 该场景各次回放中最长的帧数 */
    function load(sc, maxFrames) {
      clearDyn();
      cur = { sc, maxFrames: maxFrames || 600 };
      W = (sc.world || D.world) * S; half = W / 2;
      applyEnv();
      const isl = waterU.uIsl.value; waterU.uIslN.value = Math.min(sc.islands.length, MAXI);
      sc.islands.slice(0, MAXI).forEach(([x, y, r], k) => isl[k].set(PX(x), PZ(y), r * S * 0.9));
      buildIslands(sc.islands); buildBorder();
      const M = sc.start.length, shipCol = (i) => col("--s" + (i % 8 + 1));
      for (let i = 0; i < M; i++) {
        const [sx, sy] = sc.start[i], [gx, gy] = sc.goal[i], color = shipCol(i);
        addGoal(i, gx, gy, color); addShip(i, color);
      }
      evFr = null;
      for (let k = 0; k < 40; k++) {
        const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.13), flat("#ffffff", 0.9));
        m.rotation.order = "YXZ"; m.rotation.x = -Math.PI / 2; m.visible = false; dyn.add(m); links.push(m);
      }
      const dc = document.createElement("canvas"); dc.width = 320; dc.height = 80;
      const tex = new THREE.CanvasTexture(dc); tex.encoding = THREE.sRGBEncoding;
      distSprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, toneMapped: false }));
      distSprite.renderOrder = 8; distSprite.visible = false; distSprite.userData.canvas = dc; dyn.add(distSprite);
      resetCamera(true);
    }

    function setDistLabel(text, color) {
      if (text === distText) return;
      distText = text;
      const c = distSprite.userData.canvas, g = c.getContext("2d");
      g.clearRect(0, 0, c.width, c.height);
      g.fillStyle = col("--panel"); g.globalAlpha = 0.94;
      g.beginPath(); g.moveTo(22, 8); g.arcTo(312, 8, 312, 72, 22); g.arcTo(312, 72, 8, 72, 22); g.arcTo(8, 72, 8, 8, 22); g.arcTo(8, 8, 312, 8, 22); g.fill();
      g.globalAlpha = 1; g.fillStyle = color; g.font = "700 38px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(text, 160, 43);
      distSprite.material.map.needsUpdate = true;
    }

    // ---------- 镜头 ----------
    const cam = { target: new THREE.Vector3(), radius: 86, az: 0, pol: 0.74 };
    const want = { target: new THREE.Vector3(), radius: 86, az: 0, pol: 0.74 };
    let followOffset = 0, wasFollow = -1, lastT = 0, lastUser = -1e9, swayT = 0, sway = 0, fitted = true;
    let evFr = null, evK = [], prevK = 0;
    // 全景镜头的距离：按画面宽高比取刚好能装下整片海域的值（画面越宽可以靠得越近）
    let shift = 0;       // 画面右侧被浮动面板占去一块时，把整个场景向左平移这个比例（占画面宽度）
    const overviewRadius = () => W * Math.min(2.1, Math.max(1.16, 0.36 + 1.62 / ((camera.aspect || 1.6) * (1 - 2 * shift))));
    function resetCamera(snap) {
      want.target.set(0, 0, W * 0.05); want.radius = overviewRadius(); want.az = 0; want.pol = 0.74; followOffset = 0; fitted = true; swayT = 0;
      if (snap === true) { cam.target.copy(want.target); cam.radius = want.radius; cam.az = want.az; cam.pol = want.pol; wasFollow = -1; }
    }
    function zoom(f) { want.radius = Math.max(9, Math.min(W * 3.2, want.radius * f)); fitted = false; lastUser = performance.now() / 1000; }
    const el = renderer.domElement; el.style.touchAction = "pan-y"; el.style.cursor = "grab";
    let drag = null;
    el.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; el.setPointerCapture(e.pointerId); el.style.cursor = "grabbing"; lastUser = performance.now() / 1000; });
    el.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      lastUser = performance.now() / 1000;
      if (wasFollow >= 0) followOffset -= dx * 0.007; else want.az -= dx * 0.007;
      want.pol = Math.max(0.12, Math.min(1.46, want.pol - dy * 0.005));
    });
    const endDrag = () => { drag = null; el.style.cursor = "grab"; };
    el.addEventListener("pointerup", endDrag); el.addEventListener("pointercancel", endDrag);
    el.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.0012)); }, { passive: false });

    function resize() {
      const w = host.clientWidth, h = host.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false); camera.aspect = w / h;
      if (shift) camera.setViewOffset(w, h, shift * w, 0, w, h); else camera.clearViewOffset();
      camera.updateProjectionMatrix();
      if (fitted && wasFollow < 0) want.radius = overviewRadius();   // 画面形状变了（比如进入全屏），全景重新取景
    }

    /* view: { ships: [{x, y, psi, status, partner}], frames, a, k, F, focus, follow, pair, time, still } */
    function render(view) {
      if (!cur) return;
      const M = ships.length, st = view.ships, t = view.still ? 0 : view.time, fr = view.frames, F = view.F;
      skyU.uTime.value = t;
      const far = Math.max(1, Math.min(cam.radius / 42, 3));   // 镜头拉远时把船、号码牌和线条放大，保证看得清
      // 每艘船结束航行（到达或出事）的帧，用来触发光环特效
      if (evFr !== fr) {
        evFr = fr; prevK = view.k; evK = [];
        for (let i = 0; i < M; i++) {
          let k = 0;
          while (k < fr.length && fr[k][i * F + 4] === ACTIVE) k++;
          evK.push(k < fr.length ? k : Infinity);
          ships[i].fxT0 = -1e9;
        }
      }
      const playingForward = view.k > prevK && view.k - prevK < 12;

      let nearest = null, nLink = 0;
      const tooClose = new Array(M).fill(false);
      for (let i = 0; i < M; i++) for (let j = i + 1; j < M; j++) {
        if (st[i].status !== ACTIVE || st[j].status !== ACTIVE) continue;
        const d = Math.hypot(st[i].x - st[j].x, st[i].y - st[j].y), close = d < D.safeDist;
        if (close) tooClose[i] = tooClose[j] = true;
        const watched = (st[i].partner === j || st[j].partner === i) && [view.follow, view.pair, view.focus].some((q) => q === i || q === j);
        if (!(close || watched) || nLink >= links.length) continue;
        const ax = PX(st[i].x), az = PZ(st[i].y), bx = PX(st[j].x), bz = PZ(st[j].y), m = links[nLink++];
        m.visible = true; m.material.color.copy(lin(col(close ? "--bad" : "--warn")));
        m.scale.set(Math.hypot(bx - ax, bz - az), far, 1); m.rotation.y = Math.atan2(-(bz - az), bx - ax);
        m.position.set((ax + bx) / 2, 0.17, (az + bz) / 2);
        if (!nearest || d < nearest.d) nearest = { d, close, x: (ax + bx) / 2, z: (az + bz) / 2 };
      }
      for (let k = nLink; k < links.length; k++) links[k].visible = false;
      distSprite.visible = !!nearest;
      if (nearest) {
        setDistLabel(view.distText ? view.distText(nearest.d) : Math.round(nearest.d / 10) * 10 + " m",
          col(nearest.close ? "--bad" : "--warn"));
        distSprite.position.set(nearest.x, 1.2 + 0.5 * far, nearest.z); distSprite.scale.set(4.4 * far, 1.1 * far, 1);
      }
      for (const b of beams) b.rotation.y = t * 0.7 + b.userData.phase;

      for (let i = 0; i < M; i++) {
        const s = st[i], o = ships[i], x = PX(s.x), z = PZ(s.y), dim = view.focus >= 0 && view.focus !== i;
        const active = s.status === ACTIVE, arrived = s.status === SUCCESS, sc = 0.8 + 0.5 * far;
        o.g.visible = !arrived; o.label.visible = active; o.cross.visible = !active && !arrived; o.wake.visible = active;
        o.ring.visible = active && (tooClose[i] || s.partner >= 0);     // 安全圈只在需要留意别的船时出现
        // 船随波起伏；出事的船倾斜下沉
        const w = swell(x, z, t), cs = Math.cos(s.psi), sn = Math.sin(s.psi);
        o.g.scale.setScalar(sc);
        o.g.position.set(x, active ? w.h * 0.8 : -0.3 * sc, z);
        o.g.rotation.y = s.psi;
        o.g.rotation.z = active ? (w.gx * cs - w.gz * sn) * 0.9 : -0.28;            // 纵摇
        o.g.rotation.x = active ? (w.gx * sn + w.gz * cs) * 1.4 : 0.5;              // 横摇
        o.label.scale.setScalar(1.3 * far); o.cross.scale.setScalar(1.7 * far);
        o.label.position.set(x, 1.5 * sc + 0.8 * far, z); o.cross.position.set(x, 1.2 * sc + 0.9 * far, z);
        o.label.material.opacity = dim ? 0.3 : 1;
        o.ring.position.set(x, 0.16, z);
        o.ringMat.color.copy(lin(tooClose[i] ? col("--bad") : "#ffffff")); o.ringMat.opacity = tooClose[i] ? 0.95 : 0.3;
        o.trailMat.uniforms.uOpacity.value = dim ? 0.2 : 0.9;

        // 航迹彗尾：第 0 个点是船现在的位置，往后依次取之前各帧的位置
        const NT = o.NT, tw0 = (view.focus === i ? 0.3 : 0.2) * far, tp = o.pos;
        const tpx = (k) => (k === 0 ? x : PX(fr[Math.max(view.a - (k - 1), 0)][i * F]));
        const tpz = (k) => (k === 0 ? z : PZ(fr[Math.max(view.a - (k - 1), 0)][i * F + 1]));
        for (let k = 0; k < NT; k++) {
          const k0 = Math.max(k - 1, 0), k1 = Math.min(k + 1, NT - 1);
          let dx = tpx(k1) - tpx(k0), dz = tpz(k1) - tpz(k0); const len = Math.hypot(dx, dz) || 1; dx /= len; dz /= len;
          const cx = tpx(k), cz = tpz(k), tw = tw0 * (1 - 0.75 * k / (NT - 1));
          tp[k * 6] = cx - dz * tw; tp[k * 6 + 1] = 0.13; tp[k * 6 + 2] = cz + dx * tw;
          tp[k * 6 + 3] = cx + dz * tw; tp[k * 6 + 4] = 0.13; tp[k * 6 + 5] = cz - dx * tw;
        }
        o.trail.geometry.attributes.position.needsUpdate = true;

        // 到达 / 出事的瞬间：一圈扩散的光环（按现实时间播放，快放时也看得清）
        if (playingForward && prevK < evK[i] && view.k >= evK[i]) { o.fxT0 = view.time; o.fxKind = arrived ? 1 : 2; }
        const fu = (view.time - o.fxT0) / (o.fxKind === 1 ? 1.5 : 1.1);
        if (fu >= 0 && fu < 1 && !active) {
          const base = o.fxKind === 1 ? goals[i].r : 1.1 * sc, ease = 1 - Math.pow(1 - fu, 2.2);
          o.fxMat.color.copy(o.fxKind === 1 ? o.color : lin(col("--bad"))); o.fxMat.opacity = 0.95 * Math.pow(1 - fu, 1.4);
          if (o.fxKind === 1) o.fx.position.set(goals[i].pos.x, 0.2, goals[i].pos.z); else o.fx.position.set(x, 0.2, z);
          o.fx2.position.copy(o.fx.position);
          o.fx.scale.setScalar(base * (1 + 4.5 * ease)); o.fx2.scale.setScalar(base * (1 + 2.2 * ease));
          o.fx.visible = o.fx2.visible = true;
        } else o.fx.visible = o.fx2.visible = false;

        // 尾浪：从船尾向后取最近的若干个航迹点
        if (active) {
          const wp = o.wpos, NW = o.NW, sx = x - cs * 1.35 * sc, sz = z + sn * 1.35 * sc;   // 船尾位置
          const frac = view.k - view.a;
          for (let k = 0; k < NW; k++) {
            // 第 k 个采样点位于 (k - frac) 帧之前
            const back = k === 0 ? 0 : k - 1 + frac, idx = view.a - (k - 1);
            let cx, cz;
            if (k === 0) { cx = sx; cz = sz; }
            else if (idx >= 0) { cx = PX(fr[idx][i * F]); cz = PZ(fr[idx][i * F + 1]); }
            else { cx = PX(fr[0][i * F]); cz = PZ(fr[0][i * F + 1]); }
            const age = Math.min(back / (NW - 2), 1), wd = (0.2 + 2.1 * Math.pow(age, 0.8)) * sc * 0.8;
            // 用相邻采样估计方向
            const nIdx = Math.max(idx - 1, 0), nx0 = k === 0 ? x : cx, nz0 = k === 0 ? z : cz;
            let dx = (k === 0 ? sx : PX(fr[nIdx][i * F])) - nx0, dz = (k === 0 ? sz : PZ(fr[nIdx][i * F + 1])) - nz0;
            let len = Math.hypot(dx, dz);
            if (len < 1e-4) { dx = -cs; dz = sn; len = 1; }
            dx /= len; dz /= len;
            wp[k * 6] = cx - dz * wd; wp[k * 6 + 1] = 0.15; wp[k * 6 + 2] = cz + dx * wd;
            wp[k * 6 + 3] = cx + dz * wd; wp[k * 6 + 4] = 0.15; wp[k * 6 + 5] = cz - dx * wd;
          }
          o.wake.geometry.attributes.position.needsUpdate = true;
        }

        const goal = goals[i], gs = arrived ? 1 : 0;
        if (goal.state !== gs) {
          goal.state = gs; goal.label.material.map = arrived ? goal.done : goal.num; goal.label.material.needsUpdate = true;
          goal.discMat.opacity = arrived ? 0.8 : 0.2;
        }
        // 到达的瞬间光柱闪亮一下，然后暗下来
        goal.pillarMat.uniforms.uStr.value = goal.base * (arrived ? 0.3 + (fu >= 0 && fu < 1 && o.fxKind === 1 ? 3.2 * Math.pow(1 - fu, 2) : 0) : 1);
        goal.label.scale.setScalar(1.2 * far); goal.label.position.y = 1.6 + 1.1 * far;
        goal.label.material.opacity = dim ? 0.3 : 1;
      }

      // 镜头：跟随某艘船，或停在使用者摆好的位置
      const dt = Math.min(Math.max(view.time - lastT, 0), 0.1); lastT = view.time;
      if (view.follow >= 0 && view.follow < M) {
        const s = st[view.follow], o = view.pair >= 0 && view.pair < M && st[view.pair].status === ACTIVE ? st[view.pair] : null;
        if (wasFollow !== view.follow) { followOffset = 0; want.radius = 19; want.pol = 1.31; }
        if (o) {                                     // 自动镜头：把两艘当事船都框进画面
          const gap = Math.hypot(s.x - o.x, s.y - o.y) * S;
          want.target.set((PX(s.x) + PX(o.x)) / 2, 1.0, (PZ(s.y) + PZ(o.y)) / 2);
          want.radius = Math.max(22, Math.min(gap * 1.5 + 14, 70)); want.pol = 1.08;
        } else want.target.set(PX(s.x), 1.4, PZ(s.y));
        want.az = Math.atan2(-Math.cos(s.psi), Math.sin(s.psi)) + followOffset;
      } else if (wasFollow >= 0) resetCamera();
      wasFollow = view.follow;
      prevK = view.k;
      // 全景时镜头缓慢左右摆动，画面更有纵深；使用者拖动或缩放后暂停几秒
      if (view.orbit && !view.still && view.follow < 0 && !drag && view.time - lastUser > 5) swayT += dt;
      const swayTo = view.orbit && view.follow < 0 ? 0.22 * Math.sin(swayT * 0.16) : 0;
      sway += (swayTo - sway) * Math.min(dt * 2, 1);
      const kk = view.still ? 1 : 1 - Math.exp(-dt * 3.2);
      cam.target.lerp(want.target, kk);
      cam.radius += (want.radius - cam.radius) * kk; cam.pol += (want.pol - cam.pol) * kk;
      let da = want.az + sway - cam.az; da = Math.atan2(Math.sin(da), Math.cos(da)); cam.az += da * kk;
      camera.position.set(
        cam.target.x + cam.radius * Math.sin(cam.pol) * Math.sin(cam.az),
        Math.max(cam.target.y + cam.radius * Math.cos(cam.pol), 0.6),
        cam.target.z + cam.radius * Math.sin(cam.pol) * Math.cos(cam.az));
      camera.lookAt(cam.target);
      sky.position.copy(camera.position);
      renderer.render(scene, camera);
    }

    function setShift(f) { if (f !== shift) { shift = f; resize(); } }
    return { load, render, resize, setShift, resetCamera: () => resetCamera(), zoom, reload: () => cur && load(cur.sc, cur.maxFrames) };
  }

  window.ShipScene3D = { create };
})();
