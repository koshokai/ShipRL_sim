(function () {
  "use strict";
  const D = window.SHIPRL_REPLAY;
  const $ = (id) => document.getElementById(id);
  const I18N = window.SHIPRL_I18N;
  let T = I18N.pick(I18N.guess());      // 界面文字：T("键", 参数...)，语言可以随时切换
  if (!D) { $("caption").textContent = T("noData"); return; }

  const PILOTS = () => ({
    straight: { who: T("pilotStraight"), how: T("pilotStraightHow") },
    ppo: { who: T("pilotAI"), how: T("pilotAIHow") },
  });
  const SPEEDS = [["slow", 15], ["normal", 40], ["fast", 110]];
  const ST = { ACTIVE: 0, SUCCESS: 1, COLLISION: 2, GROUNDING: 3, TIMEOUT: 4 };
  const F = 6; // 每艘船每帧的字段数：x, y, 航向×100, 航速×10, 状态, 危险他船

  const saved = (window.claude && window.claude.hot && window.claude.hot.data) || {};
  const state = {
    scene: Math.min(saved.scene | 0, D.scenes.length - 1),
    run: typeof saved.run === "string" ? saved.run : "ppo",
    k: saved.k || 0,          // 当前帧（可为小数，帧间插值）
    playing: !matchMedia("(prefers-reduced-motion: reduce)").matches,
    rate: 40,                 // 模拟秒 / 现实秒
    focus: -1,                // 鼠标悬停的船
    follow: -1,               // 3D 镜头跟随的船
    pair: -1,                 // 自动镜头同时框住的另一艘船
    auto: saved.auto !== false, // 自动镜头：跟着解说里正在发生的事走
    view: saved.view === "2d" ? "2d" : "3d",
    lang: I18N.langs.some(([k]) => k === saved.lang) ? saved.lang : I18N.guess(),
  };
  T = I18N.pick(state.lang);
  if (window.claude && window.claude.hot && window.claude.hot.snapshot) {
    window.claude.hot.snapshot(() => ({ scene: state.scene, run: state.run, k: Math.floor(state.k), view: state.view, auto: state.auto, lang: state.lang,
      folded: [...document.querySelectorAll(".card.folded")].map((c) => c.dataset.fold) }));
  }

  const scene = () => D.scenes[state.scene];
  const run = () => scene().runs[state.run];
  // 「学习过程」场景的驾驶者是各个训练阶段；其他场景是「未训练 / AI 训练后」
  const runKeys = () => (scene().pilots ? scene().pilots.map((p) => p.key) : Object.keys(scene().runs));
  const defaultRun = () => (scene().pilots ? runKeys()[0] : "ppo" in scene().runs ? "ppo" : runKeys()[0]);
  const wan = (n) => T("steps", n);
  const sailTime = (steps) => T("sail", steps * D.stepDt / 86400);   // 训练步数折合成模拟海域里的累计航行时间
  const sceneTitle = (sc, plain) => {
    const kind = sc.id.replace(/^learning-/, "").split("-")[0];
    return T("sceneTitle", T.dict.scenario[kind] || kind, sc.start.length, (sc.world || D.world) / 1000, !plain && !!sc.pilots);
  };
  // 解说事件按当前语言生成文字（旧数据没有 code 时退回到数据里的中文）
  const EV_SHIPS = { arrive: 1, crash: 2, out: 1, island: 1, timeout: 1, turn: 2, slow: 2, round: 1, close: 2 };
  const evText = (ev) => {
    const f = ev.code && T.dict.ev[ev.code];
    if (!f) return ev.text;
    const n = EV_SHIPS[ev.code] || 0;
    return f(...ev.args.map((a, i) => (i < n ? T("ship", a + 1) : a === "L" ? T("left") : a === "R" ? T("right") : a)));
  };
  const pilotInfo = (key) => {
    const p = (scene().pilots || []).find((q) => q.key === key);
    if (!p) return PILOTS()[key] || { who: key, how: "" };
    return { who: p.steps ? wan(p.steps) : T("untrainedShort"), num: runKeys().indexOf(key) + 1,
             how: T("stageHow", p.steps ? wan(p.steps) : "", sailTime(p.steps)) };
  };
  const nShips = () => scene().start.length;
  const world = () => scene().world || D.world;
  const lastK = () => run().frames.length - 1;
  const mmss = (sec) => String(Math.floor(sec / 60)).padStart(2, "0") + ":" + String(Math.floor(sec % 60)).padStart(2, "0");

  // ---------- 颜色（跟随主题） ----------
  let css = null;
  const col = (name) => {
    if (!css) css = getComputedStyle(document.documentElement);
    return css.getPropertyValue(name).trim();
  };
  const shipCol = (i) => col("--s" + (i % 8 + 1));   // 船多于 8 艘时颜色循环使用，靠编号区分
  const invalidate = () => { css = null; if (view3d) view3d.reload(); draw(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", invalidate);
  new MutationObserver(invalidate).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  // ---------- 读取某一时刻的船舶状态 ----------
  function shipAt(i, k) {
    k = Math.max(0, Math.min(k, lastK()));
    const fr = run().frames, a = Math.floor(k), b = Math.min(a + 1, lastK()), f = k - a;
    const A = fr[a], B = fr[b], o = i * F;
    let dpsi = (B[o + 2] - A[o + 2]) / 100;
    dpsi = Math.atan2(Math.sin(dpsi), Math.cos(dpsi));
    return {
      x: A[o] + (B[o] - A[o]) * f, y: A[o + 1] + (B[o + 1] - A[o + 1]) * f,
      psi: A[o + 2] / 100 + dpsi * f, u: A[o + 3] / 10,
      status: A[o + 4], partner: A[o + 4] === ST.ACTIVE ? A[o + 5] : -1,
    };
  }

  // ---------- 两种视图：3D 实景 / 平面海图 ----------
  const chartBox = $("chartBox"), canvas = $("chart"), ctx = canvas.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let view3d = null;
  try { if (window.THREE && window.ShipScene3D) view3d = window.ShipScene3D.create($("view3d"), D, col); } catch (e) { view3d = null; }
  if (!view3d) { state.view = "2d"; $("viewSeg").hidden = true; }
  let size = 600, dpr = 1;
  function resize() {
    if (state.view === "3d") { view3d.resize(); draw(); return; }
    const w = canvas.clientWidth;
    if (!w) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    size = w;
    canvas.width = canvas.height = Math.round(w * dpr);
    draw();
  }
  new ResizeObserver(resize).observe(chartBox);
  function setView(v) {
    state.view = v; chartBox.dataset.view = v;
    [...$("viewSeg").querySelectorAll("button")].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === v)));
    if (v !== "3d") setFollow(-1);
    placeLive();
    resize();
  }
  function setFollow(i, pair) {
    state.follow = i; state.pair = pair === undefined ? -1 : pair;
    [...$("fleet").children].forEach((li, k) => { li.classList.toggle("follow", k === i); li.setAttribute("aria-pressed", String(k === i)); });
    $("camReset").textContent = i >= 0 && !state.auto ? T("stopFollow", i + 1) : T("camReset");
  }
  function setAuto(on) {
    state.auto = on; $("camAuto").setAttribute("aria-pressed", String(on));
    if (!on && state.pair >= 0) state.pair = -1;
    setFollow(on ? -1 : state.follow);
  }
  // 自动镜头：解说里出现新事件时，把镜头带到当事的船那里；一段时间没有新事件就回到全景
  let autoSince = 0;
  function director(ev) {
    if (!state.auto || state.view !== "3d" || !state.playing || scene().pilots) return;   // 训练动画节奏快，镜头保持全景
    const now = performance.now();
    if (!ev.ships.length) { setFollow(-1); autoSince = now; return; }
    if (now - autoSince < 4500 && ev.type !== "crash") return;
    setFollow(ev.ships[0], ev.ships.length > 1 ? ev.ships[1] : -1); autoSince = now;
  }
  [...$("viewSeg").querySelectorAll("button")].forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("camReset").addEventListener("click", () => { setAuto(false); setFollow(-1); if (view3d) view3d.resetCamera(); });
  $("camAuto").addEventListener("click", () => setAuto(!state.auto));
  $("zoomIn").addEventListener("click", () => view3d && view3d.zoom(0.8));
  $("zoomOut").addEventListener("click", () => view3d && view3d.zoom(1.25));

  function draw() {
    if (state.view !== "3d") return draw2d();
    const M = nShips();
    view3d.render({
      ships: Array.from({ length: M }, (_, i) => shipAt(i, state.k)),
      frames: run().frames, a: Math.max(0, Math.min(Math.floor(state.k), lastK())), k: Math.max(0, Math.min(state.k, lastK())), F,
      focus: state.focus, follow: state.follow, pair: state.pair, time: performance.now() / 1000, still,
      orbit: state.auto, distText: (d) => T("dist", d),
    });
  }

  const px = (m) => m * size / world();          // 米 -> 像素
  const X = (x) => px(x), Y = (y) => size - px(y); // y 轴向北

  function draw2d() {
    if (!size) return;
    const S = scene(), M = nShips(), k = state.k, font = col("--font-body");
    const ships = Array.from({ length: M }, (_, i) => shipAt(i, k));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineJoin = ctx.lineCap = "round";

    // 海面与公里网格
    ctx.fillStyle = col("--sea"); ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = col("--sea-grid"); ctx.lineWidth = 1;
    for (let g = 1000; g < world(); g += 1000) {
      ctx.beginPath(); ctx.moveTo(X(g), 0); ctx.lineTo(X(g), size); ctx.moveTo(0, Y(g)); ctx.lineTo(size, Y(g)); ctx.stroke();
    }
    // 岛屿：先画浅水区，再画陆地
    ctx.fillStyle = col("--shallow");
    for (const [x, y, r] of S.islands) { ctx.beginPath(); ctx.arc(X(x), Y(y), px(r + 110), 0, 7); ctx.fill(); }
    for (const [x, y, r] of S.islands) {
      ctx.beginPath(); ctx.arc(X(x), Y(y), px(r), 0, 7);
      ctx.fillStyle = col("--land"); ctx.fill();
      ctx.strokeStyle = col("--land-edge"); ctx.lineWidth = 1.2; ctx.stroke();
    }

    // 计划中的直线航线、起点、目的地
    for (let i = 0; i < M; i++) {
      const dim = state.focus >= 0 && state.focus !== i;
      const [sx, sy] = S.start[i], [gx, gy] = S.goal[i], c = shipCol(i);
      ctx.globalAlpha = dim ? 0.12 : 0.3;
      ctx.strokeStyle = c; ctx.lineWidth = 1; ctx.setLineDash([2, 5]);
      ctx.beginPath(); ctx.moveTo(X(sx), Y(sy)); ctx.lineTo(X(gx), Y(gy)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = dim ? 0.3 : 1;
      ctx.beginPath(); ctx.arc(X(sx), Y(sy), 3, 0, 7); ctx.fillStyle = col("--panel"); ctx.fill();
      ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.stroke();
      const arrived = ships[i].status === ST.SUCCESS, gr = Math.max(px(D.goalRadius), 11);
      ctx.beginPath(); ctx.arc(X(gx), Y(gy), gr, 0, 7);
      if (arrived) { ctx.fillStyle = c; ctx.fill(); }
      ctx.lineWidth = 2; ctx.setLineDash(arrived ? [] : [4, 3]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = arrived ? "#fff" : col("--ink");
      ctx.font = "600 12px " + font; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(arrived ? "✓" : String(i + 1), X(gx), Y(gy) + 0.5);
      ctx.globalAlpha = 1;
    }

    // 航迹
    const fr = run().frames, a = Math.max(0, Math.min(Math.floor(k), lastK()));
    for (let i = 0; i < M; i++) {
      const dim = state.focus >= 0 && state.focus !== i;
      ctx.strokeStyle = shipCol(i); ctx.lineWidth = state.focus === i ? 3.5 : 2.5; ctx.globalAlpha = dim ? 0.2 : 0.85;
      ctx.beginPath(); ctx.moveTo(X(fr[0][i * F]), Y(fr[0][i * F + 1]));
      for (let j = 1; j <= a; j++) ctx.lineTo(X(fr[j][i * F]), Y(fr[j][i * F + 1]));
      ctx.lineTo(X(ships[i].x), Y(ships[i].y)); ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // 安全圈与「互相留意」连线（距离只标最近的一对，避免标签叠在一起）
    const safeR = px(D.safeDist / 2), tooClose = new Array(M).fill(false);
    let nearest = null;
    for (let i = 0; i < M; i++) for (let j = i + 1; j < M; j++) {
      if (ships[i].status !== ST.ACTIVE || ships[j].status !== ST.ACTIVE) continue;
      const d = Math.hypot(ships[i].x - ships[j].x, ships[i].y - ships[j].y);
      const close = d < D.safeDist;
      if (close) tooClose[i] = tooClose[j] = true;
      if (!(close || ships[i].partner === j || ships[j].partner === i)) continue;
      ctx.strokeStyle = close ? col("--bad") : col("--warn"); ctx.lineWidth = close ? 2 : 1.5; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(X(ships[i].x), Y(ships[i].y)); ctx.lineTo(X(ships[j].x), Y(ships[j].y)); ctx.stroke();
      ctx.setLineDash([]);
      if (!nearest || d < nearest.d) nearest = { d, close, i, j };
    }
    let distLabel = null;
    if (nearest) {
      const { d, close, i, j } = nearest;
      distLabel = {
        text: T("dist", d),
        x: (X(ships[i].x) + X(ships[j].x)) / 2, y: (Y(ships[i].y) + Y(ships[j].y)) / 2 + (d < 700 ? px(D.safeDist / 2) + 16 : 0),
        color: close ? col("--bad") : col("--warn"),
      };
    }

    // 船
    const L = Math.max(px(210), M > 12 ? 15 : 20), Bm = L * 0.4;
    for (let i = 0; i < M; i++) {
      const s = ships[i], cx = X(s.x), cy = Y(s.y), c = shipCol(i);
      if (s.status === ST.SUCCESS) continue;
      ctx.globalAlpha = state.focus >= 0 && state.focus !== i ? 0.35 : 1;
      if (s.status !== ST.ACTIVE) {
        // 出事地点
        ctx.strokeStyle = col("--bad"); ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(cx - 7, cy - 7); ctx.lineTo(cx + 7, cy + 7); ctx.moveTo(cx + 7, cy - 7); ctx.lineTo(cx - 7, cy + 7); ctx.stroke();
        ctx.beginPath(); ctx.arc(cx, cy, 13, 0, 7); ctx.lineWidth = 1.5; ctx.stroke();
        ctx.globalAlpha = 1;
        continue;
      }
      ctx.beginPath(); ctx.arc(cx, cy, safeR, 0, 7);
      ctx.strokeStyle = tooClose[i] ? col("--bad") : col("--ink-2");
      ctx.lineWidth = tooClose[i] ? 1.8 : 1; ctx.globalAlpha *= tooClose[i] ? 0.9 : 0.4; ctx.stroke();
      ctx.globalAlpha = state.focus >= 0 && state.focus !== i ? 0.35 : 1;
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-s.psi);
      ctx.beginPath();
      ctx.moveTo(L / 2, 0); ctx.lineTo(L * 0.15, Bm / 2); ctx.lineTo(-L / 2, Bm / 2); ctx.lineTo(-L / 2, -Bm / 2); ctx.lineTo(L * 0.15, -Bm / 2);
      ctx.closePath(); ctx.fillStyle = c; ctx.fill();
      ctx.strokeStyle = col("--panel"); ctx.lineWidth = 1.5; ctx.stroke();
      ctx.restore();
      // 编号牌
      const bx = cx + 15, by = cy - 15;
      ctx.beginPath(); ctx.arc(bx, by, 9, 0, 7); ctx.fillStyle = col("--panel"); ctx.fill();
      ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = col("--ink"); ctx.font = "700 11px " + font; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(i + 1), bx, by + 0.5);
      ctx.globalAlpha = 1;
    }

    if (distLabel) {
      ctx.font = "600 12px " + font; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const w = ctx.measureText(distLabel.text).width + 12;
      const lx = Math.max(w / 2 + 4, Math.min(size - w / 2 - 4, distLabel.x));
      ctx.fillStyle = col("--panel"); ctx.globalAlpha = 0.92; ctx.fillRect(lx - w / 2, distLabel.y - 10, w, 20); ctx.globalAlpha = 1;
      ctx.fillStyle = distLabel.color; ctx.fillText(distLabel.text, lx, distLabel.y + 0.5);
    }

    // 指北针与比例尺
    ctx.fillStyle = ctx.strokeStyle = col("--ink-2"); ctx.lineWidth = 1.5;
    const nx = size - 24, ny = 34;
    ctx.beginPath(); ctx.moveTo(nx, ny - 16); ctx.lineTo(nx + 6, ny + 4); ctx.lineTo(nx, ny); ctx.lineTo(nx - 6, ny + 4); ctx.closePath(); ctx.fill();
    ctx.font = "600 11px " + font; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(T("north"), nx, ny + 7);
    const bar = px(1000);
    ctx.beginPath(); ctx.moveTo(14, 20); ctx.lineTo(14, 14); ctx.lineTo(14 + bar, 14); ctx.lineTo(14 + bar, 20); ctx.stroke();
    ctx.textBaseline = "top"; ctx.fillText(T("km1"), 14 + bar / 2, 19);
  }

  // ---------- 侧栏：船队状态 ----------
  let fleetCache = [];
  function buildFleet() {
    const ul = $("fleet"); ul.textContent = ""; fleetCache = [];
    for (let i = 0; i < nShips(); i++) {
      const li = document.createElement("li");
      li.innerHTML = '<span class="badge"></span><span class="name"></span><span class="pill"></span><span class="meta"></span>';
      li.querySelector(".badge").textContent = i + 1;
      li.querySelector(".badge").style.background = "var(--s" + (i % 8 + 1) + ")";
      li.querySelector(".name").textContent = T("ship", i + 1);
      li.addEventListener("pointerenter", () => { state.focus = i; draw(); });
      li.addEventListener("pointerleave", () => { state.focus = -1; draw(); });
      // 点一下：3D 镜头跟随这艘船；再点一下取消
      li.tabIndex = 0; li.setAttribute("role", "button"); li.setAttribute("aria-pressed", "false");
      const toggle = () => {
        if (state.view !== "3d") return;
        const target = !state.auto && state.follow === i ? -1 : i;
        setAuto(false); setFollow(target); draw();
      };
      li.addEventListener("click", toggle);
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      ul.appendChild(li); fleetCache.push("");
    }
  }
  function updateFleet() {
    const S = scene(), items = $("fleet").children;
    for (let i = 0; i < nShips(); i++) {
      const s = shipAt(i, state.k);
      let pill, kind, meta;
      const left = Math.hypot(S.goal[i][0] - s.x, S.goal[i][1] - s.y);
      if (s.status === ST.SUCCESS) { pill = T("pillArrived"); kind = "done"; meta = T("metaArrived"); }
      else if (s.status === ST.COLLISION) { pill = T("pillCollided"); kind = "lost"; meta = T("metaCollided"); }
      else if (s.status === ST.GROUNDING) { pill = T("pillAground"); kind = "lost"; meta = T("metaAground"); }
      else if (s.status === ST.TIMEOUT) { pill = T("pillTimeout"); kind = "lost"; meta = T("metaTimeout"); }
      else {
        if (s.partner >= 0) { pill = T("pillWatching", s.partner + 1); kind = "avoid"; } else { pill = T("pillSailing"); kind = ""; }
        meta = T("metaSailing", Math.round(s.u * 1.944), (left / 1000).toFixed(1));
      }
      const key = pill + "|" + meta;
      if (fleetCache[i] === key) continue;
      fleetCache[i] = key;
      const p = items[i].querySelector(".pill");
      p.textContent = pill; p.dataset.s = kind;
      items[i].querySelector(".meta").textContent = meta;
    }
  }

  // ---------- 解说 ----------
  let lastEvent = -2;
  function buildFeed() {
    const ol = $("feed"), ticks = $("ticks"); ol.textContent = ""; ticks.textContent = ""; lastEvent = -2;
    run().events.forEach((ev) => {
      const li = document.createElement("li"); li.dataset.type = ev.type;
      const b = document.createElement("button"), t = document.createElement("time"), s = document.createElement("span");
      t.textContent = mmss(ev.k * D.stepDt); s.textContent = evText(ev);
      b.append(t, s); b.addEventListener("click", () => seek(ev.k));
      li.appendChild(b); ol.appendChild(li);
      if (ev.type !== "info") {
        const tick = document.createElement("i"); tick.dataset.type = ev.type;
        tick.style.left = (100 * ev.k / Math.max(lastK(), 1)) + "%"; ticks.appendChild(tick);
      }
    });
  }
  function updateFeed() {
    const evs = run().events;
    let cur = -1;
    for (let i = 0; i < evs.length; i++) if (evs[i].k <= state.k + 1e-6) cur = i;
    if (cur === lastEvent) return;
    lastEvent = cur;
    const items = $("feed").children;
    for (let i = 0; i < items.length; i++) {
      items[i].classList.toggle("future", i > cur);
      items[i].classList.toggle("now", i === cur);
    }
    const cap = $("caption");
    if (cur >= 0) director(evs[cur]);
    if (cur >= 0) {
      cap.textContent = evText(evs[cur]); cap.dataset.type = evs[cur].type;
      const feed = $("feed"), el = items[cur];
      feed.scrollTop = Math.max(0, el.offsetTop - feed.offsetTop - feed.clientHeight / 2 + el.clientHeight / 2);
    }
  }

  // ---------- 选择器 ----------
  function buildPickers() {
    const tabs = $("sceneTabs");
    tabs.querySelectorAll("button").forEach((b) => b.remove());
    D.scenes.forEach((sc, i) => {
      const b = document.createElement("button"); b.className = "tab"; b.textContent = sceneTitle(sc);
      b.addEventListener("click", () => { state.scene = i; state.run = defaultRun(); state.k = 0; state.playing = true; setFollow(-1); load(); });
      tabs.appendChild(b);
    });
    const sp = $("speed");
    sp.querySelectorAll("button").forEach((b) => b.remove());
    SPEEDS.forEach(([label, rate]) => {
      const b = document.createElement("button"); b.className = "tab"; b.textContent = T(label);
      b.dataset.rate = rate;
      b.addEventListener("click", () => { userRate = true; setRate(rate); });
      sp.appendChild(b);
    });
    setRate(state.rate);
  }
  function setRate(rate) {
    state.rate = rate;
    [...$("speed").querySelectorAll("button")].forEach((x) => x.setAttribute("aria-pressed", String(+x.dataset.rate === rate)));
  }
  function buildVersus() {
    const box = $("versus"); box.textContent = "";
    box.classList.toggle("stages", !!scene().pilots); box.dataset.label = T("stageLabel");
    runKeys().forEach((key) => {
      const res = scene().runs[key].result, M = nShips(), p = pilotInfo(key);
      const b = document.createElement("button"); b.className = "pilot";
      b.setAttribute("aria-pressed", String(key === state.run));
      const cls = res.arrived === M ? "all" : res.arrived === 0 ? "none" : "";
      b.innerHTML = '<span class="who"></span><span class="score"><b class="' + cls + '"></b><span class="unit"></span></span><span class="how"></span>';
      b.querySelector(".unit").textContent = T("arrivedOf");
      b.querySelector(".who").textContent = p.who;
      if (p.num) { const n = document.createElement("span"); n.className = "num"; n.textContent = p.num; b.querySelector(".who").prepend(n); }
      b.querySelector(".how").textContent = p.how;
      if (p.num) b.title = p.how;
      b.querySelector("b").textContent = res.arrived + " / " + M;
      b.addEventListener("click", () => { state.run = key; state.k = 0; state.playing = true; load(); });
      box.appendChild(b);
    });
  }
  function buildBench() {
    if (!D.benchmark || !D.benchmark.length) { $("benchCard").hidden = true; return; }
    $("benchNote").textContent = T("benchNote");
    const box = $("bench"); box.textContent = "";
    D.benchmark.forEach((row) => {
      const div = document.createElement("div"), h = document.createElement("h3");
      const label0 = row.scenario ? T("sceneTitle", T.dict.scenario[row.scenario] || row.scenario, row.ships, row.world / 1000, false) : row.label;
      h.textContent = T("benchRow", label0, row.episodes); div.appendChild(h);
      [["ppo", T("pilotAI"), "ai"], ["straight", T("pilotStraight"), ""]].forEach(([key, label, cls]) => {
        if (!row[key]) return;
        const pct = (row[key].success * 100).toFixed(1) + "%";
        const r = document.createElement("div"); r.className = "bar-row " + cls;
        r.innerHTML = "<span></span><div class=\"bar\"><i></i></div><b></b>";
        r.querySelector("span").textContent = label;
        r.querySelector("i").style.width = (row[key].success * 100) + "%";
        r.querySelector("b").textContent = pct;
        div.appendChild(r);
      });
      box.appendChild(div);
    });
    if (D.trainSteps) $("trainNote").textContent = T("trainNote", (D.trainSteps / 1e6).toFixed(1),
      Math.round(D.trainSteps * D.stepDt / 3600 / 24).toLocaleString(T.dict.locale));
  }

  // ---------- 学习过程：失误率随训练量下降 ----------
  const L = D.learning;
  const FAIL = [["ship_collision", "failCollision", "--s1"], ["grounding", "failGrounding", "--s2"], ["timeout", "failTimeout", "--s3"]];
  const failOf = (p) => 1 - p.success;
  // 横轴用对数式刻度：前 100 万步占掉三分之一的宽度，因为大部分本事是在那时学会的
  const X0 = 2e5;
  const xFrac = (s, maxS) => Math.log1p(s / X0) / Math.log1p(maxS / X0);
  const xInv = (u, maxS) => X0 * Math.expm1(u * Math.log1p(maxS / X0));
  const pct = (v) => (v * 100).toFixed(v > 0 && v < 0.0995 ? 1 : 0) + "%";
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  let learnZoom = false;
  const learnScene = () => (L ? D.scenes.findIndex((s) => s.id === L.sceneId) : -1);
  function gotoStage(key) {
    state.scene = learnScene(); state.run = key; state.k = 0; state.playing = true; setFollow(-1); load();
    $("chartBox").scrollIntoView({ behavior: still ? "auto" : "smooth", block: "center" });
  }
  function buildLearning() {
    if (!L || !L.points || L.points.length < 2) return;
    $("learnCard").hidden = false;
    const first = L.points[0], last = L.points[L.points.length - 1];
    const lsc = D.scenes[learnScene()];
    $("learnNote").textContent = T("learnNote", lsc ? sceneTitle(lsc, true) : L.label, L.episodes, L.ships.toLocaleString(T.dict.locale));
    const tiles = [[T("tileBefore"), pct(failOf(first)), T("tileFailSub")], [T("tileAfter"), pct(failOf(last)), T("tileFailSub")],
                   [T("tileTotal"), wan(last.steps), T("tileSail", sailTime(last.steps))]];
    $("learnTiles").textContent = ""; $("learnLegend").textContent = ""; $("learnTable").textContent = "";
    tiles.forEach(([k, v, s]) => {
      const d = document.createElement("div"); d.className = "tile";
      d.innerHTML = '<div class="k"></div><div class="v"></div><div class="s"></div>';
      d.children[0].textContent = k; d.children[1].textContent = v; d.children[2].textContent = s;
      $("learnTiles").appendChild(d);
    });
    FAIL.forEach(([, label, color]) => {
      const li = document.createElement("li"), sw = document.createElement("span");
      sw.className = "sw"; sw.style.background = "var(" + color + ")"; li.append(sw, T(label)); $("learnLegend").appendChild(li);
    });
    const li = document.createElement("li"), sw = document.createElement("span");
    sw.className = "sw line"; li.append(sw, T("failTotal")); $("learnLegend").appendChild(li);
    $("learnHint").textContent = T("learnHint", learnScene() >= 0);
    // 数据表
    const table = document.createElement("table");
    const thead = document.createElement("thead"), hr = document.createElement("tr");
    ["thSteps", "thOk", "thColl", "thGround", "thTimeout"].forEach((k) => { const th = document.createElement("th"); th.textContent = T(k); hr.appendChild(th); });
    thead.appendChild(hr); table.appendChild(thead);
    const tb = document.createElement("tbody");
    L.points.forEach((p) => {
      const tr = document.createElement("tr");
      [p.steps ? wan(p.steps) : "0", pct(p.success), pct(p.ship_collision), pct(p.grounding), pct(p.timeout)].forEach((t) => {
        const td = document.createElement("td"); td.textContent = t; tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    table.appendChild(tb); $("learnTable").appendChild(table);
  }
  let learnW = 0, learnKey = "";
  function drawLearning() {
    if (!L || $("learnCard").hidden) return;
    const box = $("learnChart"), W = box.clientWidth;
    if (!W) return;
    const active = state.scene === learnScene() ? state.run : "";
    const key = W + "|" + learnZoom + "|" + active + "|" + state.lang;
    if (key === learnKey) return;
    learnKey = key; learnW = W;
    const H = Math.round(Math.max(230, Math.min(340, W * 0.4))), m = { l: 44, r: 20, t: 16, b: 40 };
    const pts = L.points, maxS = pts[pts.length - 1].steps, yMax = learnZoom ? 0.1 : 1;
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const x = (s) => m.l + iw * xFrac(s, maxS);
    const y = (v) => m.t + ih * (1 - v / yMax);
    box.textContent = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": T("chartAria", pct(failOf(pts[0])), pct(failOf(pts[pts.length - 1]))) }, box);
    const clip = svgEl("clipPath", { id: "learnClip" }, svgEl("defs", {}, svg));
    svgEl("rect", { x: m.l, y: m.t - 1, width: iw + 1, height: ih + 1 }, clip);
    // 网格与纵轴
    for (let i = 0; i <= 4; i++) {
      const v = yMax * i / 4;
      svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), style: "stroke: var(--line)", "stroke-width": 1 }, svg);
      svgEl("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = (v * 100).toFixed(yMax < 1 && i % 2 ? 1 : 0) + "%";
    }
    // 横轴刻度（前期拉开，后期压紧）
    let lastX = -1e9;
    [0, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 4e7, 8e7].filter((s) => s <= maxS * 1.001).forEach((s) => {
      if (x(s) - lastX < 58) return;
      lastX = x(s);
      svgEl("line", { x1: x(s), x2: x(s), y1: H - m.b, y2: H - m.b + 5, style: "stroke: var(--ink-2)", "stroke-width": 1 }, svg);
      svgEl("text", { x: x(s), y: H - m.b + 19, "text-anchor": "middle" }, svg).textContent = s ? T("stepsShort", s) : "0";
    });
    svgEl("text", { x: W - m.r, y: H - 4, "text-anchor": "end" }, svg).textContent = T("axisSteps");
    // 堆叠面积：出事的原因
    const g = svgEl("g", { "clip-path": "url(#learnClip)" }, svg);
    let base = pts.map(() => 0);
    FAIL.forEach(([k, , color]) => {
      const top = pts.map((p, i) => base[i] + p[k]);
      let d = "";
      pts.forEach((p, i) => { d += (i ? "L" : "M") + x(p.steps).toFixed(1) + " " + y(top[i]).toFixed(1); });
      for (let i = pts.length - 1; i >= 0; i--) d += "L" + x(pts[i].steps).toFixed(1) + " " + y(base[i]).toFixed(1);
      svgEl("path", { d: d + "Z", style: "fill: var(" + color + "); stroke: var(--panel)", "stroke-width": 2, "stroke-linejoin": "round" }, g);
      base = top;
    });
    svgEl("polyline", { points: pts.map((p) => x(p.steps).toFixed(1) + "," + y(failOf(p)).toFixed(1)).join(" "),
      fill: "none", style: "stroke: var(--ink)", "stroke-width": 2, "stroke-linejoin": "round" }, g);
    svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: "stroke: var(--ink-2)", "stroke-width": 1 }, svg);
    // 悬停：十字线 + 数值
    const cross = svgEl("line", { y1: m.t, y2: H - m.b, style: "stroke: var(--ink-2)", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
    const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; box.appendChild(tip);
    const show = (p) => {
      cross.setAttribute("x1", x(p.steps)); cross.setAttribute("x2", x(p.steps)); cross.setAttribute("visibility", "visible");
      tip.textContent = "";
      const head = document.createElement("div"); head.className = "head"; head.textContent = p.steps ? T("tipTrained", wan(p.steps)) : T("tipNot"); tip.appendChild(head);
      const subl = document.createElement("div"); subl.className = "sub"; subl.textContent = p.steps ? T("tipSail", sailTime(p.steps)) : T("tipRandom"); tip.appendChild(subl);
      [["", T("failTotal"), failOf(p)]].concat(FAIL.map(([k, label, color]) => [color, T(label), p[k]])).forEach(([color, label, v]) => {
        const row = document.createElement("div"); row.className = "row";
        const sw = document.createElement("span"); sw.className = color ? "sw" : "sw line"; if (color) sw.style.background = "var(" + color + ")";
        const b = document.createElement("b"); b.textContent = pct(v);
        row.append(sw, label, b); tip.appendChild(row);
      });
      tip.hidden = false;
      const tw = tip.offsetWidth, px0 = x(p.steps);
      tip.style.left = Math.round(px0 + 14 + tw > W ? px0 - 14 - tw : px0 + 14) + "px";
    };
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    const hit = svgEl("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const px0 = e.clientX - svg.getBoundingClientRect().left;
      let best = pts[0];
      pts.forEach((p) => { if (Math.abs(x(p.steps) - px0) < Math.abs(x(best.steps) - px0)) best = p; });
      show(best);
    });
    hit.addEventListener("pointerleave", hide);
    // 可回放的训练阶段
    const sc = D.scenes[learnScene()];
    if (sc) sc.pilots.forEach((pl, n) => {
      const p = pts.find((q) => q.steps === pl.steps);
      if (!p) return;
      const cy = Math.max(y(failOf(p)), m.t), dot = svgEl("g", { class: "stage-dot" + (pl.key === active ? " on" : ""), tabindex: 0, role: "button",
        "aria-label": T("stageAria", n + 1, pct(failOf(p))) }, svg);
      svgEl("circle", { cx: x(p.steps), cy, r: 10 }, dot);
      svgEl("text", { x: x(p.steps), y: cy + 4, "text-anchor": "middle" }, dot).textContent = n + 1;
      dot.addEventListener("click", () => gotoStage(pl.key));
      dot.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); gotoStage(pl.key); } });
      dot.addEventListener("pointerenter", () => show(p)); dot.addEventListener("pointerleave", hide);
      dot.addEventListener("focus", () => show(p)); dot.addEventListener("blur", hide);
    });
    // 终点直接标注
    const end = pts[pts.length - 1];
    svgEl("text", { x: W - m.r, y: Math.max(y(failOf(end)) - 16, m.t + 10), "text-anchor": "end", style: "fill: var(--ink); font-weight: 600" }, svg)
      .textContent = T("lastLabel", pct(failOf(end)));
  }

  // ---------- 训练动画：右侧曲线跟着左侧的回放一起往前走 ----------
  let live = null;
  function buildLive() {
    const card = $("liveCard"), on = !!(L && scene().pilots && state.scene === learnScene());
    card.hidden = !on;
    document.querySelector(".stage").classList.toggle("learning", on);
    if (!on) { live = null; return; }
    const box = $("liveChart"), W = box.clientWidth;
    const hud = $("liveCard").parentNode.id === "hudSlot";
    if (!W || (live && live.W === W && live.hud === hud)) return;
    const H = hud ? Math.round(Math.max(130, Math.min(210, W * 0.5))) : Math.round(Math.max(190, Math.min(250, W * 0.6)));
    const m = { l: 40, r: 14, t: 12, b: 34 };
    const pts = L.points, maxS = pts[pts.length - 1].steps, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const x = (s) => m.l + iw * xFrac(s, maxS), y = (v) => m.t + ih * (1 - v);
    box.textContent = "";
    const svg = svgEl("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": T("chartAria", pct(failOf(pts[0])), pct(failOf(pts[pts.length - 1]))) }, box);
    const clipRect = svgEl("rect", { x: m.l, y: 0, width: 0, height: H }, svgEl("clipPath", { id: "liveClip" }, svgEl("defs", {}, svg)));
    for (let i = 0; i <= 4; i++) {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: y(i / 4), y2: y(i / 4), style: "stroke: var(--line)", "stroke-width": 1 }, svg);
      svgEl("text", { x: m.l - 7, y: y(i / 4) + 4, "text-anchor": "end" }, svg).textContent = i * 25 + "%";
    }
    let lastX = -1e9;
    [0, 2.5e5, 1e6, 5e6, 2e7, 4e7, 8e7].filter((s) => s <= maxS * 1.001).forEach((s) => {
      if (x(s) - lastX < 50) return;
      lastX = x(s);
      svgEl("line", { x1: x(s), x2: x(s), y1: H - m.b, y2: H - m.b + 5, style: "stroke: var(--ink-2)", "stroke-width": 1 }, svg);
      svgEl("text", { x: x(s), y: H - m.b + 18, "text-anchor": "middle" }, svg).textContent = s ? T("stepsShort", s) : "0";
    });
    svgEl("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, svg).textContent = T("axisSteps");
    const g = svgEl("g", { "clip-path": "url(#liveClip)" }, svg);
    let base = pts.map(() => 0);
    FAIL.forEach(([k, , color]) => {
      const top = pts.map((p, i) => base[i] + p[k]);
      let d = "";
      pts.forEach((p, i) => { d += (i ? "L" : "M") + x(p.steps).toFixed(1) + " " + y(top[i]).toFixed(1); });
      for (let i = pts.length - 1; i >= 0; i--) d += "L" + x(pts[i].steps).toFixed(1) + " " + y(base[i]).toFixed(1);
      svgEl("path", { d: d + "Z", style: "fill: var(" + color + "); stroke: var(--panel)", "stroke-width": 2, "stroke-linejoin": "round" }, g);
      base = top;
    });
    svgEl("polyline", { points: pts.map((p) => x(p.steps).toFixed(1) + "," + y(failOf(p)).toFixed(1)).join(" "),
      fill: "none", style: "stroke: var(--ink)", "stroke-width": 2, "stroke-linejoin": "round" }, g);
    svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: "stroke: var(--ink-2)", "stroke-width": 1 }, svg);
    const guide = svgEl("line", { y1: m.t, y2: H - m.b, style: "stroke: var(--accent)", "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);
    const dot = svgEl("circle", { r: 6, class: "live-dot" }, svg);
    if (!$("liveLegend").children.length) {
      FAIL.forEach(([, label, color]) => {
        const li = document.createElement("li"), sw = document.createElement("span");
        sw.className = "sw"; sw.style.background = "var(" + color + ")"; li.append(sw, T(label)); $("liveLegend").appendChild(li);
      });
    }
    live = { W, hud, m, iw, x, y, maxS, xs: pts.map((p) => x(p.steps)), clipRect, guide, dot };
  }
  function updateLive() {
    if (!live) return;
    const pl = scene().pilots, n = Math.max(0, runKeys().indexOf(state.run)), pts = L.points;
    const f = lastK() ? Math.min(state.k / lastK(), 1) : 1;
    const x0 = live.x(pl[n].steps), x1 = n + 1 < pl.length ? live.x(pl[n + 1].steps) : x0;
    const cx = x0 + (x1 - x0) * f;                      // 本阶段播放期间，曲线推进到下一个阶段的位置
    let i = 0;
    while (i < pts.length - 2 && live.xs[i + 1] < cx) i++;
    const t = Math.max(0, Math.min(1, (cx - live.xs[i]) / Math.max(live.xs[i + 1] - live.xs[i], 1e-6)));
    const v = failOf(pts[i]) + t * (failOf(pts[i + 1]) - failOf(pts[i]));
    const steps = xInv((cx - live.m.l) / live.iw, live.maxS);
    live.clipRect.setAttribute("width", Math.max(cx - live.m.l, 0).toFixed(1));
    live.guide.setAttribute("x1", cx.toFixed(1)); live.guide.setAttribute("x2", cx.toFixed(1));
    live.dot.setAttribute("cx", cx.toFixed(1)); live.dot.setAttribute("cy", live.y(v).toFixed(1));
    const done = n === pl.length - 1 && f >= 1;
    $("liveCard").classList.toggle("done", done);
    let arr = 0;
    for (let q = 0; q < nShips(); q++) if (shipAt(q, state.k).status === ST.SUCCESS) arr++;
    $("liveStage").textContent = T("liveStage", n + 1, pl.length);
    $("liveSteps").textContent = steps < 5000 ? T("liveNot") : T("liveTrained", wan(steps));
    $("liveArr").textContent = T("liveArr", arr, nShips());
    $("liveFail").textContent = pct(v);
  }

  // ---------- 播放控制 ----------
  let userRate = false;
  let nextAt = 0;
  let loadedScene = -1;
  function load() {
    if (!(state.run in scene().runs)) state.run = defaultRun();
    nextAt = 0;
    state.k = Math.min(state.k, lastK());
    if (view3d && loadedScene !== state.scene) {
      view3d.load(scene(), Math.max(...Object.values(scene().runs).map((r) => r.frames.length)));
    }
    if (loadedScene !== state.scene) { userRate = false; setRate(lastK() > 250 ? 110 : 40); loadedScene = state.scene; }   // 航程长的场景默认快放
    if (scene().pilots && !userRate) setRate(Math.max(110, lastK() * D.stepDt / 8));   // 训练动画：每个阶段最多播 8 秒
    buildLive(); fitHud();
    if (scene().pilots && state.playing && state.k === 0) {      // 阶段开头：画面中央打出「阶段 n · 已训练多少」
      const n = runKeys().indexOf(state.run), steps = scene().pilots[n].steps;
      flash(steps ? T("liveTrained", wan(steps)) : T("liveNot"), T("flashStage", n + 1), "", 1500);
    }
    [...$("sceneTabs").querySelectorAll("button")].forEach((b, i) => b.setAttribute("aria-pressed", String(i === state.scene)));
    buildVersus(); buildFleet(); buildFeed(); setFollow(Math.min(state.follow, nShips() - 1));
    $("scrub").max = lastK();
    $("clockEnd").textContent = mmss(lastK() * D.stepDt);
    drawLearning();
    render();
  }
  function render() {
    $("scrub").value = state.k;
    $("clockNow").textContent = mmss(state.k * D.stepDt);
    $("play").textContent = state.playing ? "❚❚" : (state.k >= lastK() ? "↺" : "▶");
    updateFleet(); updateFeed(); updateLive(); draw();
  }
  function seek(k) { nextAt = 0; state.k = Math.max(0, Math.min(k, lastK())); state.playing = false; render(); }
  $("play").addEventListener("click", () => {
    nextAt = 0;
    if (state.k >= lastK()) state.k = 0;
    state.playing = !state.playing; render();
  });
  $("scrub").addEventListener("input", (e) => seek(parseFloat(e.target.value)));
  addEventListener("keydown", (e) => {
    if (e.code !== "Space" || /^(BUTTON|INPUT|SELECT|TEXTAREA|LI)$/.test(e.target.tagName)) return;
    e.preventDefault(); $("play").click();
  });

  let prev = 0;
  function tick(now) {
    // 第一帧的时间戳可能早于脚本启动时刻，时间步不能为负
    const dt = prev ? Math.max(0, Math.min((now - prev) / 1000, 0.1)) : 0; prev = now;
    if (state.playing) {
      state.k += dt * state.rate / D.stepDt;
      if (state.k >= lastK()) {
        state.k = lastK(); state.playing = false;
        // 训练动画：一个阶段播完，稍等片刻接着播下一个阶段；最后一个阶段播完多停一会儿，再从头循环
        if (scene().pilots) {
          const n = runKeys().indexOf(state.run), final = n === runKeys().length - 1, a = run().result.arrived, M = nShips();
          nextAt = now + (final ? 5000 : 1500);
          flash(a === M ? T("flashAll", M) : T("flashResult", a, M), T("flashStage", n + 1), a === M ? "good" : a === 0 ? "bad" : "", final ? 4600 : 1400);
        }
      }
      render();
    } else if (state.view === "3d" && !still) draw();   // 暂停时海浪和镜头仍然在动
    if (state.auto && state.follow >= 0 && now - autoSince > 9000) setFollow(-1);
    if (nextAt && now >= nextAt) {
      nextAt = 0; state.run = runKeys()[(runKeys().indexOf(state.run) + 1) % runKeys().length]; state.k = 0; state.playing = true; setFollow(-1); load();
    }
    requestAnimationFrame(tick);
  }

  // ---------- 画面中央的大字 ----------
  function flash(main, small, kind, ms) {
    const el = $("flash"); el.textContent = "";
    if (small) { const s = document.createElement("small"); s.textContent = small; el.appendChild(s); }
    el.append(main); el.dataset.kind = kind || ""; el.style.setProperty("--dur", ms + "ms");
    el.classList.remove("show"); void el.offsetWidth; el.classList.add("show");
  }

  // ---------- 损失面板的位置：宽屏时浮在 3D 画面右上角，窄屏或平面海图时放在画面下方 ----------
  const wide = matchMedia("(min-width: 900px)");
  function placeLive(quiet) {
    const slot = $(wide.matches && state.view === "3d" ? "hudSlot" : "liveSlot"), card = $("liveCard");
    if (card.parentNode === slot) return;
    slot.appendChild(card);
    if (quiet !== true) { buildLive(); updateLive(); fitHud(); }
  }
  // 面板浮在画面里时，3D 场景整体向左让出一点位置
  function fitHud() { if (view3d) view3d.setShift($("liveCard").parentNode.id === "hudSlot" && !$("liveCard").hidden ? 0.06 : 0); }
  wide.addEventListener("change", () => placeLive());

  // ---------- 全屏 ----------
  const chartEl = $("chartBox");
  let fsReal = false;
  function setTheater(on) {
    chartEl.classList.toggle("theater", on);
    $("fullBtn").textContent = T(on ? "exitFull" : "full"); $("fullBtn").setAttribute("aria-pressed", String(on));
    resize();
  }
  $("fullBtn").addEventListener("click", () => {
    const on = !chartEl.classList.contains("theater");
    setTheater(on);
    // 能用浏览器的真全屏就用；不被允许时（比如嵌在别的页面里）退回到铺满整个窗口
    if (on) { try { const pr = chartEl.requestFullscreen && chartEl.requestFullscreen(); if (pr && pr.catch) pr.catch(() => {}); } catch (e) { /* 忽略 */ } }
    else if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  });
  document.addEventListener("fullscreenchange", () => {
    if (document.fullscreenElement) fsReal = true;
    else if (fsReal) { fsReal = false; setTheater(false); }
  });
  addEventListener("keydown", (e) => { if (e.key === "Escape" && chartEl.classList.contains("theater")) setTheater(false); });

  // ---------- 语言 ----------
  const folds = [];
  function applyStatic() {
    document.documentElement.lang = { zh: "zh-CN", ja: "ja", en: "en" }[state.lang];
    document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = T(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-label]").forEach((el) => { el.setAttribute("aria-label", T(el.dataset.i18nLabel)); });
    [...$("langSeg").children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
    $("fullBtn").textContent = T(chartEl.classList.contains("theater") ? "exitFull" : "full");
    folds.forEach((f) => f());
  }
  function setLang(lang) {
    state.lang = lang; T = I18N.pick(lang);
    applyStatic();
    buildPickers(); buildBench(); buildLearning();
    live = null; $("liveLegend").textContent = ""; $("flash").textContent = ""; $("flash").classList.remove("show");
    load(); setFollow(state.follow, state.pair);
  }
  I18N.langs.forEach(([key, name]) => {
    const b = document.createElement("button"); b.className = "tab"; b.textContent = name; b.dataset.lang = key; b.lang = key;
    b.addEventListener("click", () => setLang(key));
    $("langSeg").appendChild(b);
  });

  // 卡片最小化：标题右边加一个「收起 / 展开」按钮
  document.querySelectorAll(".card[data-fold]").forEach((card) => {
    const head = document.createElement("div"), btn = document.createElement("button");
    head.className = "card-head"; btn.className = "fold"; btn.type = "button";
    const title = card.querySelector("h2");
    card.insertBefore(head, title); head.append(title, btn);
    const set = (folded) => {
      card.classList.toggle("folded", folded);
      btn.textContent = T(folded ? "expand" : "collapse");
      btn.setAttribute("aria-expanded", String(!folded));
      btn.setAttribute("aria-label", T(folded ? "expand" : "collapse") + " " + title.textContent);
    };
    btn.addEventListener("click", () => set(!card.classList.contains("folded")));
    folds.push(() => set(card.classList.contains("folded")));
    // 默认只展开主画面和损失面板，其余说明性的卡片收起
    set(saved.folded ? saved.folded.includes(card.dataset.fold) : card.hasAttribute("data-folded"));
  });
  $("learnZoom").addEventListener("click", () => {
    learnZoom = !learnZoom; $("learnZoom").setAttribute("aria-pressed", String(learnZoom)); drawLearning();
  });
  applyStatic(); placeLive(true);
  buildPickers(); buildBench(); buildLearning(); load(); setView(state.view); setAuto(state.auto);
  new ResizeObserver(drawLearning).observe($("learnChart"));
  new ResizeObserver(() => { buildLive(); updateLive(); }).observe($("liveChart"));
  requestAnimationFrame(tick);
})();
