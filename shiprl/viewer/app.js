(function () {
  "use strict";
  const D = window.SHIPRL_REPLAY;
  const $ = (id) => document.getElementById(id);
  if (!D) { $("caption").textContent = "没有找到回放数据 replay-data.js"; return; }

  const PILOTS = {
    straight: { who: "未训练", how: "只会朝目的地直线开，不看路" },
    ppo: { who: "AI 训练后", how: "自己学会了绕岛和让路" },
  };
  const SPEEDS = [["慢", 15], ["正常", 40], ["快", 110]];
  const ST = { ACTIVE: 0, SUCCESS: 1, COLLISION: 2, GROUNDING: 3, TIMEOUT: 4 };
  const F = 6; // 每艘船每帧的字段数：x, y, 航向×100, 航速×10, 状态, 危险他船

  const saved = (window.claude && window.claude.hot && window.claude.hot.data) || {};
  const state = {
    scene: Math.min(saved.scene | 0, D.scenes.length - 1),
    run: saved.run in PILOTS ? saved.run : "ppo",
    k: saved.k || 0,          // 当前帧（可为小数，帧间插值）
    playing: !matchMedia("(prefers-reduced-motion: reduce)").matches,
    rate: 40,                 // 模拟秒 / 现实秒
    focus: -1,                // 鼠标悬停的船
    follow: -1,               // 3D 镜头跟随的船
    pair: -1,                 // 自动镜头同时框住的另一艘船
    auto: saved.auto !== false, // 自动镜头：跟着解说里正在发生的事走
    view: saved.view === "2d" ? "2d" : "3d",
  };
  if (window.claude && window.claude.hot && window.claude.hot.snapshot) {
    window.claude.hot.snapshot(() => ({ scene: state.scene, run: state.run, k: Math.floor(state.k), view: state.view, auto: state.auto }));
  }

  const scene = () => D.scenes[state.scene];
  const run = () => scene().runs[state.run];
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
    resize();
  }
  function setFollow(i, pair) {
    state.follow = i; state.pair = pair === undefined ? -1 : pair;
    [...$("fleet").children].forEach((li, k) => { li.classList.toggle("follow", k === i); li.setAttribute("aria-pressed", String(k === i)); });
    $("camReset").textContent = i >= 0 && !state.auto ? "停止跟随 " + (i + 1) + "号船" : "回到全景";
  }
  function setAuto(on) {
    state.auto = on; $("camAuto").setAttribute("aria-pressed", String(on));
    if (!on && state.pair >= 0) state.pair = -1;
    setFollow(on ? -1 : state.follow);
  }
  // 自动镜头：解说里出现新事件时，把镜头带到当事的船那里；一段时间没有新事件就回到全景
  let autoSince = 0;
  function director(ev) {
    if (!state.auto || state.view !== "3d" || !state.playing) return;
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
        text: "相距 " + (d >= 1000 ? (d / 1000).toFixed(1) + " 公里" : Math.round(d / 10) * 10 + " 米"),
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
    ctx.font = "600 11px " + font; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText("北", nx, ny + 7);
    const bar = px(1000);
    ctx.beginPath(); ctx.moveTo(14, 20); ctx.lineTo(14, 14); ctx.lineTo(14 + bar, 14); ctx.lineTo(14 + bar, 20); ctx.stroke();
    ctx.textBaseline = "top"; ctx.fillText("1 公里", 14 + bar / 2, 19);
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
      li.querySelector(".name").textContent = (i + 1) + "号船";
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
      if (s.status === ST.SUCCESS) { pill = "✓ 已到达"; kind = "done"; meta = "安全抵达目的地"; }
      else if (s.status === ST.COLLISION) { pill = "✕ 相撞"; kind = "lost"; meta = "与其他船相撞，航行中止"; }
      else if (s.status === ST.GROUNDING) { pill = "✕ 搁浅"; kind = "lost"; meta = "撞上岛屿或驶出海域"; }
      else if (s.status === ST.TIMEOUT) { pill = "✕ 超时"; kind = "lost"; meta = "没能按时到达"; }
      else {
        if (s.partner >= 0) { pill = "留意 " + (s.partner + 1) + "号船"; kind = "avoid"; } else { pill = "航行中"; kind = ""; }
        meta = "航速 " + Math.round(s.u * 1.944) + " 节 · 离目的地 " + (left / 1000).toFixed(1) + " 公里";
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
      t.textContent = mmss(ev.k * D.stepDt); s.textContent = ev.text;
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
      cap.textContent = evs[cur].text; cap.dataset.type = evs[cur].type;
      const feed = $("feed"), el = items[cur];
      feed.scrollTop = Math.max(0, el.offsetTop - feed.offsetTop - feed.clientHeight / 2 + el.clientHeight / 2);
    }
  }

  // ---------- 选择器 ----------
  function buildPickers() {
    const tabs = $("sceneTabs");
    D.scenes.forEach((sc, i) => {
      const b = document.createElement("button"); b.className = "tab"; b.textContent = sc.title;
      b.addEventListener("click", () => { state.scene = i; state.k = 0; state.playing = true; setFollow(-1); load(); });
      tabs.appendChild(b);
    });
    const sp = $("speed");
    SPEEDS.forEach(([label, rate]) => {
      const b = document.createElement("button"); b.className = "tab"; b.textContent = label;
      b.dataset.rate = rate;
      b.addEventListener("click", () => setRate(rate));
      sp.appendChild(b);
    });
  }
  function setRate(rate) {
    state.rate = rate;
    [...$("speed").querySelectorAll("button")].forEach((x) => x.setAttribute("aria-pressed", String(+x.dataset.rate === rate)));
  }
  function buildVersus() {
    const box = $("versus"); box.textContent = "";
    Object.keys(scene().runs).forEach((key) => {
      const res = scene().runs[key].result, M = nShips(), p = PILOTS[key] || { who: key, how: "" };
      const b = document.createElement("button"); b.className = "pilot";
      b.setAttribute("aria-pressed", String(key === state.run));
      const cls = res.arrived === M ? "all" : res.arrived === 0 ? "none" : "";
      b.innerHTML = '<span class="who"></span><span class="score"><b class="' + cls + '"></b>艘安全到达</span><span class="how"></span>';
      b.querySelector(".who").textContent = p.who;
      b.querySelector(".how").textContent = p.how;
      b.querySelector("b").textContent = res.arrived + " / " + M;
      b.addEventListener("click", () => { state.run = key; state.k = 0; state.playing = true; load(); });
      box.appendChild(b);
    });
  }
  function buildBench() {
    if (!D.benchmark || !D.benchmark.length) { $("benchCard").hidden = true; return; }
    $("benchNote").textContent = "上面的场景是挑出来的例子。下面是每种条件各跑几十到几百个随机生成的海域后，船安全到达目的地的比例。AI 并不完美，偶尔也会出事。";
    const box = $("bench");
    D.benchmark.forEach((row) => {
      const div = document.createElement("div"), h = document.createElement("h3");
      h.textContent = row.label + "（" + row.episodes + " 个随机海域）"; div.appendChild(h);
      [["ppo", "AI 训练后", "ai"], ["straight", "未训练", ""]].forEach(([key, label, cls]) => {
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
    if (D.trainSteps) $("trainNote").textContent = "这个 AI 的训练量约为 " + (D.trainSteps / 1e6).toFixed(1) +
      " 百万步决策，相当于在模拟海域里累计航行约 " + Math.round(D.trainSteps * D.stepDt / 3600 / 24) + " 天。所有船共用同一个「大脑」，各自只根据自己看到的情况做决定。";
  }

  // ---------- 播放控制 ----------
  let loadedScene = -1;
  function load() {
    state.k = Math.min(state.k, lastK());
    if (view3d && loadedScene !== state.scene) {
      view3d.load(scene(), Math.max(...Object.values(scene().runs).map((r) => r.frames.length)));
    }
    if (loadedScene !== state.scene) { setRate(lastK() > 250 ? 110 : 40); loadedScene = state.scene; }   // 航程长的场景默认快放
    [...$("sceneTabs").querySelectorAll("button")].forEach((b, i) => b.setAttribute("aria-pressed", String(i === state.scene)));
    buildVersus(); buildFleet(); buildFeed(); setFollow(Math.min(state.follow, nShips() - 1));
    $("scrub").max = lastK();
    $("clockEnd").textContent = mmss(lastK() * D.stepDt);
    render();
  }
  function render() {
    $("scrub").value = state.k;
    $("clockNow").textContent = mmss(state.k * D.stepDt);
    $("play").textContent = state.playing ? "❚❚" : (state.k >= lastK() ? "↺" : "▶");
    updateFleet(); updateFeed(); draw();
  }
  function seek(k) { state.k = Math.max(0, Math.min(k, lastK())); state.playing = false; render(); }
  $("play").addEventListener("click", () => {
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
      if (state.k >= lastK()) { state.k = lastK(); state.playing = false; }
      render();
    } else if (state.view === "3d" && !still) draw();   // 暂停时海浪和镜头仍然在动
    if (state.auto && state.follow >= 0 && now - autoSince > 9000) setFollow(-1);
    requestAnimationFrame(tick);
  }

  buildPickers(); buildBench(); load(); setView(state.view); setAuto(state.auto);
  requestAnimationFrame(tick);
})();
