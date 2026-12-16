let runs = [];
let activeRun = null;
let frameIdx = 0;
let playing = false;
let timer = null;
let viewMode = "3d"; // "3d" | "2d"
let followDrone = false;
let orbitYaw = -0.68;
let orbitPitch = 0.62;
let zoomScale = 1.05;
let dragState = null;

const canvas = document.getElementById("traj-canvas");
const ctx = canvas.getContext("2d");
const errCanvas = document.getElementById("error-canvas");
const errCtx = errCanvas.getContext("2d");
const camCanvas = document.getElementById("cam-canvas");
const camCtx = camCanvas.getContext("2d");

const scrubber = document.getElementById("scrubber");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const btnView = document.getElementById("btn-view");
const btnFollow = document.getElementById("btn-follow");
const speedSelect = document.getElementById("speed-select");

const BATTLEFIELD_STRUCTS = [
  { x: 14, y: 8, w: 5.5, d: 4.5, h: 6.5, c: "#334155" },
  { x: -16, y: 12, w: 6.0, d: 5.0, h: 7.5, c: "#3f4c63" },
  { x: -18, y: -12, w: 5.0, d: 6.0, h: 5.5, c: "#334155" },
  { x: 12, y: -15, w: 6.5, d: 4.5, h: 6.0, c: "#3b495e" },
  { x: 24, y: -2, w: 4.5, d: 4.5, h: 5.0, c: "#2e3b4e" },
  { x: -4, y: 20, w: 5.0, d: 4.0, h: 4.5, c: "#2e3b4e" },
  { x: 4, y: -22, w: 4.5, d: 5.0, h: 5.2, c: "#334155" },
];

async function init() {
  const resp = await fetch("data/runs.json");
  const data = await resp.json();
  runs = data.runs || [];

  const tabs = document.getElementById("run-tabs");
  runs.forEach((run, i) => {
    const btn = document.createElement("button");
    btn.className = "tab-btn" + (i === 0 ? " active" : "");
    btn.textContent = run.title;
    btn.onclick = () => selectRun(i);
    tabs.appendChild(btn);
  });

  if (runs.length > 0) selectRun(0);
}

function selectRun(index) {
  stopPlayback();
  activeRun = runs[index];
  frameIdx = 0;

  document.querySelectorAll(".tab-btn").forEach((b, i) => {
    b.classList.toggle("active", i === index);
  });

  document.getElementById("run-title").textContent = activeRun.title;
  document.getElementById("run-subtitle").textContent = activeRun.subtitle;
  document.getElementById("eval-plot").src = activeRun.plot;

  scrubber.max = Math.max(activeRun.frames.length - 1, 0);
  scrubber.value = 0;

  renderMetrics(activeRun);
  renderFrame();
  startPlayback();
}

function renderMetrics(run) {
  const m = run.metrics;
  const rt = run.runtime || {};
  const list = document.getElementById("metrics-list");
  const rows =
    run.phase === 3
      ? [
          ["Overall VIO RMSE (0.01s grid)", `${m.vio_rmse_xy_m.toFixed(3)} m`],
          ["VIO Sim(2) RMSE / Scale", `${m.vio_sim2_rmse_m.toFixed(3)} m (${m.vio_sim2_scale.toFixed(3)})`],
          ["Normal / Blackout / Post RMSE", `${m.vio_normal_flight_rmse_m.toFixed(3)} / ${m.vio_blackout_rmse_m.toFixed(3)} / ${m.vio_post_recovery_rmse_m.toFixed(3)} m`],
          ["VO-Only / IMU-Only RMSE", `${m.vo_rmse_xy_m.toFixed(3)} / ${m.imu_rmse_xy_m.toFixed(3)} m`],
          ["Blackout / Recovery Time", `${m.blackout_duration_s.toFixed(2)}s / ${(m.recovery_time_s ?? 0).toFixed(3)}s (${m.recovery_frames ?? 0}f)`],
          ["Cam FPS / VIO Latency", `${(rt.camera_measured_wall_hz ?? 0).toFixed(2)} FPS / ${m.mean_processing_ms.toFixed(2)} ms`],
          ["Dropped Cam / Sync Errors", `${m.dropped_camera_frames} / ${m.sync_errors}`],
        ]
      : [
          ["GT Path / VO Path", `${m.gt_path_length_m.toFixed(2)} m / ${m.vo_path_length_m.toFixed(2)} m`],
          ["Raw Start-Aligned RMSE", `${m.rmse_xy_m.toFixed(3)} m`],
          ["Sim(2) RMSE / Scale", `${m.rmse_sim2_aligned_m.toFixed(3)} m (${m.sim2_scale.toFixed(3)})`],
          ["Mean Features / Inliers", `${m.mean_features.toFixed(1)} / ${m.mean_inliers.toFixed(1)}`],
          ["Cam Wall FPS / Mean Latency", `${(rt.camera_measured_wall_hz ?? m.mean_vo_fps).toFixed(2)} FPS / ${m.mean_processing_ms.toFixed(2)} ms`],
          ["Valid Frames / Lost Frames", `${m.num_samples} / ${m.lost_frames}`],
        ];

  list.innerHTML = rows
    .map(([k, v]) => `<div class="metric-row"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");
}

function renderFrame() {
  if (!activeRun || !activeRun.frames.length) return;
  const frames = activeRun.frames;
  const cur = frames[frameIdx];
  const endT = frames[frames.length - 1].t;

  document.getElementById("time-readout").textContent = `${cur.t.toFixed(2)}s / ${endT.toFixed(2)}s`;
  document.getElementById("t-sim").textContent = `${cur.t.toFixed(2)} s`;
  document.getElementById("t-cam").textContent = cur.blk ? "BLACKOUT (SUPPRESSED)" : "ACTIVE (33.3 Hz)";
  document.getElementById("t-feat").textContent = `${cur.feat}`;
  document.getElementById("t-inl").textContent = `${cur.inl}`;
  document.getElementById("t-err").textContent = `${cur.err_vio.toFixed(2)} m`;
  document.getElementById("t-sig").textContent = activeRun.phase === 3 ? `${cur.sig.toFixed(3)} m` : "N/A";
  document.getElementById("t-imu-err").textContent = cur.err_imu !== undefined ? `${cur.err_imu.toFixed(2)} m` : "N/A";
  document.getElementById("t-yaw").textContent = `${cur.yaw_deg.toFixed(1)} deg`;

  const pill = document.getElementById("mode-pill");
  pill.textContent = cur.mode;
  pill.className = "mode-pill";
  if (cur.blk) pill.classList.add("blackout");
  else if (cur.mode.includes("RECOVERY") || cur.mode.includes("RESTORED")) pill.classList.add("recovery");

  const camBadge = document.getElementById("cam-feed-badge");
  camBadge.textContent = cur.blk ? "BLACKOUT (0 FPS)" : cur.mode.includes("RECOVERY") ? "RECOVERING" : "33.3 Hz ACTIVE";
  camBadge.classList.toggle("blackout", !!cur.blk);

  document.getElementById("blackout-banner").classList.toggle("hidden", !cur.blk);

  const visible = frames.slice(0, frameIdx + 1);
  if (viewMode === "3d") drawBattlefield3D(visible, frames, cur);
  else drawCanvas2D(visible, frames, cur);

  drawErrorChart(frames, frameIdx);
  drawCameraPreview(cur);
}

function drawBattlefield3D(visible, all, cur) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  let targetX = 0;
  let targetY = 0;
  if (followDrone && cur.gt) {
    targetX = cur.gt[0];
    targetY = cur.gt[1];
  }

  const cosY = Math.cos(orbitYaw);
  const sinY = Math.sin(orbitYaw);
  const sinP = Math.sin(orbitPitch);
  const cosP = Math.cos(orbitPitch);
  const camDist = 68 / zoomScale;
  const focal = 620;

  const project = (x, y, z) => {
    const dx = x - targetX;
    const dy = y - targetY;
    const dz = z - 2.0;
    const rx = dx * cosY - dy * sinY;
    const ry = dx * sinY + dy * cosY;
    const ryTilt = ry * cosP + dz * sinP;
    const rzDepth = -ry * sinP + dz * cosP + camDist;
    if (rzDepth < 2) return null;
    const k = focal / rzDepth;
    return [w * 0.5 + rx * k, h * 0.56 - ryTilt * k, rzDepth];
  };

  // Terrain grid
  ctx.lineWidth = 1;
  for (let m = -40; m <= 40; m += 8) {
    ctx.strokeStyle = m === 0 ? "rgba(56, 189, 248, 0.28)" : "rgba(36, 50, 71, 0.55)";
    const a1 = project(m, -40, 0);
    const b1 = project(m, 40, 0);
    if (a1 && b1) {
      ctx.beginPath(); ctx.moveTo(a1[0], a1[1]); ctx.lineTo(b1[0], b1[1]); ctx.stroke();
    }
    const a2 = project(-40, m, 0);
    const b2 = project(40, m, 0);
    if (a2 && b2) {
      ctx.beginPath(); ctx.moveTo(a2[0], a2[1]); ctx.lineTo(b2[0], b2[1]); ctx.stroke();
    }
  }

  // Home Base pad at (0,0,0)
  const padPts = [[-2, -2], [2, -2], [2, 2], [-2, 2]].map(([px, py]) => project(px, py, 0.05));
  if (padPts.every(Boolean)) {
    ctx.fillStyle = "rgba(250, 204, 21, 0.16)";
    ctx.strokeStyle = "rgba(250, 204, 21, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(padPts[0][0], padPts[0][1]);
    padPts.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // 3D Battlefield buildings
  BATTLEFIELD_STRUCTS.forEach((b) => {
    const hw = b.w * 0.5;
    const hd = b.d * 0.5;
    const base = [
      project(b.x - hw, b.y - hd, 0),
      project(b.x + hw, b.y - hd, 0),
      project(b.x + hw, b.y + hd, 0),
      project(b.x - hw, b.y + hd, 0),
    ];
    const top = [
      project(b.x - hw, b.y - hd, b.h),
      project(b.x + hw, b.y - hd, b.h),
      project(b.x + hw, b.y + hd, b.h),
      project(b.x - hw, b.y + hd, b.h),
    ];
    if (!base.every(Boolean) || !top.every(Boolean)) return;

    ctx.fillStyle = "rgba(30, 41, 59, 0.55)";
    ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      ctx.beginPath();
      ctx.moveTo(base[i][0], base[i][1]);
      ctx.lineTo(base[n][0], base[n][1]);
      ctx.lineTo(top[n][0], top[n][1]);
      ctx.lineTo(top[i][0], top[i][1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "rgba(51, 65, 85, 0.72)";
    ctx.beginPath();
    ctx.moveTo(top[0][0], top[0][1]);
    top.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  });

  // Ground shadow projections + 3D flight trajectories at z=8m
  const droneZ = 8.0;
  const drawPath3D = (key, zAlt, color, width, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath();
    let started = false;
    visible.forEach((f) => {
      if (!f[key]) return;
      const p = project(f[key][0], f[key][1], zAlt);
      if (!p) return;
      if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
      else ctx.lineTo(p[0], p[1]);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawPath3D("gt", 0.08, "rgba(59, 130, 246, 0.25)", 1.5);
  drawPath3D("imu", droneZ, "#f97316", 1.8);
  drawPath3D("vo", droneZ, "#06b6d4", 2.0, true);
  drawPath3D("gt", droneZ, "#3b82f6", 2.6);
  drawPath3D("vio", droneZ, "#22c55e", 2.8);

  // Blackout segment markers in 3D
  ctx.fillStyle = "#ef4444";
  visible.forEach((f) => {
    if (f.blk && f.vio) {
      const p = project(f.vio[0], f.vio[1], droneZ);
      if (p) {
        ctx.beginPath(); ctx.arc(p[0], p[1], 3.0, 0, Math.PI * 2); ctx.fill();
      }
    }
  });

  // Downward-facing camera FOV cone & 3D quadcopter at current GT pose
  if (cur.gt) {
    const gx = cur.gt[0];
    const gy = cur.gt[1];
    const yaw = (cur.yaw_deg * Math.PI) / 180;
    const dPos = project(gx, gy, droneZ);
    const gPos = project(gx, gy, 0.1);

    const fovHalf = 3.2;
    const fovCorners = [
      project(gx - fovHalf, gy - fovHalf, 0.05),
      project(gx + fovHalf, gy - fovHalf, 0.05),
      project(gx + fovHalf, gy + fovHalf, 0.05),
      project(gx - fovHalf, gy + fovHalf, 0.05),
    ];

    if (dPos && fovCorners.every(Boolean)) {
      ctx.fillStyle = cur.blk ? "rgba(239, 68, 68, 0.14)" : "rgba(56, 189, 248, 0.11)";
      ctx.strokeStyle = cur.blk ? "rgba(239, 68, 68, 0.65)" : "rgba(56, 189, 248, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(fovCorners[0][0], fovCorners[0][1]);
      fovCorners.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      fovCorners.forEach((c) => {
        ctx.beginPath(); ctx.moveTo(dPos[0], dPos[1]); ctx.lineTo(c[0], c[1]); ctx.stroke();
      });
    }

    if (dPos && gPos) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(dPos[0], dPos[1]); ctx.lineTo(gPos[0], gPos[1]); ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3D Quadcopter arms & rotors
    const armLen = 1.65;
    const armAngles = [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75];
    if (dPos) {
      armAngles.forEach((ang, idx) => {
        const rx = gx + armLen * Math.cos(yaw + ang);
        const ry = gy + armLen * Math.sin(yaw + ang);
        const rPt = project(rx, ry, droneZ + 0.12);
        if (!rPt) return;
        ctx.strokeStyle = idx < 2 ? "#38bdf8" : "#cbd5e1";
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(dPos[0], dPos[1]); ctx.lineTo(rPt[0], rPt[1]); ctx.stroke();

        ctx.strokeStyle = cur.blk ? "#ef4444" : "#22c55e";
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(rPt[0], rPt[1], 7.5, 0, Math.PI * 2); ctx.stroke();
      });

      const nose = project(gx + 2.5 * Math.cos(yaw), gy + 2.5 * Math.sin(yaw), droneZ + 0.15);
      if (nose) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.moveTo(dPos[0], dPos[1]); ctx.lineTo(nose[0], nose[1]); ctx.stroke();
      }

      ctx.fillStyle = "#3b82f6";
      ctx.beginPath(); ctx.arc(dPos[0], dPos[1], 5, 0, Math.PI * 2); ctx.fill();
    }

    // Estimated VIO / VO marker
    const estKey = cur.vio ? "vio" : "vo";
    if (cur[estKey]) {
      const ePos = project(cur[estKey][0], cur[estKey][1], droneZ);
      if (ePos) {
        ctx.fillStyle = cur.blk ? "#ef4444" : "#22c55e";
        ctx.beginPath(); ctx.arc(ePos[0], ePos[1], 6, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
    }
  }
}

function drawCanvas2D(visible, all, cur) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const xs = [];
  const ys = [];
  all.forEach((f) => {
    ["gt", "vio", "vo", "imu"].forEach((k) => {
      if (f[k]) { xs.push(f[k][0]); ys.push(f[k][1]); }
    });
  });

  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = Math.max(maxX - minX, maxY - minY, 12) * 1.18;
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const scale = Math.min(w - 80, h - 60) / span;
  const toPx = (pt) => [w * 0.5 + (pt[0] - cx) * scale, h * 0.5 - (pt[1] - cy) * scale];

  ctx.strokeStyle = "#1a2434";
  ctx.lineWidth = 1;
  for (let m = -40; m <= 40; m += 10) {
    const [gx] = toPx([m, 0]);
    const [, gy] = toPx([0, m]);
    ctx.beginPath(); ctx.moveTo(gx, 16); ctx.lineTo(gx, h - 16); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(16, gy); ctx.lineTo(w - 16, gy); ctx.stroke();
  }

  const drawPath = (key, color, width, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath();
    let started = false;
    visible.forEach((f) => {
      if (!f[key]) return;
      const [px, py] = toPx(f[key]);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawPath("imu", "#f97316", 1.8);
  drawPath("vo", "#06b6d4", 2.0, true);
  drawPath("gt", "#3b82f6", 2.8);
  drawPath("vio", "#22c55e", 2.8);

  ctx.fillStyle = "#ef4444";
  visible.forEach((f) => {
    if (f.blk && f.vio) {
      const [px, py] = toPx(f.vio);
      ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
    }
  });

  if (cur.gt) {
    const [gx, gy] = toPx(cur.gt);
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath(); ctx.arc(gx, gy, 5.5, 0, Math.PI * 2); ctx.fill();
  }
  const estKey = cur.vio ? "vio" : "vo";
  if (cur[estKey]) {
    const [ex, ey] = toPx(cur[estKey]);
    ctx.fillStyle = cur.blk ? "#ef4444" : "#22c55e";
    ctx.beginPath(); ctx.arc(ex, ey, 6, 0, Math.PI * 2); ctx.fill();
  }
}

function drawErrorChart(frames, idx) {
  const w = errCanvas.width;
  const h = errCanvas.height;
  errCtx.clearRect(0, 0, w, h);
  if (!frames.length) return;

  const padL = 38;
  const padR = 14;
  const padT = 12;
  const padB = 20;
  const maxT = Math.max(frames[frames.length - 1].t, 1);
  const maxErr = Math.max(
    2.0,
    ...frames.map((f) => Math.max(f.err_vio || 0, Math.min(f.err_imu || 0, 22)))
  );

  const tx = (t) => padL + (t / maxT) * (w - padL - padR);
  const ty = (v) => h - padB - (Math.min(v, maxErr) / maxErr) * (h - padT - padB);

  // Shade blackout window
  const blkFrames = frames.filter((f) => f.blk);
  if (blkFrames.length) {
    const x1 = tx(blkFrames[0].t);
    const x2 = tx(blkFrames[blkFrames.length - 1].t);
    errCtx.fillStyle = "rgba(239, 68, 68, 0.16)";
    errCtx.fillRect(x1, padT, Math.max(x2 - x1, 4), h - padT - padB);
  }

  // Horizontal grid + labels
  errCtx.strokeStyle = "#1b2638";
  errCtx.fillStyle = "#7c8ea8";
  errCtx.font = "10px monospace";
  [0, 0.5, 1].forEach((frac) => {
    const val = maxErr * frac;
    const y = ty(val);
    errCtx.beginPath(); errCtx.moveTo(padL, y); errCtx.lineTo(w - padR, y); errCtx.stroke();
    errCtx.fillText(`${val.toFixed(1)}m`, 4, y + 3);
  });

  const plotSeries = (getter, color, width) => {
    errCtx.strokeStyle = color;
    errCtx.lineWidth = width;
    errCtx.beginPath();
    frames.forEach((f, i) => {
      const val = getter(f);
      if (val === undefined) return;
      const x = tx(f.t);
      const y = ty(val);
      if (i === 0) errCtx.moveTo(x, y);
      else errCtx.lineTo(x, y);
    });
    errCtx.stroke();
  };

  plotSeries((f) => f.err_imu, "rgba(249, 115, 22, 0.7)", 1.5);
  plotSeries((f) => (activeRun.phase === 3 ? f.sig : undefined), "#38bdf8", 1.5);
  plotSeries((f) => f.err_vio, "#22c55e", 2.2);

  // Current playhead
  const curX = tx(frames[idx].t);
  errCtx.strokeStyle = "#e2e8f0";
  errCtx.lineWidth = 1.4;
  errCtx.beginPath(); errCtx.moveTo(curX, padT); errCtx.lineTo(curX, h - padB); errCtx.stroke();
}

function drawCameraPreview(cur) {
  const w = camCanvas.width;
  const h = camCanvas.height;
  camCtx.clearRect(0, 0, w, h);

  if (cur.blk) {
    camCtx.fillStyle = "#12090c";
    camCtx.fillRect(0, 0, w, h);
    for (let i = 0; i < 140; i++) {
      const rx = ((i * 73 + Math.round(cur.t * 97)) % w);
      const ry = ((i * 41 + Math.round(cur.t * 131)) % h);
      camCtx.fillStyle = i % 3 === 0 ? "rgba(239,68,68,0.22)" : "rgba(148,163,184,0.14)";
      camCtx.fillRect(rx, ry, 3, 2);
    }
    camCtx.strokeStyle = "#ef4444";
    camCtx.lineWidth = 2;
    camCtx.strokeRect(4, 4, w - 8, h - 8);
    camCtx.fillStyle = "#fca5a5";
    camCtx.font = "bold 14px monospace";
    camCtx.textAlign = "center";
    camCtx.fillText("A2 CAMERA BLACKOUT (0 FRAMES)", w * 0.5, h * 0.45);
    camCtx.font = "12px monospace";
    camCtx.fillStyle = "#fecaca";
    camCtx.fillText("ES-EKF RUNNING ON 100 Hz IMU ONLY", w * 0.5, h * 0.58);
    camCtx.textAlign = "left";
    return;
  }

  // Simulated scrolling textured battlefield view driven by GT motion + yaw
  const gx = cur.gt ? cur.gt[0] : 0;
  const gy = cur.gt ? cur.gt[1] : 0;
  const yaw = (cur.yaw_deg * Math.PI) / 180;

  camCtx.fillStyle = "#16202b";
  camCtx.fillRect(0, 0, w, h);

  camCtx.save();
  camCtx.translate(w * 0.5, h * 0.5);
  camCtx.rotate(-yaw);
  const pxPerM = 16;
  const offX = -(gx * pxPerM) % 48;
  const offY = (gy * pxPerM) % 48;

  camCtx.strokeStyle = "rgba(71, 85, 105, 0.45)";
  camCtx.lineWidth = 1;
  for (let x = -w; x <= w; x += 48) {
    camCtx.beginPath(); camCtx.moveTo(x + offX, -h); camCtx.lineTo(x + offX, h); camCtx.stroke();
  }
  for (let y = -h; y <= h; y += 48) {
    camCtx.beginPath(); camCtx.moveTo(-w, y + offY); camCtx.lineTo(w, y + offY); camCtx.stroke();
  }

  // Draw deterministic terrain landmark blocks passing beneath the camera
  BATTLEFIELD_STRUCTS.forEach((b) => {
    const sx = (b.x - gx) * pxPerM;
    const sy = -(b.y - gy) * pxPerM;
    if (Math.abs(sx) < w && Math.abs(sy) < h) {
      camCtx.fillStyle = "rgba(100, 116, 139, 0.5)";
      camCtx.strokeStyle = "#94a3b8";
      camCtx.fillRect(sx - b.w * 7, sy - b.d * 7, b.w * 14, b.d * 14);
      camCtx.strokeRect(sx - b.w * 7, sy - b.d * 7, b.w * 14, b.d * 14);
    }
  });
  camCtx.restore();

  // Draw tracked Shi-Tomasi/LK inlier & outlier points proportional to cur.feat / cur.inl
  const dots = Math.min(cur.feat, 48);
  const inliers = Math.round((cur.inl / Math.max(cur.feat, 1)) * dots);
  for (let i = 0; i < dots; i++) {
    const px = 22 + (((i * 67 + Math.round(gx * 9)) % (w - 44)) + (w - 44)) % (w - 44);
    const py = 22 + (((i * 43 + Math.round(gy * 9)) % (h - 44)) + (h - 44)) % (h - 44);
    camCtx.fillStyle = i < inliers ? "#22c55e" : "#f97316";
    camCtx.beginPath(); camCtx.arc(px, py, 2.4, 0, Math.PI * 2); camCtx.fill();
  }

  camCtx.fillStyle = "rgba(10, 15, 23, 0.78)";
  camCtx.fillRect(8, 8, 225, 22);
  camCtx.fillStyle = "#bae6fd";
  camCtx.font = "11px monospace";
  camCtx.fillText(`FEAT: ${cur.feat} | INLIERS: ${cur.inl} | 320x240`, 14, 23);
}

function startPlayback() {
  if (!activeRun) return;
  if (frameIdx >= activeRun.frames.length - 1) frameIdx = 0;
  playing = true;
  btnPlay.textContent = "Pause";
  const speed = Number(speedSelect.value || 2);
  timer = setInterval(() => {
    if (frameIdx < activeRun.frames.length - 1) {
      frameIdx += 1;
    } else {
      frameIdx = 0; // loop smoothly so the live telemetry replay stays alive
    }
    scrubber.value = frameIdx;
    renderFrame();
  }, Math.max(16, 85 / speed));
}

function stopPlayback() {
  playing = false;
  btnPlay.textContent = "Play";
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}

btnPlay.onclick = () => (playing ? stopPlayback() : startPlayback());
btnReset.onclick = () => {
  stopPlayback();
  frameIdx = 0;
  scrubber.value = 0;
  renderFrame();
};
btnView.onclick = () => {
  viewMode = viewMode === "3d" ? "2d" : "3d";
  btnView.textContent = viewMode === "3d" ? "View: 3D Tactical" : "View: 2D Top-Down";
  document.getElementById("canvas-hint").style.display = viewMode === "3d" ? "block" : "none";
  renderFrame();
};
btnFollow.onclick = () => {
  followDrone = !followDrone;
  btnFollow.textContent = followDrone ? "Camera: Follow Drone" : "Camera: Free Orbit";
  renderFrame();
};
speedSelect.onchange = () => {
  if (playing) {
    stopPlayback();
    startPlayback();
  }
};
scrubber.oninput = (e) => {
  stopPlayback();
  frameIdx = Number(e.target.value);
  renderFrame();
};

canvas.addEventListener("mousedown", (e) => {
  if (viewMode !== "3d") return;
  dragState = { x: e.clientX, y: e.clientY, yaw: orbitYaw, pitch: orbitPitch };
});
window.addEventListener("mousemove", (e) => {
  if (!dragState) return;
  orbitYaw = dragState.yaw + (e.clientX - dragState.x) * 0.008;
  orbitPitch = Math.max(0.15, Math.min(1.4, dragState.pitch + (e.clientY - dragState.y) * 0.006));
  renderFrame();
});
window.addEventListener("mouseup", () => { dragState = null; });
canvas.addEventListener("wheel", (e) => {
  if (viewMode !== "3d") return;
  e.preventDefault();
  zoomScale = Math.max(0.55, Math.min(2.2, zoomScale * (e.deltaY < 0 ? 1.08 : 0.92)));
  renderFrame();
}, { passive: false });

init();
