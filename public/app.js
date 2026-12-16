let runs = [];
let activeRun = null;
let frameIdx = 0;
let playing = false;
let timer = null;

const canvas = document.getElementById("traj-canvas");
const ctx = canvas.getContext("2d");
const scrubber = document.getElementById("scrubber");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const speedSelect = document.getElementById("speed-select");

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
  frameIdx = activeRun.frames.length - 1;

  document.querySelectorAll(".tab-btn").forEach((b, i) => {
    b.classList.toggle("active", i === index);
  });

  document.getElementById("run-title").textContent = activeRun.title;
  document.getElementById("run-subtitle").textContent = activeRun.subtitle;
  document.getElementById("eval-plot").src = activeRun.plot;

  scrubber.max = Math.max(activeRun.frames.length - 1, 0);
  scrubber.value = frameIdx;

  renderMetrics(activeRun);
  renderFrame();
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

  document.getElementById("blackout-banner").classList.toggle("hidden", !cur.blk);

  drawCanvas(frames.slice(0, frameIdx + 1), frames);
}

function drawCanvas(visible, all) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const xs = [];
  const ys = [];
  all.forEach((f) => {
    ["gt", "vio", "vo", "imu"].forEach((k) => {
      if (f[k]) {
        xs.push(f[k][0]);
        ys.push(f[k][1]);
      }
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

  // Grid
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

  // Highlight blackout points on VIO
  ctx.fillStyle = "#ef4444";
  visible.forEach((f) => {
    if (f.blk && f.vio) {
      const [px, py] = toPx(f.vio);
      ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
    }
  });

  // Current markers
  const last = visible[visible.length - 1];
  const [gx, gy] = toPx(last.gt);
  ctx.fillStyle = "#3b82f6";
  ctx.beginPath(); ctx.arc(gx, gy, 5, 0, Math.PI * 2); ctx.fill();

  const estKey = last.vio ? "vio" : "vo";
  if (last[estKey]) {
    const [ex, ey] = toPx(last[estKey]);
    ctx.fillStyle = last.blk ? "#ef4444" : "#22c55e";
    ctx.beginPath(); ctx.arc(ex, ey, 6, 0, Math.PI * 2); ctx.fill();
  }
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
      scrubber.value = frameIdx;
      renderFrame();
    } else {
      stopPlayback();
    }
  }, Math.max(16, 100 / speed));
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

init();
