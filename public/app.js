"use strict";

let dashboardMode = "replay"; // "replay" | "live"
let runs = [];
let replayWorldData = { size_x_m: 100, size_y_m: 100, buildings: [], landmarks: [], home_beacons: [] };
let worldData = { size_x_m: 100, size_y_m: 100, buildings: [], landmarks: [], home_beacons: [] };
let cameraFramesRecorded = false;
let activeRun = null;
let activeRunIndex = 0;
let frameIdx = 0;
let playing = false;
let rafId = null;
let lastWallMs = null;
let simClockS = 0;
let viewMode = "3d"; // "3d" | "2d"
let followDrone = false;
let orbitYaw = -0.68;
let orbitPitch = 0.62;
let zoomScale = 1.05;
let dragState = null;

const MAX_LIVE_FRAMES = 600;
const liveState = {
  socket: null,
  status: "disconnected", // "disconnected" | "connecting" | "connected" | "stale"
  manualClose: false,
  reconnectTimer: null,
  staleTimer: null,
  lastPacketWallMs: 0,
  lastSimT: null,
  packetsRecv: 0,
  camJpgRecv: 0,
  camRateTimes: [],
  camFpsMeasured: 0,
  hello: null,
  frames: [],
  latestTelemetry: null,
  latestBitmap: null,
  latestOverlay: null,
  latestCamSeq: 0,
  runView: null,
};

const trajCanvas = document.getElementById("traj-canvas");
const trajCtx = trajCanvas.getContext("2d");
const errCanvas = document.getElementById("error-canvas");
const errCtx = errCanvas.getContext("2d");
const traj2dCanvas = document.getElementById("traj2d-canvas");
const traj2dCtx = traj2dCanvas.getContext("2d");
const featCanvas = document.getElementById("feat-canvas");
const featCtx = featCanvas.getContext("2d");
const liveCamCanvas = document.getElementById("live-cam-canvas");
const liveCamCtx = liveCamCanvas ? liveCamCanvas.getContext("2d") : null;

const scrubber = document.getElementById("scrubber");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const btnView = document.getElementById("btn-view");
const btnFollow = document.getElementById("btn-follow");
const btnCamReset = document.getElementById("btn-cam-reset");
const speedSelect = document.getElementById("speed-select");
const evalPlotImg = document.getElementById("eval-plot");
const evalPlotFallback = document.getElementById("eval-plot-fallback");

const btnModeReplay = document.getElementById("btn-mode-replay");
const btnModeLive = document.getElementById("btn-mode-live");
const btnWsConnect = document.getElementById("btn-ws-connect");
const btnWsClear = document.getElementById("btn-ws-clear");
const wsUrlInput = document.getElementById("ws-url-input");
const wsTokenInput = document.getElementById("ws-token-input");
const chkAutoReconnect = document.getElementById("chk-auto-reconnect");
const chkCamOverlay = document.getElementById("chk-cam-overlay");

const liveFlightDeck = document.getElementById("live-flight-deck");
const btnLiveManual = document.getElementById("btn-live-manual");
const btnLiveAuto = document.getElementById("btn-live-auto");
const liveTrajSelect = document.getElementById("live-traj-select");
const btnLivePause = document.getElementById("btn-live-pause");
const btnLiveReset = document.getElementById("btn-live-reset");
const btnLiveBlackout = document.getElementById("btn-live-blackout");
const chkKbdFlight = document.getElementById("chk-kbd-flight");
const liveCmdReadout = document.getElementById("live-cmd-readout");
const flightPadButtons = Array.from(document.querySelectorAll(".f-key[data-fcmd]"));

const liveControl = {
  kbKeys: new Set(),
  btnKeys: new Set(),
  txTimer: null,
  sentZeroOnRelease: true,
};

function fmt(val, decimals = 2, suffix = "") {
  return Number.isFinite(val) ? `${val.toFixed(decimals)}${suffix}` : "N/A";
}

function fmtInt(val) {
  return Number.isFinite(val) ? String(Math.round(val)) : "N/A";
}

function escHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normalizeAssetPath(path) {
  if (!path || typeof path !== "string") return "";
  if (path.startsWith("./") || path.startsWith("/") || /^https?:\/\//i.test(path)) {
    return path;
  }
  return `./${path}`;
}

function showLoadError(message) {
  const banner = document.getElementById("load-error");
  banner.textContent = message;
  banner.classList.remove("hidden");

  document.getElementById("run-title").textContent = "Telemetry Load Failed";
  document.getElementById("run-subtitle").textContent = "Unable to initialize recorded Webots replay.";
  document.getElementById("phase-badge").textContent = "OFFLINE";

  const statusPill = document.getElementById("playback-status");
  statusPill.textContent = "ERROR";
  statusPill.className = "status-pill error";

  const modePill = document.getElementById("mode-pill");
  modePill.textContent = "DATA LOAD ERROR";
  modePill.className = "mode-pill blackout";

  btnPlay.textContent = "Play";
  btnPlay.disabled = true;
  btnReset.disabled = true;
  scrubber.disabled = true;
}

function clearLoadError() {
  const banner = document.getElementById("load-error");
  banner.textContent = "";
  banner.classList.add("hidden");
  btnPlay.disabled = false;
  btnReset.disabled = false;
  scrubber.disabled = false;
}

evalPlotImg.addEventListener("load", () => {
  evalPlotImg.classList.remove("hidden");
  evalPlotFallback.classList.add("hidden");
  evalPlotFallback.textContent = "";
});

evalPlotImg.addEventListener("error", () => {
  evalPlotImg.classList.add("hidden");
  const src = evalPlotImg.getAttribute("src") || "(none)";
  evalPlotFallback.textContent = `Offline evaluation plot image could not be loaded (${src}). Verify the asset exists under public/assets/ and network/SSO access is active.`;
  evalPlotFallback.classList.remove("hidden");
});

async function init() {
  const params = new URLSearchParams(window.location.search);
  const wsParam = params.get("ws");
  const tokenParam = params.get("token");
  const modeParam = params.get("mode");
  if (wsParam && /^wss?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/.*)?$/i.test(wsParam)) {
    wsUrlInput.value = wsParam;
  }
  if (tokenParam) {
    wsTokenInput.value = tokenParam;
  }

  try {
    const resp = await fetch("./data/runs.json", {
      credentials: "same-origin",
      cache: "no-store",
    });

    if (!resp.ok) {
      const ssoHint =
        resp.status === 401 || resp.status === 403
          ? " Vercel Deployment Protection / SSO authentication may be required."
          : "";
      throw new Error(`HTTP ${resp.status} (${resp.statusText || "Request failed"}) fetching ./data/runs.json.${ssoHint}`);
    }

    const contentType = (resp.headers.get("content-type") || "").toLowerCase();
    if (!contentType.includes("json")) {
      throw new Error(
        `Expected JSON response from ./data/runs.json, got Content-Type "${contentType || "unknown"}" (an HTML SSO login page or local file restriction may have intercepted the request).`
      );
    }

    const data = await resp.json();
    if (!data || !Array.isArray(data.runs) || data.runs.length === 0) {
      throw new Error("Telemetry bundle ./data/runs.json contains zero flight runs.");
    }

    clearLoadError();
    runs = data.runs;
    cameraFramesRecorded = data.camera_frames_recorded === true;
    if (data.world && typeof data.world === "object") {
      replayWorldData = {
        size_x_m: Number.isFinite(data.world.size_x_m) ? data.world.size_x_m : 100,
        size_y_m: Number.isFinite(data.world.size_y_m) ? data.world.size_y_m : 100,
        buildings: Array.isArray(data.world.buildings) ? data.world.buildings : [],
        landmarks: Array.isArray(data.world.landmarks) ? data.world.landmarks : [],
        home_beacons: Array.isArray(data.world.home_beacons) ? data.world.home_beacons : [],
      };
      worldData = replayWorldData;
    }

    document.getElementById("world-dims").textContent = `${worldData.size_x_m}m × ${worldData.size_y_m}m ENU · trishul_battlefield.wbt`;

    const tabs = document.getElementById("run-tabs");
    tabs.innerHTML = "";
    runs.forEach((run, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn" + (i === 0 ? " active" : "");
      btn.textContent = run.title || run.id;
      btn.onclick = () => selectRun(i);
      tabs.appendChild(btn);
    });

    renderComparisonTable();
    selectRun(0, modeParam === "live");
  } catch (err) {
    const fileHint =
      window.location.protocol === "file:"
        ? " Note: opening index.html via file:// blocks fetch(). Serve public/ over HTTP (e.g. python -m http.server)."
        : "";
    showLoadError(`Failed to load telemetry: ${err.message || err}.${fileHint}`);
  }

  if (modeParam === "live") {
    setDashboardMode("live");
  }
}

function selectRun(index, deferReplayStart = false) {
  if (!runs[index]) return;
  if (dashboardMode !== "replay") {
    setDashboardMode("replay", false);
  }
  stopPlayback();
  activeRunIndex = index;
  activeRun = runs[index];
  worldData = replayWorldData;
  frameIdx = 0;
  simClockS = activeRun.frames && activeRun.frames.length ? activeRun.frames[0].t : 0;
  lastWallMs = null;

  document.querySelectorAll(".tab-btn").forEach((b, i) => {
    b.classList.toggle("active", i === index);
  });

  document.getElementById("run-title").textContent = activeRun.title || activeRun.id;
  document.getElementById("run-subtitle").textContent = activeRun.subtitle || activeRun.source_dir || "";
  document.getElementById("phase-badge").textContent = activeRun.phase === 3 ? "PHASE 3 · ES-EKF VIO" : "PHASE 2 · VO BASELINE";

  const plotPath = normalizeAssetPath(activeRun.plot);
  document.getElementById("eval-plot-path").textContent = plotPath || "N/A";
  if (plotPath) {
    evalPlotImg.classList.remove("hidden");
    evalPlotFallback.classList.add("hidden");
    evalPlotImg.src = plotPath;
  } else {
    evalPlotImg.classList.add("hidden");
    evalPlotFallback.textContent = "No evaluation plot path configured for this run.";
    evalPlotFallback.classList.remove("hidden");
  }

  const maxIdx = Math.max((activeRun.frames || []).length - 1, 0);
  scrubber.max = maxIdx;
  scrubber.value = 0;

  updateCameraNotice(activeRun);
  renderMetrics(activeRun);
  renderComparisonTable();
  renderFrame();
  if (!deferReplayStart) {
    startPlayback();
  }
}

function updateCameraNotice(run) {
  const noticeHead = document.querySelector(".cam-notice-head");
  const noticeBody = document.getElementById("cam-notice-body");
  const camStream = run.streams && run.streams.camera ? run.streams.camera : null;
  const specStr = camStream
    ? `${camStream.width || 320}×${camStream.height || 240} ${camStream.pixel_format || "BGR8"} @ ${fmt(camStream.nominal_hz, 2, " Hz")}`
    : "320×240 BGR8 @ 33.33 Hz";

  if (cameraFramesRecorded) {
    noticeHead.textContent = "RECORDED CAMERA STREAM";
    noticeBody.textContent = `Displaying genuine recorded ${specStr} frames from logs.`;
  } else {
    noticeHead.textContent = "RAW PIXEL FRAMES NOT RECORDED IN LOGS";
    noticeBody.innerHTML = `<code>save_snapshots: false</code> in simulation config. Live <code>${escHtml(specStr)}</code> video requires local Webots R2025a; genuine recorded feature-tracking &amp; RANSAC outputs are shown below.`;
  }
}

function renderMetrics(run) {
  const m = run.metrics || {};
  const rt = run.runtime || {};
  const sync = run.sync_stats || {};
  const list = document.getElementById("metrics-list");

  const rows =
    run.phase === 3
      ? [
          ["Overall VIO RMSE (0.01s grid)", fmt(m.vio_rmse_xy_m, 3, " m")],
          ["VIO Sim(2) RMSE / Scale", `${fmt(m.vio_sim2_rmse_m, 3, " m")} (${fmt(m.vio_sim2_scale, 3)})`],
          [
            "Normal / Blackout / Post RMSE",
            `${fmt(m.vio_normal_flight_rmse_m, 3)} / ${fmt(m.vio_blackout_rmse_m, 3)} / ${fmt(m.vio_post_recovery_rmse_m, 3, " m")}`,
          ],
          ["VO-Only / IMU-Only RMSE", `${fmt(m.vo_rmse_xy_m, 3)} / ${fmt(m.imu_rmse_xy_m, 3, " m")}`],
          [
            "Blackout / Visual Recovery",
            `${fmt(m.blackout_duration_s, 2, "s")} / ${fmt(m.recovery_time_s, 3, "s")} (${fmtInt(m.recovery_frames)}f)`,
          ],
          [
            "Cam Wall FPS / VIO FPS",
            `${fmt(rt.camera_measured_wall_hz, 2, " FPS")} / ${fmt(m.effective_fps ?? rt.vio_fps, 2, " FPS")}`,
          ],
          ["Mean VIO Processing Latency", fmt(m.mean_processing_ms, 2, " ms")],
          [
            "Dropped Cam / Missing IMU / Sync Err",
            `${fmtInt(sync.dropped_camera_frames ?? m.dropped_camera_frames)} / ${fmtInt(sync.missing_imu_gaps ?? m.missing_imu_gaps)} / ${fmtInt(sync.sync_errors ?? m.sync_errors)}`,
          ],
          [
            "Out-of-Order / Dup IMU / Max Δt",
            `${fmtInt(sync.out_of_order_imu)} / ${fmtInt(sync.duplicate_imu_rejected)} / ${fmt(sync.max_imu_dt_s, 3, "s")}`,
          ],
        ]
      : [
          ["GT Path / VO Path Length", `${fmt(m.gt_path_length_m, 2, " m")} / ${fmt(m.vo_path_length_m, 2, " m")}`],
          ["Raw Start-Aligned VO RMSE", fmt(m.rmse_xy_m, 3, " m")],
          ["Sim(2) Aligned RMSE / Scale", `${fmt(m.rmse_sim2_aligned_m, 3, " m")} (${fmt(m.sim2_scale, 3)})`],
          ["Path Scale Ratio (VO / GT)", fmt(m.scale_ratio, 4)],
          ["Mean Features / Inliers", `${fmt(m.mean_features, 1)} / ${fmt(m.mean_inliers, 1)}`],
          [
            "Cam Wall FPS / Mean VO FPS",
            `${fmt(rt.camera_measured_wall_hz, 2, " FPS")} / ${fmt(m.mean_vo_fps, 2, " FPS")}`,
          ],
          ["Mean VO Processing Latency", fmt(m.mean_processing_ms, 2, " ms")],
          ["Valid Samples / Lost Frames", `${fmtInt(m.num_samples)} / ${fmtInt(m.lost_frames)}`],
          [
            "Cam Samples / IMU Samples",
            `${fmtInt(rt.camera_samples ?? sync.camera_samples)} / ${fmtInt(rt.imu_samples ?? sync.imu_samples)}`,
          ],
        ];

  list.innerHTML = rows
    .map(([k, v]) => `<div class="metric-row"><span>${escHtml(k)}</span><strong>${escHtml(v)}</strong></div>`)
    .join("");
}

function renderComparisonTable() {
  const tbody = document.getElementById("run-compare-body");
  if (!tbody) return;

  tbody.innerHTML = runs
    .map((run, idx) => {
      const m = run.metrics || {};
      const rt = run.runtime || {};
      const isP3 = run.phase === 3;
      const dur = isP3 ? m.duration_s : m.duration_s;
      const primaryRmse = isP3 ? fmt(m.vio_rmse_xy_m, 3, "m") : fmt(m.rmse_xy_m, 3, "m");
      const sim2 = isP3
        ? `${fmt(m.vio_sim2_rmse_m, 3, "m")} (${fmt(m.vio_sim2_scale, 2)})`
        : `${fmt(m.rmse_sim2_aligned_m, 3, "m")} (${fmt(m.sim2_scale, 2)})`;
      const baselines = isP3
        ? `${fmt(m.vo_rmse_xy_m, 2, "m")} / ${fmt(m.imu_rmse_xy_m, 2, "m")}`
        : `${fmt(m.rmse_xy_m, 2, "m")} / N/A`;
      const blkRec = isP3
        ? `${fmt(m.blackout_duration_s, 1, "s")} / ${fmt(m.recovery_time_s, 3, "s")}`
        : "None (VO)";
      const fpsMs = `${fmt(rt.camera_measured_wall_hz ?? m.mean_vo_fps, 1)} / ${fmt(m.mean_processing_ms, 2, "ms")}`;
      const activeClass = idx === activeRunIndex ? "active-row" : "";

      return `
        <tr class="${activeClass}" data-run-idx="${idx}">
          <td><strong>${escHtml(run.scenario || run.id)}</strong></td>
          <td class="mono">P${escHtml(run.phase)}</td>
          <td class="mono">${escHtml(fmt(dur, 2, "s"))}</td>
          <td class="mono">${escHtml(primaryRmse)}</td>
          <td class="mono">${escHtml(sim2)}</td>
          <td class="mono">${escHtml(baselines)}</td>
          <td class="mono">${escHtml(blkRec)}</td>
          <td class="mono">${escHtml(fpsMs)}</td>
          <td><button type="button" class="btn btn-sm ${idx === activeRunIndex ? "primary" : ""}" data-load-idx="${idx}">${idx === activeRunIndex ? "Active" : "Load"}</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-run-idx]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = Number(tr.getAttribute("data-run-idx"));
      if (Number.isFinite(idx)) selectRun(idx);
    });
  });
}

function getBlackoutState(run, cur) {
  if (run.phase !== 3) {
    return { key: "na", label: "N/A (PHASE 2 VO)", pillClass: "blk-pill na" };
  }
  if (cur.blk === true) {
    return { key: "active", label: "BLACKOUT ACTIVE (IMU-ONLY)", pillClass: "blk-pill active" };
  }
  const rec = typeof cur.rec === "string" ? cur.rec : "";
  if (rec === "RECOVERING") {
    return { key: "recovering", label: "VISUAL RECOVERY", pillClass: "blk-pill recovering" };
  }
  if (rec.startsWith("RESTORED")) {
    return { key: "restored", label: "VISUAL RESTORED", pillClass: "blk-pill restored" };
  }
  return { key: "normal", label: "NORMAL (CAMERA ACTIVE)", pillClass: "blk-pill normal" };
}

function renderBlackoutPanel(run, cur) {
  const state = getBlackoutState(run, cur);
  const pill = document.getElementById("blk-state-pill");
  pill.textContent = state.label;
  pill.className = state.pillClass;

  const ev = Array.isArray(run.blackout) && run.blackout.length > 0 ? run.blackout[0] : null;
  const phaseLabel = document.getElementById("blk-phase-label");
  const countdown = document.getElementById("blk-countdown");
  const barFill = document.getElementById("blk-bar-fill");
  const details = document.getElementById("blk-details");

  if (run.phase !== 3 || !ev) {
    phaseLabel.textContent = "Phase 2 Camera-Only VO Baseline";
    countdown.textContent = "No A2 Blackout";
    barFill.style.width = "0%";
    barFill.className = "blk-bar-fill";
    details.innerHTML = [
      ["Blackout Status", "N/A (Phase 2 VO Only)"],
      ["Trigger Source", "None"],
      ["IMU-Only Propagation", "Not Enabled in Phase 2"],
      ["Visual Recovery", "N/A"],
    ]
      .map(([k, v]) => `<div class="metric-row"><span>${escHtml(k)}</span><strong>${escHtml(v)}</strong></div>`)
      .join("");
    return;
  }

  const tStart = ev.start_time_sim;
  const tEnd = ev.actual_end_time_sim ?? ev.expected_end_time_sim;
  const durationS = Number.isFinite(tStart) && Number.isFinite(tEnd) ? tEnd - tStart : run.metrics?.blackout_duration_s;

  if (cur.blk) {
    const elapsed = Math.max(0, cur.t - tStart);
    const rem = Math.max(0, tEnd - cur.t);
    const pct = durationS > 0 ? Math.min(100, Math.max(0, (elapsed / durationS) * 100)) : 100;
    phaseLabel.textContent = "A2 Smoke Screen Active · IMU-Only";
    countdown.textContent = `${elapsed.toFixed(2)}s / ${fmt(durationS, 2, "s")} (rem ${rem.toFixed(2)}s)`;
    barFill.style.width = `${pct.toFixed(1)}%`;
    barFill.className = "blk-bar-fill active";
  } else if (state.key === "recovering") {
    phaseLabel.textContent = "Visual Recovery Converging";
    countdown.textContent = `t = ${fmt(cur.t, 2, "s")} · ${cur.rec}`;
    barFill.style.width = "100%";
    barFill.className = "blk-bar-fill";
  } else if (state.key === "restored") {
    phaseLabel.textContent = "Fused Visual-Inertial Navigation Restored";
    countdown.textContent = cur.rec || "RESTORED";
    barFill.style.width = "100%";
    barFill.className = "blk-bar-fill restored";
  } else if (Number.isFinite(tStart) && cur.t < tStart) {
    const until = Math.max(0, tStart - cur.t);
    phaseLabel.textContent = "Pre-Blackout (Visual + IMU Nominal)";
    countdown.textContent = `Blackout in ${until.toFixed(2)}s`;
    barFill.style.width = "0%";
    barFill.className = "blk-bar-fill";
  } else {
    phaseLabel.textContent = "Normal Camera-Aided Operation";
    countdown.textContent = cur.rec || "NORMAL";
    barFill.style.width = "100%";
    barFill.className = "blk-bar-fill restored";
  }

  const rows = [
    ["Trigger Source", ev.trigger_source || "SCHEDULED_A2"],
    ["Blackout Window", `${fmt(tStart, 2, "s")} → ${fmt(tEnd, 2, "s")}`],
    ["Duration / Suppressed Frames", `${fmt(durationS, 2, "s")} · ${fmtInt(ev.suppressed_frames)} frames`],
    ["IMU-Only Propagation", cur.blk ? "ACTIVE (100 Hz)" : "STANDBY (Visual Active)"],
    ["Recovery Time / Frames", `${fmt(ev.recovery_time_s, 3, "s")} / ${fmtInt(ev.recovery_frames)} frames`],
    [
      "σXY Contraction (Pre → Post)",
      `${fmt(ev.pre_recovery_sigma_xy_m, 3, "m")} → ${fmt(ev.post_recovery_sigma_xy_m, 3, "m")}`,
    ],
    ["EKF Recovery Correction Norm", fmt(ev.correction_norm_m, 3, " m")],
  ];

  details.innerHTML = rows
    .map(([k, v]) => `<div class="metric-row"><span>${escHtml(k)}</span><strong>${escHtml(v)}</strong></div>`)
    .join("");
}

function renderImuPanel(run, cur) {
  const imu = cur.imu_raw || {};
  const badge = document.getElementById("imu-status-badge");
  badge.textContent = imu.status || "100 Hz";

  document.getElementById("imu-ax").textContent = fmt(imu.ax, 3, " m/s²");
  document.getElementById("imu-ay").textContent = fmt(imu.ay, 3, " m/s²");
  document.getElementById("imu-az").textContent = fmt(imu.az, 3, " m/s²");
  document.getElementById("imu-gx").textContent = fmt(imu.gx, 4, " rad/s");
  document.getElementById("imu-gy").textContent = fmt(imu.gy, 4, " rad/s");
  document.getElementById("imu-gz").textContent = fmt(imu.gz, 4, " rad/s");

  const hasVioRpy = run.phase === 3 && Array.isArray(cur.vio_rpy);
  const rpy = hasVioRpy ? cur.vio_rpy : cur.gt_rpy;
  const rpySrc = hasVioRpy ? "VIO" : "GT Ref";
  const roll = Array.isArray(rpy) ? fmt(rpy[0], 1, "°") : "N/A";
  const pitch = Array.isArray(rpy) ? fmt(rpy[1], 1, "°") : "N/A";
  const yaw = Array.isArray(rpy) ? fmt(rpy[2], 1, "°") : fmt(cur.yaw_deg, 1, "°");

  document.getElementById("imu-rp").textContent = `${roll} / ${pitch}`;
  document.getElementById("imu-yaw").textContent = `${rpySrc}: ${yaw}`;

  const nomHz = run.streams?.imu?.nominal_hz ?? 100.0;
  const wallHz = run.runtime?.imu_measured_wall_hz;
  document.getElementById("imu-rate-note").textContent = `Nominal: ${fmt(nomHz, 1, " Hz")} · Measured Wall Rate: ${fmt(wallHz, 2, " Hz")}`;
}

function renderVioPanel(run, cur) {
  const disabledBanner = document.getElementById("vio-disabled-banner");
  const badge = document.getElementById("vio-status-badge");

  if (run.phase === 2) {
    disabledBanner.classList.remove("hidden");
    badge.textContent = "DISABLED (VO ONLY)";
    document.getElementById("vio-xy").textContent = `VO: ${fmt(cur.vo?.[0], 2)}, ${fmt(cur.vo?.[1], 2)} m`;
    document.getElementById("vio-z").textContent = "N/A (2D Planar VO)";
    document.getElementById("vio-vxy").textContent = "N/A (VIO Disabled)";
    document.getElementById("vio-vz-yaw").textContent = `VO Yaw: ${fmt(cur.yaw_deg, 1, "°")}`;
    document.getElementById("vio-sxy").textContent = "N/A (No EKF Cov)";
    document.getElementById("vio-sig").textContent = "N/A";
    document.getElementById("vio-err").textContent = `VO: ${fmt(cur.err_vo, 3, " m")}`;
    document.getElementById("imu-err").textContent = "N/A";
    document.getElementById("vio-mode-note").textContent = `Mode: ${cur.mode || "CAMERA-ONLY VO"} · Confidence: ${fmt(cur.conf, 3)}`;
    return;
  }

  disabledBanner.classList.add("hidden");
  badge.textContent = cur.blk ? "IMU-ONLY" : "ES-EKF ACTIVE";

  document.getElementById("vio-xy").textContent = `${fmt(cur.vio?.[0], 2)}, ${fmt(cur.vio?.[1], 2)} m`;
  document.getElementById("vio-z").textContent = `${fmt(cur.vio?.[2], 2, " m")} (rel ${fmt(cur.vio_rel_z, 2, "m")})`;
  document.getElementById("vio-vxy").textContent = `${fmt(cur.vio_vel?.[0], 2)}, ${fmt(cur.vio_vel?.[1], 2)} m/s`;
  document.getElementById("vio-vz-yaw").textContent = `${fmt(cur.vio_vel?.[2], 2, " m/s")} · ${fmt(cur.vio_rpy?.[2] ?? cur.yaw_deg, 1, "°")}`;
  document.getElementById("vio-sxy").textContent = `${fmt(cur.std?.[0], 3)} / ${fmt(cur.std?.[1], 3, " m")}`;
  document.getElementById("vio-sig").textContent = `${fmt(cur.sig, 3)} / ${fmt(cur.std?.[2], 3, "m")} / ${fmt(cur.std?.[3], 2, "°")}`;
  document.getElementById("vio-err").textContent = `VIO ${fmt(cur.err_vio, 3, "m")} · VO ${fmt(cur.err_vo, 3, "m")}`;
  document.getElementById("imu-err").textContent = fmt(cur.err_imu, 3, " m");
  document.getElementById("vio-mode-note").textContent = `Mode: ${cur.mode || "N/A"} · Visual Update: ${cur.vis_upd ? "YES" : "NO"} · Conf: ${fmt(cur.conf, 3)}`;
}

function renderCameraPanel(cur) {
  const camBadge = document.getElementById("cam-feed-badge");
  const blkBox = document.getElementById("cam-blackout-box");

  if (cur.blk) {
    blkBox.classList.remove("hidden");
    camBadge.textContent = "BLACKOUT (0 FPS)";
    camBadge.className = "cam-badge blackout";
    document.getElementById("t-cam").textContent = "SUPPRESSED (0 FPS)";
  } else if (cur.rec === "RECOVERING" || (cur.mode && cur.mode.includes("RECOVERY"))) {
    blkBox.classList.add("hidden");
    camBadge.textContent = "RECOVERING";
    camBadge.className = "cam-badge warn";
    document.getElementById("t-cam").textContent = "RECOVERING";
  } else if (cur.cam_avail === false) {
    blkBox.classList.add("hidden");
    camBadge.textContent = "NO NEW FRAME";
    camBadge.className = "cam-badge warn";
    document.getElementById("t-cam").textContent = "IMU TICK (NO CAM)";
  } else {
    blkBox.classList.add("hidden");
    camBadge.textContent = "33.3 Hz ACTIVE";
    camBadge.className = "cam-badge";
    document.getElementById("t-cam").textContent = "ACTIVE (33.3 Hz)";
  }

  document.getElementById("t-feat").textContent = fmtInt(cur.feat);
  document.getElementById("t-inl").textContent = fmtInt(cur.inl);
  document.getElementById("t-inlier-pct").textContent =
    Number.isFinite(cur.feat) && cur.feat > 0 && Number.isFinite(cur.inl)
      ? `${((cur.inl / cur.feat) * 100).toFixed(1)}%`
      : "N/A (0 feat)";
  document.getElementById("t-conf").textContent = fmt(cur.conf, 3);
  document.getElementById("t-tstat").textContent = cur.tstat || "N/A";
}

function renderFrame() {
  if (!activeRun || !activeRun.frames || !activeRun.frames.length) return;
  const frames = activeRun.frames;
  const cur = frames[frameIdx];
  const endT = frames[frames.length - 1].t;

  document.getElementById("time-readout").textContent = `${fmt(cur.t, 2, "s")} / ${fmt(endT, 2, "s")}`;

  const pill = document.getElementById("mode-pill");
  const modeStr = cur.mode || "UNKNOWN";
  pill.textContent = modeStr;
  pill.className = "mode-pill";
  if (cur.blk) {
    pill.classList.add("blackout");
  } else if (modeStr.includes("RECOVERY") || modeStr.includes("RESTORED")) {
    pill.classList.add("recovery");
  } else if (modeStr.includes("IMU-ONLY")) {
    pill.classList.add("imu-startup");
  }

  document.getElementById("blackout-banner").classList.toggle("hidden", !cur.blk);

  if (activeRun.phase === 3) {
    document.getElementById("comp-summary").textContent = `t=${fmt(cur.t, 2, "s")} · VIO ${fmt(cur.err_vio, 2, "m")} · VO ${fmt(cur.err_vo, 2, "m")} · IMU ${fmt(cur.err_imu, 2, "m")}`;
  } else {
    document.getElementById("comp-summary").textContent = `t=${fmt(cur.t, 2, "s")} · VO ${fmt(cur.err_vo, 2, "m")} (Phase 2)`;
  }

  renderCameraPanel(cur);
  renderBlackoutPanel(activeRun, cur);
  renderImuPanel(activeRun, cur);
  renderVioPanel(activeRun, cur);

  const visible = frames.slice(0, frameIdx + 1);
  if (viewMode === "3d") {
    drawBattlefield3D(visible, frames, cur);
  } else {
    drawBattlefield2D(trajCanvas, trajCtx, visible, frames, cur, true);
  }

  drawErrorChart(frames, frameIdx, activeRun.phase);
  drawFeaturesChart(frames, frameIdx);
  drawBattlefield2D(traj2dCanvas, traj2dCtx, visible, frames, cur, false);
}

// ======================= LIVE TELEMETRY BRIDGE MODE =======================

function setDashboardMode(mode, autoConnect = true) {
  dashboardMode = mode === "live" ? "live" : "replay";
  const isLive = dashboardMode === "live";

  btnModeReplay.classList.toggle("active", !isLive);
  btnModeLive.classList.toggle("active", isLive);
  btnModeLive.classList.toggle("live-active", isLive);

  document.getElementById("live-connect-bar").classList.toggle("hidden", !isLive);
  document.getElementById("replay-only-controls").classList.toggle("hidden", isLive);
  document.getElementById("live-cam-wrap").classList.toggle("hidden", !isLive);
  document.getElementById("cam-notice").classList.toggle("hidden", isLive);
  if (liveFlightDeck) liveFlightDeck.classList.toggle("hidden", !isLive);

  const globalBadge = document.getElementById("global-source-badge");
  const sourcePill = document.getElementById("source-pill");
  const globalNote = document.getElementById("global-mode-note");

  if (isLive) {
    stopPlayback();
    clearLoadError();
    followDrone = true;
    zoomScale = 1.55;
    btnFollow.textContent = "Camera: Follow Drone";
    globalBadge.textContent = "LIVE WEBOTS TELEMETRY";
    globalBadge.className = "badge live";
    sourcePill.textContent = "SOURCE: LIVE LOCAL BRIDGE";
    globalNote.textContent = "Live Local Webots Interactive Control Mode";

    const statusPill = document.getElementById("playback-status");
    statusPill.textContent = "LIVE STREAM";
    statusPill.className = "status-pill playing";

    document.getElementById("run-title").textContent = liveState.hello
      ? `Live Webots Simulation — ${liveState.hello.config?.trajectory_type || "custom"}`
      : "Live Webots Telemetry (Awaiting Connection)";
    document.getElementById("run-subtitle").textContent =
      "Real-time Webots R2025a sensor, camera, and ES-EKF VIO stream over local WebSocket bridge.";
    document.getElementById("phase-badge").textContent =
      liveState.hello?.config?.vio_enabled === false ? "LIVE · PHASE 2 VO" : "LIVE · PHASE 3 VIO";

    if (liveState.frames.length) {
      renderLiveState();
    } else {
      resetLiveDisplays();
    }
    if (autoConnect && liveState.status === "disconnected") {
      connectLive();
    }
  } else {
    dashboardMode = "replay";
    clearLiveStickInputs();
    disconnectLive(true);
    followDrone = false;
    zoomScale = 1.05;
    btnFollow.textContent = "Camera: Free Orbit";
    globalBadge.textContent = "RECORDED WEBOTS REPLAY";
    globalBadge.className = "badge replay";
    sourcePill.textContent = "SOURCE: SAVED LOGS (REPLAY)";
    globalNote.textContent = "Replay Mode Active · Connect Local Webots for Live";

    if (activeRun) {
      worldData = replayWorldData;
      document.getElementById("world-dims").textContent = `${worldData.size_x_m}m × ${worldData.size_y_m}m ENU · trishul_battlefield.wbt`;
      document.getElementById("run-title").textContent = activeRun.title || activeRun.id;
      document.getElementById("run-subtitle").textContent = activeRun.subtitle || activeRun.source_dir || "";
      document.getElementById("phase-badge").textContent = activeRun.phase === 3 ? "PHASE 3 · ES-EKF VIO" : "PHASE 2 · VO BASELINE";
      const sp = document.getElementById("playback-status");
      if (sp) {
        sp.textContent = "PAUSED";
        sp.className = "status-pill paused";
      }
      updateCameraNotice(activeRun);
      renderMetrics(activeRun);
      renderFrame();
      if (autoConnect) startPlayback();
    }
  }
}

function updateLiveConnectionUI(status, detailText = "") {
  liveState.status = status;
  const pill = document.getElementById("live-conn-pill");
  const btnConn = document.getElementById("btn-ws-connect");
  const statusPill = document.getElementById("playback-status");
  if (!pill || !btnConn) return;

  if (status === "connected") {
    pill.textContent = "CONNECTED (LIVE)";
    pill.className = "conn-pill connected";
    btnConn.textContent = "Disconnect";
    if (dashboardMode === "live") {
      statusPill.textContent = "LIVE STREAM";
      statusPill.className = "status-pill playing";
    }
  } else if (status === "connecting") {
    pill.textContent = "CONNECTING...";
    pill.className = "conn-pill connecting";
    btnConn.textContent = "Cancel";
    if (dashboardMode === "live") {
      statusPill.textContent = "CONNECTING";
      statusPill.className = "status-pill paused";
    }
  } else if (status === "stale") {
    pill.textContent = "STALE (>1.5s NO DATA)";
    pill.className = "conn-pill stale";
    btnConn.textContent = "Disconnect";
    if (dashboardMode === "live") {
      statusPill.textContent = "STALE";
      statusPill.className = "status-pill paused";
    }
  } else {
    pill.textContent = "DISCONNECTED";
    pill.className = "conn-pill disconnected";
    btnConn.textContent = "Connect";
    if (dashboardMode === "live") {
      statusPill.textContent = "DISCONNECTED";
      statusPill.className = "status-pill error";
      const mp = document.getElementById("mode-pill");
      mp.textContent = "BRIDGE DISCONNECTED";
      mp.className = "mode-pill blackout";
    }
  }

  const meta = document.getElementById("live-conn-meta");
  if (meta) {
    const suffix = detailText ? ` · ${detailText}` : "";
    meta.textContent = `Packets: ${liveState.packetsRecv} · Camera JPEG: ${liveState.camJpgRecv} (${liveState.camFpsMeasured.toFixed(1)} FPS)${suffix}`;
  }
}

function resetLiveDisplays() {
  document.getElementById("time-readout").textContent = "0.00s (LIVE)";
  const mp = document.getElementById("mode-pill");
  mp.textContent = liveState.status === "connected" ? "AWAITING TELEMETRY" : "BRIDGE DISCONNECTED";
  mp.className = liveState.status === "connected" ? "mode-pill" : "mode-pill blackout";
  document.getElementById("blackout-banner").classList.add("hidden");
  document.getElementById("cam-blackout-box").classList.add("hidden");
  document.getElementById("live-cam-stream-info").textContent = "Waiting for Webots /camera/image_raw JPEG...";
  drawLiveCameraPlaceholder("DISCONNECTED / WAITING FOR WEBOTS");
  trajCtx.clearRect(0, 0, trajCanvas.width, trajCanvas.height);
  errCtx.clearRect(0, 0, errCanvas.width, errCanvas.height);
  traj2dCtx.clearRect(0, 0, traj2dCanvas.width, traj2dCanvas.height);
  featCtx.clearRect(0, 0, featCanvas.width, featCanvas.height);
}

function drawLiveCameraPlaceholder(label, isBlackout = false, elapsedS = 0, remainingS = 0) {
  if (!liveCamCtx) return;
  const w = liveCamCanvas.width;
  const h = liveCamCanvas.height;
  liveCamCtx.clearRect(0, 0, w, h);
  liveCamCtx.fillStyle = isBlackout ? "#160b0e" : "#070b11";
  liveCamCtx.fillRect(0, 0, w, h);
  liveCamCtx.strokeStyle = isBlackout ? "#ef4444" : "#243247";
  liveCamCtx.lineWidth = isBlackout ? 3 : 1;
  liveCamCtx.strokeRect(2, 2, w - 4, h - 4);
  liveCamCtx.textAlign = "center";
  liveCamCtx.fillStyle = isBlackout ? "#fca5a5" : "#93a4bd";
  liveCamCtx.font = "bold 14px monospace";
  liveCamCtx.fillText(label, w * 0.5, h * 0.45);
  if (isBlackout) {
    liveCamCtx.font = "12px monospace";
    liveCamCtx.fillStyle = "#fecaca";
    liveCamCtx.fillText(`IMU-ONLY PROPAGATION | Elapsed ${elapsedS.toFixed(2)}s · Rem ${remainingS.toFixed(2)}s`, w * 0.5, h * 0.58);
  }
  liveCamCtx.textAlign = "left";
}

function drawLiveCameraFrame() {
  if (!liveCamCtx || dashboardMode !== "live") return;
  const latest = liveState.latestTelemetry;
  if (latest && latest.blackout && latest.blackout.active) {
    drawLiveCameraPlaceholder(
      "A2 CAMERA BLACKOUT — FRAMES SUPPRESSED",
      true,
      latest.blackout.elapsed_s || 0,
      latest.blackout.remaining_s || 0
    );
    return;
  }
  if (!liveState.latestBitmap) {
    drawLiveCameraPlaceholder("AWAITING LIVE /camera/image_raw JPEG...");
    return;
  }
  const w = liveCamCanvas.width;
  const h = liveCamCanvas.height;
  liveCamCtx.clearRect(0, 0, w, h);
  liveCamCtx.drawImage(liveState.latestBitmap, 0, 0, w, h);

  if (chkCamOverlay && chkCamOverlay.checked && liveState.latestOverlay && Array.isArray(liveState.latestOverlay.pts)) {
    const ov = liveState.latestOverlay;
    const sx = w / Math.max(ov.width || 320, 1);
    const sy = h / Math.max(ov.height || 240, 1);
    const pts = ov.pts;
    for (let i = 0; i + 2 < pts.length; i += 3) {
      const px = pts[i] * sx;
      const py = pts[i + 1] * sy;
      const isInlier = pts[i + 2] === 1;
      liveCamCtx.fillStyle = isInlier ? "#22c55e" : "#f97316";
      liveCamCtx.beginPath();
      liveCamCtx.arc(px, py, isInlier ? 2.4 : 1.6, 0, Math.PI * 2);
      liveCamCtx.fill();
    }
  }
}

function connectLive() {
  if (liveState.reconnectTimer) {
    clearTimeout(liveState.reconnectTimer);
    liveState.reconnectTimer = null;
  }
  if (liveState.socket) {
    disconnectLive(true);
  }

  let urlStr = (wsUrlInput.value || "ws://127.0.0.1:8765").trim();
  const tok = (wsTokenInput.value || "").trim();
  try {
    const parsed = new URL(urlStr);
    if (tok) parsed.searchParams.set("token", tok);
    urlStr = parsed.toString();
  } catch (e) {
    updateLiveConnectionUI("disconnected", `Invalid WebSocket URL: ${urlStr}`);
    return;
  }

  liveState.manualClose = false;
  updateLiveConnectionUI("connecting", `Dialing ${wsUrlInput.value.trim()}`);

  const ws = new WebSocket(urlStr);
  ws.binaryType = "arraybuffer";
  liveState.socket = ws;

  ws.onopen = () => {
    liveState.lastPacketWallMs = performance.now();
    updateLiveConnectionUI("connected", "Connected to local bridge");
    if (!liveState.staleTimer) {
      liveState.staleTimer = setInterval(() => {
        if (!liveState.socket || liveState.socket.readyState !== WebSocket.OPEN) return;
        const ageMs = performance.now() - liveState.lastPacketWallMs;
        if (ageMs > 1500 && liveState.status === "connected") {
          updateLiveConnectionUI("stale", "No packets >1.5s (Webots paused or stopped)");
        }
      }, 400);
    }
  };

  ws.onmessage = (event) => {
    liveState.lastPacketWallMs = performance.now();
    if (liveState.status !== "connected") {
      updateLiveConnectionUI("connected", "Stream active");
    }
    if (event.data instanceof ArrayBuffer) {
      handleLiveBinaryFrame(event.data);
    } else if (typeof event.data === "string") {
      handleLiveTextMessage(event.data);
    }
  };

  ws.onerror = () => {
    updateLiveConnectionUI("disconnected", "WebSocket error (check Webots --live-bridge & Origin)");
  };

  ws.onclose = (ev) => {
    liveState.socket = null;
    if (liveState.staleTimer) {
      clearInterval(liveState.staleTimer);
      liveState.staleTimer = null;
    }
    if (liveState.latestBitmap && typeof liveState.latestBitmap.close === "function") {
      liveState.latestBitmap.close();
      liveState.latestBitmap = null;
    }
    const reason = ev.reason ? ` (${ev.reason})` : "";
    updateLiveConnectionUI("disconnected", `Closed code ${ev.code}${reason}`);
    if (dashboardMode === "live") {
      drawLiveCameraPlaceholder("BRIDGE DISCONNECTED");
      const camBadge = document.getElementById("cam-feed-badge");
      if (camBadge) {
        camBadge.textContent = "DISCONNECTED";
        camBadge.className = "cam-badge blackout";
      }
      const tCam = document.getElementById("t-cam");
      if (tCam) tCam.textContent = "DISCONNECTED";
    }
    if (dashboardMode === "live" && !liveState.manualClose && chkAutoReconnect.checked) {
      liveState.reconnectTimer = setTimeout(() => {
        if (dashboardMode === "live" && !liveState.manualClose) connectLive();
      }, 2000);
    }
  };
}

function disconnectLive(manual = true) {
  liveState.manualClose = manual;
  if (liveState.reconnectTimer) {
    clearTimeout(liveState.reconnectTimer);
    liveState.reconnectTimer = null;
  }
  if (liveState.staleTimer) {
    clearInterval(liveState.staleTimer);
    liveState.staleTimer = null;
  }
  if (liveState.socket) {
    try {
      liveState.socket.close(1000, "Client disconnect");
    } catch (_err) {
      // ignore
    }
    liveState.socket = null;
  }
  updateLiveConnectionUI("disconnected", manual ? "Disconnected by operator" : "Connection closed");
}

function handleLiveBinaryFrame(buf) {
  if (!buf || buf.byteLength < 22) return;
  const view = new DataView(buf);
  // "TRCM" little-endian = 0x4D435254
  if (view.getUint32(0, true) !== 0x4d435254) return;
  const camSeq = view.getUint32(4, true);
  const width = view.getUint16(8, true);
  const height = view.getUint16(10, true);
  const tSim = view.getFloat64(12, true);
  const jpgBytes = buf.slice(20);
  const blob = new Blob([jpgBytes], { type: "image/jpeg" });

  liveState.camJpgRecv += 1;
  liveState.latestCamSeq = camSeq;
  const now = performance.now();
  liveState.camRateTimes.push(now);
  while (liveState.camRateTimes.length > 2 && now - liveState.camRateTimes[0] > 2000) {
    liveState.camRateTimes.shift();
  }
  if (liveState.camRateTimes.length >= 2) {
    const spanS = (liveState.camRateTimes[liveState.camRateTimes.length - 1] - liveState.camRateTimes[0]) / 1000;
    liveState.camFpsMeasured = spanS > 0.05 ? (liveState.camRateTimes.length - 1) / spanS : 0;
  }

  const infoEl = document.getElementById("live-cam-stream-info");
  if (infoEl) {
    infoEl.textContent = `Seq #${camSeq} · ${width}×${height} JPEG (${(jpgBytes.byteLength / 1024).toFixed(1)} KB) @ ${liveState.camFpsMeasured.toFixed(1)} FPS · t=${fmt(tSim, 2, "s")}`;
  }

  createImageBitmap(blob)
    .then((bmp) => {
      if (liveState.latestBitmap && typeof liveState.latestBitmap.close === "function") {
        liveState.latestBitmap.close();
      }
      liveState.latestBitmap = bmp;
      drawLiveCameraFrame();
    })
    .catch(() => {});
}

function handleLiveTextMessage(rawText) {
  let msg;
  try {
    msg = JSON.parse(rawText);
  } catch (_err) {
    return;
  }
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "hello") {
    liveState.hello = msg;
    if (msg.world && typeof msg.world === "object" && dashboardMode === "live") {
      worldData = msg.world;
      document.getElementById("world-dims").textContent = `${worldData.size_x_m}m × ${worldData.size_y_m}m ENU · LIVE trishul_battlefield.wbt`;
    }
    if (dashboardMode === "live") {
      document.getElementById("run-title").textContent = `Live Webots Simulation — ${msg.config?.trajectory_type || "custom"}`;
      document.getElementById("phase-badge").textContent =
        msg.config?.vio_enabled === false ? "LIVE · PHASE 2 VO" : "LIVE · PHASE 3 VIO";
    }
    return;
  }

  if (msg.type === "heartbeat") {
    updateLiveConnectionUI(
      "connected",
      msg.sim_active ? "Stream active" : "Webots paused / awaiting step"
    );
    return;
  }

  if (msg.type !== "telemetry" || !Number.isFinite(msg.t)) return;

  liveState.packetsRecv += 1;
  // Detect simulation reset (R key)
  if (liveState.lastSimT !== null && msg.t + 0.5 < liveState.lastSimT) {
    liveState.frames = [];
  }
  liveState.lastSimT = msg.t;
  liveState.latestTelemetry = msg;
  liveState.latestOverlay = msg.overlay || null;

  const vio = msg.vio;
  const vo = msg.vo;
  const imu = msg.imu;
  const gt = msg.evaluation_gt;
  const blkActive = Boolean(msg.blackout && msg.blackout.active);
  if (blkActive && liveState.latestBitmap) {
    liveState.latestBitmap.close();
    liveState.latestBitmap = null;
  }

  const normalized = {
    t: msg.t,
    gt: gt ? gt.pos_xyz : null,
    gt_rpy: gt ? gt.rpy_deg : null,
    vio: vio ? vio.pos_xyz : null,
    vio_rel_z: vio ? vio.rel_z : null,
    vio_vel: vio ? vio.vel_xyz : null,
    vio_rpy: vio ? vio.rpy_deg : null,
    vo: vo ? vo.xy : vio ? vio.vo_only_xy : null,
    imu: vio ? vio.imu_only_xy : null,
    yaw_deg: vio?.rpy_deg?.[2] ?? vo?.yaw_deg ?? gt?.rpy_deg?.[2] ?? 0,
    std: vio ? vio.std : null,
    sig: vio ? vio.sig_xy : null,
    err_vio: gt ? gt.err_vio_xy : null,
    err_vo: gt ? gt.err_vo_xy : null,
    err_imu: gt ? gt.err_imu_xy : null,
    blk: blkActive,
    cam_avail: vio ? vio.cam_avail : !blkActive,
    vis_upd: vio ? vio.vis_upd : Boolean(vo),
    mode: vio ? vio.mode : vo ? `CAMERA-ONLY VO (${vo.status})` : `${msg.sim?.state || "LIVE"}`,
    rec: vio ? vio.rec : "NORMAL",
    feat: vio ? vio.feat : vo ? vo.feat : 0,
    inl: vio ? vio.inl : vo ? vo.inl : 0,
    conf: vio ? vio.conf : vo ? vo.conf : 0,
    tstat: vio ? vio.tstat : vo ? vo.status : "INIT",
    ms: vio ? vio.ms : vo ? vo.ms : null,
    fps: vio ? vio.fps : vo ? vo.fps : null,
    imu_raw: imu,
  };

  liveState.frames.push(normalized);
  if (liveState.frames.length > MAX_LIVE_FRAMES) {
    liveState.frames.shift();
  }

  const camStats = msg.camera?.stats || {};
  const imuStats = msg.imu_stats || {};
  liveState.runView = {
    id: "live_webots",
    phase: vio ? 3 : 2,
    blackout: msg.blackout?.events || [],
    streams: {
      imu: { nominal_hz: liveState.hello?.config?.imu_nominal_hz ?? 100.0 },
    },
    runtime: {
      camera_measured_wall_hz: camStats.measured_wall_hz,
      imu_measured_wall_hz: imuStats.measured_wall_hz,
    },
    sync_stats: msg.sync || {},
    metrics: {},
    frames: liveState.frames,
  };

  updateLiveConnectionUI("connected", `${msg.sim?.state || "RUNNING"}:${msg.sim?.mode || "LIVE"}`);
  if (dashboardMode === "live") {
    renderLiveState();
  }
}

function renderLivePerformanceMetrics(pkt) {
  const list = document.getElementById("metrics-list");
  if (!list) return;
  const camStats = pkt.camera?.stats || {};
  const imuStats = pkt.imu_stats || {};
  const sync = pkt.sync || {};
  const vio = pkt.vio;
  const vo = pkt.vo;
  const gt = pkt.evaluation_gt;

  const rows = [
    ["Sim Time / Autopilot", `${fmt(pkt.t, 2, "s")} · ${pkt.sim?.mode || "--"}`],
    ["Webots Step FPS / State", `${fmt(pkt.sim?.sim_fps, 1, " Hz")} · ${pkt.sim?.state || "--"}`],
    [
      "Cam Rate (Sim / Wall / JPEG)",
      `${fmt(camStats.measured_sim_hz, 1)} / ${fmt(camStats.measured_wall_hz, 1)} / ${liveState.camFpsMeasured.toFixed(1)} Hz`,
    ],
    ["IMU Rate (Sim / Wall)", `${fmt(imuStats.measured_sim_hz, 1)} / ${fmt(imuStats.measured_wall_hz, 1, " Hz")}`],
    ["VIO / VO Latency", `${fmt(vio?.ms, 2, " ms")} / ${fmt(vo?.ms, 2, " ms")}`],
    ["VIO / VO FPS", `${fmt(vio?.fps, 1)} / ${fmt(vo?.fps, 1, " FPS")}`],
    [
      "Dropped Cam / Delayed",
      `${fmtInt(sync.dropped_camera_frames ?? camStats.dropped_seq_count)} / ${fmtInt(camStats.delayed_sample_count)}`,
    ],
    [
      "Missing IMU / Sync Errors",
      `${fmtInt(sync.missing_imu_gaps)} / ${fmtInt(sync.sync_errors)}`,
    ],
    [
      "Live Error (VIO / VO / IMU)",
      gt ? `${fmt(gt.err_vio_xy, 2)} / ${fmt(gt.err_vo_xy, 2)} / ${fmt(gt.err_imu_xy, 2, " m")}` : "GT Disabled",
    ],
  ];

  list.innerHTML = rows
    .map(([k, v]) => `<div class="metric-row"><span>${escHtml(k)}</span><strong>${escHtml(v)}</strong></div>`)
    .join("");
}

function renderLiveState() {
  const pkt = liveState.latestTelemetry;
  const runView = liveState.runView;
  if (!pkt || !runView || !runView.frames.length) return;

  const frames = runView.frames;
  const idx = frames.length - 1;
  const cur = frames[idx];

  document.getElementById("time-readout").textContent = `${fmt(cur.t, 2, "s")} (LIVE)`;
  document.getElementById("run-subtitle").textContent =
    `${pkt.sim?.state || "RUNNING"}:${pkt.sim?.mode || "--"} · ${pkt.sim?.movement || ""} · ${pkt.sim?.autopilot || ""}`;

  const pill = document.getElementById("mode-pill");
  const modeStr = cur.mode || "LIVE";
  pill.textContent = modeStr;
  pill.className = "mode-pill";
  if (cur.blk) pill.classList.add("blackout");
  else if (modeStr.includes("RECOVERY") || modeStr.includes("RESTORED")) pill.classList.add("recovery");
  else if (modeStr.includes("IMU-ONLY")) pill.classList.add("imu-startup");

  document.getElementById("blackout-banner").classList.toggle("hidden", !cur.blk);
  document.getElementById("comp-summary").textContent = pkt.evaluation_gt
    ? `LIVE t=${fmt(cur.t, 2, "s")} · VIO ${fmt(cur.err_vio, 2, "m")} · VO ${fmt(cur.err_vo, 2, "m")} · IMU ${fmt(cur.err_imu, 2, "m")}`
    : `LIVE t=${fmt(cur.t, 2, "s")} · ${modeStr}`;

  renderCameraPanel(cur);
  renderBlackoutPanel(runView, cur);
  renderImuPanel(runView, cur);
  renderVioPanel(runView, cur);
  renderLivePerformanceMetrics(pkt);
  renderLiveFlightDeck(pkt);
  drawLiveCameraFrame();

  if (viewMode === "3d") {
    drawBattlefield3D(frames, frames, cur);
  } else {
    drawBattlefield2D(trajCanvas, trajCtx, frames, frames, cur, true);
  }
  drawErrorChart(frames, idx, runView.phase);
  drawFeaturesChart(frames, idx);
  drawBattlefield2D(traj2dCanvas, traj2dCtx, frames, frames, cur, false);
}

function drawBattlefield3D(visible, all, cur) {
  const w = trajCanvas.width;
  const h = trajCanvas.height;
  trajCtx.clearRect(0, 0, w, h);

  const primaryPose = cur.gt
    ? [cur.gt[0], cur.gt[1], Number.isFinite(cur.gt[2]) ? cur.gt[2] : 8.0]
    : cur.vio
    ? [cur.vio[0], cur.vio[1], cur.vio.length >= 3 && Number.isFinite(cur.vio[2]) ? cur.vio[2] : 8.0]
    : cur.vo
    ? [cur.vo[0], cur.vo[1], 8.0]
    : null;

  let targetX = 0;
  let targetY = 0;
  if (followDrone && primaryPose) {
    targetX = primaryPose[0];
    targetY = primaryPose[1];
  }

  const cosY = Math.cos(orbitYaw);
  const sinY = Math.sin(orbitYaw);
  const sinP = Math.sin(orbitPitch);
  const cosP = Math.cos(orbitPitch);
  const camDist = 70 / zoomScale;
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
    return [w * 0.5 + rx * k, h * 0.56 - ryTilt * k, rzDepth, k];
  };

  // Terrain grid + tactical arena perimeter + cross roads matching 100m x 100m ENU arena
  const halfSpan = Math.min(50, Math.round((worldData.size_x_m || 100) * 0.5));
  const arenaCorners = [
    project(-halfSpan, -halfSpan, 0),
    project(halfSpan, -halfSpan, 0),
    project(halfSpan, halfSpan, 0),
    project(-halfSpan, halfSpan, 0),
  ];
  if (arenaCorners.every(Boolean)) {
    trajCtx.fillStyle = "rgba(11, 18, 28, 0.72)";
    trajCtx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    trajCtx.lineWidth = 1.5;
    trajCtx.beginPath();
    trajCtx.moveTo(arenaCorners[0][0], arenaCorners[0][1]);
    arenaCorners.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
    trajCtx.closePath();
    trajCtx.fill();
    trajCtx.stroke();
  }

  // Cross-axis asphalt roadways
  const drawRoadStrip = (x0, y0, x1, y1) => {
    const pts = [project(x0, y0, 0.015), project(x1, y0, 0.015), project(x1, y1, 0.015), project(x0, y1, 0.015)];
    if (!pts.every(Boolean)) return;
    trajCtx.fillStyle = "rgba(30, 41, 59, 0.52)";
    trajCtx.beginPath();
    trajCtx.moveTo(pts[0][0], pts[0][1]);
    pts.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
    trajCtx.closePath();
    trajCtx.fill();
  };
  drawRoadStrip(-halfSpan, -2.6, halfSpan, 2.6);
  drawRoadStrip(-2.6, -halfSpan, 2.6, halfSpan);

  trajCtx.lineWidth = 1;
  for (let m = -48; m <= 48; m += 8) {
    trajCtx.strokeStyle = m === 0 ? "rgba(56, 189, 248, 0.32)" : "rgba(36, 50, 71, 0.45)";
    const a1 = project(m, -halfSpan, 0);
    const b1 = project(m, halfSpan, 0);
    if (a1 && b1) {
      trajCtx.beginPath(); trajCtx.moveTo(a1[0], a1[1]); trajCtx.lineTo(b1[0], b1[1]); trajCtx.stroke();
    }
    const a2 = project(-halfSpan, m, 0);
    const b2 = project(halfSpan, m, 0);
    if (a2 && b2) {
      trajCtx.beginPath(); trajCtx.moveTo(a2[0], a2[1]); trajCtx.lineTo(b2[0], b2[1]); trajCtx.stroke();
    }
  }

  // Compass markers around arena
  [
    ["N (+Y)", 0, halfSpan + 3.2],
    ["S (-Y)", 0, -halfSpan - 3.2],
    ["E (+X)", halfSpan + 3.2, 0],
    ["W (-X)", -halfSpan - 3.2, 0],
  ].forEach(([lbl, cx, cy]) => {
    const p = project(cx, cy, 0.2);
    if (!p) return;
    trajCtx.fillStyle = "rgba(148, 163, 184, 0.8)";
    trajCtx.font = "bold 10px monospace";
    trajCtx.textAlign = "center";
    trajCtx.fillText(lbl, p[0], p[1]);
  });
  trajCtx.textAlign = "left";

  // Home Base helipad at (0, 0, 0.04)
  const padPts = [[-4.8, -4.8], [4.8, -4.8], [4.8, 4.8], [-4.8, 4.8]].map(([px, py]) => project(px, py, 0.04));
  if (padPts.every(Boolean)) {
    trajCtx.fillStyle = "rgba(250, 204, 21, 0.16)";
    trajCtx.strokeStyle = "rgba(250, 204, 21, 0.82)";
    trajCtx.lineWidth = 1.6;
    trajCtx.beginPath();
    trajCtx.moveTo(padPts[0][0], padPts[0][1]);
    padPts.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
    trajCtx.closePath();
    trajCtx.fill();
    trajCtx.stroke();
    const hp = project(0, 0, 0.06);
    if (hp) {
      trajCtx.fillStyle = "rgba(250, 204, 21, 0.72)";
      trajCtx.font = "bold 11px monospace";
      trajCtx.textAlign = "center";
      trajCtx.fillText("H", hp[0], hp[1] + 4);
      trajCtx.textAlign = "left";
    }
  }

  // Home beacons from worlds/trishul_battlefield.wbt
  (worldData.home_beacons || []).forEach((b) => {
    const p0 = project(b.x, b.y, 0);
    const p1 = project(b.x, b.y, b.h || 0.3);
    if (p0 && p1) {
      trajCtx.strokeStyle = "#facc15";
      trajCtx.lineWidth = 2.5;
      trajCtx.beginPath(); trajCtx.moveTo(p0[0], p0[1]); trajCtx.lineTo(p1[0], p1[1]); trajCtx.stroke();
      trajCtx.fillStyle = "#fde047";
      trajCtx.beginPath(); trajCtx.arc(p1[0], p1[1], 3.2, 0, Math.PI * 2); trajCtx.fill();
    }
  });

  // Sort buildings + landmarks back-to-front by center depth
  const structures = [];
  (worldData.buildings || []).forEach((b) => {
    const cp = project(b.x, b.y, (b.z_base || 0) + (b.h || 4) * 0.5);
    if (cp) structures.push({ kind: "building", item: b, depth: cp[2] });
  });
  (worldData.landmarks || []).forEach((lm) => {
    const cp = project(lm.x, lm.y, (lm.z_base || 0) + (lm.h || 5) * 0.5);
    if (cp) structures.push({ kind: "landmark", item: lm, depth: cp[2] });
  });
  structures.sort((a, b) => b.depth - a.depth);

  structures.forEach(({ kind, item }) => {
    if (kind === "building") {
      const b = item;
      const hw = b.w * 0.5;
      const hd = b.d * 0.5;
      const yaw = b.yaw || 0;
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const zb = b.z_base || 0;
      const zt = zb + b.h;

      const corners = [
        [-hw, -hd],
        [hw, -hd],
        [hw, hd],
        [-hw, hd],
      ].map(([lx, ly]) => [b.x + lx * cy - ly * sy, b.y + lx * sy + ly * cy]);

      const base = corners.map(([wx, wy]) => project(wx, wy, zb));
      const top = corners.map(([wx, wy]) => project(wx, wy, zt));
      if (!base.every(Boolean) || !top.every(Boolean)) return;

      trajCtx.lineWidth = 1;
      for (let i = 0; i < 4; i++) {
        const n = (i + 1) % 4;
        const shade = i === 0 || i === 1 ? "rgba(30, 41, 59, 0.72)" : "rgba(20, 29, 43, 0.76)";
        trajCtx.fillStyle = shade;
        trajCtx.strokeStyle = "rgba(100, 116, 139, 0.55)";
        trajCtx.beginPath();
        trajCtx.moveTo(base[i][0], base[i][1]);
        trajCtx.lineTo(base[n][0], base[n][1]);
        trajCtx.lineTo(top[n][0], top[n][1]);
        trajCtx.lineTo(top[i][0], top[i][1]);
        trajCtx.closePath();
        trajCtx.fill();
        trajCtx.stroke();
      }
      trajCtx.fillStyle = "rgba(56, 72, 94, 0.85)";
      trajCtx.strokeStyle = "rgba(148, 163, 184, 0.55)";
      trajCtx.beginPath();
      trajCtx.moveTo(top[0][0], top[0][1]);
      top.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
      trajCtx.closePath();
      trajCtx.fill();
      trajCtx.stroke();
    } else {
      const lm = item;
      const segs = 10;
      const zb = lm.z_base || 0;
      const zt = zb + lm.h;
      const r = lm.r || 1.1;
      const base = [];
      const top = [];
      for (let i = 0; i < segs; i++) {
        const ang = (i / segs) * Math.PI * 2;
        const wx = lm.x + r * Math.cos(ang);
        const wy = lm.y + r * Math.sin(ang);
        base.push(project(wx, wy, zb));
        top.push(project(wx, wy, zt));
      }
      if (!base.every(Boolean) || !top.every(Boolean)) return;

      trajCtx.fillStyle = "rgba(217, 119, 6, 0.32)";
      trajCtx.strokeStyle = "rgba(245, 158, 11, 0.65)";
      trajCtx.lineWidth = 1;
      for (let i = 0; i < segs; i++) {
        const n = (i + 1) % segs;
        trajCtx.beginPath();
        trajCtx.moveTo(base[i][0], base[i][1]);
        trajCtx.lineTo(base[n][0], base[n][1]);
        trajCtx.lineTo(top[n][0], top[n][1]);
        trajCtx.lineTo(top[i][0], top[i][1]);
        trajCtx.closePath();
        trajCtx.fill();
        trajCtx.stroke();
      }
      trajCtx.fillStyle = "rgba(245, 158, 11, 0.55)";
      trajCtx.beginPath();
      trajCtx.moveTo(top[0][0], top[0][1]);
      top.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
      trajCtx.closePath();
      trajCtx.fill();
      trajCtx.stroke();
    }
  });

  // Unambiguous Z-coordinate path helper
  const drawPath3D = (getXYZ, color, width, dashed = false) => {
    trajCtx.save();
    trajCtx.strokeStyle = color;
    trajCtx.lineWidth = width;
    if (dashed) trajCtx.setLineDash([6, 5]);
    trajCtx.beginPath();
    let started = false;
    visible.forEach((f) => {
      const xyz = getXYZ(f);
      if (!xyz) return;
      const p = project(xyz[0], xyz[1], xyz[2]);
      if (!p) return;
      if (!started) {
        trajCtx.moveTo(p[0], p[1]);
        started = true;
      } else {
        trajCtx.lineTo(p[0], p[1]);
      }
    });
    trajCtx.stroke();
    trajCtx.restore();
  };

  // GT ground shadow at 0.05m
  drawPath3D((f) => (f.gt ? [f.gt[0], f.gt[1], 0.05] : null), "rgba(59, 130, 246, 0.28)", 1.5);
  // 2D planar IMU-only & VO baselines rendered on the GT flight altitude plane
  drawPath3D((f) => (f.imu ? [f.imu[0], f.imu[1], f.gt ? f.gt[2] : 8.0] : null), "#f97316", 1.8);
  drawPath3D((f) => (f.vo ? [f.vo[0], f.vo[1], f.gt ? f.gt[2] : 8.0] : null), "#06b6d4", 2.0, true);
  // True 3D GT & Fused VIO trajectories using actual Z
  drawPath3D((f) => (f.gt ? [f.gt[0], f.gt[1], f.gt[2] ?? 8.0] : null), "#3b82f6", 2.6);
  drawPath3D(
    (f) => (f.vio ? [f.vio[0], f.vio[1], f.vio.length >= 3 ? f.vio[2] : (f.gt ? f.gt[2] : 8.0)] : null),
    "#22c55e",
    2.8
  );

  // Red blackout markers
  trajCtx.fillStyle = "#ef4444";
  visible.forEach((f) => {
    if (!f.blk) return;
    const pt = f.vio
      ? [f.vio[0], f.vio[1], f.vio.length >= 3 ? f.vio[2] : (f.gt ? f.gt[2] : 8.0)]
      : f.gt
      ? [f.gt[0], f.gt[1], f.gt[2] ?? 8.0]
      : null;
    if (!pt) return;
    const p = project(pt[0], pt[1], pt[2]);
    if (p) {
      trajCtx.beginPath();
      trajCtx.arc(p[0], p[1], 3.0, 0, Math.PI * 2);
      trajCtx.fill();
    }
  });

  // Articulated 3D quadcopter helper (FLU body rotated into ENU world)
  const drawQuadcopter3D = (posXYZ, rpyDeg, rotorPhase, opts) => {
    const [dx, dy, dz] = posXYZ;
    const roll = ((rpyDeg?.[0] || 0) * Math.PI) / 180;
    const pitch = ((rpyDeg?.[1] || 0) * Math.PI) / 180;
    const yaw = ((rpyDeg?.[2] || 0) * Math.PI) / 180;
    const sc = opts.scaleM || 1.9;
    const cr = Math.cos(roll), sr = Math.sin(roll);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);

    // Rz(yaw) * Ry(pitch) * Rx(roll)
    const bodyToWorld = (bx, by, bz) => {
      const lx = bx * sc, ly = by * sc, lz = bz * sc;
      const y1 = ly * cr - lz * sr;
      const z1 = ly * sr + lz * cr;
      const x2 = lx * cp + z1 * sp;
      const z2 = -lx * sp + z1 * cp;
      const wx = x2 * cy - y1 * sy + dx;
      const wy = x2 * sy + y1 * cy + dy;
      return project(wx, wy, z2 + dz);
    };

    const dPos = project(dx, dy, dz);
    if (!dPos) return;

    if (opts.showShadow) {
      const gPos = project(dx, dy, 0.06);
      if (gPos) {
        trajCtx.save();
        trajCtx.strokeStyle = opts.isBlackout ? "rgba(239, 68, 68, 0.55)" : "rgba(56, 189, 248, 0.45)";
        trajCtx.setLineDash([4, 4]);
        trajCtx.lineWidth = 1.3;
        trajCtx.beginPath(); trajCtx.moveTo(dPos[0], dPos[1]); trajCtx.lineTo(gPos[0], gPos[1]); trajCtx.stroke();
        trajCtx.setLineDash([]);
        // Ground beacon ring
        const pulseR = 10 + 3 * Math.sin(performance.now() * 0.006);
        trajCtx.fillStyle = "rgba(15, 23, 42, 0.65)";
        trajCtx.beginPath(); trajCtx.ellipse(gPos[0], gPos[1], 11, 5.5, 0, 0, Math.PI * 2); trajCtx.fill();
        trajCtx.strokeStyle = opts.isBlackout ? "rgba(239, 68, 68, 0.78)" : "rgba(56, 189, 248, 0.75)";
        trajCtx.lineWidth = 1.4;
        trajCtx.beginPath(); trajCtx.ellipse(gPos[0], gPos[1], pulseR, pulseR * 0.5, 0, 0, Math.PI * 2); trajCtx.stroke();
        trajCtx.restore();
      }
    }

    if (opts.showFovCone) {
      const fovHalf = Math.max(2.0, dz * 0.42);
      const localCorners = [
        [fovHalf, -fovHalf],
        [fovHalf, fovHalf],
        [-fovHalf, fovHalf],
        [-fovHalf, -fovHalf],
      ].map(([lx, ly]) => project(dx + lx * cy - ly * sy, dy + lx * sy + ly * cy, 0.05));

      if (localCorners.every(Boolean)) {
        trajCtx.save();
        trajCtx.fillStyle = opts.isBlackout ? "rgba(239, 68, 68, 0.14)" : "rgba(56, 189, 248, 0.11)";
        trajCtx.strokeStyle = opts.isBlackout ? "rgba(239, 68, 68, 0.75)" : "rgba(56, 189, 248, 0.5)";
        trajCtx.lineWidth = 1.3;
        trajCtx.beginPath();
        trajCtx.moveTo(localCorners[0][0], localCorners[0][1]);
        localCorners.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
        trajCtx.closePath();
        trajCtx.fill();
        trajCtx.stroke();
        localCorners.forEach((c) => {
          trajCtx.beginPath(); trajCtx.moveTo(dPos[0], dPos[1]); trajCtx.lineTo(c[0], c[1]); trajCtx.stroke();
        });
        if (opts.isBlackout) {
          trajCtx.beginPath();
          trajCtx.moveTo(localCorners[0][0], localCorners[0][1]); trajCtx.lineTo(localCorners[2][0], localCorners[2][1]);
          trajCtx.moveTo(localCorners[1][0], localCorners[1][1]); trajCtx.lineTo(localCorners[3][0], localCorners[3][1]);
          trajCtx.stroke();
        }
        trajCtx.restore();
      }
    }

    trajCtx.save();
    if (opts.isGhost) trajCtx.globalAlpha = 0.65;

    // Landing skids
    if (!opts.isGhost) {
      trajCtx.strokeStyle = "#64748b";
      trajCtx.lineWidth = 2.0;
      [-0.36, 0.36].forEach((syOff) => {
        const s0 = bodyToWorld(-0.48, syOff, -0.26);
        const s1 = bodyToWorld(0.48, syOff, -0.26);
        const c0 = bodyToWorld(-0.22, syOff * 0.75, 0.0);
        const c1 = bodyToWorld(0.22, syOff * 0.75, 0.0);
        if (s0 && s1) {
          trajCtx.beginPath(); trajCtx.moveTo(s0[0], s0[1]); trajCtx.lineTo(s1[0], s1[1]); trajCtx.stroke();
        }
        if (s0 && c0) {
          trajCtx.beginPath(); trajCtx.moveTo(s0[0], s0[1]); trajCtx.lineTo(c0[0], c0[1]); trajCtx.stroke();
        }
        if (s1 && c1) {
          trajCtx.beginPath(); trajCtx.moveTo(s1[0], s1[1]); trajCtx.lineTo(c1[0], c1[1]); trajCtx.stroke();
        }
      });
    }

    // X-frame arms & spinning rotors
    const rotorOffsets = [
      [0.88, 0.88, true, 1],
      [0.88, -0.88, true, -1],
      [-0.88, 0.88, false, -1],
      [-0.88, -0.88, false, 1],
    ];
    rotorOffsets.forEach(([ax, ay, isFront, spinDir]) => {
      const hub = bodyToWorld(ax * 0.22, ay * 0.22, 0.02);
      const tip = bodyToWorld(ax, ay, 0.12);
      if (!hub || !tip) return;

      trajCtx.strokeStyle = opts.isGhost
        ? "#22c55e"
        : isFront
        ? "#38bdf8"
        : "#cbd5e1";
      trajCtx.lineWidth = opts.isGhost ? 2.0 : 3.4;
      trajCtx.beginPath(); trajCtx.moveTo(hub[0], hub[1]); trajCtx.lineTo(tip[0], tip[1]); trajCtx.stroke();

      // Motor hub
      trajCtx.fillStyle = opts.isGhost ? "#22c55e" : "#e2e8f0";
      trajCtx.beginPath(); trajCtx.arc(tip[0], tip[1], opts.isGhost ? 2.4 : 3.4, 0, Math.PI * 2); trajCtx.fill();

      // Rotor disc + spinning blades
      const edgePt = bodyToWorld(ax + 0.56, ay, 0.14);
      const rPx = edgePt ? Math.max(8, Math.hypot(edgePt[0] - tip[0], edgePt[1] - tip[1])) : 12;
      trajCtx.fillStyle = opts.isGhost
        ? "rgba(34, 197, 94, 0.14)"
        : opts.isBlackout
        ? "rgba(239, 68, 68, 0.16)"
        : isFront
        ? "rgba(56, 189, 248, 0.20)"
        : "rgba(148, 163, 184, 0.16)";
      trajCtx.strokeStyle = opts.isGhost
        ? "#22c55e"
        : opts.isBlackout
        ? "#ef4444"
        : isFront
        ? "#38bdf8"
        : "#94a3b8";
      trajCtx.lineWidth = 1.5;
      trajCtx.beginPath(); trajCtx.ellipse(tip[0], tip[1], rPx, rPx * 0.55, 0, 0, Math.PI * 2); trajCtx.fill(); trajCtx.stroke();

      const ang = rotorPhase * spinDir + (isFront ? 0.4 : 1.9);
      const bx0 = bodyToWorld(ax + 0.52 * Math.cos(ang), ay + 0.52 * Math.sin(ang), 0.14);
      const bx1 = bodyToWorld(ax - 0.52 * Math.cos(ang), ay - 0.52 * Math.sin(ang), 0.14);
      if (bx0 && bx1) {
        trajCtx.strokeStyle = opts.isGhost ? "#86efac" : "#f8fafc";
        trajCtx.lineWidth = 1.8;
        trajCtx.beginPath(); trajCtx.moveTo(bx0[0], bx0[1]); trajCtx.lineTo(bx1[0], bx1[1]); trajCtx.stroke();
      }
    });

    // Fuselage body & top avionics canopy
    const bodyHull = [
      bodyToWorld(0.62, -0.22, 0.04),
      bodyToWorld(0.62, 0.22, 0.04),
      bodyToWorld(-0.56, 0.26, 0.04),
      bodyToWorld(-0.56, -0.26, 0.04),
    ];
    if (bodyHull.every(Boolean)) {
      trajCtx.fillStyle = opts.isGhost ? "rgba(34, 197, 94, 0.28)" : "#1e293b";
      trajCtx.strokeStyle = opts.isGhost ? "#4ade80" : "#94a3b8";
      trajCtx.lineWidth = 1.6;
      trajCtx.beginPath();
      trajCtx.moveTo(bodyHull[0][0], bodyHull[0][1]);
      bodyHull.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
      trajCtx.closePath();
      trajCtx.fill();
      trajCtx.stroke();
    }
    const canopy = [
      bodyToWorld(0.38, -0.14, 0.18),
      bodyToWorld(0.38, 0.14, 0.18),
      bodyToWorld(-0.34, 0.16, 0.18),
      bodyToWorld(-0.34, -0.16, 0.18),
    ];
    if (canopy.every(Boolean)) {
      trajCtx.fillStyle = opts.isGhost ? "rgba(74, 222, 128, 0.45)" : opts.isBlackout ? "#ef4444" : "#38bdf8";
      trajCtx.beginPath();
      trajCtx.moveTo(canopy[0][0], canopy[0][1]);
      canopy.slice(1).forEach((p) => trajCtx.lineTo(p[0], p[1]));
      trajCtx.closePath();
      trajCtx.fill();
    }

    // Forward nose vector + front/rear LEDs
    const nose = bodyToWorld(1.55, 0, 0.08);
    if (nose) {
      trajCtx.strokeStyle = opts.isGhost ? "#4ade80" : "#facc15";
      trajCtx.lineWidth = 2.4;
      trajCtx.beginPath(); trajCtx.moveTo(dPos[0], dPos[1]); trajCtx.lineTo(nose[0], nose[1]); trajCtx.stroke();
      trajCtx.fillStyle = opts.isGhost ? "#4ade80" : "#fde047";
      trajCtx.beginPath(); trajCtx.arc(nose[0], nose[1], 3.2, 0, Math.PI * 2); trajCtx.fill();
    }
    const tailLed = bodyToWorld(-0.62, 0, 0.09);
    if (tailLed && !opts.isGhost) {
      trajCtx.fillStyle = "#ef4444";
      trajCtx.beginPath(); trajCtx.arc(tailLed[0], tailLed[1], 3.0, 0, Math.PI * 2); trajCtx.fill();
    }

    // Floating 3D HUD tag
    if (opts.labelText) {
      trajCtx.font = "bold 11px monospace";
      const tw = trajCtx.measureText(opts.labelText).width;
      const lx = Math.min(w - tw - 16, Math.max(8, dPos[0] + 18));
      const ly = Math.max(24, dPos[1] - 24);
      trajCtx.fillStyle = "rgba(11, 16, 24, 0.86)";
      trajCtx.strokeStyle = opts.isBlackout ? "#ef4444" : "#38bdf8";
      trajCtx.lineWidth = 1.2;
      trajCtx.beginPath();
      trajCtx.rect(lx - 5, ly - 13, tw + 10, 18);
      trajCtx.fill();
      trajCtx.stroke();
      trajCtx.fillStyle = opts.isBlackout ? "#fecaca" : "#e2e8f0";
      trajCtx.fillText(opts.labelText, lx, ly);
    }

    trajCtx.restore();
  };

  const pausedSim = typeof cur.mode === "string" && cur.mode.includes("PAUSED");
  const rotorPhase = pausedSim ? 0.5 : performance.now() * 0.025;

  const estPt = cur.vio
    ? [cur.vio[0], cur.vio[1], cur.vio.length >= 3 && Number.isFinite(cur.vio[2]) ? cur.vio[2] : (primaryPose ? primaryPose[2] : 8.0)]
    : cur.vo
    ? [cur.vo[0], cur.vo[1], primaryPose ? primaryPose[2] : 8.0]
    : null;

  // Draw VIO / VO estimated ghost quadcopter + drift tether when distinct from primary GT drone
  if (cur.gt && estPt) {
    const gPos = project(cur.gt[0], cur.gt[1], Number.isFinite(cur.gt[2]) ? cur.gt[2] : 8.0);
    const ePos = project(estPt[0], estPt[1], estPt[2]);
    if (gPos && ePos) {
      trajCtx.save();
      trajCtx.strokeStyle = cur.blk ? "rgba(239, 68, 68, 0.78)" : "rgba(34, 197, 94, 0.65)";
      trajCtx.setLineDash([3, 3]);
      trajCtx.lineWidth = 1.5;
      trajCtx.beginPath(); trajCtx.moveTo(gPos[0], gPos[1]); trajCtx.lineTo(ePos[0], ePos[1]); trajCtx.stroke();
      trajCtx.restore();
    }
    const ghostRpy = Array.isArray(cur.vio_rpy) ? cur.vio_rpy : [0, 0, cur.yaw_deg || 0];
    drawQuadcopter3D(estPt, ghostRpy, rotorPhase, {
      isGhost: true,
      isBlackout: Boolean(cur.blk),
      scaleM: 1.55,
      showFovCone: false,
      showShadow: false,
      labelText: null,
    });
  }

  // Draw primary 3D quadcopter (GT pose when present, else VIO/VO fallback so drone is ALWAYS visible)
  if (primaryPose) {
    const primaryRpy = Array.isArray(cur.gt_rpy)
      ? cur.gt_rpy
      : Array.isArray(cur.vio_rpy)
      ? cur.vio_rpy
      : [0, 0, cur.yaw_deg || 0];
    const spd = Array.isArray(cur.vio_vel)
      ? Math.hypot(cur.vio_vel[0] || 0, cur.vio_vel[1] || 0)
      : null;
    const altStr = `ALT ${primaryPose[2].toFixed(1)}m`;
    const spdStr = spd !== null ? ` · ${spd.toFixed(1)}m/s` : "";
    const tagMode = cur.blk ? " · BLACKOUT" : (cur.mode && cur.mode.includes("MANUAL")) ? " · MANUAL" : "";
    drawQuadcopter3D(primaryPose, primaryRpy, rotorPhase, {
      isGhost: false,
      isBlackout: Boolean(cur.blk),
      scaleM: 1.95,
      showFovCone: true,
      showShadow: true,
      labelText: `TRISHUL ${altStr}${spdStr}${tagMode}`,
    });
  }
}

function drawBattlefield2D(targetCanvas, targetCtx, visible, all, cur, showStructures) {
  const w = targetCanvas.width;
  const h = targetCanvas.height;
  targetCtx.clearRect(0, 0, w, h);

  const xs = [];
  const ys = [];
  all.forEach((f) => {
    ["gt", "vio", "vo", "imu"].forEach((k) => {
      if (f[k] && Number.isFinite(f[k][0]) && Number.isFinite(f[k][1])) {
        xs.push(f[k][0]);
        ys.push(f[k][1]);
      }
    });
  });

  if (!xs.length) return;

  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = Math.max(maxX - minX, maxY - minY, 12) * 1.18;
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const pad = showStructures ? 64 : 28;
  const scale = Math.min(w - pad, h - pad) / span;
  const toPx = (pt) => [w * 0.5 + (pt[0] - cx) * scale, h * 0.5 - (pt[1] - cy) * scale];

  // Grid
  targetCtx.strokeStyle = "#182233";
  targetCtx.lineWidth = 1;
  for (let m = -48; m <= 48; m += 10) {
    const [gx] = toPx([m, 0]);
    const [, gy] = toPx([0, m]);
    if (gx >= 8 && gx <= w - 8) {
      targetCtx.beginPath(); targetCtx.moveTo(gx, 8); targetCtx.lineTo(gx, h - 8); targetCtx.stroke();
    }
    if (gy >= 8 && gy <= h - 8) {
      targetCtx.beginPath(); targetCtx.moveTo(8, gy); targetCtx.lineTo(w - 8, gy); targetCtx.stroke();
    }
  }

  if (showStructures) {
    (worldData.buildings || []).forEach((b) => {
      const hw = b.w * 0.5;
      const hd = b.d * 0.5;
      const yaw = b.yaw || 0;
      const cyw = Math.cos(yaw);
      const syw = Math.sin(yaw);
      const pts = [
        [-hw, -hd],
        [hw, -hd],
        [hw, hd],
        [-hw, hd],
      ].map(([lx, ly]) => toPx([b.x + lx * cyw - ly * syw, b.y + lx * syw + ly * cyw]));
      targetCtx.fillStyle = "rgba(30, 41, 59, 0.55)";
      targetCtx.strokeStyle = "rgba(100, 116, 139, 0.45)";
      targetCtx.beginPath();
      targetCtx.moveTo(pts[0][0], pts[0][1]);
      pts.slice(1).forEach((p) => targetCtx.lineTo(p[0], p[1]));
      targetCtx.closePath();
      targetCtx.fill();
      targetCtx.stroke();
    });

    (worldData.landmarks || []).forEach((lm) => {
      const [lx, ly] = toPx([lm.x, lm.y]);
      targetCtx.fillStyle = "rgba(245, 158, 11, 0.35)";
      targetCtx.strokeStyle = "rgba(245, 158, 11, 0.7)";
      targetCtx.beginPath();
      targetCtx.arc(lx, ly, Math.max(3, (lm.r || 1.1) * scale), 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.stroke();
    });
  }

  const drawPath = (key, color, width, dashed = false) => {
    targetCtx.save();
    targetCtx.strokeStyle = color;
    targetCtx.lineWidth = width;
    if (dashed) targetCtx.setLineDash([5, 4]);
    targetCtx.beginPath();
    let started = false;
    visible.forEach((f) => {
      if (!f[key]) return;
      const [px, py] = toPx(f[key]);
      if (!started) {
        targetCtx.moveTo(px, py);
        started = true;
      } else {
        targetCtx.lineTo(px, py);
      }
    });
    targetCtx.stroke();
    targetCtx.restore();
  };

  drawPath("imu", "#f97316", 1.7);
  drawPath("vo", "#06b6d4", 1.9, true);
  drawPath("gt", "#3b82f6", 2.5);
  drawPath("vio", "#22c55e", 2.6);

  targetCtx.fillStyle = "#ef4444";
  visible.forEach((f) => {
    if (!f.blk) return;
    const pt = f.vio || f.gt;
    if (!pt) return;
    const [px, py] = toPx(pt);
    targetCtx.beginPath();
    targetCtx.arc(px, py, showStructures ? 3.0 : 2.3, 0, Math.PI * 2);
    targetCtx.fill();
  });

  if (cur.gt) {
    const [gx, gy] = toPx(cur.gt);
    targetCtx.fillStyle = "#3b82f6";
    targetCtx.beginPath();
    targetCtx.arc(gx, gy, showStructures ? 5.2 : 4.2, 0, Math.PI * 2);
    targetCtx.fill();
  }
  const estKey = cur.vio ? "vio" : "vo";
  if (cur[estKey]) {
    const [ex, ey] = toPx(cur[estKey]);
    targetCtx.fillStyle = cur.blk ? "#ef4444" : cur.vio ? "#22c55e" : "#06b6d4";
    targetCtx.beginPath();
    targetCtx.arc(ex, ey, showStructures ? 5.8 : 4.5, 0, Math.PI * 2);
    targetCtx.fill();
  }
}

function drawErrorChart(frames, idx, runPhase = 3) {
  const w = errCanvas.width;
  const h = errCanvas.height;
  errCtx.clearRect(0, 0, w, h);
  if (!frames.length) return;

  const padL = 40;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const maxT = Math.max(frames[frames.length - 1].t, 1);

  const maxErr = Math.max(
    2.0,
    ...frames.map((f) =>
      Math.max(
        Number.isFinite(f.err_vio) ? f.err_vio : 0,
        Number.isFinite(f.err_vo) ? f.err_vo : 0,
        Number.isFinite(f.sig) ? f.sig : 0,
        Number.isFinite(f.err_imu) ? Math.min(f.err_imu, 22) : 0
      )
    )
  );

  const tx = (t) => padL + (t / maxT) * (w - padL - padR);
  const ty = (v) => h - padB - (Math.min(v, maxErr) / maxErr) * (h - padT - padB);

  const blkFrames = frames.filter((f) => f.blk);
  if (blkFrames.length) {
    const x1 = tx(blkFrames[0].t);
    const x2 = tx(blkFrames[blkFrames.length - 1].t);
    errCtx.fillStyle = "rgba(239, 68, 68, 0.16)";
    errCtx.fillRect(x1, padT, Math.max(x2 - x1, 4), h - padT - padB);
  }

  errCtx.strokeStyle = "#1b2638";
  errCtx.fillStyle = "#7c8ea8";
  errCtx.font = "10px monospace";
  [0, 0.5, 1].forEach((frac) => {
    const val = maxErr * frac;
    const y = ty(val);
    errCtx.beginPath(); errCtx.moveTo(padL, y); errCtx.lineTo(w - padR, y); errCtx.stroke();
    errCtx.fillText(`${val.toFixed(1)}m`, 4, y + 3);
  });

  [0, 0.5, 1].forEach((frac) => {
    const tVal = maxT * frac;
    const x = tx(tVal);
    errCtx.fillText(`${tVal.toFixed(1)}s`, Math.min(x, w - 34), h - 6);
  });

  const plotSeries = (getter, color, width, dashed = false) => {
    errCtx.save();
    errCtx.strokeStyle = color;
    errCtx.lineWidth = width;
    if (dashed) errCtx.setLineDash([5, 4]);
    errCtx.beginPath();
    let started = false;
    frames.forEach((f) => {
      const val = getter(f);
      if (!Number.isFinite(val)) return;
      const x = tx(f.t);
      const y = ty(val);
      if (!started) {
        errCtx.moveTo(x, y);
        started = true;
      } else {
        errCtx.lineTo(x, y);
      }
    });
    errCtx.stroke();
    errCtx.restore();
  };

  if (runPhase === 3) {
    plotSeries((f) => f.err_imu, "rgba(249, 115, 22, 0.78)", 1.6);
    plotSeries((f) => f.sig, "#38bdf8", 1.5);
  }
  plotSeries((f) => f.err_vo, "#06b6d4", 1.8, true);
  if (runPhase === 3) {
    plotSeries((f) => f.err_vio, "#22c55e", 2.2);
  }

  const curX = tx(frames[idx].t);
  errCtx.strokeStyle = "#e2e8f0";
  errCtx.lineWidth = 1.4;
  errCtx.beginPath(); errCtx.moveTo(curX, padT); errCtx.lineTo(curX, h - padB); errCtx.stroke();
}

function drawFeaturesChart(frames, idx) {
  const w = featCanvas.width;
  const h = featCanvas.height;
  featCtx.clearRect(0, 0, w, h);
  if (!frames.length) return;

  const padL = 34;
  const padR = 12;
  const padT = 10;
  const padB = 20;
  const maxT = Math.max(frames[frames.length - 1].t, 1);
  const maxCount = Math.max(
    40,
    ...frames.map((f) => Math.max(Number.isFinite(f.feat) ? f.feat : 0, Number.isFinite(f.inl) ? f.inl : 0))
  );

  const tx = (t) => padL + (t / maxT) * (w - padL - padR);
  const ty = (v) => h - padB - (Math.min(v, maxCount) / maxCount) * (h - padT - padB);

  const blkFrames = frames.filter((f) => f.blk);
  if (blkFrames.length) {
    const x1 = tx(blkFrames[0].t);
    const x2 = tx(blkFrames[blkFrames.length - 1].t);
    featCtx.fillStyle = "rgba(239, 68, 68, 0.18)";
    featCtx.fillRect(x1, padT, Math.max(x2 - x1, 4), h - padT - padB);
  }

  featCtx.strokeStyle = "#1b2638";
  featCtx.fillStyle = "#7c8ea8";
  featCtx.font = "10px monospace";
  [0, 0.5, 1].forEach((frac) => {
    const val = Math.round(maxCount * frac);
    const y = ty(val);
    featCtx.beginPath(); featCtx.moveTo(padL, y); featCtx.lineTo(w - padR, y); featCtx.stroke();
    featCtx.fillText(`${val}`, 4, y + 3);
  });

  const plotCount = (getter, color, width) => {
    featCtx.strokeStyle = color;
    featCtx.lineWidth = width;
    featCtx.beginPath();
    let started = false;
    frames.forEach((f) => {
      const val = getter(f);
      if (!Number.isFinite(val)) return;
      const x = tx(f.t);
      const y = ty(val);
      if (!started) {
        featCtx.moveTo(x, y);
        started = true;
      } else {
        featCtx.lineTo(x, y);
      }
    });
    featCtx.stroke();
  };

  plotCount((f) => f.feat, "#38bdf8", 1.7);
  plotCount((f) => f.inl, "#22c55e", 2.0);

  const curX = tx(frames[idx].t);
  featCtx.strokeStyle = "#e2e8f0";
  featCtx.lineWidth = 1.4;
  featCtx.beginPath(); featCtx.moveTo(curX, padT); featCtx.lineTo(curX, h - padB); featCtx.stroke();
}

function tickPlayback(nowMs) {
  if (!playing || !activeRun || !activeRun.frames || !activeRun.frames.length) return;
  const frames = activeRun.frames;
  const speed = Number(speedSelect.value || 1);

  if (lastWallMs === null) {
    lastWallMs = nowMs;
  }
  const rawDtS = Math.max(0, (nowMs - lastWallMs) / 1000);
  lastWallMs = nowMs;

  const dtSim = Math.min(rawDtS, 0.1) * speed;
  simClockS += dtSim;

  const endT = frames[frames.length - 1].t;
  if (frameIdx >= frames.length - 1 && simClockS > endT + 0.15) {
    frameIdx = 0;
    simClockS = frames[0].t;
  } else {
    while (frameIdx + 1 < frames.length && frames[frameIdx + 1].t <= simClockS + 1e-6) {
      frameIdx += 1;
    }
  }

  scrubber.value = frameIdx;
  renderFrame();

  if (playing) {
    rafId = requestAnimationFrame(tickPlayback);
  }
}

function startPlayback() {
  if (!activeRun || !activeRun.frames || !activeRun.frames.length) return;
  if (frameIdx >= activeRun.frames.length - 1) {
    frameIdx = 0;
  }
  simClockS = activeRun.frames[frameIdx].t;
  lastWallMs = null;
  playing = true;
  btnPlay.textContent = "Pause";

  const statusPill = document.getElementById("playback-status");
  statusPill.textContent = "PLAYING";
  statusPill.className = "status-pill playing";

  if (rafId !== null) cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(tickPlayback);
}

function stopPlayback() {
  playing = false;
  btnPlay.textContent = "Play";

  const statusPill = document.getElementById("playback-status");
  if (!statusPill.classList.contains("error")) {
    statusPill.textContent = "PAUSED";
    statusPill.className = "status-pill paused";
  }

  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  lastWallMs = null;
}

btnPlay.onclick = () => (playing ? stopPlayback() : startPlayback());

btnReset.onclick = () => {
  stopPlayback();
  frameIdx = 0;
  if (activeRun && activeRun.frames && activeRun.frames.length) {
    simClockS = activeRun.frames[0].t;
  } else {
    simClockS = 0;
  }
  scrubber.value = 0;
  renderFrame();
};

btnView.onclick = () => {
  viewMode = viewMode === "3d" ? "2d" : "3d";
  btnView.textContent = viewMode === "3d" ? "View: 3D Tactical" : "View: 2D Top-Down";
  document.getElementById("canvas-hint").style.display = viewMode === "3d" ? "block" : "none";
  if (dashboardMode === "live") renderLiveState();
  else renderFrame();
};

btnFollow.onclick = () => {
  followDrone = !followDrone;
  btnFollow.textContent = followDrone ? "Camera: Follow Drone" : "Camera: Free Orbit";
  if (dashboardMode === "live") renderLiveState();
  else renderFrame();
};

if (btnCamReset) {
  btnCamReset.onclick = () => {
    orbitYaw = -0.68;
    orbitPitch = 0.62;
    zoomScale = followDrone ? 1.55 : 1.05;
    if (dashboardMode === "live") renderLiveState();
    else renderFrame();
  };
}

function sendLiveCommand(payload) {
  if (!liveState.socket || liveState.socket.readyState !== WebSocket.OPEN) return false;
  try {
    liveState.socket.send(JSON.stringify(payload));
    return true;
  } catch (_err) {
    return false;
  }
}

function getCombinedStickState() {
  const active = new Set([...liveControl.kbKeys, ...liveControl.btnKeys]);
  const vx = (active.has("fwd") ? 1 : 0) - (active.has("back") ? 1 : 0);
  const vy = (active.has("left") ? 1 : 0) - (active.has("right") ? 1 : 0);
  const vz = (active.has("up") ? 1 : 0) - (active.has("down") ? 1 : 0);
  const yaw = (active.has("yaw_l") ? 1 : 0) - (active.has("yaw_r") ? 1 : 0);
  const boost = active.has("boost");
  const hasMotion = vx !== 0 || vy !== 0 || vz !== 0 || yaw !== 0;
  return { active, vx, vy, vz, yaw, boost, hasMotion };
}

function updateFlightPadUI() {
  const st = getCombinedStickState();
  flightPadButtons.forEach((btn) => {
    const key = btn.getAttribute("data-fcmd");
    btn.classList.toggle("pressed", st.active.has(key));
  });
  if (liveCmdReadout) {
    if (st.hasMotion) {
      liveCmdReadout.textContent = `CMD ACTIVE: vx ${st.vx.toFixed(1)}, vy ${st.vy.toFixed(1)}, vz ${st.vz.toFixed(1)} · yaw ${st.yaw.toFixed(1)}${st.boost ? " · BOOST" : ""}`;
    } else {
      liveCmdReadout.textContent = "CMD: IDLE (0.0, 0.0, 0.0) · Yaw 0.0 · Press W/A/S/D or hold buttons to fly";
    }
  }
}

function flushLiveStickInput() {
  updateFlightPadUI();
  if (dashboardMode !== "live" || !liveState.socket || liveState.socket.readyState !== WebSocket.OPEN) return;
  const st = getCombinedStickState();
  if (st.hasMotion) {
    liveControl.sentZeroOnRelease = false;
    sendLiveCommand({
      type: "cmd",
      cmd: "manual_input",
      vx_norm: st.vx,
      vy_norm: st.vy,
      vz_norm: st.vz,
      yaw_norm: st.yaw,
      boost: st.boost,
    });
  } else if (!liveControl.sentZeroOnRelease) {
    liveControl.sentZeroOnRelease = true;
    sendLiveCommand({
      type: "cmd",
      cmd: "manual_input",
      vx_norm: 0,
      vy_norm: 0,
      vz_norm: 0,
      yaw_norm: 0,
      boost: false,
    });
  }
}

function ensureLiveStickLoop() {
  if (!liveControl.txTimer) {
    liveControl.txTimer = setInterval(flushLiveStickInput, 50);
  }
}

function clearLiveStickInputs() {
  liveControl.kbKeys.clear();
  liveControl.btnKeys.clear();
  flushLiveStickInput();
}

function renderLiveFlightDeck(pkt) {
  if (!liveFlightDeck || dashboardMode !== "live") return;
  const mode = String(pkt.sim?.mode || "").toUpperCase();
  const state = String(pkt.sim?.state || "").toUpperCase();
  const apStr = String(pkt.sim?.autopilot || "").toLowerCase();
  const blkActive = Boolean(pkt.blackout && pkt.blackout.active);

  if (btnLiveManual) {
    btnLiveManual.classList.toggle("primary", mode === "MANUAL");
  }
  if (btnLiveAuto) {
    btnLiveAuto.classList.toggle("primary", mode === "AUTOPILOT");
  }
  if (liveTrajSelect && document.activeElement !== liveTrajSelect) {
    if (apStr.includes("figure_eight")) liveTrajSelect.value = "figure_eight";
    else if (apStr.includes("urban_patrol")) liveTrajSelect.value = "urban_patrol";
  }
  if (btnLivePause) {
    btnLivePause.textContent = state === "PAUSED" ? "Resume" : "Pause";
  }
  if (btnLiveBlackout) {
    btnLiveBlackout.disabled = blkActive;
    btnLiveBlackout.textContent = blkActive ? "A2 Blackout Running..." : "Trigger A2 Blackout (3.0s)";
  }
}

if (btnLiveManual) {
  btnLiveManual.onclick = () => sendLiveCommand({ type: "cmd", cmd: "set_mode", mode: "MANUAL" });
}
if (btnLiveAuto) {
  btnLiveAuto.onclick = () => sendLiveCommand({ type: "cmd", cmd: "set_mode", mode: "AUTOPILOT" });
}
if (liveTrajSelect) {
  liveTrajSelect.onchange = () => {
    sendLiveCommand({ type: "cmd", cmd: "set_trajectory", trajectory: liveTrajSelect.value });
  };
}
if (btnLivePause) {
  btnLivePause.onclick = () => sendLiveCommand({ type: "cmd", cmd: "toggle_pause" });
}
if (btnLiveReset) {
  btnLiveReset.onclick = () => {
    clearLiveStickInputs();
    sendLiveCommand({ type: "cmd", cmd: "reset" });
  };
}
if (btnLiveBlackout) {
  btnLiveBlackout.onclick = () => sendLiveCommand({ type: "cmd", cmd: "trigger_blackout" });
}

flightPadButtons.forEach((btn) => {
  const fcmd = btn.getAttribute("data-fcmd");
  const startHold = (e) => {
    e.preventDefault();
    liveControl.btnKeys.add(fcmd);
    ensureLiveStickLoop();
    flushLiveStickInput();
  };
  const endHold = () => {
    if (liveControl.btnKeys.delete(fcmd)) {
      flushLiveStickInput();
    }
  };
  btn.addEventListener("pointerdown", startHold);
  btn.addEventListener("pointerup", endHold);
  btn.addEventListener("pointercancel", endHold);
  btn.addEventListener("pointerleave", endHold);
});

const KBD_FLIGHT_MAP = {
  KeyW: "fwd",
  KeyS: "back",
  KeyA: "left",
  KeyD: "right",
  KeyQ: "yaw_l",
  KeyE: "yaw_r",
  Space: "up",
  ArrowUp: "up",
  KeyC: "down",
  ArrowDown: "down",
  ShiftLeft: "boost",
  ShiftRight: "boost",
};

function isTypingInField(target) {
  if (!target) return false;
  const tag = String(target.tagName || "").toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const t = String(target.type || "text").toLowerCase();
    return t !== "checkbox" && t !== "button";
  }
  return Boolean(target.isContentEditable);
}

window.addEventListener("keydown", (e) => {
  if (dashboardMode !== "live" || !chkKbdFlight || !chkKbdFlight.checked) return;
  if (isTypingInField(e.target)) return;

  const stick = KBD_FLIGHT_MAP[e.code];
  if (stick) {
    if (e.code === "Space" || e.code === "ArrowUp" || e.code === "ArrowDown") {
      e.preventDefault();
    }
    if (!liveControl.kbKeys.has(stick)) {
      liveControl.kbKeys.add(stick);
      ensureLiveStickLoop();
      flushLiveStickInput();
    }
    return;
  }

  if (e.repeat) return;
  if (e.code === "KeyM") {
    sendLiveCommand({ type: "cmd", cmd: "toggle_mode" });
  } else if (e.code === "KeyB") {
    sendLiveCommand({ type: "cmd", cmd: "trigger_blackout" });
  } else if (e.code === "KeyR") {
    clearLiveStickInputs();
    sendLiveCommand({ type: "cmd", cmd: "reset" });
  } else if (e.code === "KeyP") {
    sendLiveCommand({ type: "cmd", cmd: "toggle_pause" });
  }
});

window.addEventListener("keyup", (e) => {
  const stick = KBD_FLIGHT_MAP[e.code];
  if (stick && liveControl.kbKeys.delete(stick)) {
    flushLiveStickInput();
  }
});

window.addEventListener("blur", clearLiveStickInputs);

btnModeReplay.onclick = () => setDashboardMode("replay");
btnModeLive.onclick = () => setDashboardMode("live");

btnWsConnect.onclick = () => {
  if (liveState.socket && (liveState.socket.readyState === WebSocket.OPEN || liveState.socket.readyState === WebSocket.CONNECTING)) {
    disconnectLive(true);
  } else {
    connectLive();
  }
};

btnWsClear.onclick = () => {
  liveState.frames = [];
  liveState.lastSimT = null;
  liveState.runView = null;
  if (dashboardMode === "live") resetLiveDisplays();
};

if (chkCamOverlay) {
  chkCamOverlay.onchange = () => {
    if (dashboardMode === "live") drawLiveCameraFrame();
  };
}

speedSelect.onchange = () => {
  if (activeRun && activeRun.frames && activeRun.frames[frameIdx]) {
    simClockS = activeRun.frames[frameIdx].t;
  }
  lastWallMs = null;
};

scrubber.oninput = (e) => {
  stopPlayback();
  frameIdx = Math.max(0, Math.min(Number(e.target.value) || 0, (activeRun?.frames?.length || 1) - 1));
  if (activeRun && activeRun.frames && activeRun.frames[frameIdx]) {
    simClockS = activeRun.frames[frameIdx].t;
  }
  renderFrame();
};

trajCanvas.addEventListener("mousedown", (e) => {
  if (viewMode !== "3d") return;
  dragState = { x: e.clientX, y: e.clientY, yaw: orbitYaw, pitch: orbitPitch };
});

window.addEventListener("mousemove", (e) => {
  if (!dragState) return;
  orbitYaw = dragState.yaw + (e.clientX - dragState.x) * 0.008;
  orbitPitch = Math.max(0.15, Math.min(1.4, dragState.pitch + (e.clientY - dragState.y) * 0.006));
  if (dashboardMode === "live") renderLiveState();
  else renderFrame();
});

window.addEventListener("mouseup", () => {
  dragState = null;
});

trajCanvas.addEventListener(
  "wheel",
  (e) => {
    if (viewMode !== "3d") return;
    e.preventDefault();
    zoomScale = Math.max(0.55, Math.min(2.2, zoomScale * (e.deltaY < 0 ? 1.08 : 0.92)));
    if (dashboardMode === "live") renderLiveState();
    else renderFrame();
  },
  { passive: false }
);

init();
