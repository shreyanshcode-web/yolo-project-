(() => {
  const PRODUCTION_API_URL = "https://yolo-project-api.onrender.com";
  const LOCAL_API_URL = "http://127.0.0.1:8000";
  const STORAGE_KEY = "yolo_project_api_url";

  const DEFAULT_PRESETS = {
    hallway: {
      frame_width: 640,
      frame_height: 480,
      target: [340, 84],
      detections: [
        { label: "chair", confidence: 0.91, bbox: [180, 210, 315, 420], depth_score: 0.78 },
        { label: "person", confidence: 0.88, bbox: [410, 140, 520, 380], depth_score: 0.62 },
        { label: "potted plant", confidence: 0.79, bbox: [45, 240, 125, 430], depth_score: 0.72 },
      ],
    },
    crossing: {
      frame_width: 640,
      frame_height: 480,
      target: [190, 75],
      detections: [
        { label: "bicycle", confidence: 0.93, bbox: [260, 225, 430, 440], depth_score: 0.84 },
        { label: "person", confidence: 0.85, bbox: [95, 165, 175, 360], depth_score: 0.55 },
        { label: "traffic light", confidence: 0.76, bbox: [520, 40, 585, 185], depth_score: 0.25 },
      ],
    },
    blocked: {
      frame_width: 640,
      frame_height: 480,
      target: [320, 72],
      detections: [
        { label: "couch", confidence: 0.94, bbox: [95, 250, 545, 445], depth_score: 0.91 },
        { label: "backpack", confidence: 0.81, bbox: [265, 185, 365, 265], depth_score: 0.76 },
      ],
    },
  };

  function resolveInitialApiUrl() {
    const queryApi = new URLSearchParams(window.location.search).get("api");
    if (queryApi) return queryApi.replace(/\/+$/, "");
    if (window.PLE_API_URL) return String(window.PLE_API_URL).replace(/\/+$/, "");
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved) return saved.replace(/\/+$/, "");
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1" || host === "") {
      return LOCAL_API_URL;
    }
    return PRODUCTION_API_URL;
  }

  let apiBaseUrl = resolveInitialApiUrl();
  let presets = { ...DEFAULT_PRESETS };
  let state = {
    frame_width: 640,
    frame_height: 480,
    target: [340, 84],
    detections: [...DEFAULT_PRESETS.hallway.detections],
    lastPlan: null,
  };

  const statusPill = document.getElementById("health-status");
  const apiConfigForm = document.getElementById("api-config-form");
  const apiUrlInput = document.getElementById("api-url-input");
  const resetApiBtn = document.getElementById("reset-api-btn");
  const canvas = document.getElementById("scene-canvas");
  const ctx = canvas.getContext("2d");
  const runPlanBtn = document.getElementById("run-plan-btn");
  const clearBoxesBtn = document.getElementById("clear-boxes-btn");
  const addBoxForm = document.getElementById("add-box-form");
  const uploadForm = document.getElementById("upload-form");
  const modelSelect = document.getElementById("model-select");
  const guidanceOutput = document.getElementById("guidance-output");
  const detectionsTbody = document.getElementById("detections-tbody");
  const modelsList = document.getElementById("models-list");

  apiUrlInput.value = apiBaseUrl;

  function drawScene(plan) {
    const w = state.frame_width;
    const h = state.frame_height;
    canvas.width = w;
    canvas.height = h;

    ctx.fillStyle = "#0b1320";
    ctx.fillRect(0, 0, w, h);

    // Subtle spatial grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 40; y < h; y += 40) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const boxes = plan?.detections || state.detections;
    for (const det of boxes) {
      const [x1, y1, x2, y2] = det.bbox;
      const hazard = det.hazard_level || (det.depth_score >= 0.72 ? "critical" : det.depth_score >= 0.45 ? "caution" : "clear");
      const stroke = hazard === "critical" ? "#f87171" : hazard === "caution" ? "#fbbf24" : "#38bdf8";
      const fill = hazard === "critical" ? "rgba(248, 113, 113, 0.2)" : hazard === "caution" ? "rgba(251, 191, 36, 0.16)" : "rgba(56, 189, 248, 0.14)";

      ctx.fillStyle = fill;
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const tag = `${det.label} (${Math.round((det.confidence ?? 0.85) * 100)}%)`;
      ctx.font = "600 13px system-ui, sans-serif";
      const textW = ctx.measureText(tag).width + 12;
      const labelY = Math.max(20, y1);
      ctx.fillStyle = stroke;
      ctx.fillRect(x1, labelY - 20, textW, 20);
      ctx.fillStyle = "#08121e";
      ctx.fillText(tag, x1 + 6, labelY - 6);
    }

    // Draw A* path if available
    if (plan?.path?.length >= 2) {
      ctx.save();
      ctx.strokeStyle = plan.path_blocked ? "#f87171" : "#34d399";
      ctx.lineWidth = 4;
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.moveTo(plan.path[0][0], plan.path[0][1]);
      for (let i = 1; i < plan.path.length; i++) {
        ctx.lineTo(plan.path[i][0], plan.path[i][1]);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Observer origin (bottom center)
    const startPt = plan?.start || [w / 2, h - 14];
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(startPt[0], startPt[1], 8, 0, Math.PI * 2);
    ctx.fill();

    // Target goal
    const goalPt = plan?.target || state.target;
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(goalPt[0], goalPt[1], 8, 0, Math.PI * 2);
    ctx.fill();
  }

  function renderDetectionsTable(plan) {
    detectionsTbody.replaceChildren();
    const list = plan?.detections || state.detections;
    if (!list.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "muted";
      td.textContent = "No obstacles in scene.";
      tr.append(td);
      detectionsTbody.append(tr);
      return;
    }

    list.forEach((det, idx) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = det.label;

      const hazard = det.hazard_level || (det.depth_score >= 0.72 ? "critical" : det.depth_score >= 0.45 ? "caution" : "clear");
      const tdHazard = document.createElement("td");
      tdHazard.textContent = hazard === "critical" ? "⚠ Critical" : hazard === "caution" ? "◆ Caution" : "✓ Clear";

      const tdDepth = document.createElement("td");
      tdDepth.textContent = `${Math.round((det.depth_score ?? 0.5) * 100)}%`;

      const tdAction = document.createElement("td");
      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn btn-secondary btn-small";
      rmBtn.textContent = "Remove";
      rmBtn.addEventListener("click", () => {
        state.detections.splice(idx, 1);
        runPlan();
      });
      tdAction.append(rmBtn);

      tr.append(th, tdHazard, tdDepth, tdAction);
      detectionsTbody.append(tr);
    });
  }

  function renderGuidance(plan) {
    guidanceOutput.replaceChildren();
    const cueClass = plan.navigation_command === "stop"
      ? "cue-stop"
      : plan.navigation_command === "forward"
        ? "cue-ok"
        : "cue-warn";
    const cueIcon = plan.navigation_command === "stop"
      ? "■"
      : plan.navigation_command === "veer-left"
        ? "↖"
        : plan.navigation_command === "veer-right"
          ? "↗"
          : "↑";

    const banner = document.createElement("div");
    banner.className = `cue-banner ${cueClass}`;
    const cmdText = document.createElement("span");
    cmdText.textContent = `${cueIcon} Command: ${plan.navigation_command.toUpperCase()}`;
    const audioText = document.createElement("span");
    audioText.textContent = plan.audio_cue;
    banner.append(cmdText, audioText);

    const kpis = document.createElement("div");
    kpis.className = "kpi-grid";
    const entries = [
      ["Safety Clearance", `${plan.clearance_score}/100`],
      ["Path Distance", `${plan.path_distance_px} px`],
      ["Waypoints", String(plan.waypoints_count)],
      ["Engine Mode", plan.engine_mode],
    ];
    for (const [label, value] of entries) {
      const box = document.createElement("div");
      box.className = "kpi";
      const l = document.createElement("span");
      l.className = "kpi-label";
      l.textContent = label;
      const v = document.createElement("strong");
      v.className = "kpi-value";
      v.textContent = value;
      box.append(l, v);
      kpis.append(box);
    }

    guidanceOutput.append(banner, kpis);
  }

  async function runPlan() {
    drawScene(state.lastPlan);
    renderDetectionsTable(state.lastPlan);
    try {
      const res = await fetch(`${apiBaseUrl}/api/detect/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame_width: state.frame_width,
          frame_height: state.frame_height,
          target: state.target,
          model_name: modelSelect.value || "yolov8n.pt",
          detections: state.detections,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const plan = await res.json();
      state.lastPlan = plan;
      drawScene(plan);
      renderDetectionsTable(plan);
      renderGuidance(plan);
    } catch (err) {
      guidanceOutput.replaceChildren();
      const errBanner = document.createElement("div");
      errBanner.className = "cue-banner cue-stop";
      errBanner.textContent = `✕ Planner request failed: ${err.message}`;
      guidanceOutput.append(errBanner);
    }
  }

  async function loadBackendInfo() {
    statusPill.className = "status-pill status-pending";
    statusPill.textContent = "Checking API…";
    try {
      const res = await fetch(`${apiBaseUrl}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const health = await res.json();
      statusPill.className = "status-pill status-ok";
      statusPill.textContent = `● Connected (${health.available_weights?.length || 0} weights)`;

      const modelsRes = await fetch(`${apiBaseUrl}/api/models`);
      if (modelsRes.ok) {
        const meta = await modelsRes.json();
        if (meta.presets) presets = meta.presets;
        if (Array.isArray(meta.weights) && meta.weights.length) {
          modelSelect.replaceChildren();
          for (const w of meta.weights) {
            const opt = document.createElement("option");
            opt.value = w.name;
            opt.textContent = `${w.name} (${w.size_mb} MB)`;
            modelSelect.append(opt);
          }
        }
        modelsList.replaceChildren();
        for (const w of meta.weights || []) {
          const li = document.createElement("li");
          li.textContent = `${w.name} — ${w.family} (${w.size_mb} MB)`;
          modelsList.append(li);
        }
        for (const m of meta.modules || []) {
          const li = document.createElement("li");
          li.textContent = `${m.file}: ${m.role}`;
          modelsList.append(li);
        }
      }
      await runPlan();
    } catch (err) {
      statusPill.className = "status-pill status-error";
      statusPill.textContent = `✕ Offline (${err.message})`;
      drawScene(null);
      renderDetectionsTable(null);
    }
  }

  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = state.frame_width / rect.width;
    const scaleY = state.frame_height / rect.height;
    state.target = [
      Math.round((e.clientX - rect.left) * scaleX),
      Math.round((e.clientY - rect.top) * scaleY),
    ];
    runPlan();
  });

  document.querySelectorAll("[data-scene]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scene = presets[btn.dataset.scene];
      if (!scene) return;
      state.frame_width = scene.frame_width;
      state.frame_height = scene.frame_height;
      state.target = [...scene.target];
      state.detections = scene.detections.map((d) => ({ ...d, bbox: [...d.bbox] }));
      runPlan();
    });
  });

  runPlanBtn.addEventListener("click", runPlan);

  clearBoxesBtn.addEventListener("click", () => {
    state.detections = [];
    runPlan();
  });

  addBoxForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!addBoxForm.checkValidity()) {
      const first = addBoxForm.querySelector(":invalid");
      if (first) first.focus();
      return;
    }
    const els = addBoxForm.elements;
    state.detections.push({
      label: els.label.value.trim(),
      confidence: 0.9,
      bbox: [Number(els.x1.value), Number(els.y1.value), Number(els.x2.value), Number(els.y2.value)],
      depth_score: Number(els.depth_score.value),
    });
    runPlan();
  });

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("frame-file");
    if (!fileInput.files?.length) return;
    const selectedFile = fileInput.files[0];
    try {
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read file."));
        reader.readAsDataURL(selectedFile);
      });
      const res = await fetch(`${apiBaseUrl}/api/detect/upload`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: selectedFile.name,
          model_name: modelSelect.value || "yolov8n.pt",
          image_base64: dataUrl,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const plan = await res.json();
      state.frame_width = plan.frame.width;
      state.frame_height = plan.frame.height;
      state.target = [...plan.target];
      state.detections = plan.detections.map((d) => ({ ...d }));
      state.lastPlan = plan;
      drawScene(plan);
      renderDetectionsTable(plan);
      renderGuidance(plan);
    } catch (err) {
      guidanceOutput.replaceChildren();
      const errBanner = document.createElement("div");
      errBanner.className = "cue-banner cue-stop";
      errBanner.textContent = `✕ Upload error: ${err.message}`;
      guidanceOutput.append(errBanner);
    }
  });

  apiConfigForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const cleaned = apiUrlInput.value.trim().replace(/\/+$/, "");
    if (!cleaned) return;
    apiBaseUrl = cleaned;
    window.localStorage.setItem(STORAGE_KEY, apiBaseUrl);
    loadBackendInfo();
  });

  resetApiBtn.addEventListener("click", () => {
    window.localStorage.removeItem(STORAGE_KEY);
    apiBaseUrl = resolveInitialApiUrl();
    apiUrlInput.value = apiBaseUrl;
    loadBackendInfo();
  });

  loadBackendInfo();
})();
