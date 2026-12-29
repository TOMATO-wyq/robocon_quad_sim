(() => {
  "use strict";

  let arenaData = null;
  let liveState = null;
  let rvizInfo = null;
  let sse = null;

  // 2D Canvas Camera state (world meters -> screen pixels)
  const cam2d = {
    cx: 0.0,
    cy: 0.0,
    scale: 68.0, // px per meter
    followDog: true,
    dragging: false,
    lastX: 0,
    lastY: 0,
  };

  let dualVideo = true;
  let sliderDebounce = null;
  const pressedKeys = new Set();

  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 2600) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  window.closeModal = (id) => $(id).classList.add("hidden");

  async function postJson(url, body = {}) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  // =========================================================================
  // Initialization
  // =========================================================================

  const urlParams = new URLSearchParams(window.location.search);
  const snapshotOnly = urlParams.get("snapshot") === "1";
  const focusInitial = urlParams.get("focus") === "1";

  async function init() {
    try {
      if (window.__BOOT_ARENA__ && window.__BOOT_STATE__) {
        arenaData = window.__BOOT_ARENA__;
        liveState = window.__BOOT_STATE__;
      } else {
        const resp = await fetch("/api/arena");
        arenaData = await resp.json();
        const stResp = await fetch("/api/state");
        liveState = await stResp.json();
      }
      rvizInfo = arenaData.rviz || null;
      buildTpMatrix(arenaData.tp_presets || []);
      updateUI(liveState);
      if (focusInitial && liveState && liveState.gt_pose) {
        cam2d.followDog = true;
        $("btnFollowDog").classList.add("active");
        cam2d.scale = 175.0;
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      } else {
        cam2d.followDog = false;
        $("btnFollowDog").classList.remove("active");
        fitArenaView();
      }
      bindEvents();
      drawArena2D();
      drawWaveforms();
      if (!snapshotOnly) {
        initVideoStreams();
        connectSSE();
        requestAnimationFrame(renderLoop);
      } else {
        $("connDot").classList.add("online");
        $("connDot").classList.remove("offline");
      }
    } catch (err) {
      showToast(`初始化失败: ${err.message}`, 5000);
    }
  }

  function connectSSE() {
    if (sse) sse.close();
    sse = new EventSource("/api/stream");
    sse.onopen = () => {
      $("connDot").classList.add("online");
      $("connDot").classList.remove("offline");
    };
    sse.onmessage = (ev) => {
      try {
        liveState = JSON.parse(ev.data);
        updateUI(liveState);
      } catch (_) {}
    };
    sse.onerror = () => {
      $("connDot").classList.remove("online");
      $("connDot").classList.add("offline");
    };
  }

  // =========================================================================
  // Build TP Matrix & Course List
  // =========================================================================

  function buildTpMatrix(presets) {
    const host = $("tpMatrix");
    host.innerHTML = "";
    const groups = new Map();
    for (const p of presets) {
      if (!groups.has(p.group)) groups.set(p.group, { label: p.group_label, items: [] });
      groups.get(p.group).items.push(p);
    }
    for (const [, grp] of groups) {
      const block = document.createElement("div");
      const title = document.createElement("div");
      title.className = "tp-group-title";
      title.textContent = grp.label;
      block.appendChild(title);

      const grid = document.createElement("div");
      grid.className = "tp-btn-grid";
      for (const p of grp.items) {
        const btn = document.createElement("button");
        btn.className = "tp-btn";
        btn.dataset.presetId = p.preset_id;
        btn.textContent = p.label;
        btn.title = `${p.note} (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, z=${p.z.toFixed(3)}, yaw=${p.yaw_deg}°)`;
        btn.addEventListener("click", async () => {
          try {
            const res = await postJson("/api/tp", {
              preset_id: p.preset_id,
              random_perturb: $("chkRandomPerturb").checked,
              auto_switch_mode: $("chkAutoMode").checked,
            });
            const sp = res.spawn;
            const pt = res.perturbation;
            const pTxt = (Math.abs(pt.dx) > 1e-4 || Math.abs(pt.dy) > 1e-4)
              ? ` [扰动 dx=${pt.dx >= 0 ? "+" : ""}${(pt.dx * 100).toFixed(1)}cm, dy=${pt.dy >= 0 ? "+" : ""}${(pt.dy * 100).toFixed(1)}cm, dyaw=${pt.dyaw_deg >= 0 ? "+" : ""}${pt.dyaw_deg.toFixed(1)}°]`
              : "";
            showToast(`TP → ${p.group_label} · ${p.label} (${sp.x.toFixed(2)}, ${sp.y.toFixed(2)})${pTxt}`);
            if (cam2d.followDog) {
              cam2d.cx = sp.x;
              cam2d.cy = sp.y;
            }
          } catch (e) {
            showToast(`TP 失败: ${e.message}`);
          }
        });
        grid.appendChild(btn);
      }
      block.appendChild(grid);
      host.appendChild(block);
    }
  }

  function renderCourseList(stages) {
    const host = $("courseList");
    if (!stages || !stages.length) return;
    if (host.childElementCount !== stages.length) {
      host.innerHTML = "";
      for (const s of stages) {
        const row = document.createElement("div");
        row.className = "course-row";
        row.dataset.index = s.index;

        const left = document.createElement("div");
        left.className = "course-name";
        const dot = document.createElement("span");
        dot.className = `st-dot ${s.status || "pending"}`;
        const lbl = document.createElement("span");
        lbl.textContent = `${s.index + 1}. ${s.label}`;
        left.appendChild(dot);
        left.appendChild(lbl);

        const btn = document.createElement("button");
        btn.className = `course-toggle ${s.action}`;
        btn.textContent = s.action;
        btn.addEventListener("click", async () => {
          const next = (liveState.course_stages || []).map((it) => ({
            index: it.index,
            action: it.index === s.index ? (it.action === "traverse" ? "bypass" : "traverse") : it.action,
          }));
          try {
            await postJson("/api/mode", { mode: "full_course", course_stages: next });
            showToast(`关卡 ${s.label} 已切换为 ${next[s.index].action}`);
          } catch (e) {
            showToast(`更新关卡失败: ${e.message}`);
          }
        });
        row.appendChild(left);
        row.appendChild(btn);
        host.appendChild(row);
      }
    } else {
      for (let i = 0; i < stages.length; i++) {
        const s = stages[i];
        const row = host.children[i];
        const dot = row.querySelector(".st-dot");
        const btn = row.querySelector(".course-toggle");
        dot.className = `st-dot ${s.status || "pending"}`;
        btn.className = `course-toggle ${s.action}`;
        btn.textContent = s.action;
      }
    }
  }

  // =========================================================================
  // Video Streams (MJPEG)
  // =========================================================================

  function setVideoSrc(imgEl, view) {
    if (snapshotOnly) {
      imgEl.src = `/api/snapshot/${view}.jpg?t=${Date.now()}`;
    } else {
      imgEl.src = `/api/video/${view}.mjpeg?t=${Date.now()}`;
    }
  }

  function initVideoStreams() {
    const v1 = $("selViewPrimary").value;
    const v2 = $("selViewSecondary").value;
    setVideoSrc($("imgPrimary"), v1);
    setVideoSrc($("imgSecondary"), v2);
    syncActiveViews();
  }

  function syncActiveViews() {
    const views = [$("selViewPrimary").value];
    if (dualVideo) views.push($("selViewSecondary").value);
    postJson("/api/views", { views }).catch(() => {});
  }

  // =========================================================================
  // Event Bindings
  // =========================================================================

  function bindEvents() {
    // Playback
    $("btnPlayPause").addEventListener("click", () => {
      const act = liveState && liveState.running ? "pause" : "play";
      postJson("/api/control", { action: act }).catch((e) => showToast(e.message));
    });
    $("btnStep").addEventListener("click", () => {
      postJson("/api/control", { action: "step" }).catch((e) => showToast(e.message));
    });
    $("btnReset").addEventListener("click", () => {
      postJson("/api/control", { action: "reset" })
        .then(() => showToast("已在当前起点重置仿真"))
        .catch((e) => showToast(e.message));
    });
    for (const btn of $("speedScaleGroup").querySelectorAll(".seg-btn")) {
      btn.addEventListener("click", () => {
        const sc = parseFloat(btn.dataset.scale);
        postJson("/api/control", { action: "speed", speed_scale: sc }).catch((e) => showToast(e.message));
      });
    }

    // Recording
    $("btnRecord").addEventListener("click", async () => {
      const isRec = liveState && liveState.recording && liveState.recording.active;
      try {
        if (isRec) {
          const res = await postJson("/api/record", { action: "stop" });
          showToast(`MP4 已保存: ${res.path}`, 4500);
        } else {
          const res = await postJson("/api/record", { action: "start" });
          showToast(`开始录屏 → ${res.path}`, 3200);
        }
      } catch (e) {
        showToast(`录屏操作失败: ${e.message}`);
      }
    });

    // Modes
    for (const btn of $("modeButtons").querySelectorAll(".mode-btn")) {
      btn.addEventListener("click", async () => {
        const mode = btn.dataset.mode;
        try {
          await postJson("/api/mode", { mode });
          showToast(`已切换模式: ${btn.textContent}`);
        } catch (e) {
          showToast(`切换模式失败: ${e.message}`);
        }
      });
    }

    // Teleop pad buttons (hold to move, release to stop; Stop button latches zero)
    for (const btn of document.querySelectorAll(".tp-key")) {
      const k = btn.dataset.teleop;
      const sendZero = () => {
        btn.classList.remove("pressed");
        postJson("/api/teleop", { vx: 0, vy: 0, wz: 0 }).catch(() => {});
      };
      const sendDir = (ev) => {
        if (ev) ev.preventDefault();
        if (liveState && liveState.mode !== "manual") {
          postJson("/api/mode", { mode: "manual" }).catch(() => {});
        }
        const p = (liveState && liveState.params) || { vx_max: 0.55, vy_max: 0.30, wz_max: 0.55 };
        const vx = k === "w" ? p.vx_max * 0.75 : k === "s" ? -p.vx_max * 0.55 : 0;
        const vy = k === "a" ? p.vy_max * 0.75 : k === "d" ? -p.vy_max * 0.75 : 0;
        const wz = k === "q" ? p.wz_max * 0.8 : k === "e" ? -p.wz_max * 0.8 : 0;
        if (k !== "stop") btn.classList.add("pressed");
        postJson("/api/teleop", { vx, vy, wz }).catch(() => {});
      };
      if (k === "stop") {
        btn.addEventListener("click", sendDir);
      } else {
        btn.addEventListener("pointerdown", sendDir);
        btn.addEventListener("pointerup", sendZero);
        btn.addEventListener("pointercancel", sendZero);
        btn.addEventListener("pointerleave", (ev) => {
          if (ev.buttons === 1 || btn.classList.contains("pressed")) sendZero();
        });
      }
    }

    // Keyboard WASD/QE/Space/P
    window.addEventListener("keydown", (ev) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
      const key = ev.key.toLowerCase();
      if (key === "p") {
        $("btnPlayPause").click();
        return;
      }
      if (["w", "a", "s", "d", "q", "e", " "].includes(key)) {
        ev.preventDefault();
        if (key === " ") {
          pressedKeys.clear();
          postJson("/api/teleop", { vx: 0, vy: 0, wz: 0 }).catch(() => {});
          return;
        }
        if (!pressedKeys.has(key)) {
          pressedKeys.add(key);
          pushKeyboardTeleop();
        }
      }
    });
    window.addEventListener("keyup", (ev) => {
      const key = ev.key.toLowerCase();
      if (pressedKeys.has(key)) {
        pressedKeys.delete(key);
        pushKeyboardTeleop();
      }
    });

    // Multi-view cameras
    $("selViewPrimary").addEventListener("change", () => {
      setVideoSrc($("imgPrimary"), $("selViewPrimary").value);
      syncActiveViews();
    });
    $("selViewSecondary").addEventListener("change", () => {
      setVideoSrc($("imgSecondary"), $("selViewSecondary").value);
      syncActiveViews();
    });
    $("btnDualToggle").addEventListener("click", () => {
      dualVideo = !dualVideo;
      $("btnDualToggle").classList.toggle("active", dualVideo);
      $("btnDualToggle").textContent = dualVideo ? "双屏" : "单屏";
      $("videoGrid").classList.toggle("dual", dualVideo);
      $("slotSecondary").classList.toggle("hidden", !dualVideo);
      syncActiveViews();
    });

    // Speed Presets & Sliders
    for (const btn of $("speedPresetBtns").querySelectorAll("button")) {
      btn.addEventListener("click", async () => {
        const preset = btn.dataset.preset;
        try {
          await postJson("/api/params", { preset });
          showToast(`已加载速度档位: ${btn.textContent}`);
        } catch (e) {
          showToast(e.message);
        }
      });
    }
    for (const sl of $("slidersBox").querySelectorAll("input[type='range']")) {
      sl.addEventListener("input", () => {
        updateSliderLabel(sl.dataset.key, parseFloat(sl.value));
        clearTimeout(sliderDebounce);
        sliderDebounce = setTimeout(() => {
          const key = sl.dataset.key;
          const val = parseFloat(sl.value);
          const payload = { [key]: val };
          if (key === "ramp_descend_speed") {
            payload.stairs_ascend_speed = val;
            payload.rough_pit_cross_speed = val;
          }
          postJson("/api/params", { params: payload }).catch((e) => showToast(e.message));
        }, 80);
      });
    }

    $("btnResetParams").addEventListener("click", () => {
      postJson("/api/params", { preset: "default" })
        .then(() => showToast("已恢复默认比赛参数"))
        .catch((e) => showToast(e.message));
    });

    $("btnExportYaml").addEventListener("click", async () => {
      try {
        const resp = await fetch("/api/params/yaml");
        const txt = await resp.text();
        $("yamlPreview").textContent = txt;
        $("yamlModal").classList.remove("hidden");
      } catch (e) {
        showToast(e.message);
      }
    });

    $("btnCopyYaml").addEventListener("click", () => {
      navigator.clipboard?.writeText($("yamlPreview").textContent || "");
      showToast("已复制 YAML 到剪贴板");
    });

    // Fault Injection
    $("btnNan1s").addEventListener("click", () => {
      postJson("/api/faults", { action: "nan_1s" }).then(() => showToast("已注入 1.0s 全 NaN 深度盲区"));
    });
    $("btnNanToggle").addEventListener("click", () => {
      postJson("/api/faults", { action: "nan_toggle" });
    });
    $("btnDrop1s").addEventListener("click", () => {
      postJson("/api/faults", { action: "drop_1s" }).then(() => showToast("已注入 1.0s 相机丢帧"));
    });
    $("btnDropToggle").addEventListener("click", () => {
      postJson("/api/faults", { action: "drop_toggle" });
    });
    $("btnInjectOdom").addEventListener("click", () => {
      const dx = parseFloat($("inOdomDx").value) || 0;
      const dy = parseFloat($("inOdomDy").value) || 0;
      const dyaw_deg = parseFloat($("inOdomDyaw").value) || 0;
      postJson("/api/faults", { action: "odom_offset", dx, dy, dyaw_deg })
        .then(() => showToast(`已叠加里程计偏移 (${dx}m, ${dy}m, ${dyaw_deg}°)`));
    });
    $("btnClearFaults").addEventListener("click", () => {
      postJson("/api/faults", { action: "clear_all" }).then(() => showToast("已清除全部注入故障"));
    });

    // RViz2 Modal
    $("btnRvizModal").addEventListener("click", async () => {
      $("rvizModal").classList.remove("hidden");
      try {
        const r = await fetch("/api/rviz/status");
        rvizInfo = await r.json();
        renderRvizModal(rvizInfo);
      } catch (_) {}
    });
    $("btnRvizLaunch").addEventListener("click", async () => {
      try {
        rvizInfo = await postJson("/api/rviz", { action: "launch" });
        renderRvizModal(rvizInfo);
        showToast("已启动 RViz2");
      } catch (e) {
        showToast(`RViz2 启动受限: ${e.message}`, 4000);
      }
    });
    $("btnRvizStop").addEventListener("click", async () => {
      rvizInfo = await postJson("/api/rviz", { action: "stop" });
      renderRvizModal(rvizInfo);
      showToast("已关闭 RViz2");
    });
    $("btnCopyRvizCmd").addEventListener("click", () => {
      navigator.clipboard?.writeText($("rvizCmd1").textContent || "");
      showToast("已复制 RViz2 启动命令");
    });

    // Canvas pan/zoom/follow
    const cv = $("arenaCanvas");
    $("btnFollowDog").addEventListener("click", () => {
      cam2d.followDog = !cam2d.followDog;
      $("btnFollowDog").classList.toggle("active", cam2d.followDog);
    });
    $("btnFocusDog").addEventListener("click", () => {
      cam2d.followDog = true;
      $("btnFollowDog").classList.add("active");
      cam2d.scale = 175.0;
      if (liveState && liveState.gt_pose) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      }
    });
    $("btnFitArena").addEventListener("click", () => {
      cam2d.followDog = false;
      $("btnFollowDog").classList.remove("active");
      fitArenaView();
    });

    cv.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.16 : 1 / 1.16;
      cam2d.scale = Math.max(30, Math.min(450, cam2d.scale * factor));
    }, { passive: false });

    cv.addEventListener("dblclick", () => {
      cam2d.followDog = true;
      $("btnFollowDog").classList.add("active");
      cam2d.scale = 175.0;
      if (liveState && liveState.gt_pose) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      }
      showToast("已聚焦放大至机器狗周围");
    });

    cv.addEventListener("mousedown", (ev) => {
      cam2d.dragging = true;
      cam2d.followDog = false;
      $("btnFollowDog").classList.remove("active");
      cam2d.lastX = ev.clientX;
      cam2d.lastY = ev.clientY;
    });
    window.addEventListener("mouseup", () => { cam2d.dragging = false; });
    cv.addEventListener("mousemove", (ev) => {
      const rect = cv.getBoundingClientRect();
      const sx = ev.clientX - rect.left;
      const sy = ev.clientY - rect.top;
      const wx = cam2d.cx + (sx - rect.width / 2) / cam2d.scale;
      const wy = cam2d.cy - (sy - rect.height / 2) / cam2d.scale;
      $("cursorCoord").textContent = `x=${wx >= 0 ? "+" : ""}${wx.toFixed(2)}m, y=${wy >= 0 ? "+" : ""}${wy.toFixed(2)}m`;
      if (cam2d.dragging) {
        const dx = ev.clientX - cam2d.lastX;
        const dy = ev.clientY - cam2d.lastY;
        cam2d.lastX = ev.clientX;
        cam2d.lastY = ev.clientY;
        cam2d.cx -= dx / cam2d.scale;
        cam2d.cy += dy / cam2d.scale;
      }
    });
  }

  function pushKeyboardTeleop() {
    if (liveState && liveState.mode !== "manual" && pressedKeys.size > 0) {
      postJson("/api/mode", { mode: "manual" }).catch(() => {});
    }
    const p = (liveState && liveState.params) || { vx_max: 0.55, vy_max: 0.30, wz_max: 0.55 };
    let vx = 0, vy = 0, wz = 0;
    if (pressedKeys.has("w")) vx += p.vx_max * 0.78;
    if (pressedKeys.has("s")) vx -= p.vx_max * 0.55;
    if (pressedKeys.has("a")) vy += p.vy_max * 0.78;
    if (pressedKeys.has("d")) vy -= p.vy_max * 0.78;
    if (pressedKeys.has("q")) wz += p.wz_max * 0.80;
    if (pressedKeys.has("e")) wz -= p.wz_max * 0.80;
    postJson("/api/teleop", { vx, vy, wz }).catch(() => {});
  }

  function renderRvizModal(info) {
    if (!info) return;
    $("rvizStatusBox").innerHTML =
      `<div>ROS 2 Humble: <b>${info.ros2_humble_detected ? "已检测到" : "未安装"}</b> | DISPLAY: <b>${info.display || "无头 (Headless)"}</b> | 运行状态: <b>${info.running ? "运行中 PID=" + info.pid : "未启动"}</b></div>` +
      `<div style="margin-top:4px;color:#94a3b8;">${info.note}</div>`;
    $("rvizCmd1").textContent = info.copy_cmd_rviz || "";
    $("rvizCmd2").textContent = info.copy_cmd_ros2_stack || "";
    $("btnRvizLaunch").disabled = !info.can_launch || info.running;
    $("btnRvizStop").disabled = !info.running;
  }

  function updateSliderLabel(key, val) {
    const el = $(`val_${key}`);
    if (!el) return;
    if (key === "brief_flight_max_ticks") el.textContent = `${Math.round(val)} 拍`;
    else if (key === "slalom_heading_max_dev_deg") el.textContent = `${val.toFixed(1)}°`;
    else if (key === "slalom_lateral_offset") el.textContent = `${val.toFixed(2)} m`;
    else if (key === "wz_max") el.textContent = `${val.toFixed(2)} rad/s`;
    else el.textContent = `${val.toFixed(2)} m/s`;
  }

  function fitArenaView() {
    const cv = $("arenaCanvas");
    const rect = cv.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const sx = (rect.width - 36) / 14.4;
    const sy = (rect.height - 36) / 6.4;
    cam2d.scale = Math.max(30, Math.min(sx, sy));
    cam2d.cx = 0.0;
    cam2d.cy = 0.0;
  }

  // =========================================================================
  // UI Telemetry Update
  // =========================================================================

  function updateUI(st) {
    if (!st) return;
    $("simTimeVal").textContent = `t=${(st.sim_time_s || 0).toFixed(2)}s`;
    $("rtfVal").textContent = `RTF ${(st.rtf || 1.0).toFixed(2)}x`;

    // Play/Pause & Speed
    $("btnPlayPause").textContent = st.running ? "❚❚ 暂停" : "▶ 播放";
    for (const b of $("speedScaleGroup").querySelectorAll(".seg-btn")) {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.scale) - (st.speed_scale || 1)) < 0.01);
    }

    // Recording
    const rec = st.recording || {};
    $("btnRecord").classList.toggle("recording", !!rec.active);
    $("btnRecord").textContent = rec.active ? `■ 停止 (${(rec.duration_s || 0).toFixed(1)}s)` : "● 录屏";

    // Mode & FSM badges
    $("modeBadge").textContent = (st.mode || "manual").toUpperCase();
    $("fsmBadge").textContent = st.fsm_state || "MANUAL";
    $("missionBadge").textContent = st.mission_state || "MANUAL";
    const hold = st.hold_reason || "NONE";
    $("holdBadge").textContent = hold;
    $("holdBadge").className = hold === "NONE" ? "tag tag-muted" : "tag tag-rose";
    $("fsmBadge").className =
      ["HOLD", "FAILED"].includes(st.fsm_state) ? "tag tag-rose"
      : ["CROSS", "NEXT", "VERIFY", "MANUAL"].includes(st.fsm_state) ? "tag tag-green"
      : "tag tag-amber";

    // Mode buttons & subpanels
    for (const b of $("modeButtons").querySelectorAll(".mode-btn")) {
      b.classList.toggle("active", b.dataset.mode === st.mode);
    }
    $("manualPanel").classList.toggle("hidden", st.mode !== "manual");
    $("coursePanel").classList.toggle("hidden", st.mode !== "full_course");
    if (st.mode === "full_course") renderCourseList(st.course_stages || []);

    // Active TP highlight
    $("presetBadge").textContent = st.preset_id || "custom";
    for (const b of $("tpMatrix").querySelectorAll(".tp-btn")) {
      b.classList.toggle("active", b.dataset.presetId === st.preset_id);
    }

    // Telemetry KPIs
    const gt = st.gt_pose || {};
    const odom = st.odom_pose || {};
    const cmd = st.cmd || {};
    const drift = st.drift || {};
    const clr = st.clearances || {};

    $("vxVal").textContent = `${(cmd.vx || 0).toFixed(2)} / ${(gt.vx || 0).toFixed(2)} m/s`;
    $("teleopCmdVal").textContent = `vx=${(cmd.vx || 0).toFixed(2)} vy=${(cmd.vy || 0).toFixed(2)} wz=${(cmd.wz || 0).toFixed(2)}`;
    $("rpyVal").textContent = `${(gt.pitch_deg || 0).toFixed(1)}° / ${(gt.roll_deg || 0).toFixed(1)}°`;
    $("odomConfVal").textContent = (odom.confidence ?? 0).toFixed(2);
    const legs = odom.active_stance_legs ?? 0;
    $("stanceCountVal").textContent = `${legs}/4`;
    const probs = odom.stance_prob || [0, 0, 0, 0];
    const dots = $("stanceDots").children;
    for (let i = 0; i < 4; i++) {
      dots[i].classList.toggle("on", (probs[i] || 0) >= 0.45);
    }
    $("driftVal").textContent = `${(drift.d2_cm || 0).toFixed(1)} / ${(drift.d3_cm || 0).toFixed(1)} cm`;
    $("hudDrift").textContent = `${(drift.d2_cm || 0).toFixed(1)} cm (${(drift.dyaw_deg || 0).toFixed(1)}°)`;

    const poleStr = clr.nearest_pole_mm != null && clr.nearest_pole_mm < 5000 ? `${Math.round(clr.nearest_pole_mm)}mm` : ">5m";
    const cliffStr = clr.cliff_edge_mm != null ? `${Math.round(clr.cliff_edge_mm)}mm` : "平地";
    $("clearVal").textContent = `${poleStr} / ${cliffStr}`;
    $("hudPoleClear").textContent = poleStr;
    $("hudPoleClear").style.color = (clr.nearest_pole_mm != null && clr.nearest_pole_mm < 60) ? "#fb7185" : "#34d399";
    $("hudCliffClear").textContent = clr.cliff_edge_mm != null ? `${Math.round(clr.cliff_edge_mm)}mm (${clr.cliff_surface})` : "平地";
    $("hudCliffClear").style.color = (clr.cliff_edge_mm != null && clr.cliff_edge_mm < 50) ? "#fb7185" : "#38bdf8";

    // Abnormal contact alert banner
    const abn = st.abnormal_contacts || [];
    if (abn.length > 0) {
      $("alertBanner").classList.remove("hidden");
      $("alertText").textContent = abn.join("  |  ");
    } else {
      $("alertBanner").classList.add("hidden");
    }

    // Params & sliders (only sync if user isn't dragging that slider)
    const p = st.params || {};
    $("paramPresetBadge").textContent = p.preset_name || "custom";
    for (const b of $("speedPresetBtns").querySelectorAll("button")) {
      b.classList.toggle("active", b.dataset.preset === p.preset_name);
    }
    for (const sl of $("slidersBox").querySelectorAll("input[type='range']")) {
      if (document.activeElement === sl) continue;
      const k = sl.dataset.key;
      if (p[k] !== undefined) {
        sl.value = p[k];
        updateSliderLabel(k, parseFloat(p[k]));
      }
    }

    // Fault badges
    const f = st.faults || {};
    $("btnNanToggle").textContent = `持续 NaN 盲区: ${f.nan_blind_persistent ? "开" : "关"}`;
    $("btnNanToggle").classList.toggle("btn-danger", !!f.nan_blind_persistent);
    $("btnDropToggle").textContent = `持续丢帧: ${f.cam_drop_persistent ? "开" : "关"}`;
    $("btnDropToggle").classList.toggle("btn-danger", !!f.cam_drop_persistent);

    const activeFaults = [];
    if (f.nan_blind_active) activeFaults.push(f.nan_blind_persistent ? "全NaN盲区(持续)" : `全NaN盲区(${f.nan_blind_remaining_s}s)`);
    if (f.cam_drop_active) activeFaults.push(f.cam_drop_persistent ? "相机丢帧(持续)" : `相机丢帧(${f.cam_drop_remaining_s}s)`);
    if (Math.abs(f.odom_offset_dx_m || 0) > 1e-4 || Math.abs(f.odom_offset_dy_m || 0) > 1e-4 || Math.abs(f.odom_offset_dyaw_deg || 0) > 0.05) {
      activeFaults.push(`Odom偏移(${f.odom_offset_dx_m}m, ${f.odom_offset_dy_m}m, ${f.odom_offset_dyaw_deg}°)`);
    }
    $("faultStatusLine").textContent = activeFaults.length ? `激活故障: ${activeFaults.join(" | ")}` : "当前无注入故障";
    $("faultStatusLine").classList.toggle("active", activeFaults.length > 0);
  }

  // =========================================================================
  // 2D Arena Canvas & Waveform Rendering (60fps)
  // =========================================================================

  function renderLoop() {
    drawArena2D();
    drawWaveforms();
    requestAnimationFrame(renderLoop);
  }

  function resizeCanvasToDisplaySize(cv) {
    const dpr = window.devicePixelRatio || 1;
    const rect = cv.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
    }
    return { w: rect.width, h: rect.height, dpr };
  }

  function drawArena2D() {
    const cv = $("arenaCanvas");
    if (!arenaData) return;
    const { w, h, dpr } = resizeCanvasToDisplaySize(cv);
    const ctx = cv.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    // Follow robot smoothly if enabled
    if (cam2d.followDog && liveState && liveState.gt_pose) {
      cam2d.cx += (liveState.gt_pose.x - cam2d.cx) * 0.14;
      cam2d.cy += (liveState.gt_pose.y - cam2d.cy) * 0.14;
    }

    const toX = (wx) => w / 2 + (wx - cam2d.cx) * cam2d.scale;
    const toY = (wy) => h / 2 - (wy - cam2d.cy) * cam2d.scale;
    const toS = (m) => m * cam2d.scale;

    // Background
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, w, h);

    const g = arenaData.geometry;
    const ar = g.arena;

    // Arena floor (14m x 6m)
    ctx.fillStyle = "#162032";
    ctx.fillRect(toX(ar.xmin), toY(ar.ymax), toS(ar.xmax - ar.xmin), toS(ar.ymax - ar.ymin));

    // 1m grid inside arena
    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = Math.ceil(ar.xmin); x <= Math.floor(ar.xmax); x++) {
      ctx.moveTo(toX(x), toY(ar.ymin));
      ctx.lineTo(toX(x), toY(ar.ymax));
    }
    for (let y = Math.ceil(ar.ymin); y <= Math.floor(ar.ymax); y++) {
      ctx.moveTo(toX(ar.xmin), toY(y));
      ctx.lineTo(toX(ar.xmax), toY(y));
    }
    ctx.stroke();

    // Arena outer border
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.strokeRect(toX(ar.xmin), toY(ar.ymax), toS(ar.xmax - ar.xmin), toS(ar.ymax - ar.ymin));

    // Helper: draw rotated box
    function drawBox(x, y, hx, hy, yaw, fill, stroke, lw = 1.2) {
      ctx.save();
      ctx.translate(toX(x), toY(y));
      ctx.rotate(-yaw);
      ctx.fillStyle = fill;
      ctx.fillRect(-toS(hx), -toS(hy), toS(2 * hx), toS(2 * hy));
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw;
        ctx.strokeRect(-toS(hx), -toS(hy), toS(2 * hx), toS(2 * hy));
      }
      ctx.restore();
    }

    // Helper: draw polygon
    function drawPoly(pts, fill, stroke) {
      if (!pts || !pts.length) return;
      ctx.beginPath();
      ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]));
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
    }

    // L-Rough Pit gravel & wood zones + walls
    drawPoly(g.gravel_poly, "rgba(148, 163, 184, 0.28)", "rgba(148,163,184,0.4)");
    drawPoly(g.wood_poly, "rgba(161, 98, 7, 0.30)", "rgba(217,119,6,0.45)");
    for (const pw of g.pit_walls || []) {
      drawBox(pw.x, pw.y, pw.hx, pw.hy, pw.yaw || 0, "#15803d", "#4ade80", 1);
    }

    // Main obstacle boxes (bridge, high wall, stairs, platform_08, platform_09)
    for (const b of g.boxes || []) {
      let fill = "rgba(34, 197, 94, 0.30)";
      let stroke = "#4ade80";
      if (b.name === "platform_04") { fill = "rgba(16, 185, 129, 0.35)"; stroke = "#34d399"; }
      else if (b.name === "high_wall_00") { fill = "rgba(239, 68, 68, 0.45)"; stroke = "#f87171"; }
      else if (b.name.startsWith("platform_0")) { fill = "rgba(20, 184, 166, 0.35)"; stroke = "#2dd4bf"; }
      drawBox(b.x, b.y, b.hx, b.hy, b.yaw || 0, fill, stroke, 1.5);
    }

    // 0.36m Platform gap (hatched danger zone)
    if (g.platform_gap) {
      const pg = g.platform_gap;
      drawBox(pg.x, pg.y, pg.hx, pg.hy, 0, "rgba(244, 63, 94, 0.22)", "#fb7185", 1.2);
    }

    // 20 deg Ramp
    if (g.ramp) {
      const r = g.ramp;
      drawBox(r.x, r.y, r.hx, r.hy, 0, "rgba(56, 189, 248, 0.24)", "#38bdf8", 1.4);
      // Draw descending arrow (+Y)
      ctx.strokeStyle = "#7dd3fc";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(toX(r.x), toY(r.y - 0.30));
      ctx.lineTo(toX(r.x), toY(r.y + 0.30));
      ctx.lineTo(toX(r.x - 0.12), toY(r.y + 0.16));
      ctx.moveTo(toX(r.x), toY(r.y + 0.30));
      ctx.lineTo(toX(r.x + 0.12), toY(r.y + 0.16));
      ctx.stroke();
    }

    // Start Zones 1 & 2 (dashed red)
    for (const sz of g.start_zones || []) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      drawBox(sz.x, sz.y, sz.hx, sz.hy, 0, "rgba(250, 204, 21, 0.14)", "#f87171", 1.5);
      ctx.restore();
    }

    // Stepping stones & platforms
    for (const st of g.stepping_stones || []) {
      drawBox(st.x, st.y, st.hx, st.hy, 0, st.is_platform ? "rgba(34, 197, 94, 0.28)" : "rgba(74, 222, 128, 0.42)", "#4ade80", 1);
    }

    // Tire array (2x4 rings)
    for (const t of g.tires || []) {
      ctx.beginPath();
      ctx.arc(toX(t.x), toY(t.y), toS(t.r_outer), 0, Math.PI * 2);
      ctx.fillStyle = "rgba(30, 41, 59, 0.9)";
      ctx.fill();
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = Math.max(1.5, toS(0.055));
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(toX(t.x), toY(t.y), toS(t.r_inner), 0, Math.PI * 2);
      ctx.fillStyle = "#162032";
      ctx.fill();
    }

    // Limit frame
    if (g.limit_frame) {
      const lf = g.limit_frame;
      ctx.save();
      ctx.setLineDash([4, 3]);
      drawBox(lf.x, lf.y, lf.hx, lf.hy, 0, "rgba(245, 158, 11, 0.14)", "#f59e0b", 1.6);
      ctx.restore();
    }

    // L-piles 3 required circles A/C/B (Φ300mm dashed red)
    for (const c of g.required_circles || []) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(toX(c.x), toY(c.y), toS(c.radius), 0, Math.PI * 2);
      ctx.fillStyle = "rgba(244, 63, 94, 0.10)";
      ctx.fill();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#fda4af";
      ctx.font = "bold 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(c.name, toX(c.x), toY(c.y) + 3);
    }

    // L-piles 6 poles (Φ100mm)
    for (const pl of g.poles || []) {
      ctx.beginPath();
      ctx.arc(toX(pl.x), toY(pl.y), Math.max(2.5, toS(pl.radius)), 0, Math.PI * 2);
      ctx.fillStyle = "#22c55e";
      ctx.fill();
      ctx.strokeStyle = "#bbf7d0";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Clean arena labels
    if (cam2d.scale >= 38) {
      ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "center";
      const labels = [
        [-2.0, 2.55, "独木桥 (3.0×0.4m)"],
        [1.2, 2.55, "高墙 30cm"],
        [4.55, 2.55, "梅花桩 2×3"],
        [-5.70, 2.62, "L 砖木坑"],
        [-6.20, -1.10, "20°斜坡"],
        [-5.04, -2.58, "P08 / 断口 / P09"],
        [-4.32, -1.45, "楼梯"],
        [-2.00, -2.68, "轮胎阵 2×4"],
        [1.00, -2.62, "限高框 29cm"],
        [4.65, -2.55, "L 形 6 桩 (A→C→B)"],
        [0.0, -0.58, "启动区 1"],
        [-6.20, -2.58, "启动区 2"],
      ];
      for (const [lx, ly, txt] of labels) {
        ctx.fillText(txt, toX(lx), toY(ly));
      }
    }

    // =======================================================================
    // Live Robot Overlays
    // =======================================================================
    if (liveState && liveState.gt_pose) {
      const gt = liveState.gt_pose;
      const odom = liveState.odom_pose || gt;
      const faults = liveState.faults || {};

      // Planned path (lime dotted)
      const pathPts = liveState.planned_path || [];
      if (pathPts.length >= 2) {
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#84cc16";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(toX(pathPts[0][0]), toY(pathPts[0][1]));
        for (let i = 1; i < pathPts.length; i++) ctx.lineTo(toX(pathPts[i][0]), toY(pathPts[i][1]));
        ctx.stroke();
        ctx.restore();
      }

      // Trajectories
      if ($("chkShowTraj").checked) {
        const tOdom = liveState.traj_odom || [];
        if (tOdom.length >= 2) {
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = "rgba(251, 191, 36, 0.78)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(toX(tOdom[0][0]), toY(tOdom[0][1]));
          for (let i = 1; i < tOdom.length; i++) ctx.lineTo(toX(tOdom[i][0]), toY(tOdom[i][1]));
          ctx.stroke();
          ctx.restore();
        }
        const tTrue = liveState.traj_true || [];
        if (tTrue.length >= 2) {
          ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(toX(tTrue[0][0]), toY(tTrue[0][1]));
          for (let i = 1; i < tTrue.length; i++) ctx.lineTo(toX(tTrue[i][0]), toY(tTrue[i][1]));
          ctx.stroke();
        }
      }

      // D435i 88.8° FOV wedge
      if ($("chkShowFov").checked) {
        const halfFov = ((g.d435i_fov_deg || 88.8) * Math.PI) / 360.0;
        const range = g.d435i_range_m || 3.5;
        const camX = gt.x + 0.28 * Math.cos(gt.yaw_rad);
        const camY = gt.y + 0.28 * Math.sin(gt.yaw_rad);
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(toX(camX), toY(camY));
        ctx.arc(toX(camX), toY(camY), toS(range), -gt.yaw_rad - halfFov, -gt.yaw_rad + halfFov);
        ctx.closePath();
        if (faults.nan_blind_active || faults.cam_drop_active) {
          ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
          ctx.strokeStyle = "rgba(251, 113, 133, 0.7)";
        } else {
          ctx.fillStyle = "rgba(56, 189, 248, 0.10)";
          ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        }
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      }

      // Odom estimated robot ghost outline (dashed amber)
      drawRobotOutline(ctx, toX, toY, toS, odom.x, odom.y, odom.yaw_rad, true);

      // Drift connector line between True and Odom
      if (Math.hypot(odom.x - gt.x, odom.y - gt.y) > 0.01) {
        ctx.save();
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(toX(gt.x), toY(gt.y));
        ctx.lineTo(toX(odom.x), toY(odom.y));
        ctx.stroke();
        ctx.restore();
      }

      // True robot body + 4 feet + rear-bent shank envelopes!
      drawRobotOutline(ctx, toX, toY, toS, gt.x, gt.y, gt.yaw_rad, false);
      const feet = liveState.feet_map || {};
      const shanks = liveState.shanks_map || {};
      const legs = ["FL", "FR", "RR", "RL"];
      for (const leg of legs) {
        const fxy = feet[leg];
        const sxy = shanks[leg];
        // Rear-bent shank envelope (knee/shank protrusion in XY)
        if (sxy && fxy) {
          ctx.strokeStyle = "rgba(250, 204, 21, 0.85)";
          ctx.lineWidth = Math.max(1.8, toS(0.018));
          ctx.beginPath();
          ctx.moveTo(toX(sxy[0]), toY(sxy[1]));
          ctx.lineTo(toX(fxy[0]), toY(fxy[1]));
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(toX(sxy[0]), toY(sxy[1]), Math.max(2.2, toS(0.022)), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(250, 204, 21, 0.35)";
          ctx.fill();
          ctx.strokeStyle = "#facc15";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        // Foot contact sphere projection
        if (fxy) {
          ctx.beginPath();
          ctx.arc(toX(fxy[0]), toY(fxy[1]), Math.max(2.8, toS(0.024)), 0, Math.PI * 2);
          ctx.fillStyle = "#34d399";
          ctx.fill();
          ctx.strokeStyle = "#064e3b";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }

    ctx.restore();
  }

  function drawRobotOutline(ctx, toX, toY, toS, x, y, yaw, isOdom) {
    ctx.save();
    ctx.translate(toX(x), toY(y));
    ctx.rotate(-yaw);
    // XZ2 chassis envelope: ~0.46m length x 0.28m width
    const hl = 0.23;
    const hw = 0.14;
    if (isOdom) {
      ctx.setLineDash([4, 3]);
      ctx.fillStyle = "rgba(251, 191, 36, 0.14)";
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.6;
    } else {
      ctx.fillStyle = "rgba(56, 189, 248, 0.24)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.0;
    }
    ctx.fillRect(-toS(hl), -toS(hw), toS(2 * hl), toS(2 * hw));
    ctx.strokeRect(-toS(hl), -toS(hw), toS(2 * hl), toS(2 * hw));

    // Nose heading arrow (+X)
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(toS(hl + 0.10), 0);
    ctx.lineTo(toS(hl + 0.02), -toS(0.055));
    ctx.moveTo(toS(hl + 0.10), 0);
    ctx.lineTo(toS(hl + 0.02), toS(0.055));
    ctx.stroke();
    ctx.restore();
  }

  // =========================================================================
  // Lightweight 10s Live Waveforms
  // =========================================================================

  function drawWaveforms() {
    if (!liveState || !liveState.waveforms) return;
    const data = liveState.waveforms;
    drawChart("waveVel", data, [
      { key: "vx_cmd", color: "#38bdf8", dash: [4, 3] },
      { key: "vx_act", color: "#34d399" },
    ], -0.4, 0.9, "m/s");

    drawChart("waveRpy", data, [
      { key: "pitch_deg", color: "#fbbf24" },
      { key: "roll_deg", color: "#c084fc" },
    ], -25, 25, "°");

    drawChart("waveOdom", data, [
      { key: "odom_conf", color: "#38bdf8", scale: 1.0 },
      { key: "stance_legs", color: "#34d399", scale: 0.25 },
      { key: "drift_2d_cm", color: "#fb7185", scale: 0.02 }, // 50cm -> 1.0 full scale
    ], 0, 1.05, "");
  }

  function drawChart(canvasId, samples, series, ymin, ymax, unit) {
    const cv = $(canvasId);
    const { w, h, dpr } = resizeCanvasToDisplaySize(cv);
    const ctx = cv.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, w, h);

    // Horizontal reference grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Zero line if inside range
    if (ymin < 0 && ymax > 0) {
      const zy = h - ((0 - ymin) / (ymax - ymin)) * h;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.30)";
      ctx.beginPath();
      ctx.moveTo(0, zy);
      ctx.lineTo(w, zy);
      ctx.stroke();
    }

    if (samples.length >= 2) {
      const tEnd = samples[samples.length - 1].t;
      const tStart = tEnd - 10.0;
      const padL = 4, padR = 4, padT = 8, padB = 8;
      const pw = w - padL - padR;
      const ph = h - padT - padB;

      for (const s of series) {
        ctx.save();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.6;
        if (s.dash) ctx.setLineDash(s.dash);
        ctx.beginPath();
        let started = false;
        const mul = s.scale ?? 1.0;
        for (const pt of samples) {
          if (pt.t < tStart) continue;
          const x = padL + ((pt.t - tStart) / 10.0) * pw;
          const v = (pt[s.key] ?? 0) * mul;
          const vn = Math.max(0, Math.min(1, (v - ymin) / (ymax - ymin)));
          const y = padT + (1 - vn) * ph;
          if (!started) { ctx.moveTo(x, y); started = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // Y-axis range hint
    ctx.fillStyle = "rgba(148, 163, 184, 0.6)";
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText(`${ymax}${unit}`, 4, 10);
    ctx.fillText(`${ymin}${unit}`, 4, h - 3);
    ctx.restore();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
