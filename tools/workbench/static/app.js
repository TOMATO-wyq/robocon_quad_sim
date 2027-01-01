(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // Constants & Label Maps
  // =========================================================================

  const VIEW_LABELS = {
    third_person: "跟随",
    top_down: "俯视",
    foot_closeup: "足部",
    d435i_rgb: "RGB",
    d435i_depth: "深度",
  };

  const SKILL_LABELS = {
    skill_bridge: "独木桥",
    skill_slalom: "L 形绕桩",
    skill_stairs: "上楼梯",
    skill_ramp: "下斜坡",
    skill_rough_pit: "砖木坑",
  };

  const FSM_LABELS = {
    MANUAL: "手控 MANUAL",
    SEARCH: "搜索 SEARCH",
    ALIGN: "对准 ALIGN",
    CROSS: "通过中 CROSS",
    VERIFY: "验证 VERIFY",
    NEXT: "下一关 NEXT",
    HOLD: "等待 HOLD",
    FAILED: "失败 FAILED",
    COMPLETED: "完成 DONE",
    COMPLETE: "完成 DONE",
    DONE: "完成 DONE",
    IDLE: "空闲 IDLE",
    PRE_SCAN_RELOC: "扫描纠偏",
    STAGE_APPROACH: "对准出发",
    TRAVERSE_SKILL: "闯关通过",
    SLALOM_ALIGN_RELOC: "绕桩纠偏",
    GOTO_DETECT: "接近检测",
    DETECT_AND_RELOC: "检测纠偏",
    BYPASS_ROUTE: "平滑绕行",
    HW_ALIGN: "高墙对准",
    HW_ATTEMPT: "高墙冲刺",
    HW_POST_CROSS: "高墙收稳",
  };

  const SURFACE_LABELS = {
    narrow_bridge: "桥边",
    platform_08: "P08边",
    platform_09: "P09边",
    ramp_10: "坡边",
    platform_03: "台边",
    platform_02: "台边",
  };

  const VIDEO_MODE_LABELS = {
    single: "单画面",
    pip: "画中画",
    dual: "双视角",
  };

  const SPLIT_STORAGE_KEY = "robocon_wb_v2_split_ratio";

  // =========================================================================
  // Runtime State
  // =========================================================================

  const urlParams = new URLSearchParams(window.location.search);
  const snapshotOnly = urlParams.get("snapshot") === "1";
  const fitInitial = urlParams.get("fit") === "1";

  let arenaData = null;
  let liveState = null;
  let pendingState = null;
  let rvizInfo = null;
  let sse = null;
  let sseConnected = false;
  let dataStale = false;

  // Dual-canvas split state (user preferred ratio preserved across narrow clamps)
  let preferredSplit = (() => {
    try {
      const saved = parseFloat(localStorage.getItem(SPLIT_STORAGE_KEY) || "");
      if (Number.isFinite(saved) && saved >= 0.25 && saved <= 0.78) return saved;
    } catch (_) {}
    return 0.58;
  })();

  // Video state (default: single third_person; preferred secondary: d435i_depth)
  let primaryView = "third_person";
  let secondaryView = "d435i_depth";
  let videoMode = "single"; // "single" | "pip" | "dual"
  let pipCorner = "br"; // "tl" | "tr" | "bl" | "br"

  // 2D Map Camera State (default: follow @ 175 px/m)
  const cam2d = {
    cx: 0.0,
    cy: 0.0,
    scale: 175.0,
    mode: "follow", // "follow" | "fit" | "free"
    dragging: false,
    lastX: 0,
    lastY: 0,
    showTraj: true,
    showFov: true,
  };

  // Drawer state (default CLOSED)
  let drawerOpen = false;
  let activeDrawerTab = "tuning"; // "tuning" | "mission" | "diag"
  let drawerTriggerEl = null;

  // Popover & Modal stack
  let activePopoverId = null;
  let popoverTriggerEl = null;
  let activeInfoKind = null;

  // TP Popover state
  let tpRecentIds = []; // max 2
  let tpExpandedGroups = new Set();
  let tpHighlightIdx = -1;
  let tpVisiblePresetIds = [];
  let tpInFlight = false;
  let tpLastAttempt = null;
  let presetById = new Map();

  // Alert state & history (deduplicated)
  let lastAnnouncedAlertKey = "";
  const alertHistory = []; // [{key, text, firstT, lastT, count}]

  // Param tuning per-key merged debounce
  let pendingParamPatch = {};
  let paramFlushTimer = null;
  const dirtyParamKeys = new Set();

  // Teleop state
  const pressedKeys = new Set();
  let teleopActive = false;
  let joyDragging = false;
  let joyPointerId = null;

  // Toast timer
  let toastTimer = null;

  // =========================================================================
  // Helpers
  // =========================================================================

  function formatSigned(val, digits) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    return Number(val).toFixed(digits);
  }

  function formatDurationMMSS(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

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

  function showToast(msg, opts = {}) {
    const { duration = 3200, detail = "", actions = [] } = opts;
    const el = $("toast");
    $("toastText").textContent = msg;

    const actHost = $("toastActions");
    actHost.innerHTML = "";
    const detEl = $("toastDetail");
    detEl.textContent = detail || "";
    detEl.classList.add("is-hidden");

    if (detail) {
      const btnDet = document.createElement("button");
      btnDet.type = "button";
      btnDet.className = "ui-btn ui-btn-sm";
      btnDet.textContent = "详情";
      btnDet.addEventListener("click", () => {
        const hidden = detEl.classList.toggle("is-hidden");
        btnDet.textContent = hidden ? "详情" : "收起";
      });
      actHost.appendChild(btnDet);
    }

    for (const act of actions) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ui-btn ui-btn-sm ui-btn-accent";
      b.textContent = act.label;
      b.addEventListener("click", () => {
        act.onClick();
        el.classList.add("is-hidden");
      });
      actHost.appendChild(b);
    }

    el.classList.remove("is-hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("is-hidden"), duration);
  }

  // =========================================================================
  // Initialization
  // =========================================================================

  async function init() {
    try {
      if (window.__BOOT_ARENA__ && window.__BOOT_STATE__) {
        arenaData = window.__BOOT_ARENA__;
        liveState = window.__BOOT_STATE__;
      } else {
        const [aResp, sResp] = await Promise.all([fetch("/api/arena"), fetch("/api/state")]);
        arenaData = await aResp.json();
        liveState = await sResp.json();
      }
      rvizInfo = arenaData.rviz || null;
      presetById = new Map((arenaData.tp_presets || []).map((p) => [p.preset_id, p]));

      const initPreset = presetById.get(liveState.preset_id);
      if (initPreset) tpExpandedGroups.add(initPreset.group);

      applySplitLayout();
      updateVideoLayoutMode("single", { syncBackend: false });
      bindEvents();
      setupResizeObservers();
      renderRvizSection(rvizInfo);
      renderPolicyPresets(arenaData.policy_presets || [], (liveState && liveState.policy) || arenaData.policy || null);

      if (fitInitial) {
        setMapMode("fit");
      } else if (liveState && liveState.gt_pose) {
        cam2d.mode = "follow";
        cam2d.scale = 175.0;
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
        updateMapModeButtons();
      }

      if (snapshotOnly) {
        sseConnected = true;
        dataStale = false;
        applyState(liveState);
        loadStreamImage($("imgPrimary"), primaryView, $("primaryStatusOverlay"));
        drawArena2D();
        drawWaveformsIfVisible();
      } else {
        applyState(liveState);
        syncVideoStreams();
        connectSSE();
        requestAnimationFrame(renderLoop);
      }
    } catch (err) {
      showToast(`初始化失败: ${err.message}`, { duration: 5000 });
    }
  }

  function connectSSE() {
    if (sse) sse.close();
    sse = new EventSource("/api/stream");
    sse.onopen = () => {
      sseConnected = true;
      dataStale = false;
      updateConnectionVisuals();
      updateAlertSlot(liveState);
    };
    sse.onmessage = (ev) => {
      try {
        sseConnected = true;
        dataStale = false;
        pendingState = JSON.parse(ev.data);
      } catch (_) {}
    };
    sse.onerror = () => {
      sseConnected = false;
      dataStale = true;
      updateConnectionVisuals();
      updateAlertSlot(liveState);
      updateBottomBarStaleness();
      updateCameraOverlays();
    };
  }

  // =========================================================================
  // Dual-Canvas Split & Resize Observers
  // =========================================================================

  function isVerticalSplit() {
    return window.innerWidth < 960;
  }

  function applySplitLayout() {
    const stage = $("dualStage");
    const camPane = $("paneCamera");
    const mapPane = $("paneMap");
    if (!stage || !camPane || !mapPane) return;

    if (isVerticalSplit()) {
      camPane.style.width = "";
      camPane.style.height = `calc(${Math.round(preferredSplit * 100)}% - 4px)`;
      updateCameraPaneWidthClass();
      updateDualVideoOrientation();
      return;
    }

    camPane.style.height = "";
    const totalW = stage.clientWidth;
    if (totalW <= 0) return;
    const usableW = Math.max(100, totalW - 8);
    let camW = Math.round(usableW * preferredSplit);

    // Respect 400px minimum per side when stage width permits, without overwriting preferredSplit
    const minSide = usableW >= 800 ? 400 : Math.floor(usableW * 0.30);
    camW = Math.max(minSide, Math.min(usableW - minSide, camW));

    camPane.style.width = `${camW}px`;
    updateCameraPaneWidthClass();
    updateDualVideoOrientation();

    if (cam2d.mode === "fit") {
      fitArenaView();
    }
  }

  function setPreferredSplit(ratio) {
    preferredSplit = Math.max(0.25, Math.min(0.75, ratio));
    try {
      localStorage.setItem(SPLIT_STORAGE_KEY, preferredSplit.toFixed(3));
    } catch (_) {}
    applySplitLayout();
    drawArena2D();
    updateLayoutMenuActive();
  }

  function updateLayoutMenuActive() {
    for (const item of $("layoutPopover").querySelectorAll("[data-split]")) {
      const r = parseFloat(item.dataset.split);
      item.classList.toggle("active", Math.abs(r - preferredSplit) < 0.02);
    }
  }

  function updateCameraPaneWidthClass() {
    const camPane = $("paneCamera");
    if (camPane) camPane.classList.toggle("is-narrow", camPane.clientWidth < 460);
    const mapPane = $("paneMap");
    if (mapPane) mapPane.classList.toggle("is-narrow", mapPane.clientWidth < 460);
  }

  function updateDualVideoOrientation() {
    if (videoMode !== "dual") return;
    const stage = $("videoStage");
    const w = stage.clientWidth || 1;
    const h = stage.clientHeight || 1;
    // Compare rendered area of two 16:10 (1.6) contain frames in H vs V split
    const srcAspect = 1.6;
    const containArea = (bw, bh) => {
      const s = Math.min(bw / srcAspect, bh);
      return (s * srcAspect) * s;
    };
    const areaH = containArea(w / 2, h);
    const areaV = containArea(w, h / 2);
    stage.classList.toggle("mode-dual-h", areaH >= areaV);
    stage.classList.toggle("mode-dual-v", areaV > areaH);
  }

  function setupResizeObservers() {
    const roStage = new ResizeObserver(() => {
      applySplitLayout();
      if (cam2d.mode === "fit") fitArenaView();
      drawArena2D();
      drawWaveformsIfVisible();
    });
    roStage.observe($("dualStage"));
    roStage.observe($("paneMap"));
    roStage.observe($("paneCamera"));

    window.addEventListener("resize", () => {
      applySplitLayout();
      if (activePopoverId && popoverTriggerEl) {
        positionPopover($(activePopoverId), popoverTriggerEl);
      }
      drawArena2D();
      drawWaveformsIfVisible();
    });
  }

  // =========================================================================
  // Video Streams & Single/PiP/Dual Mode (Strict Secondary Stream Release)
  // =========================================================================

  function loadStreamImage(imgEl, view, overlayEl) {
    if (overlayEl) {
      overlayEl.textContent = "等待图像";
      overlayEl.classList.remove("is-hidden");
    }
    imgEl.onload = () => {
      if (overlayEl) updateCameraOverlays();
    };
    imgEl.onerror = () => {
      if (overlayEl) {
        overlayEl.textContent = "画面已冻结";
        overlayEl.classList.remove("is-hidden");
      }
    };
    if (snapshotOnly) {
      imgEl.src = `/api/snapshot/${view}.jpg?t=${Date.now()}`;
    } else {
      imgEl.src = `/api/video/${view}.mjpeg?t=${Date.now()}`;
    }
  }

  function releaseSecondaryStream() {
    const img2 = $("imgSecondary");
    img2.onload = null;
    img2.onerror = null;
    img2.removeAttribute("src");
    $("secondaryStatusOverlay").classList.add("is-hidden");
  }

  function syncActiveViewsBackend() {
    const views = videoMode === "single" ? [primaryView] : [primaryView, secondaryView];
    postJson("/api/views", { views }).catch(() => {});
  }

  function syncVideoStreams() {
    loadStreamImage($("imgPrimary"), primaryView, $("primaryStatusOverlay"));
    if (videoMode === "single") {
      releaseSecondaryStream();
    } else {
      loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
    }
    syncActiveViewsBackend();
  }

  function setPrimaryView(view) {
    if (!VIEW_LABELS[view]) return;
    primaryView = view;
    for (const b of $("camViewPills").querySelectorAll("[data-view]")) {
      b.classList.toggle("active", b.dataset.view === view);
    }
    $("selViewPrimaryCompact").value = view;
    loadStreamImage($("imgPrimary"), primaryView, $("primaryStatusOverlay"));
    syncActiveViewsBackend();
  }

  function setSecondaryView(view) {
    if (!VIEW_LABELS[view]) return;
    secondaryView = view;
    $("selViewSecondary").value = view;
    if (videoMode !== "single") {
      loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
      syncActiveViewsBackend();
    }
  }

  function swapPrimarySecondary() {
    const tmp = primaryView;
    primaryView = secondaryView;
    secondaryView = tmp;
    for (const b of $("camViewPills").querySelectorAll("[data-view]")) {
      b.classList.toggle("active", b.dataset.view === primaryView);
    }
    $("selViewPrimaryCompact").value = primaryView;
    $("selViewSecondary").value = secondaryView;
    syncVideoStreams();
  }

  function updateVideoLayoutMode(mode, { syncBackend = true } = {}) {
    videoMode = mode;
    const stage = $("videoStage");
    const slot2 = $("slotSecondary");
    stage.classList.remove("mode-single", "mode-pip", "mode-dual-h", "mode-dual-v");

    if (mode === "single") {
      stage.classList.add("mode-single");
      slot2.classList.add("is-hidden");
      releaseSecondaryStream();
    } else if (mode === "pip") {
      stage.classList.add("mode-pip");
      slot2.dataset.corner = pipCorner;
      slot2.classList.remove("is-hidden");
      if (syncBackend) loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
    } else {
      slot2.classList.remove("is-hidden");
      updateDualVideoOrientation();
      if (syncBackend) loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
    }

    $("videoLayoutLabel").textContent = VIDEO_MODE_LABELS[mode] || "单画面";
    for (const item of $("videoLayoutPopover").querySelectorAll("[data-vmode]")) {
      item.classList.toggle("active", item.dataset.vmode === mode);
    }
    if (syncBackend) syncActiveViewsBackend();
  }

  function updateCameraOverlays() {
    const pOv = $("primaryStatusOverlay");
    const sOv = $("secondaryStatusOverlay");
    const img1 = $("imgPrimary");
    const img2 = $("imgSecondary");
    const camDropped = Boolean(liveState && liveState.faults && liveState.faults.cam_drop_active);

    if (dataStale) {
      pOv.textContent = "画面已冻结（已断连）";
      pOv.classList.remove("is-hidden");
    } else if (camDropped && (primaryView === "d435i_rgb" || primaryView === "d435i_depth")) {
      pOv.textContent = "画面已冻结（注入丢帧）";
      pOv.classList.remove("is-hidden");
    } else if (img1.complete && img1.naturalWidth > 0) {
      pOv.classList.add("is-hidden");
    }

    if (videoMode === "single") {
      sOv.classList.add("is-hidden");
    } else if (dataStale) {
      sOv.textContent = "画面已冻结（已断连）";
      sOv.classList.remove("is-hidden");
    } else if (camDropped && (secondaryView === "d435i_rgb" || secondaryView === "d435i_depth")) {
      sOv.textContent = "画面已冻结（注入丢帧）";
      sOv.classList.remove("is-hidden");
    } else if (img2.complete && img2.naturalWidth > 0) {
      sOv.classList.add("is-hidden");
    }
  }

  // =========================================================================
  // Popovers, Modals & Tools Drawer Management
  // =========================================================================

  function positionPopover(popEl, anchorEl, { align = "right", preferAbove = false } = {}) {
    if (!popEl || !anchorEl) return;
    const ar = anchorEl.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    popEl.style.left = "0px";
    popEl.style.top = "0px";
    const pr = popEl.getBoundingClientRect();
    const pw = pr.width || 240;
    const ph = pr.height || 200;

    let left = align === "right" ? ar.right - pw : ar.left;
    left = Math.max(8, Math.min(vw - pw - 8, left));

    let top = preferAbove ? ar.top - ph - 6 : ar.bottom + 6;
    if (preferAbove && top < 8) top = ar.bottom + 6;
    if (!preferAbove && top + ph > vh - 8) top = Math.max(8, ar.top - ph - 6);

    popEl.style.left = `${Math.round(left)}px`;
    popEl.style.top = `${Math.round(top)}px`;
  }

  function closePopover({ restoreFocus = false } = {}) {
    if (!activePopoverId) return;
    const pop = $(activePopoverId);
    if (pop) pop.classList.add("is-hidden");
    const trig = popoverTriggerEl;
    if (trig && trig.hasAttribute("aria-expanded")) {
      trig.setAttribute("aria-expanded", "false");
    }
    activePopoverId = null;
    popoverTriggerEl = null;
    activeInfoKind = null;
    if (restoreFocus && trig) trig.focus();
  }

  function openPopover(popId, triggerEl, opts = {}) {
    if (activePopoverId === popId) {
      closePopover({ restoreFocus: false });
      return false;
    }
    closePopover({ restoreFocus: false });
    const pop = $(popId);
    if (!pop) return false;
    pop.classList.remove("is-hidden");
    activePopoverId = popId;
    popoverTriggerEl = triggerEl || null;
    if (triggerEl && triggerEl.hasAttribute("aria-expanded")) {
      triggerEl.setAttribute("aria-expanded", "true");
    }
    positionPopover(pop, triggerEl, opts);
    return true;
  }

  function openDrawer(tab = null, triggerEl = null) {
    if (tab) setDrawerTab(tab);
    if (triggerEl) drawerTriggerEl = triggerEl;
    drawerOpen = true;
    const dr = $("toolsDrawer");
    dr.classList.remove("is-closed");
    dr.setAttribute("aria-hidden", "false");
    $("btnTools").classList.add("active");
    $("btnTools").setAttribute("aria-expanded", "true");
    applySplitLayout();
    drawArena2D();
    drawWaveformsIfVisible();
  }

  function closeDrawer({ restoreFocus = false } = {}) {
    if (!drawerOpen) return;
    if (joyDragging) stopJoystickAndZero();
    drawerOpen = false;
    const dr = $("toolsDrawer");
    dr.classList.add("is-closed");
    dr.setAttribute("aria-hidden", "true");
    $("btnTools").classList.remove("active");
    $("btnTools").setAttribute("aria-expanded", "false");
    applySplitLayout();
    drawArena2D();
    if (restoreFocus && drawerTriggerEl) drawerTriggerEl.focus();
  }

  function setDrawerTab(tab) {
    activeDrawerTab = tab;
    for (const btn of document.querySelectorAll(".drawer-tab")) {
      const on = btn.dataset.tab === tab;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    }
    $("tabTuning").classList.toggle("active", tab === "tuning");
    $("tabMission").classList.toggle("active", tab === "mission");
    $("tabDiag").classList.toggle("active", tab === "diag");
    if (tab === "diag" && drawerOpen) {
      drawWaveformsIfVisible();
      refreshRvizStatus();
    }
  }

  // =========================================================================
  // Compact TP Popover (§2.3)
  // =========================================================================

  function updateTpOptionIndicator() {
    const anyOn = $("chkRandomPerturb").checked || $("chkAutoMode").checked;
    $("tpOptInd").classList.toggle("is-on", anyOn);
  }

  function openTpPopover() {
    const opened = openPopover("tpPopover", $("btnTp"), { align: "right" });
    if (!opened) return;
    const cur = liveState && presetById.get(liveState.preset_id);
    if (cur) tpExpandedGroups.add(cur.group);
    $("tpErrorBox").classList.add("is-hidden");
    renderTpResults();
    $("tpSearch").focus();
    $("tpSearch").select();
  }

  function renderTpResults() {
    const host = $("tpResults");
    const presets = (arenaData && arenaData.tp_presets) || [];
    const curId = (liveState && liveState.preset_id) || "";
    const curPreset = presetById.get(curId);
    $("tpCurrentLabel").textContent = curPreset ? `${curPreset.group_label} · ${curPreset.label}` : (curId || "自定义");

    const q = ($("tpSearch").value || "").trim().toLowerCase();
    const matchesQuery = (p) => {
      if (!q) return true;
      const hay = `${p.group_label} ${p.label} ${p.preset_id} ${p.note} ${p.group}`.toLowerCase();
      return hay.includes(q);
    };

    host.innerHTML = "";
    tpVisiblePresetIds = [];

    const makeRow = (p, showGroupPrefix) => {
      const idx = tpVisiblePresetIds.length;
      tpVisiblePresetIds.push(p.preset_id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tp-row" + (p.preset_id === curId ? " is-current" : "");
      btn.setAttribute("role", "option");
      btn.dataset.presetId = p.preset_id;
      btn.dataset.rowIdx = String(idx);
      btn.title = `${p.note || p.label} (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, z=${p.z.toFixed(3)}, yaw=${p.yaw_deg}°)`;

      const main = document.createElement("span");
      main.className = "tp-row-main";
      if (showGroupPrefix) {
        const grp = document.createElement("span");
        grp.className = "tp-row-group";
        grp.textContent = p.group_label;
        main.appendChild(grp);
      }
      const lbl = document.createElement("span");
      lbl.className = "tp-row-label";
      lbl.textContent = p.label;
      main.appendChild(lbl);
      btn.appendChild(main);

      if (p.preset_id === curId) {
        const curTag = document.createElement("span");
        curTag.className = "tp-cur-tag";
        curTag.textContent = "当前";
        btn.appendChild(curTag);
      }

      const showInfo = () => {
        $("tpHoverInfo").textContent =
          `${p.preset_id} · (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, z=${p.z.toFixed(3)}) yaw=${p.yaw_deg}° · ${p.note || ""}`;
      };
      btn.addEventListener("mouseenter", showInfo);
      btn.addEventListener("focus", showInfo);
      btn.addEventListener("click", () => executeTp(p.preset_id));
      return btn;
    };

    // 1. Recent (up to 2, only when not searching and history exists)
    if (!q && tpRecentIds.length > 0) {
      const hdr = document.createElement("div");
      hdr.className = "tp-section-hdr";
      hdr.textContent = "最近使用";
      host.appendChild(hdr);
      for (const pid of tpRecentIds.slice(0, 2)) {
        const p = presetById.get(pid);
        if (p) host.appendChild(makeRow(p, true));
      }
    }

    // 2. Grouped presets preserving arenaData.tp_presets order
    const groups = new Map();
    for (const p of presets) {
      if (!matchesQuery(p)) continue;
      if (!groups.has(p.group)) groups.set(p.group, { group: p.group, label: p.group_label, items: [] });
      groups.get(p.group).items.push(p);
    }

    if (groups.size === 0) {
      const empty = document.createElement("div");
      empty.className = "tp-section-hdr";
      empty.textContent = "未找到匹配点位";
      host.appendChild(empty);
      tpHighlightIdx = -1;
      return;
    }

    for (const grp of groups.values()) {
      const expanded = Boolean(q) || tpExpandedGroups.has(grp.group);
      const gbtn = document.createElement("button");
      gbtn.type = "button";
      gbtn.className = "tp-group-btn";
      gbtn.setAttribute("aria-expanded", expanded ? "true" : "false");
      gbtn.innerHTML = `<span>${expanded ? "▾" : "▸"} ${escapeHtml(grp.label)}</span><span class="tabular">(${grp.items.length})</span>`;
      gbtn.addEventListener("click", () => {
        if (tpExpandedGroups.has(grp.group)) tpExpandedGroups.delete(grp.group);
        else tpExpandedGroups.add(grp.group);
        renderTpResults();
      });
      host.appendChild(gbtn);

      if (expanded) {
        for (const p of grp.items) {
          host.appendChild(makeRow(p, false));
        }
      }
    }

    tpHighlightIdx = tpVisiblePresetIds.length > 0 ? 0 : -1;
    applyTpHighlight();
  }

  function applyTpHighlight() {
    const rows = $("tpResults").querySelectorAll(".tp-row");
    rows.forEach((row, i) => {
      const on = i === tpHighlightIdx;
      row.classList.toggle("is-highlighted", on);
      if (on) {
        row.scrollIntoView({ block: "nearest" });
        const p = presetById.get(row.dataset.presetId);
        if (p) {
          $("tpHoverInfo").textContent =
            `${p.preset_id} · (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, z=${p.z.toFixed(3)}) yaw=${p.yaw_deg}° · ${p.note || ""}`;
        }
      }
    });
  }

  async function executeTp(presetId) {
    if (tpInFlight || !presetId) return;
    tpInFlight = true;
    const random_perturb = $("chkRandomPerturb").checked;
    const auto_switch_mode = $("chkAutoMode").checked;
    tpLastAttempt = { preset_id: presetId, random_perturb, auto_switch_mode };
    $("tpErrorBox").classList.add("is-hidden");

    try {
      const res = await postJson("/api/tp", tpLastAttempt);
      tpRecentIds = [presetId, ...tpRecentIds.filter((id) => id !== presetId)].slice(0, 2);
      const p = presetById.get(presetId);
      if (p) tpExpandedGroups.add(p.group);

      const sp = res.spawn || {};
      const pt = res.perturbation || { dx: 0, dy: 0, dyaw_deg: 0 };
      const hasPerturb = Math.abs(pt.dx || 0) > 1e-4 || Math.abs(pt.dy || 0) > 1e-4 || Math.abs(pt.dyaw_deg || 0) > 1e-3;
      const perturbStr = hasPerturb
        ? ` | 扰动 dx=${pt.dx >= 0 ? "+" : ""}${(pt.dx * 100).toFixed(1)}cm, dy=${pt.dy >= 0 ? "+" : ""}${(pt.dy * 100).toFixed(1)}cm, dyaw=${pt.dyaw_deg >= 0 ? "+" : ""}${Number(pt.dyaw_deg).toFixed(1)}°`
        : "";
      const detail = `落点 (${Number(sp.x).toFixed(3)}, ${Number(sp.y).toFixed(3)}, z=${Number(sp.z).toFixed(3)}) yaw=${Number(sp.yaw_deg).toFixed(1)}°${perturbStr}`;

      closePopover({ restoreFocus: true });

      const actions = [];
      if (cam2d.mode === "follow" && Number.isFinite(sp.x) && Number.isFinite(sp.y)) {
        cam2d.cx = sp.x;
        cam2d.cy = sp.y;
      } else if (cam2d.mode === "free" && Number.isFinite(sp.x) && Number.isFinite(sp.y)) {
        if (!isWorldPointVisible(sp.x, sp.y)) {
          actions.push({
            label: "定位",
            onClick: () => {
              cam2d.cx = sp.x;
              cam2d.cy = sp.y;
              drawArena2D();
            },
          });
        }
      }

      const shortName = p ? `${p.group_label} · ${p.label}` : presetId;
      showToast(`已到 ${shortName}`, { detail, actions, duration: 4000 });
    } catch (err) {
      $("tpErrorText").textContent = `TP 失败：${err.message}`;
      $("tpErrorBox").classList.remove("is-hidden");
    } finally {
      tpInFlight = false;
    }
  }

  // =========================================================================
  // Alert Slot & Popover (§3.2, §3.3 — Zero Layout Shift)
  // =========================================================================

  function collectActiveInjections(f) {
    const list = [];
    if (!f) return list;
    if (f.nan_blind_active) {
      list.push(f.nan_blind_persistent ? "全NaN盲区(持续)" : `全NaN盲区(${f.nan_blind_remaining_s}s)`);
    }
    if (f.cam_drop_active) {
      list.push(f.cam_drop_persistent ? "相机丢帧(持续)" : `相机丢帧(${f.cam_drop_remaining_s}s)`);
    }
    if (Math.abs(f.odom_offset_dx_m || 0) > 1e-4 || Math.abs(f.odom_offset_dy_m || 0) > 1e-4 || Math.abs(f.odom_offset_dyaw_deg || 0) > 0.05) {
      list.push(`Odom偏移(${f.odom_offset_dx_m}m, ${f.odom_offset_dy_m}m, ${f.odom_offset_dyaw_deg}°)`);
    }
    if (f.d435i_noise_active && f.d435i_noise_preset && f.d435i_noise_preset !== "ideal") {
      list.push(`D435i噪声(${f.d435i_noise_preset}, seed=${f.d435i_noise_seed ?? 202705})`);
    }
    return list;
  }

  function recordAlertHistory(events, simT) {
    if (!events || !events.length) return;
    for (const ev of events) {
      const existing = alertHistory.find((h) => h.key === ev);
      if (existing) {
        existing.lastT = simT;
        existing.count += 1;
      } else {
        alertHistory.unshift({ key: ev, text: ev, firstT: simT, lastT: simT, count: 1 });
        if (alertHistory.length > 16) alertHistory.pop();
      }
    }
  }

  function updateAlertSlot(st) {
    const slot = $("alertBanner");
    const dot = $("alertDot");
    const sumEl = $("alertSummary");
    const injChip = $("alertInjectBadge");
    const cntChip = $("alertCountBadge");

    const faults = (st && st.faults) || {};
    const injections = collectActiveInjections(faults);
    const abn = (st && st.abnormal_contacts) || [];
    const hold = (st && st.hold_reason) || "NONE";
    const fsm = (st && st.fsm_state) || "MANUAL";
    const isFailed = fsm === "FAILED" || (st && st.mission_state === "FAILED");
    const isHold = hold !== "NONE" || fsm === "HOLD" || (st && (st.mission_state === "SAFETY_HOLD" || st.mission_state === "CAPABILITY_HOLD"));

    if (abn.length > 0) recordAlertHistory(abn, st ? st.sim_time_s || 0 : 0);

    // Priority: Disconnected > FAILED/HOLD > Abnormal Contact > Active Injection > Normal
    let level = "level-ok";
    let dotCls = "status-dot dot-ok";
    let summary = "正常";
    let extraCount = 0;

    if (!sseConnected || dataStale) {
      level = "level-danger";
      dotCls = "status-dot dot-danger";
      summary = "断连 · 数据已冻结";
      if (isFailed || isHold) extraCount += 1;
      extraCount += abn.length;
    } else if (isFailed) {
      level = "level-danger";
      dotCls = "status-dot dot-danger";
      summary = hold !== "NONE" ? `FAILED · ${hold}` : "FAILED · 任务失败";
      extraCount += abn.length;
    } else if (isHold) {
      level = "level-warn";
      dotCls = "status-dot dot-warn";
      summary = hold !== "NONE" ? `HOLD · ${hold}` : "HOLD · 安全停机";
      extraCount += abn.length;
    } else if (abn.length > 0) {
      level = "level-danger";
      dotCls = "status-dot dot-danger";
      summary = `异常接触 · ${abn[0]}`;
      extraCount = Math.max(0, abn.length - 1);
    } else if (injections.length > 0) {
      level = "level-inject";
      dotCls = "status-dot dot-accent";
      summary = `测试注入 · ${injections[0]}`;
    }

    slot.className = `alert-slot ${level}`;
    dot.className = dotCls;
    if (sumEl.textContent !== summary) sumEl.textContent = summary;

    // Independent injection badge stays visible whenever any fault injection is active
    if (injections.length > 0) {
      const txt = `注入 ${injections.length}`;
      if (injChip.textContent !== txt) injChip.textContent = txt;
      injChip.classList.remove("is-empty");
    } else {
      injChip.classList.add("is-empty");
    }

    if (extraCount > 0) {
      const ctxt = `+${extraCount}`;
      if (cntChip.textContent !== ctxt) cntChip.textContent = ctxt;
      cntChip.classList.remove("is-empty");
    } else {
      cntChip.classList.add("is-empty");
    }

    // Screen reader transition-only announcements
    const stateKey = `${level}|${summary}|${injections.length}|${extraCount}`;
    if (stateKey !== lastAnnouncedAlertKey) {
      lastAnnouncedAlertKey = stateKey;
      $("srAnnouncer").textContent = `${summary}${injections.length ? `，主动注入 ${injections.length} 项` : ""}`;
    }

    if (activePopoverId === "alertPopover") {
      renderAlertPopoverContent(st);
    }
  }

  function renderAlertPopoverContent(st) {
    const body = $("alertDetailBody");
    const faults = (st && st.faults) || {};
    const injections = collectActiveInjections(faults);
    const abn = (st && st.abnormal_contacts) || [];
    const hold = (st && st.hold_reason) || "NONE";
    const fsm = (st && st.fsm_state) || "MANUAL";
    const mstate = (st && st.mission_state) || "MANUAL";

    let html = "";
    html += `<div class="alert-sec-title">链路与状态机</div>`;
    html += `<div class="detail-kv"><span class="detail-k">SSE 链路</span><span class="detail-v">${sseConnected && !dataStale ? "在线" : "已断连（读数已冻结）"}</span></div>`;
    html += `<div class="detail-kv"><span class="detail-k">FSM / 任务</span><span class="detail-v tabular">${escapeHtml(fsm)} / ${escapeHtml(mstate)}</span></div>`;
    html += `<div class="detail-kv"><span class="detail-k">HOLD 原因</span><span class="detail-v tabular">${escapeHtml(hold)}</span></div>`;

    html += `<div class="alert-sec-title">当前异常接触 (${abn.length})</div>`;
    if (abn.length > 0) {
      for (const e of abn) html += `<div class="alert-event-line">${escapeHtml(e)}</div>`;
    } else {
      html += `<div class="muted-text">当前拍无异常接触</div>`;
    }

    html += `<div class="alert-sec-title">主动测试注入 (${injections.length})</div>`;
    if (injections.length > 0) {
      for (const e of injections) html += `<div class="alert-event-line">${escapeHtml(e)}</div>`;
    } else {
      html += `<div class="muted-text">未注入测试故障</div>`;
    }

    if (alertHistory.length > 0) {
      html += `<div class="alert-sec-title">近期事件去重记录 (${alertHistory.length})</div>`;
      for (const h of alertHistory.slice(0, 6)) {
        html += `<div class="alert-event-line">[t=${h.lastT.toFixed(2)}s ×${h.count}] ${escapeHtml(h.text)}</div>`;
      }
    }
    body.innerHTML = html;
  }

  // =========================================================================
  // Info Popover (Run / FSM / Bottom Bar Cell Details)
  // =========================================================================

  function renderInfoPopover(kind) {
    const st = liveState || {};
    const gt = st.gt_pose || {};
    const odom = st.odom_pose || {};
    const cmd = st.cmd || {};
    const drift = st.drift || {};
    const clr = st.clearances || {};
    const rec = st.recording || {};

    let title = "详情";
    let rows = [];

    if (kind === "run") {
      const pol = st.policy || {};
      const tlim = pol.teleop_limits || {};
      title = "仿真运行详情";
      rows = [
        ["链路状态", sseConnected && !dataStale ? "SSE 在线 (15 Hz)" : "已断连（冻结）"],
        ["仿真运行", st.running ? "运行中" : "已暂停"],
        ["当前策略", pol.name ? `${pol.name} (${pol.display_type || pol.policy_type || "—"})` : "—"],
        ["物理契约", `${pol.solver || "NEWTON"} · ccd=${pol.ccd_iterations ?? "—"}${pol.joint_velocity_limit_rad_s ? ` · ±${pol.joint_velocity_limit_rad_s} rad/s` : ""}`],
        ["遥控上限", tlim.max_vx ? `vx ${tlim.max_vx} · vy ${tlim.max_vy} · wz ${tlim.max_wz}` : "—"],
        ["仿真时钟", `${(st.sim_time_s || 0).toFixed(2)} s (step ${st.control_step || 0})`],
        ["控制频率", "50 Hz (+20 ms/step)"],
        ["实时倍率 / RTF", `${st.speed_scale || 1}× / ${(st.rtf || 1).toFixed(2)}×`],
        ["当前起点 preset_id", st.preset_id || "—"],
        ["最近录屏路径", rec.last_saved || rec.path || "无"],
      ];
    } else if (kind === "fsm") {
      title = "FSM 与任务状态";
      const curStage = (st.course_stages || [])[st.active_stage_index];
      rows = [
        ["控制模式", st.mode || "manual"],
        ["FSM 状态", st.fsm_state || "MANUAL"],
        ["任务状态", st.mission_state || "MANUAL"],
        ["HOLD 原因", st.hold_reason || "NONE"],
        ["动作门控", st.action_gate || "PASSABLE_WALK"],
        ["当前关卡", curStage ? `${curStage.index + 1}. ${curStage.label}` : "—"],
        ["已完成关数", String(st.completed_stages ?? 0)],
        ["桥面净空裕度", st.clearance_margin_m != null ? `${(st.clearance_margin_m * 1000).toFixed(0)} mm` : "—"],
      ];
    } else if (kind === "vel") {
      title = "机身速度跟踪详情";
      rows = [
        ["vx 指令 / 实测", `${formatSigned(cmd.vx, 3)} / ${formatSigned(gt.vx, 3)} m/s`],
        ["vy 指令 / 实测", `${formatSigned(cmd.vy, 3)} / ${formatSigned(gt.vy, 3)} m/s`],
        ["wz 指令 / 实测", `${formatSigned(cmd.wz, 3)} / ${formatSigned(gt.wz, 3)} rad/s`],
      ];
    } else if (kind === "rpy") {
      title = "机身姿态与坐标详情";
      rows = [
        ["俯仰 Pitch", `${formatSigned(gt.pitch_deg, 2)} °`],
        ["横滚 Roll", `${formatSigned(gt.roll_deg, 2)} °`],
        ["偏航 Yaw (真值)", `${formatSigned(gt.yaw_deg, 2)} °`],
        ["真值位置 (map)", `(${formatSigned(gt.x, 3)}, ${formatSigned(gt.y, 3)}, ${formatSigned(gt.z, 3)}) m`],
      ];
    } else if (kind === "conf") {
      title = "Leg Odom 置信度与健康";
      rows = [
        ["置信度", formatSigned(odom.confidence, 3)],
        ["健康状态", odom.health || "—"],
        ["ZUPT 零速更新", odom.zupt ? "激活" : "未激活"],
        ["本地坐标 (odom)", `(${formatSigned(odom.local_x, 3)}, ${formatSigned(odom.local_y, 3)}, ${formatSigned(odom.local_z, 3)}) m`],
      ];
    } else if (kind === "stance") {
      title = "四足支撑概率 (FL / FR / RR / RL)";
      const pr = odom.stance_prob || [];
      rows = [
        ["有效支撑腿数", `${odom.active_stance_legs ?? "—"} / 4`],
        ["FL 左前腿", pr[0] != null ? `${(pr[0] * 100).toFixed(0)} %` : "—"],
        ["FR 右前腿", pr[1] != null ? `${(pr[1] * 100).toFixed(0)} %` : "—"],
        ["RR 右后腿", pr[2] != null ? `${(pr[2] * 100).toFixed(0)} %` : "—"],
        ["RL 左后腿", pr[3] != null ? `${(pr[3] * 100).toFixed(0)} %` : "—"],
      ];
    } else if (kind === "drift") {
      const rel = st.reloc || {};
      const dj = rel.delta_from_init || {};
      const mp = st.map_pose || odom;
      const ro = st.raw_odom_pose || odom;
      title = "里程计漂移与 map→odom 纠偏详情";
      rows = [
        ["原始 odom 漂移 (2D / 偏航)", `${formatSigned(drift.raw_d2_cm ?? drift.d2_cm, 2)} cm / ${formatSigned(drift.raw_dyaw_deg ?? drift.dyaw_deg, 2)} °`],
        ["纠偏后 map 误差 (2D / 偏航)", `${formatSigned(drift.d2_cm, 2)} cm / ${formatSigned(drift.dyaw_deg, 2)} °`],
        ["map→odom 累计纠偏 (Δx,Δy,Δyaw)", `(${((dj.dx_m || 0) * 100).toFixed(1)}cm, ${((dj.dy_m || 0) * 100).toFixed(1)}cm, ${formatSigned(dj.dyaw_deg || 0, 1)}°)`],
        ["最近纠偏源 / 自由度", `${rel.last_source || "NONE"} (${rel.last_dof_mode || "NONE"}) ×${rel.applied_count || 0}`],
        ["原始 odom 位姿", `(${formatSigned(ro.x, 3)}, ${formatSigned(ro.y, 3)}) yaw=${formatSigned(ro.yaw_deg, 1)}°`],
        ["纠偏后 map 位姿", `(${formatSigned(mp.x, 3)}, ${formatSigned(mp.y, 3)}) yaw=${formatSigned(mp.yaw_deg, 1)}°`],
      ];
    } else if (kind === "clear") {
      title = "障碍与悬崖净空详情";
      const poleVal = clr.nearest_pole_mm != null
        ? (clr.nearest_pole_mm >= 5000 ? ">5 m" : `${Math.round(clr.nearest_pole_mm)} mm`)
        : "—";
      const cliffVal = clr.cliff_edge_mm != null ? `${Math.round(clr.cliff_edge_mm)} mm` : "平地";
      rows = [
        ["最近 L 桩净空", poleVal],
        ["最近 L 桩编号", clr.nearest_pole_index != null && clr.nearest_pole_index >= 0 ? `#${clr.nearest_pole_index + 1}` : "—"],
        ["悬崖/台边净空", cliffVal],
        ["所在高台/表面", clr.cliff_surface || "平地 (ground)"],
      ];
    }

    $("infoPopTitle").textContent = title;
    $("infoPopBody").innerHTML = rows
      .map(([k, v]) => `<div class="detail-kv"><span class="detail-k">${escapeHtml(k)}</span><span class="detail-v">${escapeHtml(v)}</span></div>`)
      .join("");
  }

  // =========================================================================
  // UI State Application (Coalesced, Minimal DOM Mutation)
  // =========================================================================

  function updateConnectionVisuals() {
    const dot = $("connDot");
    const lbl = $("connLabel");
    if (sseConnected && !dataStale) {
      dot.className = "status-dot dot-ok";
      lbl.textContent = "在线";
    } else {
      dot.className = "status-dot dot-offline";
      lbl.textContent = "断连";
    }
  }

  function updateBottomBarStaleness() {
    for (const el of $("bottomBar").querySelectorAll(".bbar-val")) {
      el.classList.toggle("val-stale", dataStale);
    }
  }

  function applyState(st) {
    if (!st) return;
    liveState = st;

    // 1. Group 1: Run Status
    updateConnectionVisuals();
    $("runStateLabel").textContent = dataStale ? "已过期" : (st.running ? "运行中" : "已暂停");
    $("simTimeVal").textContent = `t=${(st.sim_time_s || 0).toFixed(2)}s`;
    $("rtfVal").textContent = `${(st.rtf || 1.0).toFixed(2)}×`;

    // 2. Group 2: Mode
    const mode = st.mode || "manual";
    const isSkill = mode.startsWith("skill_");
    $("btnModeManual").classList.toggle("active", mode === "manual");
    $("btnModeSkill").classList.toggle("active", isSkill);
    $("btnModeCourse").classList.toggle("active", mode === "full_course");

    const skillName = SKILL_LABELS[mode] || "";
    $("skillBtnLabel").textContent = isSkill ? `单关·${skillName}` : "单关";
    if (mode === "manual") {
      $("modeCompactLabel").textContent = "手动";
    } else if (isSkill) {
      $("modeCompactLabel").textContent = `单关·${skillName}`;
    } else {
      const activeStg = (st.course_stages || [])[st.active_stage_index];
      $("modeCompactLabel").textContent = activeStg ? `全赛道·${activeStg.label}` : "全赛道";
    }

    for (const item of $("skillPopover").querySelectorAll("[data-mode]")) {
      item.classList.toggle("active", item.dataset.mode === mode);
    }
    for (const item of $("compactModePopover").querySelectorAll("[data-mode]")) {
      item.classList.toggle("active", item.dataset.mode === mode);
    }
    for (const b of $("drawerSkillBtns").querySelectorAll("[data-mode]")) {
      b.classList.toggle("active", b.dataset.mode === mode);
    }

    // 3. Group 3: FSM Status
    const fsm = st.fsm_state || "MANUAL";
    $("fsmBadge").textContent = FSM_LABELS[fsm] || fsm;
    const fsmBtn = $("btnFsmStatus");
    const fsmDot = $("fsmDot");
    fsmBtn.classList.remove("state-cross", "state-warn", "state-danger");
    if (fsm === "FAILED") {
      fsmBtn.classList.add("state-danger");
      fsmDot.className = "status-dot dot-danger";
    } else if (fsm === "HOLD") {
      fsmBtn.classList.add("state-warn");
      fsmDot.className = "status-dot dot-warn";
    } else if (["CROSS", "VERIFY", "NEXT", "COMPLETED", "COMPLETE", "DONE", "TRAVERSE_SKILL", "BYPASS_ROUTE"].includes(fsm)) {
      fsmBtn.classList.add("state-cross");
      fsmDot.className = "status-dot dot-ok";
    } else {
      fsmDot.className = "status-dot dot-neutral";
    }

    // 4. Group 4: Permanent Alert Slot
    updateAlertSlot(st);

    // 5. Group 5: Playback & Recording
    $("playIcon").textContent = st.running ? "❚❚" : "▶";
    $("playText").textContent = st.running ? "暂停" : "播放";
    const sc = Number(st.speed_scale || 1);
    $("speedVal").textContent = sc === 1 ? "1×" : `${sc}×`;
    for (const item of $("speedPopover").querySelectorAll("[data-scale]")) {
      item.classList.toggle("active", Math.abs(parseFloat(item.dataset.scale) - sc) < 0.01);
    }

    const rec = st.recording || {};
    $("btnRecord").classList.toggle("is-recording", Boolean(rec.active));
    $("recText").textContent = rec.active ? `录制中 ${formatDurationMMSS(rec.duration_s)}` : "录制";

    // 6. Bottom Telemetry Bar (Frozen when stale!)
    updateBottomBarStaleness();
    if (!dataStale) {
      const gt = st.gt_pose || {};
      const odom = st.odom_pose || {};
      const cmd = st.cmd || {};
      const drift = st.drift || {};
      const clr = st.clearances || {};

      $("bbVxCmd").textContent = formatSigned(cmd.vx, 2);
      $("bbVxAct").textContent = formatSigned(gt.vx, 2);
      $("bbPitch").textContent = formatSigned(gt.pitch_deg, 1);
      $("bbRoll").textContent = formatSigned(gt.roll_deg, 1);
      $("bbConf").textContent = formatSigned(odom.confidence, 2);
      $("bbStance").textContent = odom.active_stance_legs != null ? `${odom.active_stance_legs}/4` : "—";
      $("bbDrift2").textContent = formatSigned(drift.d2_cm, 1);
      $("bbDrift3").textContent = formatSigned(drift.d3_cm, 1);

      const poleTxt = clr.nearest_pole_mm != null
        ? (clr.nearest_pole_mm >= 5000 ? ">5 m" : `${Math.round(clr.nearest_pole_mm)} mm`)
        : "—";
      const cliffTxt = clr.cliff_edge_mm != null ? `${Math.round(clr.cliff_edge_mm)} mm` : "平地";
      $("bbPole").textContent = poleTxt;
      $("bbPole").className = "num-clear" + (clr.nearest_pole_mm != null && clr.nearest_pole_mm < 60 ? " val-danger" : "");
      $("bbCliff").textContent = cliffTxt;
      $("bbCliff").className = "num-clear" + (clr.cliff_edge_mm != null && clr.cliff_edge_mm < 50 ? " val-danger" : "");

      // Map corner contextual clearance
      const relEl = $("mapRelevantClear");
      if (clr.cliff_edge_mm != null) {
        const sLabel = SURFACE_LABELS[clr.cliff_surface] || "台边";
        relEl.textContent = `${sLabel} ${Math.round(clr.cliff_edge_mm)} mm`;
        relEl.className = "corner-clear tabular" + (clr.cliff_edge_mm < 50 ? " is-danger" : "");
      } else if (clr.nearest_pole_mm != null && clr.nearest_pole_mm < 5000) {
        relEl.textContent = `最近柱 ${Math.round(clr.nearest_pole_mm)} mm`;
        relEl.className = "corner-clear tabular" + (clr.nearest_pole_mm < 60 ? " is-danger" : "");
      } else {
        relEl.textContent = `平地 · 漂移 ${formatSigned(drift.d2_cm, 1)} cm`;
        relEl.className = "corner-clear tabular";
      }

      $("teleopCmdVal").textContent =
        `指令 vx ${formatSigned(cmd.vx, 2)} · vy ${formatSigned(cmd.vy, 2)} · wz ${formatSigned(cmd.wz, 2)}`;
    }

    // 7. Drawer Mission / Manual / Tuning / Faults Sync
    $("missionStateTag").textContent = st.mission_state || "MANUAL";
    const isManual = mode === "manual";
    $("manualCard").classList.toggle("is-active", isManual);
    $("virtualJoystick").classList.toggle("is-disabled", !isManual);
    renderCourseList(st.course_stages || [], st.full_loop_profile || (st.params && st.params.full_loop_profile) || "safe", st.full_loop_elapsed_s || 0);
    syncPolicyControls(st.policy || null);
    syncTuningSliders(st.params || {});
    syncFaultControls(st.faults || {}, st.d435i_noise || null);
    syncVisionDebugControls(st.vision_debug || null, st.reloc || null);
    updateCameraOverlays();

    if (activePopoverId === "infoPopover" && activeInfoKind) {
      renderInfoPopover(activeInfoKind);
    }
  }

  function renderCourseList(stages, loopProfile = "safe", totalElapsedS = 0) {
    const host = $("courseList");
    const doneCount = stages.filter((s) => s.status === "completed").length;
    const bypassCount = stages.filter((s) => s.status === "bypassed").length;
    $("courseProgressText").textContent = bypassCount > 0 ? `过 ${doneCount} · 绕 ${bypassCount} / ${stages.length}` : `${doneCount}/${stages.length}`;
    if ($("fullLoopProfileTag")) {
      const targetStr = loopProfile === "race_60s" ? " / 60s" : "";
      $("fullLoopProfileTag").textContent = `${loopProfile} · ${Number(totalElapsedS || 0).toFixed(1)}s${targetStr}`;
    }
    if ($("fullLoopProfileBtns")) {
      for (const b of $("fullLoopProfileBtns").querySelectorAll("[data-loop-profile]")) {
        b.classList.toggle("active", b.dataset.loopProfile === loopProfile);
      }
    }
    if (host.childElementCount !== stages.length) {
      host.innerHTML = "";
      for (const s of stages) {
        const row = document.createElement("div");
        row.className = "course-row";

        const left = document.createElement("div");
        left.className = "course-left";
        const dot = document.createElement("span");
        dot.className = `st-dot ${s.status || "pending"}`;
        const lbl = document.createElement("span");
        lbl.className = "ellipsis";
        lbl.textContent = `${s.index + 1}. ${s.label}`;
        left.appendChild(dot);
        left.appendChild(lbl);

        const timing = document.createElement("span");
        timing.className = "muted-text tabular course-time";
        const dt = Number(s.elapsed_s || 0);
        timing.textContent = dt > 0.01 ? `${dt.toFixed(1)}s` : "—";

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `course-toggle ${s.action}`;
        btn.textContent = s.action === "traverse" ? "通过 traverse" : "绕行 bypass";
        btn.addEventListener("click", async () => {
          const next = (liveState.course_stages || []).map((it) => ({
            index: it.index,
            action: it.index === s.index ? (it.action === "traverse" ? "bypass" : "traverse") : it.action,
          }));
          try {
            await postJson("/api/mode", { mode: "full_course", course_stages: next });
            showToast(`${s.label} 已设为 ${next[s.index].action === "traverse" ? "通过" : "绕行"}`);
          } catch (e) {
            showToast(`更新关卡失败：${e.message}`);
          }
        });

        row.appendChild(left);
        row.appendChild(timing);
        row.appendChild(btn);
        host.appendChild(row);
      }
    } else {
      for (let i = 0; i < stages.length; i++) {
        const s = stages[i];
        const row = host.children[i];
        row.querySelector(".st-dot").className = `st-dot ${s.status || "pending"}`;
        const tEl = row.querySelector(".course-time");
        if (tEl) {
          const dt = Number(s.elapsed_s || 0);
          tEl.textContent = dt > 0.01 ? `${dt.toFixed(1)}s` : "—";
        }
        const btn = row.querySelector(".course-toggle");
        btn.className = `course-toggle ${s.action}`;
        btn.textContent = s.action === "traverse" ? "通过 traverse" : "绕行 bypass";
      }
    }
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

  let lastPolicyPathRendered = "";

  function renderPolicyPresets(presets, curPol) {
    const host = $("policyPresetBtns");
    if (!host) return;
    host.innerHTML = "";
    const curPath = (curPol && curPol.path) || "";
    for (const item of presets || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "policy-preset-btn" + (item.path === curPath ? " active" : "");
      btn.dataset.policyPath = item.path;
      btn.title = item.path;
      btn.textContent = item.label || item.name;
      btn.addEventListener("click", () => switchPolicy({ onnx_path: item.path }));
      host.appendChild(btn);
    }
  }

  function syncPolicyControls(pol) {
    if (!pol) return;
    const isMoe = pol.policy_type === "supermimic_moe_v1";
    const name = pol.name || "policy.onnx";
    const disp = pol.display_type || pol.policy_type || "HIMLoco V1";
    if ($("camPolicyName")) $("camPolicyName").textContent = name;
    if ($("camPolicyType")) {
      $("camPolicyType").textContent = disp;
      $("camPolicyType").classList.toggle("is-moe", isMoe);
    }
    if ($("policyTypeBadge")) {
      $("policyTypeBadge").textContent = disp;
      $("policyTypeBadge").classList.toggle("is-moe", isMoe);
    }
    if ($("policyMetaLine")) {
      const velStr = pol.joint_velocity_limit_rad_s != null ? ` · ±${pol.joint_velocity_limit_rad_s} rad/s` : "";
      const upStr = isMoe ? (pol.using_upstream ? " · 上游联动" : " · 内置回退") : " · V3零回归基线";
      $("policyMetaLine").textContent = `${name} · ${pol.solver || "NEWTON"} · ccd=${pol.ccd_iterations ?? 0}${velStr}${upStr}`;
    }
    if ($("inPolicyPath") && document.activeElement !== $("inPolicyPath") && pol.path && pol.path !== lastPolicyPathRendered) {
      $("inPolicyPath").value = pol.path;
      lastPolicyPathRendered = pol.path;
    }
    const tlim = pol.teleop_limits || {};
    if ($("inTeleopMaxVx") && document.activeElement !== $("inTeleopMaxVx") && tlim.max_vx != null) {
      $("inTeleopMaxVx").value = String(tlim.max_vx);
    }
    if ($("inTeleopMaxVy") && document.activeElement !== $("inTeleopMaxVy") && tlim.max_vy != null) {
      $("inTeleopMaxVy").value = String(tlim.max_vy);
    }
    if ($("inTeleopMaxWz") && document.activeElement !== $("inTeleopMaxWz") && tlim.max_wz != null) {
      $("inTeleopMaxWz").value = String(tlim.max_wz);
    }
    if ($("policyPresetBtns")) {
      for (const b of $("policyPresetBtns").querySelectorAll("[data-policy-path]")) {
        b.classList.toggle("active", b.dataset.policyPath === pol.path);
      }
    }
  }

  async function switchPolicy(payload) {
    try {
      const res = await postJson("/api/policy", payload);
      if (res && res.policy) {
        if (liveState) liveState.policy = res.policy;
        lastPolicyPathRendered = "";
        syncPolicyControls(res.policy);
      }
      if (res && res.policy_presets) {
        if (arenaData) arenaData.policy_presets = res.policy_presets;
        renderPolicyPresets(res.policy_presets, res.policy);
      }
      if (res && res.reloaded && res.policy) {
        const tlim = res.policy.teleop_limits || {};
        showToast(`已切换策略：${res.policy.name} (${res.policy.display_type})`, {
          detail: `solver=${res.policy.solver} ccd=${res.policy.ccd_iterations} | 遥控上限 (${tlim.max_vx}, ${tlim.max_vy}, ${tlim.max_wz})`,
          duration: 4200,
        });
      } else if (res && res.policy) {
        const tlim = res.policy.teleop_limits || {};
        showToast(`遥控上限已更新：vx=${tlim.max_vx} · vy=${tlim.max_vy} · wz=${tlim.max_wz}`);
      }
    } catch (e) {
      showToast(`策略/上限更新失败：${e.message}`, { duration: 4500 });
    }
  }

  function getEffectiveTeleopLimits() {
    const p = (liveState && liveState.params) || { vx_max: 0.55, vy_max: 0.30, wz_max: 0.55 };
    const tl = (liveState && liveState.policy && liveState.policy.teleop_limits) || null;
    if (tl) {
      return {
        vx_max: Math.max(Number(tl.max_vx) || 0.55, Number(p.vx_max) || 0.55),
        vy_max: Math.max(Number(tl.max_vy) || 0.30, Number(p.vy_max) || 0.30),
        wz_max: Math.max(Number(tl.max_wz) || 0.55, Number(p.wz_max) || 0.55),
      };
    }
    return p;
  }

  function syncTuningSliders(p) {
    if (!p) return;
    $("paramPresetBadge").textContent = p.preset_name || "custom";
    for (const b of $("speedPresetBtns").querySelectorAll("[data-preset]")) {
      b.classList.toggle("active", b.dataset.preset === p.preset_name);
    }
    if ($("slalomCurveModeBtns") && p.slalom_curve_mode) {
      if ($("val_slalom_curve_mode")) $("val_slalom_curve_mode").textContent = p.slalom_curve_mode;
      for (const b of $("slalomCurveModeBtns").querySelectorAll("[data-curve-mode]")) {
        b.classList.toggle("active", b.dataset.curveMode === p.slalom_curve_mode);
      }
    }
    for (const sl of $("slidersBox").querySelectorAll("input[type='range']")) {
      const k = sl.dataset.key;
      if (document.activeElement === sl || dirtyParamKeys.has(k)) continue;
      if (p[k] !== undefined) {
        sl.value = p[k];
        updateSliderLabel(k, parseFloat(p[k]));
      }
    }
  }

  function syncFaultControls(f, d435iNoise = null) {
    if (!f) return;
    $("btnNanToggle").textContent = `持续 NaN：${f.nan_blind_persistent ? "开" : "关"}`;
    $("btnNanToggle").classList.toggle("ui-btn-danger", Boolean(f.nan_blind_persistent));
    $("btnDropToggle").textContent = `持续丢帧：${f.cam_drop_persistent ? "开" : "关"}`;
    $("btnDropToggle").classList.toggle("ui-btn-danger", Boolean(f.cam_drop_persistent));

    const noisePreset = (d435iNoise && d435iNoise.preset) || f.d435i_noise_preset || "ideal";
    const noiseSeed = (d435iNoise && d435iNoise.seed != null) ? d435iNoise.seed : (f.d435i_noise_seed ?? 202705);
    if ($("d435iNoiseBtns")) {
      for (const b of $("d435iNoiseBtns").querySelectorAll("[data-noise-preset]")) {
        b.classList.toggle("active", b.dataset.noisePreset === noisePreset);
      }
    }
    if ($("inD435iSeed") && document.activeElement !== $("inD435iSeed")) {
      $("inD435iSeed").value = String(noiseSeed);
    }
    if ($("d435iNoiseDiag")) {
      const d = d435iNoise && d435iNoise.diagnostics;
      if (noisePreset === "ideal") {
        $("d435iNoiseDiag").textContent = "D435i 噪声: ideal (零开销直通)";
      } else if (d) {
        $("d435iNoiseDiag").textContent =
          `${noisePreset} (seed=${noiseSeed}) | 有效 ${(d.valid_ratio_in * 100).toFixed(1)}% → ${(d.valid_ratio_out * 100).toFixed(1)}%\n` +
          `左盲 ${(d.loss_left_fov_frac * 100).toFixed(1)}% · 遮挡 ${(d.loss_occlusion_frac * 100).toFixed(1)}% · 空洞 ${(d.loss_connected_hole_frac * 100).toFixed(1)}% · 飞点 ${d.flying_hits} · ${d.apply_ms.toFixed(1)}ms`;
      } else {
        $("d435iNoiseDiag").textContent = `${noisePreset} (seed=${noiseSeed}) 等待深度曝光...`;
      }
    }

    const active = collectActiveInjections(f);
    $("faultSummaryCount").textContent = active.length ? `注入 ${active.length}` : "无注入";
    $("faultStatusLine").textContent = active.length ? active.join(" | ") : "当前无注入故障";
    $("faultStatusLine").classList.toggle("is-active", active.length > 0);
  }

  function syncVisionDebugControls(vd, reloc = null) {
    if (!vd) return;
    const cfg = vd.config || { enabled: true, semantic: true, geometry: true, map_points: true, hud: true };
    const en = Boolean(cfg.enabled);
    const btn = $("btnVisionDebug");
    if (btn) {
      btn.classList.toggle("active", en);
      btn.setAttribute("aria-pressed", en ? "true" : "false");
    }
    if ($("chkVdbgEnabled")) $("chkVdbgEnabled").checked = en;
    if ($("chkVdbgSemantic")) $("chkVdbgSemantic").checked = Boolean(cfg.semantic);
    if ($("chkVdbgGeometry")) $("chkVdbgGeometry").checked = Boolean(cfg.geometry);
    if ($("chkVdbgMapPoints")) $("chkVdbgMapPoints").checked = Boolean(cfg.map_points);
    if ($("chkVdbgHud")) $("chkVdbgHud").checked = Boolean(cfg.hud);
    if ($("chkShowVisionMap")) $("chkShowVisionMap").checked = en && Boolean(cfg.map_points);

    const status = vd.status || "IDLE";
    if ($("visionDbgStatusTag")) $("visionDbgStatusTag").textContent = status;
    const metEl = $("visionDbgMetrics");
    if (metEl) {
      const validPct = ((vd.valid_ratio || 0) * 100).toFixed(1);
      const nanPct = ((vd.nan_ratio || 0) * 100).toFixed(1);
      const rmsStr = vd.rms_mm != null ? ` | RMS ${Number(vd.rms_mm).toFixed(1)}mm` : "";
      const rejStr = vd.reject_reason && vd.reject_reason !== "NONE" && status !== "LOCKED" ? ` | 原因: ${vd.reject_reason}` : "";
      metEl.textContent =
        `${vd.detector_name || "NONE"} [${status}] 置信 ${(vd.confidence || 0).toFixed(2)}${rmsStr}\n` +
        `有效 ${validPct}% | NaN ${nanPct}% | 障碍点 ${vd.obstacle_points || 0} | 耗时 ${(vd.compute_ms || 0).toFixed(1)}ms${rejStr}`;
    }
    const relEl = $("relocMetrics");
    if (relEl && reloc) {
      const dj = reloc.delta_from_init || {};
      const dxCm = ((dj.dx_m || 0) * 100).toFixed(1);
      const dyCm = ((dj.dy_m || 0) * 100).toFixed(1);
      const dyDeg = Number(dj.dyaw_deg || 0).toFixed(1);
      const sgn = (v) => (Number(v) >= 0 ? `+${v}` : `${v}`);
      relEl.textContent =
        `Reloc: ${reloc.last_source || "NONE"} [${reloc.last_dof_mode || "NONE"}] ×${reloc.applied_count || 0} (${reloc.last_status || "IDLE"})\n` +
        `map→odom Δ=(${sgn(dxCm)}cm, ${sgn(dyCm)}cm, ${sgn(dyDeg)}°) | 投票 ${reloc.pending_votes || 0}/${reloc.required_votes || 3}`;
    }
  }

  async function updateVisionDebug(patch) {
    try {
      const res = await postJson("/api/vision_debug", patch);
      if (res && res.vision_debug) {
        if (liveState) liveState.vision_debug = res.vision_debug;
        syncVisionDebugControls(res.vision_debug);
        if (snapshotOnly) {
          loadStreamImage($("imgPrimary"), primaryView, $("primaryStatusOverlay"));
          if (videoMode !== "single") loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
        }
        drawArena2D();
      }
    } catch (e) {
      showToast(`视觉 Debug 切换失败：${e.message}`);
    }
  }

  // =========================================================================
  // Merged Debounced Param Submission (Prevents Swallowing Concurrent Edits)
  // =========================================================================

  function queueParamUpdate(key, val) {
    pendingParamPatch[key] = val;
    dirtyParamKeys.add(key);
    if (key === "ramp_descend_speed") {
      pendingParamPatch.stairs_ascend_speed = val;
      pendingParamPatch.rough_pit_cross_speed = val;
    }
    clearTimeout(paramFlushTimer);
    paramFlushTimer = setTimeout(flushParamPatch, 80);
  }

  async function flushParamPatch() {
    const patch = pendingParamPatch;
    const keys = Object.keys(patch);
    if (!keys.length) return;
    pendingParamPatch = {};
    try {
      const res = await postJson("/api/params", { params: patch });
      for (const k of keys) dirtyParamKeys.delete(k);
      if (res && res.params) syncTuningSliders(res.params);
    } catch (e) {
      for (const k of keys) dirtyParamKeys.delete(k);
      showToast(`参数写入失败：${e.message}`);
    }
  }

  // =========================================================================
  // RViz2 Status
  // =========================================================================

  async function refreshRvizStatus() {
    try {
      const resp = await fetch("/api/rviz/status");
      rvizInfo = await resp.json();
      renderRvizSection(rvizInfo);
    } catch (_) {}
  }

  function renderRvizSection(info) {
    if (!info) return;
    $("rvizStateTag").textContent = info.running ? `运行中 PID ${info.pid}` : "未启动";
    $("rvizStatusBox").textContent =
      `ROS 2 Humble: ${info.ros2_humble_detected ? "已检测到" : "未检测到"} | DISPLAY: ${info.display || "无头"} | ${info.note || ""}`;
    $("rvizCmd1").textContent = info.copy_cmd_rviz || "";
    $("rvizCmd2").textContent = info.copy_cmd_ros2_stack || "";
    $("btnRvizLaunch").disabled = !info.can_launch || info.running;
    $("btnRvizStop").disabled = !info.running;
  }

  // =========================================================================
  // Teleop (Keyboard + Direction Pad + Virtual Joystick + Safety Zeroing)
  // =========================================================================

  function sendTeleopZero() {
    pressedKeys.clear();
    for (const b of document.querySelectorAll(".tp-key")) b.classList.remove("pressed");
    if (teleopActive || (liveState && liveState.mode === "manual")) {
      teleopActive = false;
      postJson("/api/teleop", { vx: 0, vy: 0, wz: 0 }).catch(() => {});
    }
  }

  function stopJoystickAndZero() {
    joyDragging = false;
    joyPointerId = null;
    const knob = $("joyKnob");
    knob.style.transform = "translate(0px, 0px)";
    sendTeleopZero();
  }

  function pushKeyboardTeleop() {
    if (liveState && liveState.mode !== "manual" && pressedKeys.size > 0) {
      postJson("/api/mode", { mode: "manual" }).catch(() => {});
    }
    const p = getEffectiveTeleopLimits();
    let vx = 0, vy = 0, wz = 0;
    if (pressedKeys.has("w")) vx += p.vx_max * 0.78;
    if (pressedKeys.has("s")) vx -= p.vx_max * 0.55;
    if (pressedKeys.has("a")) vy += p.vy_max * 0.78;
    if (pressedKeys.has("d")) vy -= p.vy_max * 0.78;
    if (pressedKeys.has("q")) wz += p.wz_max * 0.80;
    if (pressedKeys.has("e")) wz -= p.wz_max * 0.80;
    teleopActive = Math.abs(vx) > 1e-4 || Math.abs(vy) > 1e-4 || Math.abs(wz) > 1e-4;
    postJson("/api/teleop", { vx, vy, wz }).catch(() => {});
  }

  function isTextControlFocused(target) {
    if (!target) return false;
    const tag = target.tagName;
    if (["INPUT", "TEXTAREA", "SELECT", "OPTION"].includes(tag)) return true;
    if (target.isContentEditable) return true;
    return false;
  }

  // =========================================================================
  // Event Bindings
  // =========================================================================

  function bindEvents() {
    // Topbar Run / FSM details
    $("btnRunStatus").addEventListener("click", () => {
      activeInfoKind = "run";
      renderInfoPopover("run");
      openPopover("infoPopover", $("btnRunStatus"), { align: "left" });
    });
    $("btnFsmStatus").addEventListener("click", () => {
      activeInfoKind = "fsm";
      renderInfoPopover("fsm");
      openPopover("infoPopover", $("btnFsmStatus"), { align: "left" });
    });

    // Mode switching
    const switchMode = async (mode) => {
      if (teleopActive) sendTeleopZero();
      closePopover({ restoreFocus: false });
      try {
        await postJson("/api/mode", { mode });
        const label = mode === "manual" ? "手动遥控" : mode === "full_course" ? "全赛道串跑" : `单关 · ${SKILL_LABELS[mode] || mode}`;
        showToast(`已切换：${label}`);
      } catch (e) {
        showToast(`切换模式失败：${e.message}`);
      }
    };

    $("btnModeManual").addEventListener("click", () => switchMode("manual"));
    $("btnModeCourse").addEventListener("click", () => switchMode("full_course"));
    $("btnModeSkill").addEventListener("click", () => openPopover("skillPopover", $("btnModeSkill"), { align: "left" }));
    $("btnModeCompact").addEventListener("click", () => openPopover("compactModePopover", $("btnModeCompact"), { align: "left" }));

    for (const item of $("skillPopover").querySelectorAll("[data-mode]")) {
      item.addEventListener("click", () => switchMode(item.dataset.mode));
    }
    for (const item of $("compactModePopover").querySelectorAll("[data-mode]")) {
      item.addEventListener("click", () => switchMode(item.dataset.mode));
    }
    for (const b of $("drawerSkillBtns").querySelectorAll("[data-mode]")) {
      b.addEventListener("click", () => switchMode(b.dataset.mode));
    }
    $("btnEnterManual").addEventListener("click", () => switchMode("manual"));

    // Alert Slot -> Alert Details Popover
    $("alertBanner").addEventListener("click", () => {
      renderAlertPopoverContent(liveState);
      openPopover("alertPopover", $("alertBanner"), { align: "left" });
    });
    $("btnAlertOpenDiag").addEventListener("click", () => {
      closePopover({ restoreFocus: false });
      openDrawer("diag", $("btnTools"));
    });
    $("btnAlertClearFaults").addEventListener("click", () => {
      postJson("/api/faults", { action: "clear_all" })
        .then(() => showToast("已清除全部故障注入"))
        .catch((e) => showToast(e.message));
    });

    // Playback Controls
    $("btnPlayPause").addEventListener("click", () => {
      const act = liveState && liveState.running ? "pause" : "play";
      postJson("/api/control", { action: act }).catch((e) => showToast(e.message));
    });
    $("btnStep").addEventListener("click", () => {
      postJson("/api/control", { action: "step" }).catch((e) => showToast(e.message));
    });
    $("btnSpeedMenu").addEventListener("click", () => openPopover("speedPopover", $("btnSpeedMenu"), { align: "right" }));
    for (const item of $("speedPopover").querySelectorAll("[data-scale]")) {
      item.addEventListener("click", () => {
        const sc = parseFloat(item.dataset.scale);
        closePopover({ restoreFocus: true });
        postJson("/api/control", { action: "speed", speed_scale: sc }).catch((e) => showToast(e.message));
      });
    }
    $("btnReset").addEventListener("click", () => {
      postJson("/api/control", { action: "reset" })
        .then(() => showToast("已在当前起点重置仿真"))
        .catch((e) => showToast(e.message));
    });
    $("btnRecord").addEventListener("click", async () => {
      const isRec = Boolean(liveState && liveState.recording && liveState.recording.active);
      try {
        if (isRec) {
          const res = await postJson("/api/record", { action: "stop" });
          showToast("录制已保存", { detail: res.path || "", duration: 5000 });
        } else {
          const res = await postJson("/api/record", { action: "start" });
          showToast("开始录制 MP4", { detail: res.path || "", duration: 3000 });
        }
      } catch (e) {
        showToast(`录制失败：${e.message}`);
      }
    });

    // TP Button & Popover
    $("btnTp").addEventListener("click", openTpPopover);
    $("tpSearch").addEventListener("input", renderTpResults);
    $("tpSearch").addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (tpVisiblePresetIds.length > 0) {
          tpHighlightIdx = (tpHighlightIdx + 1) % tpVisiblePresetIds.length;
          applyTpHighlight();
        }
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (tpVisiblePresetIds.length > 0) {
          tpHighlightIdx = (tpHighlightIdx - 1 + tpVisiblePresetIds.length) % tpVisiblePresetIds.length;
          applyTpHighlight();
        }
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        if (tpHighlightIdx >= 0 && tpVisiblePresetIds[tpHighlightIdx]) {
          executeTp(tpVisiblePresetIds[tpHighlightIdx]);
        }
      }
    });
    $("chkRandomPerturb").addEventListener("change", updateTpOptionIndicator);
    $("chkAutoMode").addEventListener("change", updateTpOptionIndicator);
    $("btnTpRetry").addEventListener("click", () => {
      if (tpLastAttempt) executeTp(tpLastAttempt.preset_id);
    });

    // Layout & Tools Drawer
    $("btnLayout").addEventListener("click", () => {
      updateLayoutMenuActive();
      openPopover("layoutPopover", $("btnLayout"), { align: "right" });
    });
    for (const item of $("layoutPopover").querySelectorAll("[data-split]")) {
      item.addEventListener("click", () => {
        setPreferredSplit(parseFloat(item.dataset.split));
        closePopover({ restoreFocus: true });
      });
    }

    $("btnTools").addEventListener("click", () => {
      if (drawerOpen) closeDrawer({ restoreFocus: false });
      else openDrawer(activeDrawerTab, $("btnTools"));
    });
    $("btnCloseDrawer").addEventListener("click", () => closeDrawer({ restoreFocus: true }));
    for (const tabBtn of document.querySelectorAll(".drawer-tab")) {
      tabBtn.addEventListener("click", () => setDrawerTab(tabBtn.dataset.tab));
    }

    // Splitter Drag / Dblclick / Keyboard
    const splitter = $("splitter");
    let dragSplit = false;
    splitter.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      dragSplit = true;
      splitter.classList.add("is-dragging");
      splitter.setPointerCapture(ev.pointerId);
    });
    splitter.addEventListener("pointermove", (ev) => {
      if (!dragSplit) return;
      const sr = $("dualStage").getBoundingClientRect();
      if (isVerticalSplit()) {
        const ratio = (ev.clientY - sr.top) / Math.max(100, sr.height);
        setPreferredSplit(ratio);
      } else {
        const ratio = (ev.clientX - sr.left) / Math.max(100, sr.width);
        setPreferredSplit(ratio);
      }
    });
    const endSplitDrag = () => {
      dragSplit = false;
      splitter.classList.remove("is-dragging");
    };
    splitter.addEventListener("pointerup", endSplitDrag);
    splitter.addEventListener("pointercancel", endSplitDrag);
    splitter.addEventListener("dblclick", () => {
      setPreferredSplit(0.58);
      showToast("已恢复默认 58∶42 分栏");
    });
    splitter.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        setPreferredSplit(preferredSplit - 0.02);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        setPreferredSplit(preferredSplit + 0.02);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        setPreferredSplit(0.58);
      }
    });

    // Camera Views & Video Modes
    for (const b of $("camViewPills").querySelectorAll("[data-view]")) {
      b.addEventListener("click", () => setPrimaryView(b.dataset.view));
    }
    $("selViewPrimaryCompact").addEventListener("change", (ev) => setPrimaryView(ev.target.value));
    $("selViewSecondary").addEventListener("change", (ev) => setSecondaryView(ev.target.value));
    $("btnSwapViews").addEventListener("click", swapPrimarySecondary);
    $("btnVideoLayout").addEventListener("click", () => {
      openPopover("videoLayoutPopover", $("btnVideoLayout"), { align: "right" });
    });
    $("btnVisionDebug").addEventListener("click", () => {
      const curEn = Boolean(liveState && liveState.vision_debug && liveState.vision_debug.config && liveState.vision_debug.config.enabled);
      updateVisionDebug({ enabled: !curEn });
    });
    $("chkVdbgEnabled").addEventListener("change", (ev) => updateVisionDebug({ enabled: ev.target.checked }));
    $("chkVdbgSemantic").addEventListener("change", (ev) => updateVisionDebug({ semantic: ev.target.checked }));
    $("chkVdbgGeometry").addEventListener("change", (ev) => updateVisionDebug({ geometry: ev.target.checked }));
    $("chkVdbgMapPoints").addEventListener("change", (ev) => updateVisionDebug({ map_points: ev.target.checked }));
    $("chkVdbgHud").addEventListener("change", (ev) => updateVisionDebug({ hud: ev.target.checked }));
    $("chkShowVisionMap").addEventListener("change", (ev) => updateVisionDebug({ map_points: ev.target.checked }));
    for (const item of $("videoLayoutPopover").querySelectorAll("[data-vmode]")) {
      item.addEventListener("click", () => {
        updateVideoLayoutMode(item.dataset.vmode, { syncBackend: true });
        closePopover({ restoreFocus: true });
      });
    }

    // PiP Drag to Snap 4 Corners
    let pipDrag = false;
    $("pipHeader").addEventListener("pointerdown", (ev) => {
      if (videoMode !== "pip" || ev.target.closest("select, button")) return;
      pipDrag = true;
      $("pipHeader").setPointerCapture(ev.pointerId);
    });
    $("pipHeader").addEventListener("pointerup", (ev) => {
      if (!pipDrag) return;
      pipDrag = false;
      const r = $("videoStage").getBoundingClientRect();
      const leftHalf = ev.clientX < r.left + r.width / 2;
      const topHalf = ev.clientY < r.top + r.height / 2;
      pipCorner = (topHalf ? "t" : "b") + (leftHalf ? "l" : "r");
      $("slotSecondary").dataset.corner = pipCorner;
    });
    $("pipHeader").addEventListener("pointercancel", () => { pipDrag = false; });

    // Map Controls
    $("btnFollowDog").addEventListener("click", () => {
      setMapMode("follow");
      if (liveState && liveState.gt_pose) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      }
      drawArena2D();
    });
    $("btnFocusDog").addEventListener("click", () => {
      cam2d.scale = 175.0;
      setMapMode("follow");
      if (liveState && liveState.gt_pose) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      }
      drawArena2D();
    });
    $("btnFitArena").addEventListener("click", () => {
      setMapMode("fit");
      drawArena2D();
    });
    $("btnZoomIn").addEventListener("click", () => zoomMap(1.22));
    $("btnZoomOut").addEventListener("click", () => zoomMap(1 / 1.22));
    $("btnLayers").addEventListener("click", () => openPopover("layersPopover", $("btnLayers"), { align: "right" }));
    $("chkShowTraj").addEventListener("change", (ev) => { cam2d.showTraj = ev.target.checked; drawArena2D(); });
    $("chkShowFov").addEventListener("change", (ev) => { cam2d.showFov = ev.target.checked; drawArena2D(); });

    const cv = $("arenaCanvas");
    cv.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      zoomMap(ev.deltaY < 0 ? 1.16 : 1 / 1.16);
    }, { passive: false });
    cv.addEventListener("dblclick", () => {
      cam2d.scale = 175.0;
      setMapMode("follow");
      if (liveState && liveState.gt_pose) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      }
      drawArena2D();
    });
    cv.addEventListener("mousedown", (ev) => {
      cam2d.dragging = true;
      cam2d.mode = "free";
      updateMapModeButtons();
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
      $("cursorCoord").textContent = `${wx >= 0 ? "+" : ""}${wx.toFixed(2)}, ${wy >= 0 ? "+" : ""}${wy.toFixed(2)} m`;
      if (cam2d.dragging) {
        const dx = ev.clientX - cam2d.lastX;
        const dy = ev.clientY - cam2d.lastY;
        cam2d.lastX = ev.clientX;
        cam2d.lastY = ev.clientY;
        cam2d.cx -= dx / cam2d.scale;
        cam2d.cy += dy / cam2d.scale;
        drawArena2D();
      }
    });
    cv.addEventListener("mouseleave", () => {
      $("cursorCoord").textContent = "";
    });

    // Bottom Bar Cell Popovers
    for (const cell of $("bottomBar").querySelectorAll(".bbar-cell")) {
      cell.addEventListener("click", () => {
        activeInfoKind = cell.dataset.detail;
        renderInfoPopover(activeInfoKind);
        openPopover("infoPopover", cell, { align: "left", preferAbove: true });
      });
    }

    // Policy Badge & Switcher Controls
    if ($("btnCamPolicyBadge")) {
      $("btnCamPolicyBadge").addEventListener("click", () => openDrawer("tuning", $("btnCamPolicyBadge")));
    }
    if ($("btnSwitchPolicy")) {
      $("btnSwitchPolicy").addEventListener("click", () => {
        const pth = ($("inPolicyPath")?.value || "").trim();
        if (!pth) {
          showToast("请输入本地 ONNX 路径");
          return;
        }
        switchPolicy({ onnx_path: pth });
      });
    }
    if ($("inPolicyPath")) {
      $("inPolicyPath").addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          $("btnSwitchPolicy")?.click();
        }
      });
    }
    if ($("btnApplyTeleopLimits")) {
      $("btnApplyTeleopLimits").addEventListener("click", () => {
        const max_vx = parseFloat($("inTeleopMaxVx")?.value || "1.0");
        const max_vy = parseFloat($("inTeleopMaxVy")?.value || "1.0");
        const max_wz = parseFloat($("inTeleopMaxWz")?.value || "1.0");
        switchPolicy({ max_vx, max_vy, max_wz });
      });
    }

    // Tuning Presets & Sliders (Merged Debounce)
    for (const btn of $("speedPresetBtns").querySelectorAll("[data-preset]")) {
      btn.addEventListener("click", async () => {
        clearTimeout(paramFlushTimer);
        pendingParamPatch = {};
        dirtyParamKeys.clear();
        try {
          const res = await postJson("/api/params", { preset: btn.dataset.preset });
          if (res.params) syncTuningSliders(res.params);
          showToast(`已加载档位：${btn.textContent}`);
        } catch (e) {
          showToast(e.message);
        }
      });
    }
    if ($("slalomCurveModeBtns")) {
      for (const btn of $("slalomCurveModeBtns").querySelectorAll("[data-curve-mode]")) {
        btn.addEventListener("click", async () => {
          const cm = btn.dataset.curveMode;
          try {
            const res = await postJson("/api/params", { params: { slalom_curve_mode: cm } });
            if (res.params) syncTuningSliders(res.params);
            showToast(`绕桩曲线已切换为：${cm}`);
          } catch (e) {
            showToast(`切换绕桩曲线失败：${e.message}`);
          }
        });
      }
    }
    if ($("fullLoopProfileBtns")) {
      for (const btn of $("fullLoopProfileBtns").querySelectorAll("[data-loop-profile]")) {
        btn.addEventListener("click", async () => {
          const lp = btn.dataset.loopProfile;
          try {
            const res = await postJson("/api/params", { params: { full_loop_profile: lp } });
            if (res.params) syncTuningSliders(res.params);
            renderCourseList(liveState.course_stages || [], lp, liveState.full_loop_elapsed_s || 0);
            showToast(`全赛道档位已切换为：${lp === "race_60s" ? "60s 竞速档 (race_60s)" : "稳赛档 (safe)"}`);
          } catch (e) {
            showToast(`切换全赛道档位失败：${e.message}`);
          }
        });
      }
    }
    for (const sl of $("slidersBox").querySelectorAll("input[type='range']")) {
      sl.addEventListener("input", () => {
        const key = sl.dataset.key;
        const val = parseFloat(sl.value);
        updateSliderLabel(key, val);
        queueParamUpdate(key, val);
      });
    }
    $("btnResetParams").addEventListener("click", async () => {
      clearTimeout(paramFlushTimer);
      pendingParamPatch = {};
      dirtyParamKeys.clear();
      try {
        const res = await postJson("/api/params", { preset: "default" });
        if (res.params) syncTuningSliders(res.params);
        showToast("已恢复默认比赛参数");
      } catch (e) {
        showToast(e.message);
      }
    });
    $("btnExportYaml").addEventListener("click", async () => {
      await flushParamPatch();
      try {
        const resp = await fetch("/api/params/yaml");
        $("yamlPreview").textContent = await resp.text();
        $("yamlModal").classList.remove("is-hidden");
      } catch (e) {
        showToast(e.message);
      }
    });
    $("btnCopyYaml").addEventListener("click", () => {
      navigator.clipboard?.writeText($("yamlPreview").textContent || "");
      showToast("已复制 YAML 到剪贴板");
    });

    // Teleop Pad Buttons & Virtual Joystick
    for (const btn of document.querySelectorAll(".tp-key")) {
      const k = btn.dataset.teleop;
      const sendDir = (ev) => {
        if (ev) ev.preventDefault();
        if (k === "stop") {
          sendTeleopZero();
          return;
        }
        if (liveState && liveState.mode !== "manual") {
          postJson("/api/mode", { mode: "manual" }).catch(() => {});
        }
        const p = getEffectiveTeleopLimits();
        const vx = k === "w" ? p.vx_max * 0.75 : k === "s" ? -p.vx_max * 0.55 : 0;
        const vy = k === "a" ? p.vy_max * 0.75 : k === "d" ? -p.vy_max * 0.75 : 0;
        const wz = k === "q" ? p.wz_max * 0.80 : k === "e" ? -p.wz_max * 0.80 : 0;
        btn.classList.add("pressed");
        teleopActive = true;
        postJson("/api/teleop", { vx, vy, wz }).catch(() => {});
      };
      if (k === "stop") {
        btn.addEventListener("click", sendDir);
      } else {
        btn.addEventListener("pointerdown", sendDir);
        btn.addEventListener("pointerup", sendTeleopZero);
        btn.addEventListener("pointercancel", sendTeleopZero);
        btn.addEventListener("pointerleave", (ev) => {
          if (ev.buttons === 1 || btn.classList.contains("pressed")) sendTeleopZero();
        });
      }
    }

    const joy = $("virtualJoystick");
    const knob = $("joyKnob");
    const updateJoystickFromEvent = (ev) => {
      const r = joy.getBoundingClientRect();
      const maxR = r.width / 2 - 18;
      let dx = ev.clientX - (r.left + r.width / 2);
      let dy = ev.clientY - (r.top + r.height / 2);
      const dist = Math.hypot(dx, dy);
      if (dist > maxR) {
        dx = (dx / dist) * maxR;
        dy = (dy / dist) * maxR;
      }
      knob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
      const p = getEffectiveTeleopLimits();
      const vx = (-dy / maxR) * p.vx_max;
      const vy = (-dx / maxR) * p.vy_max;
      teleopActive = true;
      postJson("/api/teleop", { vx, vy, wz: 0 }).catch(() => {});
    };
    joy.addEventListener("pointerdown", (ev) => {
      if (!liveState || liveState.mode !== "manual") {
        showToast("虚拟摇杆仅手动模式可操作，可先点「切到手动」或按 WASD 接管");
        return;
      }
      ev.preventDefault();
      joyDragging = true;
      joyPointerId = ev.pointerId;
      joy.setPointerCapture(ev.pointerId);
      updateJoystickFromEvent(ev);
    });
    joy.addEventListener("pointermove", (ev) => {
      if (!joyDragging || ev.pointerId !== joyPointerId) return;
      updateJoystickFromEvent(ev);
    });
    joy.addEventListener("pointerup", () => { if (joyDragging) stopJoystickAndZero(); });
    joy.addEventListener("pointercancel", () => { if (joyDragging) stopJoystickAndZero(); });

    // Fault Injection & RViz2 inside Diagnostics Tab
    $("btnJumpAlertDetail").addEventListener("click", () => {
      renderAlertPopoverContent(liveState);
      openPopover("alertPopover", $("alertBanner"), { align: "left" });
    });
    $("btnNan1s").addEventListener("click", () => {
      postJson("/api/faults", { action: "nan_1s" }).then(() => showToast("已注入 1 s 全 NaN 盲区"));
    });
    $("btnNanToggle").addEventListener("click", () => {
      postJson("/api/faults", { action: "nan_toggle" });
    });
    $("btnDrop1s").addEventListener("click", () => {
      postJson("/api/faults", { action: "drop_1s" }).then(() => showToast("已注入 1 s 相机丢帧"));
    });
    $("btnDropToggle").addEventListener("click", () => {
      postJson("/api/faults", { action: "drop_toggle" });
    });
    $("btnInjectOdom").addEventListener("click", () => {
      const dx = parseFloat($("inOdomDx").value) || 0;
      const dy = parseFloat($("inOdomDy").value) || 0;
      const dyaw_deg = parseFloat($("inOdomDyaw").value) || 0;
      postJson("/api/faults", { action: "odom_offset", dx, dy, dyaw_deg })
        .then(() => showToast(`已叠加 Odom 偏移 (${dx}m, ${dy}m, ${dyaw_deg}°)`));
    });
    const applyD435iNoise = async (presetOverride = null) => {
      const curPreset = (liveState && liveState.d435i_noise && liveState.d435i_noise.preset) || "ideal";
      const preset = presetOverride || curPreset;
      const seed = parseInt($("inD435iSeed")?.value || "202705", 10) || 202705;
      try {
        const res = await postJson("/api/faults", { action: "d435i_noise", preset, seed });
        if (res && res.faults) syncFaultControls(res.faults, res.d435i_noise || null);
        if (snapshotOnly) {
          loadStreamImage($("imgPrimary"), primaryView, $("primaryStatusOverlay"));
          if (videoMode !== "single") loadStreamImage($("imgSecondary"), secondaryView, $("secondaryStatusOverlay"));
        }
        showToast(`D435i 深度噪声已设为：${preset} (seed=${seed})`);
      } catch (e) {
        showToast(`切换 D435i 噪声失败：${e.message}`);
      }
    };
    if ($("d435iNoiseBtns")) {
      for (const btn of $("d435iNoiseBtns").querySelectorAll("[data-noise-preset]")) {
        btn.addEventListener("click", () => applyD435iNoise(btn.dataset.noisePreset));
      }
    }
    if ($("btnApplyD435iSeed")) {
      $("btnApplyD435iSeed").addEventListener("click", () => applyD435iNoise(null));
    }
    $("btnClearFaults").addEventListener("click", () => {
      postJson("/api/faults", { action: "clear_all" }).then((res) => {
        if (res && res.faults) syncFaultControls(res.faults, res.d435i_noise || null);
        showToast("已清除全部注入故障与深度噪声");
      });
    });

    $("btnRvizLaunch").addEventListener("click", async () => {
      try {
        rvizInfo = await postJson("/api/rviz", { action: "launch" });
        renderRvizSection(rvizInfo);
        showToast("已启动 RViz2");
      } catch (e) {
        showToast(`RViz2 启动受限：${e.message}`, { duration: 4000 });
      }
    });
    $("btnRvizStop").addEventListener("click", async () => {
      rvizInfo = await postJson("/api/rviz", { action: "stop" });
      renderRvizSection(rvizInfo);
      showToast("已关闭 RViz2");
    });
    $("btnCopyRvizCmd").addEventListener("click", () => {
      navigator.clipboard?.writeText($("rvizCmd1").textContent || "");
      showToast("已复制 RViz2 启动命令");
    });

    // Popover & Modal Close Buttons & Outside Click
    for (const btn of document.querySelectorAll("[data-close-pop]")) {
      btn.addEventListener("click", () => closePopover({ restoreFocus: true }));
    }
    for (const btn of document.querySelectorAll("[data-close-modal]")) {
      btn.addEventListener("click", () => $(btn.dataset.closeModal).classList.add("is-hidden"));
    }
    $("yamlModal").addEventListener("click", (ev) => {
      if (ev.target === $("yamlModal")) $("yamlModal").classList.add("is-hidden");
    });
    document.addEventListener("mousedown", (ev) => {
      if (!activePopoverId) return;
      const pop = $(activePopoverId);
      if (pop && pop.contains(ev.target)) return;
      if (popoverTriggerEl && popoverTriggerEl.contains(ev.target)) return;
      closePopover({ restoreFocus: false });
    });

    // Global Keyboard Shortcuts (Focus-Safe & Layered Esc)
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (!$("yamlModal").classList.contains("is-hidden")) {
          $("yamlModal").classList.add("is-hidden");
          return;
        }
        if (activePopoverId) {
          closePopover({ restoreFocus: true });
          return;
        }
        if (drawerOpen) {
          closeDrawer({ restoreFocus: true });
          return;
        }
        return;
      }

      // Never hijack typing/select/popover/modal focus!
      if (isTextControlFocused(ev.target)) return;
      if (!$("yamlModal").classList.contains("is-hidden")) return;
      if (activePopoverId) return;

      const key = ev.key.toLowerCase();
      if (key === "p") {
        ev.preventDefault();
        $("btnPlayPause").click();
        return;
      }
      if (["w", "a", "s", "d", "q", "e", " "].includes(key)) {
        ev.preventDefault();
        if (key === " ") {
          sendTeleopZero();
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

    // Safety Zeroing on Window Blur / Hidden Tab
    window.addEventListener("blur", () => {
      if (joyDragging) stopJoystickAndZero();
      else if (pressedKeys.size > 0 || teleopActive) sendTeleopZero();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && (joyDragging || pressedKeys.size > 0 || teleopActive)) {
        if (joyDragging) stopJoystickAndZero();
        else sendTeleopZero();
      }
    });
  }

  // =========================================================================
  // 2D Map Modes & Rendering (175 px/m Default Follow, Unclipped Fit)
  // =========================================================================

  function setMapMode(mode) {
    cam2d.mode = mode;
    if (mode === "fit") fitArenaView();
    updateMapModeButtons();
  }

  function updateMapModeButtons() {
    $("btnFollowDog").classList.toggle("active", cam2d.mode === "follow");
    $("btnFitArena").classList.toggle("active", cam2d.mode === "fit");
  }

  function zoomMap(factor) {
    if (cam2d.mode === "fit") {
      cam2d.mode = "free";
      updateMapModeButtons();
    }
    cam2d.scale = Math.max(12, Math.min(480, cam2d.scale * factor));
    drawArena2D();
  }

  function fitArenaView() {
    const cv = $("arenaCanvas");
    const rect = cv.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    // Allow scale below 30 px/m on narrow panes so 14x6m arena is NEVER clipped
    const padX = 28;
    const padY = 64; // Reserve top/bottom floating corner pills
    const sx = Math.max(8, rect.width - padX) / 14.3;
    const sy = Math.max(8, rect.height - padY) / 6.3;
    cam2d.scale = Math.max(8, Math.min(sx, sy));
    cam2d.cx = 0.0;
    cam2d.cy = 0.0;
  }

  function isWorldPointVisible(wx, wy) {
    const rect = $("arenaCanvas").getBoundingClientRect();
    const sx = rect.width / 2 + (wx - cam2d.cx) * cam2d.scale;
    const sy = rect.height / 2 - (wy - cam2d.cy) * cam2d.scale;
    return sx >= 24 && sx <= rect.width - 24 && sy >= 44 && sy <= rect.height - 44;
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

  let hatchPatternCache = null;
  function getFaultHatchPattern(ctx) {
    if (hatchPatternCache) return hatchPatternCache;
    const pcv = document.createElement("canvas");
    pcv.width = 12;
    pcv.height = 12;
    const pctx = pcv.getContext("2d");
    pctx.fillStyle = "rgba(239, 68, 68, 0.14)";
    pctx.fillRect(0, 0, 12, 12);
    pctx.strokeStyle = "rgba(248, 113, 113, 0.55)";
    pctx.lineWidth = 1.4;
    pctx.beginPath();
    pctx.moveTo(0, 12);
    pctx.lineTo(12, 0);
    pctx.stroke();
    hatchPatternCache = ctx.createPattern(pcv, "repeat");
    return hatchPatternCache;
  }

  function drawArena2D() {
    const cv = $("arenaCanvas");
    if (!arenaData || !cv) return;
    const { w, h, dpr } = resizeCanvasToDisplaySize(cv);
    if (w < 4 || h < 4) return;
    const ctx = cv.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    if (cam2d.mode === "follow" && liveState && liveState.gt_pose) {
      const dx = liveState.gt_pose.x - cam2d.cx;
      const dy = liveState.gt_pose.y - cam2d.cy;
      if (Math.hypot(dx, dy) > 1.2 || snapshotOnly) {
        cam2d.cx = liveState.gt_pose.x;
        cam2d.cy = liveState.gt_pose.y;
      } else {
        cam2d.cx += dx * 0.18;
        cam2d.cy += dy * 0.18;
      }
    }

    const toX = (wx) => w / 2 + (wx - cam2d.cx) * cam2d.scale;
    const toY = (wy) => h / 2 - (wy - cam2d.cy) * cam2d.scale;
    const toS = (m) => m * cam2d.scale;

    // Background
    ctx.fillStyle = "#0D1117";
    ctx.fillRect(0, 0, w, h);

    const g = arenaData.geometry;
    const ar = g.arena;

    // Desaturated arena floor (14m x 6m)
    ctx.fillStyle = "#131922";
    ctx.fillRect(toX(ar.xmin), toY(ar.ymax), toS(ar.xmax - ar.xmin), toS(ar.ymax - ar.ymin));

    // Faint 1m grid
    ctx.strokeStyle = "rgba(164, 177, 194, 0.08)";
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

    // Arena outer border (desaturated warm slate so robot stands out)
    ctx.strokeStyle = "#8C7D4A";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(toX(ar.xmin), toY(ar.ymax), toS(ar.xmax - ar.xmin), toS(ar.ymax - ar.ymin));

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

    function drawPoly(pts, fill, stroke) {
      if (!pts || !pts.length) return;
      ctx.beginPath();
      ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]));
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
    }

    // Bottom Layer: Desaturated Obstacles
    drawPoly(g.gravel_poly, "rgba(148, 163, 184, 0.16)", "rgba(148,163,184,0.32)");
    drawPoly(g.wood_poly, "rgba(146, 102, 54, 0.20)", "rgba(180,130,72,0.35)");
    for (const pw of g.pit_walls || []) {
      drawBox(pw.x, pw.y, pw.hx, pw.hy, pw.yaw || 0, "#244336", "#4B7A65", 1);
    }

    for (const b of g.boxes || []) {
      let fill = "rgba(45, 95, 74, 0.34)";
      let stroke = "#4B8B6F";
      if (b.name === "platform_04") { fill = "rgba(42, 105, 86, 0.38)"; stroke = "#4FA385"; }
      else if (b.name === "high_wall_00") { fill = "rgba(153, 68, 68, 0.42)"; stroke = "#B96767"; }
      else if (b.name.startsWith("platform_0")) { fill = "rgba(40, 96, 104, 0.35)"; stroke = "#4D9CA6"; }
      drawBox(b.x, b.y, b.hx, b.hy, b.yaw || 0, fill, stroke, 1.3);
    }

    if (g.platform_gap) {
      const pg = g.platform_gap;
      drawBox(pg.x, pg.y, pg.hx, pg.hy, 0, "rgba(185, 72, 88, 0.22)", "#B95866", 1.2);
    }

    if (g.ramp) {
      const r = g.ramp;
      drawBox(r.x, r.y, r.hx, r.hy, 0, "rgba(56, 112, 148, 0.24)", "#5691B8", 1.3);
      ctx.strokeStyle = "#79AED2";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(toX(r.x), toY(r.y - 0.30));
      ctx.lineTo(toX(r.x), toY(r.y + 0.30));
      ctx.lineTo(toX(r.x - 0.11), toY(r.y + 0.16));
      ctx.moveTo(toX(r.x), toY(r.y + 0.30));
      ctx.lineTo(toX(r.x + 0.11), toY(r.y + 0.16));
      ctx.stroke();
    }

    for (const sz of g.start_zones || []) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      drawBox(sz.x, sz.y, sz.hx, sz.hy, 0, "rgba(164, 146, 86, 0.10)", "#A66A6A", 1.3);
      ctx.restore();
    }

    for (const st of g.stepping_stones || []) {
      drawBox(st.x, st.y, st.hx, st.hy, 0, st.is_platform ? "rgba(45, 95, 74, 0.26)" : "rgba(62, 115, 88, 0.38)", "#4B8B6F", 1);
    }

    for (const t of g.tires || []) {
      ctx.beginPath();
      ctx.arc(toX(t.x), toY(t.y), toS(t.r_outer), 0, Math.PI * 2);
      ctx.fillStyle = "rgba(30, 38, 50, 0.92)";
      ctx.fill();
      ctx.strokeStyle = "#6B7C93";
      ctx.lineWidth = Math.max(1.3, toS(0.055));
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(toX(t.x), toY(t.y), toS(t.r_inner), 0, Math.PI * 2);
      ctx.fillStyle = "#131922";
      ctx.fill();
    }

    if (g.limit_frame) {
      const lf = g.limit_frame;
      ctx.save();
      ctx.setLineDash([4, 3]);
      drawBox(lf.x, lf.y, lf.hx, lf.hy, 0, "rgba(180, 130, 56, 0.12)", "#A68246", 1.4);
      ctx.restore();
    }

    for (const c of g.required_circles || []) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(toX(c.x), toY(c.y), toS(c.radius), 0, Math.PI * 2);
      ctx.fillStyle = "rgba(185, 72, 92, 0.10)";
      ctx.fill();
      ctx.strokeStyle = "#B85C6E";
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#D18D9A";
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(c.name, toX(c.x), toY(c.y) + 4);
    }

    for (const pl of g.poles || []) {
      ctx.beginPath();
      ctx.arc(toX(pl.x), toY(pl.y), Math.max(2.5, toS(pl.radius)), 0, Math.PI * 2);
      ctx.fillStyle = "#3B9C6B";
      ctx.fill();
      ctx.strokeStyle = "#9CD9B9";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    if (cam2d.scale >= 24) {
      ctx.fillStyle = "rgba(164, 177, 194, 0.72)";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      const labels = [
        [-2.0, 2.58, "独木桥"],
        [1.2, 2.58, "高墙 30cm"],
        [4.55, 2.58, "梅花桩"],
        [-5.70, 2.64, "L 砖木坑"],
        [-6.20, -1.10, "20°斜坡"],
        [-5.18, -2.62, "P08 / 断口"],
        [-6.20, -2.00, "启动区 2"],
        [-4.32, -1.45, "楼梯"],
        [-2.00, -2.68, "轮胎阵"],
        [1.00, -2.64, "限高框 29cm"],
        [4.65, -2.58, "L 形 6 桩"],
        [0.0, -0.58, "启动区 1"],
      ];
      for (const [lx, ly, txt] of labels) {
        ctx.fillText(txt, toX(lx), toY(ly));
      }
    }

    // Middle & Top Layers: Planned Path, Trajectories, FOV, Raw Odom, Corrected Map, True Robot
    if (liveState && liveState.gt_pose) {
      const gt = liveState.gt_pose;
      const odom = liveState.odom_pose || gt;
      const rawOdom = liveState.raw_odom_pose || odom;
      const mapEst = liveState.map_pose || odom;
      const faults = liveState.faults || {};

      // Static exclusion boxes (9-segment full-loop bypass keep-out zones)
      const exBoxes = liveState.exclusion_boxes || [];
      if (exBoxes.length > 0) {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.fillStyle = "rgba(244, 63, 94, 0.10)";
        ctx.strokeStyle = "rgba(244, 63, 94, 0.72)";
        ctx.lineWidth = 1.4;
        ctx.font = "10px ui-monospace, monospace";
        for (const eb of exBoxes) {
          const r = eb.rect;
          if (!r || r.length !== 4) continue;
          const x1 = toX(r[0]), y1 = toY(r[3]);
          const w = toX(r[2]) - x1, h = toY(r[1]) - y1;
          ctx.fillRect(x1, y1, w, h);
          ctx.strokeRect(x1, y1, w, h);
        }
        ctx.restore();
      }

      // Planned path (lime dotted)
      const pathPts = liveState.planned_path || [];
      if (pathPts.length >= 2) {
        ctx.save();
        ctx.setLineDash([3, 4]);
        ctx.strokeStyle = "#84CC16";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(toX(pathPts[0][0]), toY(pathPts[0][1]));
        for (let i = 1; i < pathPts.length; i++) ctx.lineTo(toX(pathPts[i][0]), toY(pathPts[i][1]));
        ctx.stroke();
        ctx.restore();
      }

      // Real Vision Debug 2D Point Cloud & C++ Detector Locked Geometry (odom-projected!)
      const vd = liveState.vision_debug;
      if (vd && vd.config && vd.config.enabled && vd.config.map_points) {
        const gPts = vd.map_ground_pts || [];
        if (gPts.length > 0) {
          ctx.fillStyle = "rgba(46, 204, 113, 0.45)";
          for (let i = 0; i < gPts.length; i++) {
            ctx.fillRect(toX(gPts[i][0]) - 1.2, toY(gPts[i][1]) - 1.2, 2.4, 2.4);
          }
        }
        const oPts = vd.map_obs_pts || [];
        if (oPts.length > 0) {
          ctx.fillStyle = "rgba(255, 112, 42, 0.88)";
          for (let i = 0; i < oPts.length; i++) {
            ctx.beginPath();
            ctx.arc(toX(oPts[i][0]), toY(oPts[i][1]), 2.3, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        for (const mg of vd.map_geoms || []) {
          ctx.save();
          if (mg.type === "bridge") {
            const col = mg.locked ? "#38E8FF" : "#FACC15";
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.0;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(toX(mg.left[0][0]), toY(mg.left[0][1]));
            ctx.lineTo(toX(mg.left[1][0]), toY(mg.left[1][1]));
            ctx.lineTo(toX(mg.right[1][0]), toY(mg.right[1][1]));
            ctx.lineTo(toX(mg.right[0][0]), toY(mg.right[0][1]));
            ctx.closePath();
            ctx.stroke();

            ctx.strokeStyle = "#84F54C";
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(toX(mg.center[0][0]), toY(mg.center[0][1]));
            ctx.lineTo(toX(mg.center[1][0]), toY(mg.center[1][1]));
            ctx.stroke();

            if (mg.entrance) {
              ctx.setLineDash([]);
              ctx.fillStyle = col;
              ctx.beginPath();
              ctx.arc(toX(mg.entrance[0]), toY(mg.entrance[1]), 4, 0, Math.PI * 2);
              ctx.fill();
              ctx.font = "600 11px ui-monospace, monospace";
              ctx.textAlign = "left";
              ctx.fillText(mg.label || "Bridge", toX(mg.entrance[0]) + 6, toY(mg.entrance[1]) - 6);
            }
          } else if (mg.type === "poles") {
            for (const pl of mg.poles || []) {
              const col = pl.is_corner ? "#FACC15" : (pl.locked ? "#38E8FF" : "#FB923C");
              ctx.strokeStyle = col;
              ctx.lineWidth = 2.0;
              ctx.setLineDash([3, 2]);
              ctx.beginPath();
              ctx.arc(toX(pl.x), toY(pl.y), Math.max(5.5, toS(pl.r + 0.03)), 0, Math.PI * 2);
              ctx.stroke();
              ctx.fillStyle = col;
              ctx.font = "600 11px ui-monospace, monospace";
              ctx.textAlign = "center";
              ctx.fillText(pl.label || "P", toX(pl.x), toY(pl.y) - Math.max(8, toS(pl.r + 0.06)));
            }
          } else if (mg.type === "circles") {
            ctx.strokeStyle = "#F472B6";
            ctx.lineWidth = 1.4;
            ctx.setLineDash([3, 3]);
            for (const ci of mg.circles || []) {
              ctx.beginPath();
              ctx.arc(toX(ci.x), toY(ci.y), Math.max(6, toS(ci.r)), 0, Math.PI * 2);
              ctx.stroke();
            }
          } else if (mg.type === "front_axis") {
            const col = mg.locked ? "#38E8FF" : "#FACC15";
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.2;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(toX(mg.front[0][0]), toY(mg.front[0][1]));
            ctx.lineTo(toX(mg.front[1][0]), toY(mg.front[1][1]));
            ctx.stroke();
            ctx.strokeStyle = "#84F54C";
            ctx.beginPath();
            ctx.moveTo(toX(mg.axis[0][0]), toY(mg.axis[0][1]));
            ctx.lineTo(toX(mg.axis[1][0]), toY(mg.axis[1][1]));
            ctx.stroke();
            ctx.fillStyle = col;
            ctx.font = "600 11px ui-monospace, monospace";
            ctx.textAlign = "left";
            ctx.fillText(mg.label || "", toX(mg.axis[0][0]) + 6, toY(mg.axis[0][1]) - 6);
          }
          ctx.restore();
        }
      }

      // Triple trajectories: raw odom (amber dashed), corrected map (green), GT (cyan)
      if (cam2d.showTraj) {
        const tRaw = liveState.traj_raw_odom || liveState.traj_odom || [];
        if (tRaw.length >= 2) {
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = "rgba(245, 158, 11, 0.78)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(toX(tRaw[0][0]), toY(tRaw[0][1]));
          for (let i = 1; i < tRaw.length; i++) ctx.lineTo(toX(tRaw[i][0]), toY(tRaw[i][1]));
          ctx.stroke();
          ctx.restore();
        }
        const tMap = liveState.traj_odom || [];
        if (tMap.length >= 2) {
          ctx.strokeStyle = "rgba(34, 197, 94, 0.85)";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(toX(tMap[0][0]), toY(tMap[0][1]));
          for (let i = 1; i < tMap.length; i++) ctx.lineTo(toX(tMap[i][0]), toY(tMap[i][1]));
          ctx.stroke();
        }
        const tTrue = liveState.traj_true || [];
        if (tTrue.length >= 2) {
          ctx.strokeStyle = "rgba(56, 189, 248, 0.88)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(toX(tTrue[0][0]), toY(tTrue[0][1]));
          for (let i = 1; i < tTrue.length; i++) ctx.lineTo(toX(tTrue[i][0]), toY(tTrue[i][1]));
          ctx.stroke();
        }
      }

      // D435i FOV Wedge (Hatch + Text label when blind/dropped!)
      if (cam2d.showFov) {
        const halfFov = ((g.d435i_fov_deg || 88.8) * Math.PI) / 360.0;
        const range = g.d435i_range_m || 3.5;
        const camX = gt.x + 0.28 * Math.cos(gt.yaw_rad);
        const camY = gt.y + 0.28 * Math.sin(gt.yaw_rad);
        const isFaulted = Boolean(faults.nan_blind_active || faults.cam_drop_active);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(toX(camX), toY(camY));
        ctx.arc(toX(camX), toY(camY), toS(range), -gt.yaw_rad - halfFov, -gt.yaw_rad + halfFov);
        ctx.closePath();
        if (isFaulted) {
          ctx.fillStyle = getFaultHatchPattern(ctx);
          ctx.strokeStyle = "rgba(248, 113, 113, 0.78)";
          ctx.setLineDash([5, 3]);
        } else {
          ctx.fillStyle = "rgba(96, 165, 250, 0.09)";
          ctx.strokeStyle = "rgba(96, 165, 250, 0.42)";
        }
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.restore();

        if (isFaulted) {
          const lx = camX + 0.95 * Math.cos(gt.yaw_rad);
          const ly = camY + 0.95 * Math.sin(gt.yaw_rad);
          ctx.fillStyle = "#FCA5A5";
          ctx.font = "600 12px sans-serif";
          ctx.textAlign = "center";
          const fTxt = faults.cam_drop_active ? "注入丢帧" : "全 NaN 盲区";
          ctx.fillText(fTxt, toX(lx), toY(ly));
        }
      }

      // 1. Raw uncorrected odom robot ghost (amber dashed)
      drawRobotOutline(ctx, toX, toY, toS, rawOdom.x, rawOdom.y, rawOdom.yaw_rad, "raw_odom");

      // Drift connector line between GT and Raw Odom
      if (Math.hypot(rawOdom.x - gt.x, rawOdom.y - gt.y) > 0.01) {
        ctx.save();
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 1.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(toX(gt.x), toY(gt.y));
        ctx.lineTo(toX(rawOdom.x), toY(rawOdom.y));
        ctx.stroke();
        ctx.restore();
      }

      // 2. Relocalized corrected map pose (bright green solid box)
      drawRobotOutline(ctx, toX, toY, toS, mapEst.x, mapEst.y, mapEst.yaw_rad, "map_est");

      // 3. True robot (cyan solid + heading + 4 green feet + 4 yellow rear-bent shanks)
      drawRobotOutline(ctx, toX, toY, toS, gt.x, gt.y, gt.yaw_rad, "gt");
      const feet = liveState.feet_map || {};
      const shanks = liveState.shanks_map || {};
      for (const leg of ["FL", "FR", "RR", "RL"]) {
        const fxy = feet[leg];
        const sxy = shanks[leg];
        if (sxy && fxy) {
          ctx.strokeStyle = "#FACC15";
          ctx.lineWidth = Math.max(2, toS(0.018));
          ctx.beginPath();
          ctx.moveTo(toX(sxy[0]), toY(sxy[1]));
          ctx.lineTo(toX(fxy[0]), toY(fxy[1]));
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(toX(sxy[0]), toY(sxy[1]), Math.max(2.6, toS(0.022)), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(250, 204, 21, 0.36)";
          ctx.fill();
          ctx.strokeStyle = "#FACC15";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
        if (fxy) {
          ctx.beginPath();
          ctx.arc(toX(fxy[0]), toY(fxy[1]), Math.max(3.2, toS(0.024)), 0, Math.PI * 2);
          ctx.fillStyle = "#34D399";
          ctx.fill();
          ctx.strokeStyle = "#064E3B";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
    }

    ctx.restore();
  }

  function drawRobotOutline(ctx, toX, toY, toS, x, y, yaw, kind) {
    ctx.save();
    ctx.translate(toX(x), toY(y));
    ctx.rotate(-yaw);
    const hl = kind === "map_est" ? 0.245 : 0.23; // slightly larger outer frame for map_est so alignment with GT is crystal clear
    const hw = kind === "map_est" ? 0.155 : 0.14;
    if (kind === "raw_odom" || kind === true) {
      ctx.setLineDash([5, 3]);
      ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 2.0;
    } else if (kind === "map_est") {
      ctx.fillStyle = "rgba(34, 197, 94, 0.12)";
      ctx.strokeStyle = "#22C55E";
      ctx.lineWidth = 2.2;
    } else {
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 2.2;
    }
    ctx.fillRect(-toS(hl), -toS(hw), toS(2 * hl), toS(2 * hw));
    ctx.strokeRect(-toS(hl), -toS(hw), toS(2 * hl), toS(2 * hw));

    // Heading arrow (+X)
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(toS(hl + 0.11), 0);
    ctx.lineTo(toS(hl + 0.02), -toS(0.055));
    ctx.moveTo(toS(hl + 0.11), 0);
    ctx.lineTo(toS(hl + 0.02), toS(0.055));
    ctx.stroke();
    ctx.restore();
  }

  // =========================================================================
  // 10s Waveforms (STRICTLY Stopped When Diagnostics Tab Hidden!)
  // =========================================================================

  function drawWaveformsIfVisible() {
    if (!drawerOpen || activeDrawerTab !== "diag") return;
    if (!liveState || !liveState.waveforms) return;
    const data = liveState.waveforms;
    const tlim = getEffectiveTeleopLimits();
    const velHi = Math.max(0.9, Math.ceil((tlim.vx_max + 0.1) * 5) / 5);
    const velLo = -Math.max(0.4, Math.min(1.5, velHi * 0.5));
    drawChart("waveVel", data, [
      { key: "vx_cmd", color: "#38BDF8", dash: [4, 3] },
      { key: "vx_act", color: "#22C55E" },
    ], velLo, velHi, "m/s");

    drawChart("waveRpy", data, [
      { key: "pitch_deg", color: "#F59E0B" },
      { key: "roll_deg", color: "#C084FC" },
    ], -25, 25, "°");

    drawChart("waveOdom", data, [
      { key: "odom_conf", color: "#38BDF8", scale: 1.0 },
      { key: "stance_legs", color: "#22C55E", scale: 0.25 },
      { key: "drift_2d_cm", color: "#EF4444", scale: 0.02 },
    ], 0, 1.05, "");
  }

  function drawChart(canvasId, samples, series, ymin, ymax, unit) {
    const cv = $(canvasId);
    if (!cv) return;
    const { w, h, dpr } = resizeCanvasToDisplaySize(cv);
    if (w < 4 || h < 4) return;
    const ctx = cv.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#0D1117";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(164, 177, 194, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (ymin < 0 && ymax > 0) {
      const zy = h - ((0 - ymin) / (ymax - ymin)) * h;
      ctx.strokeStyle = "rgba(164, 177, 194, 0.28)";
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

    ctx.fillStyle = "rgba(164, 177, 194, 0.65)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(`${ymax}${unit}`, 4, 10);
    ctx.fillText(`${ymin}${unit}`, 4, h - 3);
    ctx.restore();
  }

  // =========================================================================
  // Main Animation Loop (Coalesced SSE Flush + 60fps Canvas)
  // =========================================================================

  function renderLoop() {
    if (pendingState !== null) {
      const st = pendingState;
      pendingState = null;
      applyState(st);
    }
    drawArena2D();
    drawWaveformsIfVisible();
    requestAnimationFrame(renderLoop);
  }

  // =========================================================================
  // Verification Hook (Read-Only Introspection + Synthetic Replay for Audits)
  // =========================================================================

  window.__WORKBENCH_TEST__ = {
    getState: () => liveState,
    getUiMeta: () => ({
      drawerOpen,
      activeDrawerTab,
      videoMode,
      primaryView,
      secondaryView,
      preferredSplit,
      mapMode: cam2d.mode,
      mapScale: cam2d.scale,
      sseConnected,
      dataStale,
    }),
    applySyntheticState: (patch, opts = {}) => {
      if (opts.disconnected !== undefined) {
        sseConnected = !opts.disconnected;
        dataStale = Boolean(opts.disconnected);
      }
      const merged = Object.assign({}, liveState || {}, patch);
      applyState(merged);
      drawArena2D();
      drawWaveformsIfVisible();
    },
    openDrawer: (tab) => openDrawer(tab || "tuning"),
    closeDrawer: () => closeDrawer(),
    openTp: () => openTpPopover(),
    setMapMode: (m) => { setMapMode(m); drawArena2D(); },
    setVideoMode: (m) => updateVideoLayoutMode(m, { syncBackend: true }),
    setPrimaryView: (v) => setPrimaryView(v),
    swapViews: () => swapPrimarySecondary(),
    setSplit: (r) => setPreferredSplit(r),
    setVisionDebug: (patch) => updateVisionDebug(patch),
  };

  window.addEventListener("DOMContentLoaded", init);
})();
