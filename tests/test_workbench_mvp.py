"""
ROBOCON 四足仿真本地 Web 调参工作台 MVP 端到端单测与冒烟验收。

覆盖：
1. Robocon2027.xml 赛场几何解析与全部 TP 预设点位；
2. 后端 HTTP 服务拉起、静态前端资源、/api/arena、/api/state、/api/rviz/status；
3. 全量快捷 TP 矩阵（零穿模/零崩溃/零跌倒）+ 随机扰动；
4. 手动遥控、5 类单关自主技能与全赛道 traverse/bypass 串跑模式切换；
5. 三档速度预设、滑块调参（含 brief_flight_max_ticks）、YAML 导出与恢复默认；
6. 故障注入（全 NaN 深度 1s/开关、相机丢帧、人为里程计偏移）；
7. 5 路视角 JPEG/MJPEG 帧非空；
8. 一键录屏产出合法非空 MP4。
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import pytest
import yaml

from tools.workbench.arena_map import TP_PRESETS, parse_robocon_arena_geometry
from tools.workbench.params import SPEED_PRESETS, default_params
from tools.workbench.server import WorkbenchServer
from tools.workbench.sim_engine import VALID_VIEWS


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, bytes, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _http_post_json(url: str, payload: dict, timeout: float = 10.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_arena_geometry_and_params_unit() -> None:
    geom = parse_robocon_arena_geometry()
    assert geom["arena"] == {"xmin": -7.0, "xmax": 7.0, "ymin": -3.0, "ymax": 3.0}
    assert len(geom["poles"]) == 6
    assert len(geom["required_circles"]) == 3
    assert len(geom["tires"]) == 8
    assert len(geom["start_zones"]) == 2
    assert len(geom["pit_walls"]) == 7
    assert geom["ramp"] is not None
    assert geom["d435i_fov_deg"] == pytest.approx(88.8)

    p = default_params()
    assert p.brief_flight_max_ticks == 0
    yml_txt = p.to_yaml_text()
    parsed = yaml.safe_load(yml_txt)
    assert parsed["tracker"]["brief_flight_max_ticks"] == 0
    assert set(SPEED_PRESETS.keys()) == {"conservative", "standard", "racing"}


@pytest.fixture(scope="module")
def workbench_server() -> WorkbenchServer:
    srv = WorkbenchServer(host="127.0.0.1", port=0, initial_preset="start_zone_1", start_paused=True)
    srv.start_background()
    try:
        yield srv
    finally:
        srv.close()


def test_http_static_arena_and_state(workbench_server: WorkbenchServer) -> None:
    base = workbench_server.url.rstrip("/")

    for path, expected_ct in (
        ("/", "text/html"),
        ("/static/style.css", "text/css"),
        ("/static/app.js", "javascript"),
    ):
        status, body, ct = _http_get(base + path)
        assert status == 200
        assert len(body) > 200
        assert expected_ct in ct

    status, raw, _ = _http_get(base + "/api/arena")
    assert status == 200
    arena = json.loads(raw)
    assert len(arena["tp_presets"]) == len(TP_PRESETS)
    assert "rviz" in arena
    assert arena["rviz"]["running"] is False

    status, raw, _ = _http_get(base + "/api/state")
    assert status == 200
    st = json.loads(raw)
    assert st["mode"] == "manual"
    assert "gt_pose" in st and "odom_pose" in st and "drift" in st
    assert len(st["feet_map"]) == 4
    assert len(st["shanks_map"]) == 4

    # Dual-canvas v2 structural invariants: alert slot inside topbar, TP popover & default-closed drawer
    _, html_bytes, _ = _http_get(base + "/")
    html_txt = html_bytes.decode("utf-8")
    header_start = html_txt.index("<header")
    header_end = html_txt.index("</header>")
    alert_pos = html_txt.index('id="alertBanner"')
    assert header_start < alert_pos < header_end, "#alertBanner must live inside #topbar (zero layout shift)"
    assert 'id="tpPopover"' in html_txt
    assert 'id="toolsDrawer" class="tools-drawer is-closed"' in html_txt
    assert 'id="bottomBar"' in html_txt


def test_all_tp_presets_zero_crash_zero_interpenetration(workbench_server: WorkbenchServer) -> None:
    base = workbench_server.url.rstrip("/")
    for preset in TP_PRESETS:
        res = _http_post_json(
            base + "/api/tp",
            {"preset_id": preset.preset_id, "random_perturb": False},
        )
        assert res["ok"] is True
        # Step 4 ticks (80 ms) to verify stable stand with no penetration explosion
        for _ in range(4):
            _http_post_json(base + "/api/control", {"action": "step"})
        _, raw, _ = _http_get(base + "/api/state")
        st = json.loads(raw)
        gt = st["gt_pose"]
        assert abs(gt["roll_deg"]) < 25.0, f"{preset.preset_id} tilted roll={gt['roll_deg']}"
        assert abs(gt["pitch_deg"]) < 25.0, f"{preset.preset_id} tilted pitch={gt['pitch_deg']}"
        assert gt["z"] > preset.z - 0.12, f"{preset.preset_id} dropped too low z={gt['z']}"

    # Verify random perturbation applies bounded offset
    res_p = _http_post_json(
        base + "/api/tp",
        {"preset_id": "bridge_e2w", "random_perturb": True},
    )
    assert abs(res_p["perturbation"]["dx"]) <= 0.1001
    assert abs(res_p["perturbation"]["dy"]) <= 0.1001
    assert abs(res_p["perturbation"]["dyaw_deg"]) <= 10.01


def test_modes_params_yaml_and_faults(workbench_server: WorkbenchServer) -> None:
    base = workbench_server.url.rstrip("/")

    # 1. Manual teleop
    _http_post_json(base + "/api/tp", {"preset_id": "start_zone_1"})
    _http_post_json(base + "/api/mode", {"mode": "manual"})
    _http_post_json(base + "/api/teleop", {"vx": 0.35, "vy": 0.0, "wz": 0.1})
    for _ in range(5):
        _http_post_json(base + "/api/control", {"action": "step"})
    st = json.loads(_http_get(base + "/api/state")[1])
    assert st["cmd"]["vx"] == pytest.approx(0.35, abs=1e-2)

    # 2. Single skill modes
    for preset_id, mode in (
        ("bridge_e2w", "skill_bridge"),
        ("slalom_entry_a", "skill_slalom"),
        ("stairs_bottom", "skill_stairs"),
        ("ramp_top_down", "skill_ramp"),
        ("pit_entry", "skill_rough_pit"),
    ):
        _http_post_json(base + "/api/tp", {"preset_id": preset_id})
        r = _http_post_json(base + "/api/mode", {"mode": mode})
        assert r["mode"] == mode
        for _ in range(5):
            _http_post_json(base + "/api/control", {"action": "step"})

    # 3. Full course (9-segment smooth full-loop with bypass exclusion boxes + tire_array bypass)
    st0 = json.loads(_http_get(base + "/api/state")[1])
    assert len(st0["course_stages"]) == 9
    assert any(s["obstacle_type"] == "tire_array" and s["action"] == "bypass" for s in st0["course_stages"])
    stages = [
        {"index": s["index"], "action": "bypass" if s["obstacle_type"] in ("tire_array", "limit_frame", "stepping_stones", "rough_pit") else "traverse"}
        for s in st0["course_stages"]
    ]
    r_course = _http_post_json(base + "/api/mode", {"mode": "full_course", "course_stages": stages})
    assert r_course["mode"] == "full_course"
    assert any(s["action"] == "bypass" for s in r_course["course_stages"])
    _http_post_json(base + "/api/control", {"action": "step"})
    st_fc = json.loads(_http_get(base + "/api/state")[1])
    assert st_fc["mission_state"] == "RUNNING_FULL_LOOP"
    assert len(st_fc["exclusion_boxes"]) >= 8
    assert any(b["name"] == "tire_array" for b in st_fc["exclusion_boxes"])

    # 3b. Switchable slalom curve mode (legacy_wide default -> tight_tangent -> legacy_wide)
    r_tt = _http_post_json(base + "/api/params", {"params": {"slalom_curve_mode": "tight_tangent"}})
    assert r_tt["params"]["slalom_curve_mode"] == "tight_tangent"
    _, yml_tt, _ = _http_get(base + "/api/params/yaml")
    assert yaml.safe_load(yml_tt.decode("utf-8"))["pole_slalom_fsm"]["curve_mode"] == "tight_tangent"
    r_lw = _http_post_json(base + "/api/params", {"params": {"slalom_curve_mode": "legacy_wide"}})
    assert r_lw["params"]["slalom_curve_mode"] == "legacy_wide"

    # 4. Speed presets, slider tuning, YAML export & restore default
    for preset in ("conservative", "racing", "standard"):
        r = _http_post_json(base + "/api/params", {"preset": preset})
        assert r["params"]["preset_name"] == preset

    r_custom = _http_post_json(
        base + "/api/params",
        {"params": {"vx_max": 0.62, "brief_flight_max_ticks": 2, "slalom_lateral_offset": 0.42}},
    )
    assert r_custom["params"]["vx_max"] == pytest.approx(0.62)
    assert r_custom["params"]["brief_flight_max_ticks"] == 2
    assert r_custom["params"]["slalom_lateral_offset"] == pytest.approx(0.42)

    status, yml_bytes, ct = _http_get(base + "/api/params/yaml")
    assert status == 200
    assert "yaml" in ct
    parsed = yaml.safe_load(yml_bytes.decode("utf-8"))
    assert parsed["tracker"]["max_vx_fwd_m_s"] == pytest.approx(0.62)
    assert parsed["tracker"]["brief_flight_max_ticks"] == 2
    assert parsed["pole_slalom_fsm"]["slalom_lateral_offset_m"] == pytest.approx(0.42)

    r_def = _http_post_json(base + "/api/params", {"preset": "default"})
    assert r_def["params"]["preset_name"] == "standard"
    assert r_def["params"]["brief_flight_max_ticks"] == 0

    # 5. Fault injections
    _http_post_json(base + "/api/tp", {"preset_id": "bridge_e2w"})
    _http_post_json(base + "/api/mode", {"mode": "skill_bridge"})
    _http_post_json(base + "/api/faults", {"action": "nan_1s"})
    _http_post_json(base + "/api/control", {"action": "step"})
    st = json.loads(_http_get(base + "/api/state")[1])
    assert st["faults"]["nan_blind_active"] is True

    _http_post_json(base + "/api/faults", {"action": "drop_toggle"})
    st = json.loads(_http_get(base + "/api/state")[1])
    assert st["faults"]["cam_drop_persistent"] is True

    _http_post_json(base + "/api/faults", {"action": "odom_offset_set", "dx": 0.25, "dy": -0.10, "dyaw_deg": 12.0})
    _http_post_json(base + "/api/control", {"action": "step"})
    st = json.loads(_http_get(base + "/api/state")[1])
    assert st["drift"]["d2_cm"] > 18.0

    _http_post_json(base + "/api/faults", {"action": "clear_all"})
    st = json.loads(_http_get(base + "/api/state")[1])
    assert st["faults"]["nan_blind_active"] is False
    assert st["faults"]["cam_drop_active"] is False
    assert st["faults"]["odom_offset_dx_m"] == pytest.approx(0.0)


def test_mjpeg_snapshots_and_mp4_recording(workbench_server: WorkbenchServer, tmp_path: Path) -> None:
    base = workbench_server.url.rstrip("/")

    # Warm all views & check non-empty valid JPEG for all 5 views
    _http_post_json(base + "/api/views", {"views": list(VALID_VIEWS)})
    _http_post_json(base + "/api/control", {"action": "step"})
    for v in VALID_VIEWS:
        status, jpg, ct = _http_get(f"{base}/api/snapshot/{v}.jpg")
        assert status == 200
        assert "image/jpeg" in ct
        assert len(jpg) > 1500
        assert jpg[:2] == b"\xff\xd8"

    # Check MJPEG stream returns a real multipart JPEG chunk
    with urllib.request.urlopen(f"{base}/api/video/third_person.mjpeg", timeout=5.0) as resp:
        assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
        chunk = resp.read(8192)
        assert b"--quadworkbenchframe" in chunk
        assert b"image/jpeg" in chunk
        assert b"\xff\xd8" in chunk

    # One-click MP4 recording produces valid readable MP4
    out_mp4 = tmp_path / "smoke_record.mp4"
    _http_post_json(base + "/api/tp", {"preset_id": "bridge_e2w"})
    _http_post_json(base + "/api/mode", {"mode": "skill_bridge"})
    r_start = _http_post_json(base + "/api/record", {"action": "start", "output_path": str(out_mp4)})
    assert r_start["recording"] is True
    for _ in range(18):
        _http_post_json(base + "/api/control", {"action": "step"})
    r_stop = _http_post_json(base + "/api/record", {"action": "stop"})
    assert r_stop["recording"] is False
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert frame_count >= 5
    assert width == 960 and height > 500


def test_vision_debug_overlay_and_fault_response(workbench_server: WorkbenchServer) -> None:
    base = workbench_server.url.rstrip("/")

    # 1. Narrow bridge entrance: real C++ bridge detector should lock & populate 2D point cloud + geometry
    _http_post_json(base + "/api/vision_debug", {"enabled": True, "semantic": True, "geometry": True, "map_points": True, "hud": True})
    _http_post_json(base + "/api/tp", {"preset_id": "bridge_e2w"})
    _http_post_json(base + "/api/mode", {"mode": "skill_bridge"})
    for _ in range(8):
        _http_post_json(base + "/api/control", {"action": "step"})

    st = json.loads(_http_get(base + "/api/state")[1])
    vd = st["vision_debug"]
    assert vd["config"]["enabled"] is True
    assert vd["detector_name"] == "CppBridgeDetector"
    assert vd["status"] == "LOCKED"
    assert 0.20 < vd["valid_ratio"] < 1.0
    assert vd["valid_ratio"] + vd["nan_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert vd["obstacle_points"] > 50
    assert len(vd["map_obs_pts"]) > 10
    assert any(g["type"] == "bridge" for g in vd["map_geoms"])

    # Toggle Vision Debug OFF vs ON changes rendered D435i depth JPEG genuinely
    _, jpg_on, _ = _http_get(f"{base}/api/snapshot/d435i_depth.jpg")
    r_off = _http_post_json(base + "/api/vision_debug", {"enabled": False})
    assert r_off["vision_debug"]["config"]["enabled"] is False
    _, jpg_off, _ = _http_get(f"{base}/api/snapshot/d435i_depth.jpg")
    assert len(jpg_on) > 2000 and len(jpg_off) > 2000
    assert jpg_on != jpg_off
    _http_post_json(base + "/api/vision_debug", {"enabled": True})

    # 2. L-piles slalom entrance: real C++ pole detector detects poles & 2D point cloud
    _http_post_json(base + "/api/tp", {"preset_id": "slalom_entry_a"})
    _http_post_json(base + "/api/mode", {"mode": "skill_slalom"})
    for _ in range(8):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_sl = json.loads(_http_get(base + "/api/state")[1])
    vd_sl = st_sl["vision_debug"]
    assert vd_sl["detector_name"] == "CppPoleSlalomDetector"
    assert vd_sl["obstacle_points"] > 30
    assert len(vd_sl["map_obs_pts"]) > 5
    assert any(g["type"] == "poles" and len(g["poles"]) >= 1 for g in vd_sl["map_geoms"])

    # 3. Inject all-NaN blind zone fault -> must honestly reflect NaN ~ 100% & lose lock (zero fake geometry!)
    _http_post_json(base + "/api/faults", {"action": "nan_1s"})
    for _ in range(3):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_nan = json.loads(_http_get(base + "/api/state")[1])
    vd_nan = st_nan["vision_debug"]
    assert vd_nan["nan_ratio"] > 0.98
    assert vd_nan["valid_ratio"] < 0.02
    assert vd_nan["status"] == "REJECTED"
    assert vd_nan["reject_reason"] == "all_nan_blind_zone"
    assert len(vd_nan["map_obs_pts"]) == 0
    assert len(vd_nan["map_geoms"]) == 0

    # Clear fault -> perception recovers cleanly
    _http_post_json(base + "/api/faults", {"action": "clear_all"})
    for _ in range(3):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_rec = json.loads(_http_get(base + "/api/state")[1])
    assert st_rec["vision_debug"]["valid_ratio"] > 0.20
    assert len(st_rec["vision_debug"]["map_obs_pts"]) > 5

    # 4. Physical D435i nonlinear depth noise presets (ideal -> d435i_nominal -> d435i_harsh)
    #    must genuinely degrade the SAME depth frame fed to Vision Debug and d435i_depth preview!
    _http_post_json(base + "/api/tp", {"preset_id": "bridge_e2w"})
    _http_post_json(base + "/api/mode", {"mode": "skill_bridge"})
    _http_post_json(base + "/api/control", {"action": "step"})
    st_ideal = json.loads(_http_get(base + "/api/state")[1])
    _, jpg_ideal, _ = _http_get(f"{base}/api/snapshot/d435i_depth.jpg")
    assert st_ideal["d435i_noise"]["preset"] == "ideal"

    r_nom = _http_post_json(base + "/api/faults", {"action": "d435i_noise", "preset": "d435i_nominal", "seed": 202705})
    assert r_nom["d435i_noise"]["preset"] == "d435i_nominal"
    assert r_nom["d435i_noise"]["diagnostics"] is not None
    assert r_nom["d435i_noise"]["diagnostics"]["valid_ratio_out"] < r_nom["d435i_noise"]["diagnostics"]["valid_ratio_in"]
    for _ in range(3):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_nom = json.loads(_http_get(base + "/api/state")[1])
    _, jpg_nom, _ = _http_get(f"{base}/api/snapshot/d435i_depth.jpg")
    assert st_nom["vision_debug"]["valid_ratio"] < st_ideal["vision_debug"]["valid_ratio"]
    assert jpg_nom != jpg_ideal

    r_harsh = _http_post_json(base + "/api/faults", {"action": "d435i_noise", "preset": "d435i_harsh", "seed": 202705})
    assert r_harsh["d435i_noise"]["preset"] == "d435i_harsh"
    for _ in range(3):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_harsh = json.loads(_http_get(base + "/api/state")[1])
    _, jpg_harsh, _ = _http_get(f"{base}/api/snapshot/d435i_depth.jpg")
    assert st_harsh["vision_debug"]["nan_ratio"] > st_ideal["vision_debug"]["nan_ratio"]
    assert jpg_harsh != jpg_ideal

    # Clear all restores ideal passthrough cleanly
    _http_post_json(base + "/api/faults", {"action": "clear_all"})
    st_clr = json.loads(_http_get(base + "/api/state")[1])
    assert st_clr["d435i_noise"]["preset"] == "ideal"
    assert st_clr["faults"]["d435i_noise_active"] is False


def test_full_loop_dual_presets_and_global_pole_slots(workbench_server: WorkbenchServer) -> None:
    base = workbench_server.url.rstrip("/")

    # 1. Verify /api/arena exposes safe / race_60s dual presets
    _, raw_arena, _ = _http_get(base + "/api/arena")
    arena = json.loads(raw_arena)
    assert set(arena["full_loop_profiles"].keys()) == {"safe", "race_60s"}

    # 2. Switch full_loop_profile -> race_60s -> full_course -> verify state & YAML
    r_race = _http_post_json(base + "/api/params", {"params": {"full_loop_profile": "race_60s"}})
    assert r_race["params"]["full_loop_profile"] == "race_60s"
    assert r_race["params"]["slalom_curve_mode"] == "tight_tangent"

    _, yml_bytes, _ = _http_get(base + "/api/params/yaml")
    parsed_yml = yaml.safe_load(yml_bytes.decode("utf-8"))
    assert parsed_yml["full_loop_profile"] == "race_60s"

    _http_post_json(base + "/api/mode", {"mode": "full_course", "full_loop_profile": "race_60s"})
    _http_post_json(base + "/api/control", {"action": "step"})
    st_fc = json.loads(_http_get(base + "/api/state")[1])
    assert st_fc["full_loop_profile"] == "race_60s"
    assert "full_loop_elapsed_s" in st_fc
    assert all("elapsed_s" in s for s in st_fc["course_stages"])

    # Restore default safe profile cleanly
    r_safe = _http_post_json(base + "/api/params", {"params": {"full_loop_profile": "safe"}})
    assert r_safe["params"]["full_loop_profile"] == "safe"
    assert r_safe["params"]["slalom_curve_mode"] == "legacy_wide"

    # 3. Verify VisionDebug global pole slot IDs (P0..P5) during skill_slalom
    _http_post_json(base + "/api/vision_debug", {"enabled": True, "semantic": True, "geometry": True, "map_points": True, "hud": True})
    _http_post_json(base + "/api/tp", {"preset_id": "slalom_entry_a"})
    _http_post_json(base + "/api/mode", {"mode": "skill_slalom"})
    for _ in range(10):
        _http_post_json(base + "/api/control", {"action": "step"})
    st_sl = json.loads(_http_get(base + "/api/state")[1])
    vd_sl = st_sl["vision_debug"]
    pole_geoms = [g for g in vd_sl["map_geoms"] if g["type"] == "poles"]
    assert pole_geoms and len(pole_geoms[0]["poles"]) >= 2
    for pl in pole_geoms[0]["poles"]:
        assert "slot_id" in pl
        assert 0 <= int(pl["slot_id"]) <= 5
        assert pl["label"] == (f"P{pl['slot_id']}*" if pl["slot_id"] == 3 else f"P{pl['slot_id']}")
    assert "visible_pole_slots" in vd_sl["extra_metrics"]


def test_workbench_policy_api_and_dynamic_switching(workbench_server: WorkbenchServer, tmp_path: Path) -> None:
    import urllib.error
    from tests.test_quad_sim import _write_synthetic_supermimic_moe_onnx

    base = workbench_server.url.rstrip("/")

    # 1. Default policy metadata & UI elements exposed
    status, raw_pol, _ = _http_get(base + "/api/policy")
    assert status == 200
    pol_resp = json.loads(raw_pol)
    assert pol_resp["policy"]["name"] == "policy.onnx"
    assert pol_resp["policy"]["display_type"] == "HIMLoco V1"
    assert pol_resp["policy"]["solver"] == "NEWTON"
    assert len(pol_resp["policy_presets"]) >= 1

    # 2. Update teleop speed limits without reloading model
    r_lim = _http_post_json(base + "/api/policy", {"max_vx": 1.8, "max_vy": 1.1, "max_wz": 1.8})
    assert r_lim["reloaded"] is False
    assert r_lim["policy"]["teleop_limits"]["max_vx"] == pytest.approx(1.8)
    _http_post_json(base + "/api/mode", {"mode": "manual"})
    r_tel = _http_post_json(base + "/api/teleop", {"vx": 1.5, "vy": 0.0, "wz": 0.0})
    assert r_tel["cmd"][0] == pytest.approx(1.5)

    # 3. Dynamically switch to SuperMimic-MoE ONNX -> activates CG + ccd=50 + +-15 rad/s + 2.0 m/s limits
    moe_onnx = _write_synthetic_supermimic_moe_onnx(tmp_path / "wb_test_moe.onnx")
    r_sw = _http_post_json(base + "/api/policy", {"onnx_path": str(moe_onnx)})
    assert r_sw["ok"] is True and r_sw["reloaded"] is True
    assert r_sw["policy"]["name"] == "wb_test_moe.onnx"
    assert r_sw["policy"]["display_type"] == "SuperMimic-MoE v1"
    assert r_sw["policy"]["solver"] == "CG"
    assert r_sw["policy"]["ccd_iterations"] == 50
    assert r_sw["policy"]["joint_velocity_limit_rad_s"] == pytest.approx(15.0)
    assert r_sw["policy"]["teleop_limits"]["max_vx"] == pytest.approx(2.0)
    _http_post_json(base + "/api/control", {"action": "step"})

    # 4. Invalid ONNX path returns HTTP 400 without breaking running sim
    req = urllib.request.Request(
        base + "/api/policy",
        data=json.dumps({"onnx_path": str(tmp_path / "nonexistent.onnx")}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=5.0)
    assert exc_info.value.code == 400
    st_still = json.loads(_http_get(base + "/api/state")[1])
    assert st_still["policy"]["name"] == "wb_test_moe.onnx"

    # 5. Switch cleanly back to default inputs/policy.onnx (restores HIMLoco V1 + NEWTON)
    r_back = _http_post_json(base + "/api/policy", {"onnx_path": "inputs/policy.onnx"})
    assert r_back["ok"] is True and r_back["reloaded"] is True
    assert r_back["policy"]["name"] == "policy.onnx"
    assert r_back["policy"]["display_type"] == "HIMLoco V1"
    assert r_back["policy"]["solver"] == "NEWTON"
    assert r_back["policy"]["teleop_limits"]["max_vx"] == pytest.approx(1.0)
