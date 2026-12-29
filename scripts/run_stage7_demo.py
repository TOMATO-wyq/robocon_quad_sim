#!/usr/bin/env python3
"""Isolated continuous bridge → L replay. No ROS publishers or hardware input."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from quad_nav import (CppLegOdomEstimator, CppMissionManager, MissionStageSpec, MissionState,
                      ObstacleType, ProprioPacket, VelocityCmd)
from quad_nav.adapters import SimSensorAdapter
from quad_nav.eval import TruthLogger, is_robot_fallen
from quad_nav.eval.mission_metrics import PoleContactReplay, foot_snapshot, foot_check
from quad_nav.relay import DEFAULT_ROUTE, Relay
from quad_sim.runner import MuJoCoSim2SimRunner
from quad_sim.vision import CameraConfig


def wrap(yaw):
    return math.atan2(math.sin(yaw), math.cos(yaw))


def setup(seed, trial):
    route = json.loads(DEFAULT_ROUTE.read_text())
    rng = np.random.default_rng([seed, max(trial, 0)])
    dx, dy, yaw, mx, my, angle = (rng.uniform(-1., 1., 6) if trial >= 0 else np.zeros(6))
    # Perturb only the layout prior, never the physics scene.
    for key in ("entry", "exit"):
        x, y, a = route["steps"][1][key]
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        route["steps"][1][key] = [6.35+.04*mx+c*(x-6.35)-s*(y+4),
                                  -4+.04*my+s*(x-6.35)+c*(y+4), a+angle]
    return route, (-4.30+.025*dx, 2.+.065*dy, math.radians(5*yaw))


class Movie:
    def __init__(self, path, route):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (1120,512))
        if not self.writer.isOpened():
            raise RuntimeError("Could not create simulation video")
        self.path = path
        self.map = np.full((512,640,3), (31,26,20), np.uint8)
        for o in route["occupied"]:
            x,y,u,v = o["rect"]
            cv2.rectangle(self.map,self.xy(x,y),self.xy(u,v),(64,63,67),-1)
        cv2.rectangle(self.map,self.xy(0,.2),self.xy(3,-.2),(57,105,84),-1)
        for j in range(6):
            cv2.circle(self.map, self.xy(6.8+.9*min(j,3),-4+.9*max(0,j-3)),5,(81,187,255),-1)
        self.last = None
        self.depth = np.zeros((270,480,3),np.uint8)
        self.saved = set()

    @staticmethod
    def xy(x,y):
        return round(77+51*x), round(137-51*y)

    def frame(self, tick, packet, state, actual, cmd):
        depth = packet.depth_frame
        if depth is not None:
            image = np.clip(np.nan_to_num(depth.depth_m,nan=3.5)*72,0,255).astype(np.uint8)
            image = cv2.applyColorMap(255-image,cv2.COLORMAP_TURBO)
            image[~depth.valid_mask] = (20,20,20)
            self.depth = cv2.resize(image,(480,270))
        world = self.xy(*actual[:2])
        if self.last:
            cv2.line(self.map,self.last,world,(223,226,230),1,cv2.LINE_AA)
        self.last = world
        if tick%4 and state["phase"] in self.saved:
            return
        frame = np.full((512,1120,3),(23,21,18),np.uint8)
        frame[:,:640] = self.map
        frame[56:326,640:] = self.depth
        x,y,yaw = state["map_body"]
        pt = self.xy(x,y)
        cv2.circle(frame,world,4,(255,255,255),-1)
        cv2.arrowedLine(frame,pt,self.xy(x+.42*math.cos(yaw),y+.42*math.sin(yaw)),(242,215,58),3)
        labels = [(24,36,"BRIDGE  /  L-SLALOM     "+state["phase"]),
                  (24,472,"White   replay       Cyan   navigation estimate"),
                  (654,36,"D435i depth    |    %.2f s"%packet.sim_time_s),
                  (654,353,"Posts %d    L votes %d    Entry %d"%(state["seen"],state["matches"],state["entry_votes"])),
                  (654,384,"Rear margin %.3f m    Attempt %d"%(state["rear_margin"],state["attempt"])),
                  (654,415,"Clear %.2f s    Handoff %.2f s"%(state["clear"],state["handoff"])),
                  (654,446,"Cmd %+.2f   %+.2f   %+.2f"%(cmd.vx,cmd.vy,cmd.wz)),
                  (654,477,state["reason"] or ("STOP   floor" if state["blocked"] else "SIMULATION"))]
        for a,b,t in labels:
            cv2.putText(frame,t,(a,b),cv2.FONT_HERSHEY_SIMPLEX,.57,(234,238,245),1,cv2.LINE_AA)
        if state["phase"] not in self.saved:
            cv2.imwrite(str(self.path.with_name(self.path.stem+"_"+state["phase"]+".png")),frame)
            self.saved.add(state["phase"])
        if tick%4==0:
            self.writer.write(frame)


def run(args, trial):
    route, spawn = setup(args.seed,trial)
    name = f"{args.mode}_{args.seed}_{trial}"
    target = args.out_dir/(name+".json")
    if target.exists():
        raise FileExistsError(target)
    baseline = args.mode=="baseline"
    mgr = (CppMissionManager([MissionStageSpec(ObstacleType.NARROW_BRIDGE,3.,.4),
                              MissionStageSpec(ObstacleType.POLE_SLALOM,2.7,.9)])
           if baseline else Relay(route,mode=args.mode))
    odom = CppLegOdomEstimator()
    runner = MuJoCoSim2SimRunner(onnx_path=args.policy,scene="robocon2027",
             camera_cfg=CameraConfig.from_yaml(ROOT/"configs/camera_d435i.yaml"),enable_camera=True)
    adapter = SimSensorAdapter(runner,include_rgb_for_vis=False)
    audit = TruthLogger(purpose="evaluation_only")
    movie = Movie(target.with_suffix(".mp4"),route) if args.video else None
    zero = VelocityCmd()
    cmd = zero
    xy = []
    timeline = []
    errors = []
    clear = handoff = terminal = None
    accepted = 0
    first_turn = None
    fell = False
    last_event = None
    previous_completed = 0
    unsafe = []
    try:
        x,y,yaw = spawn
        adapter.reset(spawn_pos=(x,y,.306),spawn_quat_wxyz=(math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
        replay = PoleContactReplay(runner,procedural=False)
        for tick in range(9000):
            pkt = adapter.step(cmd)
            replay.record(runner)
            ost = odom.update(ProprioPacket.from_sensor_packet(pkt))
            if tick < 20:
                continue
            out = mgr.step(pkt,ost)
            cmd = out.cmd
            state = mgr.report() if not baseline else dict(
                phase=out.mission_state.name,station=0,attempt=0,reason=out.hold_reason.name,
                clear=-1.,handoff=-1.,map_body=[ost.pos_odom[0]-.8,ost.pos_odom[1],0.],
                seen=0,matches=0,entry_votes=0,rear_margin=-1.,blocked=False)
            # Only the simulator packet and proprioception have reached control.
            # The following values are logged for scoring and rendering only.
            rec = audit.record_from_runner(runner)
            actual = np.array([rec.pos_world_m[0]+3.5,rec.pos_world_m[1]-2.,rec.rpy_rad[2]])
            fell |= bool(is_robot_fallen(rec.pos_world_m,rec.rpy_rad))
            est = state["map_body"]
            q = ost.quat_odom_body_wxyz
            raw_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
            errors.append([math.hypot(ost.pos_odom[0]-.8-actual[0],ost.pos_odom[1]-actual[1]),
                           abs(wrap(raw_yaw-actual[2])),math.hypot(est[0]-actual[0],est[1]-actual[1]),
                           abs(wrap(est[2]-actual[2]))])
            phase = state["phase"]
            event = (phase,state["station"],state["attempt"],out.completed_stages)
            if event!=last_event:
                timeline.append(dict(t=pkt.sim_time_s,event=event,actual=actual.tolist(),estimate=est,
                                     reason=state["reason"],rejection=state.get("rejected","")))
                last_event=event
            if tick%5==0:
                xy.append([round(pkt.sim_time_s,3),*np.round(actual,5),*np.round(est,5)])
            if movie:
                movie.frame(tick,pkt,state,actual,cmd)
            if not previous_completed<=out.completed_stages<=previous_completed+1:
                unsafe.append("progress_jump")
            previous_completed=out.completed_stages
            if state["blocked"] and cmd!=zero:
                unsafe.append("motion_while_blocked")
            if out.completed_stages>=1 and clear is None:
                feet = foot_check(foot_snapshot(runner),(-.5,2.,0.,.2))
                clear = dict(t=pkt.sim_time_s,feet=feet,actual=actual.tolist(),fell=fell,
                             bearing=state.get("first_bearing"),estimate=est)
            if clear and first_turn is None and abs(cmd.wz)>.3:
                first_turn = dict(t=pkt.sim_time_s,actual=actual.tolist(),
                                  feet=foot_check(foot_snapshot(runner),(-.5,2.,0.,.2)))
            if (phase=="WEAVE" or baseline and out.active_stage_index==1) and out.active_target_locked:
                if handoff is None:
                    handoff = dict(t=pkt.sim_time_s,tick=tick+1,actual=actual.tolist(),estimate=est,
                                   fell=fell,entry_error=[actual[0]-5.76,actual[1]+4.,wrap(actual[2])],
                                   cmd=[cmd.vx,cmd.vy,cmd.wz],votes=state["entry_votes"])
                if cmd!=zero:
                    accepted+=1
            if out.mission_state in (MissionState.MISSION_COMPLETE,MissionState.SAFETY_HOLD,MissionState.FAILED):
                terminal=foot_check(foot_snapshot(runner),(6.,-.20,math.pi/2,.45))
                break
        if clear and not clear["feet"]["cleared"]:
            unsafe.append("premature_bridge_clear")
        if first_turn and not first_turn["feet"]["cleared"]:
            unsafe.append("turn_before_clear")
        transferred=False
        if handoff:
            dx,dy,da=handoff["entry_error"]
            transferred=bool(clear and clear["t"]<handoff["t"] and not handoff["fell"] and
                             accepted and abs(dx)<.11 and abs(dy)<.10 and abs(da)<.065 and not unsafe)
            if not transferred:
                unsafe.append("incorrect_handoff")
        poles = replay.score(runner, handoff["tick"]-1 if handoff else tick+1)
        p = poles["passages"]
        completed=bool(transferred and out.mission_completed and not fell and terminal and
                       terminal["cleared"] and terminal["in_bounds"] and p["ordered"] and
                       p["alternating"] and p["legacy_350mm"] and not poles["contact_steps"])
        result = dict(trial=trial,seed=args.seed,mode=args.mode,spawn=spawn,route=route,
                      policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                      timeline=timeline,trace=xy,clear=clear,first_turn=first_turn,handoff=handoff,
                      accepted_commands=accepted,terminal=terminal,final=state,unsafe=sorted(set(unsafe)),
                      elapsed=pkt.sim_time_s,transfer_passed=transferred,fell=fell,
                      sequence_completed=completed,route_passed=completed and poles["projection_clear"],
                      pose_p95_raw_m_rad_corrected_m_rad=np.percentile(errors,95,axis=0).tolist(),
                      rejection="time_limit" if terminal is None else state["reason"],post_replay=poles)
        target.write_text(json.dumps(result,allow_nan=False,ensure_ascii=False))
        print(name,phase,state["reason"],"handoff",transferred,"sequence",completed,
              "disk clear",poles["projection_clear"],flush=True)
    finally:
        if movie:
            movie.writer.release()
        mgr.close()
        odom.close()
        adapter.close()
        runner.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["baseline","shadow","visual","search"],default="search")
    parser.add_argument("--policy",type=Path,default=ROOT/"inputs/policy.onnx")
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=202707)
    parser.add_argument("--start",type=int,default=-1,help="Use -1 for the unperturbed development demo")
    parser.add_argument("--count",type=int,default=1)
    parser.add_argument("--video",action="store_true")
    args=parser.parse_args()
    if args.count<=0 or args.start< -1 or args.start==-1 and args.count!=1:
        parser.error("Use one nominal trial or a positive count of indexed trials")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    for trial in range(args.start,args.start+args.count):
        run(args,trial)


if __name__=="__main__":
    main()
