"""Procedural 2D pose rigs used to draw animation pose guides.

All coordinates are normalized to a 0..1 square guide canvas (x right, y down).
"""

from __future__ import annotations

import math
from typing import Any

LEFT_DIRECTIONS = {"left", "up-left", "down-left"}


def _mirror_pt(p: tuple[float, float]) -> tuple[float, float]:
    return (1.0 - p[0], p[1])


def _mirror_pose(pose: dict[str, Any]) -> dict[str, Any]:
    out = dict(pose)
    out["points"] = {k: _mirror_pt(v) for k, v in pose["points"].items()}
    if pose.get("weapon"):
        w = dict(pose["weapon"])
        for key in ("hand", "tip"):
            if key in w:
                w[key] = _mirror_pt(w[key])
        out["weapon"] = w
    if pose.get("shield"):
        s = dict(pose["shield"])
        s["center"] = _mirror_pt(s["center"])
        out["shield"] = s
    meta = dict(pose.get("meta", {}))
    meta["mirrored"] = True
    out["meta"] = meta
    return out


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smooth_pulse(t: float, start: float, end: float) -> float:
    if t <= start or t >= end:
        return 0.0
    x = (t - start) / (end - start)
    return math.sin(math.pi * x)


def _humanoid_joints(
    *,
    action: str,
    phase: float,
    t: float,
    cyclic: bool,
    idle_preset: str,
    weapon_hand: str | None,
    weapon_type: str | None,
    has_shield: bool,
) -> tuple[dict[str, tuple[float, float]], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    s = math.sin(phase)
    c = math.cos(phase)
    bob = 0.0
    lean = 0.0
    hip_drop = 0.0
    hip_lift = 0.0
    foot_dx_l = foot_dx_r = 0.0
    foot_lift_l = foot_lift_r = 0.0
    arm_swing_l = arm_swing_r = 0.0
    arm_lift_l = arm_lift_r = 0.0
    head_dx = head_dy = 0.0
    weapon_angle = -0.65
    crouch = 0.0
    lying = 0.0

    if action == "walk":
        foot_dx_l = 0.09 * s
        foot_dx_r = -0.09 * s
        foot_lift_l = max(0.0, c) * 0.06
        foot_lift_r = max(0.0, -c) * 0.06
        arm_swing_l = -0.075 * s
        arm_swing_r = 0.075 * s
        bob = -0.015 * abs(s)
    elif action == "run":
        foot_dx_l = 0.13 * s
        foot_dx_r = -0.13 * s
        foot_lift_l = max(0.0, c) * 0.11
        foot_lift_r = max(0.0, -c) * 0.11
        arm_swing_l = -0.11 * s
        arm_swing_r = 0.11 * s
        arm_lift_l = 0.045
        arm_lift_r = 0.045
        bob = -0.025 * abs(s)
        lean = 0.06
        weapon_angle = -0.5
    elif action == "idle":
        if idle_preset == "lively":
            bob = -0.022 * s
            arm_swing_l = 0.03 * s
            arm_swing_r = -0.03 * s
            head_dy = -0.008 * c
        elif idle_preset == "looking":
            head_dx = 0.045 * s
            head_dy = -0.01 * c
            arm_swing_l = 0.012 * s
        elif idle_preset == "item":
            arm_lift_r = 0.10 + 0.015 * s
            arm_swing_r = -0.03
            head_dy = -0.008 * s
            bob = -0.010 * s
        else:  # breath
            bob = -0.014 * s
            arm_swing_l = 0.016 * s
            arm_swing_r = -0.016 * s
            head_dy = -0.008 * s
    elif action == "attack":
        wind = 0.0
        strike = 0.0
        if t < 0.35:
            wind = t / 0.35
        elif t < 0.62:
            strike = (t - 0.35) / 0.27
            wind = 1.0 - strike
        else:
            strike = 1.0 - (t - 0.62) / 0.38
        arm_swing_r = 0.10 * wind - 0.16 * strike
        arm_lift_r = 0.12 * wind + 0.04 * strike
        lean = -0.04 * wind + 0.08 * strike
        foot_dx_r = 0.05 * strike
        bob = -0.02 * strike
        weapon_angle = _lerp(-1.35, 0.55, strike) if strike > 0 else _lerp(-0.65, -1.35, wind)
    elif action == "jump":
        if t < 0.2:
            p = t / 0.2
            hip_drop = 0.05 * p
            arm_swing_l = -0.04 * p
            arm_swing_r = 0.04 * p
        elif t < 0.8:
            p = (t - 0.2) / 0.6
            arc = math.sin(math.pi * p)
            hip_lift = 0.22 * arc
            foot_lift_l = foot_lift_r = 0.14 * arc
            arm_lift_l = arm_lift_r = 0.12 * arc
            arm_swing_l = -0.05 * arc
            arm_swing_r = 0.05 * arc
        else:
            p = (t - 0.8) / 0.2
            hip_drop = 0.05 * (1.0 - p)
    elif action == "death":
        lying = min(1.0, t / 0.65)
        head_dy = 0.40 * lying
        head_dx = 0.16 * lying
        arm_lift_l = 0.10 * lying
        arm_swing_r = -0.10 * lying
        foot_dx_l = -0.05 * lying
        foot_dx_r = 0.05 * lying
        weapon_angle = -0.65 + 1.5 * lying
    elif action == "hurt":
        recoil = math.sin(math.pi * t)
        lean = -0.055 * recoil
        head_dx = -0.04 * recoil
        arm_lift_l = arm_lift_r = 0.05 * recoil
        arm_swing_l = arm_swing_r = -0.03 * recoil
        weapon_angle = -0.9
    else:  # custom
        arm_lift_r = 0.08 * max(0.0, s)
        arm_swing_r = -0.08 * s
        arm_swing_l = 0.05 * c
        bob = -0.015 * abs(s)
        head_dx = 0.02 * s
        weapon_angle = -0.7

    ground = 0.88
    hip_y = 0.57 + bob + hip_drop - hip_lift
    chest_y = 0.42 + bob * 0.7 + hip_drop * 0.5 - hip_lift
    neck_y = 0.35 + bob * 0.6 + hip_drop * 0.6 - hip_lift
    head_y = 0.25 + bob * 0.5 + hip_drop * 0.7 - hip_lift + head_dy
    xc = 0.5 + lean * 0.45

    head = (0.5 + lean * 0.9 + head_dx, head_y)
    neck = (0.5 + lean * 0.75, neck_y)
    chest = (0.5 + lean * 0.55, chest_y)
    hip_center = (0.5 + lean * 0.35, hip_y)

    hip_l = (hip_center[0] - 0.055, hip_center[1])
    hip_r = (hip_center[0] + 0.055, hip_center[1])
    foot_l = (0.5 - 0.06 + foot_dx_l, ground - foot_lift_l - hip_lift * 0.9)
    foot_r = (0.5 + 0.06 + foot_dx_r, ground - foot_lift_r - hip_lift * 0.9)
    knee_l = ((hip_l[0] + foot_l[0]) / 2 + 0.025, (hip_l[1] + foot_l[1]) / 2)
    knee_r = ((hip_r[0] + foot_r[0]) / 2 + 0.025, (hip_r[1] + foot_r[1]) / 2)

    shoulder_l = (chest[0] - 0.095, chest[1] + 0.02)
    shoulder_r = (chest[0] + 0.095, chest[1] + 0.02)
    elbow_l = (shoulder_l[0] + arm_swing_l * 0.55 - 0.01, shoulder_l[1] + 0.095 - arm_lift_l * 0.5)
    elbow_r = (shoulder_r[0] + arm_swing_r * 0.55 + 0.01, shoulder_r[1] + 0.095 - arm_lift_r * 0.5)
    hand_l = (shoulder_l[0] + arm_swing_l - 0.015, shoulder_l[1] + 0.19 - arm_lift_l)
    hand_r = (shoulder_r[0] + arm_swing_r + 0.015, shoulder_r[1] + 0.19 - arm_lift_r)

    if lying > 0:
        # blend into a lying-down pose near the ground
        head = (_lerp(head[0], 0.32, lying), _lerp(head[1], 0.80, lying))
        neck = (_lerp(neck[0], 0.44, lying), _lerp(neck[1], 0.80, lying))
        chest = (_lerp(chest[0], 0.55, lying), _lerp(chest[1], 0.80, lying))
        hip_center = (_lerp(hip_center[0], 0.70, lying), _lerp(hip_center[1], 0.82, lying))
        hip_l = (hip_center[0] - 0.03, hip_center[1])
        hip_r = (hip_center[0] + 0.03, hip_center[1])
        foot_l = (_lerp(foot_l[0], 0.86, lying), _lerp(foot_l[1], 0.84, lying))
        foot_r = (_lerp(foot_r[0], 0.80, lying), _lerp(foot_r[1], 0.86, lying))
        knee_l = ((hip_l[0] + foot_l[0]) / 2, (hip_l[1] + foot_l[1]) / 2 - 0.02)
        knee_r = ((hip_r[0] + foot_r[0]) / 2, (hip_r[1] + foot_r[1]) / 2 - 0.02)
        shoulder_l = (_lerp(shoulder_l[0], 0.50, lying), _lerp(shoulder_l[1], 0.76, lying))
        shoulder_r = (_lerp(shoulder_r[0], 0.60, lying), _lerp(shoulder_r[1], 0.76, lying))
        elbow_l = (_lerp(elbow_l[0], 0.44, lying), _lerp(elbow_l[1], 0.70, lying))
        elbow_r = (_lerp(elbow_r[0], 0.62, lying), _lerp(elbow_r[1], 0.72, lying))
        hand_l = (_lerp(hand_l[0], 0.36, lying), _lerp(hand_l[1], 0.74, lying))
        hand_r = (_lerp(hand_r[0], 0.68, lying), _lerp(hand_r[1], 0.78, lying))

    points = {
        "head": head,
        "neck": neck,
        "chest": chest,
        "hip_center": hip_center,
        "hip_l": hip_l,
        "hip_r": hip_r,
        "knee_l": knee_l,
        "knee_r": knee_r,
        "foot_l": foot_l,
        "foot_r": foot_r,
        "shoulder_l": shoulder_l,
        "shoulder_r": shoulder_r,
        "elbow_l": elbow_l,
        "elbow_r": elbow_r,
        "hand_l": hand_l,
        "hand_r": hand_r,
    }

    weapon = None
    if weapon_type:
        hand_name = "left" if weapon_hand == "left" else "right"
        hand_pt = hand_l if hand_name == "left" else hand_r
        tip = (
            hand_pt[0] + math.cos(weapon_angle) * 0.20,
            hand_pt[1] + math.sin(weapon_angle) * 0.20,
        )
        if lying > 0.5:
            tip = (hand_pt[0] + 0.20, hand_pt[1] + 0.06)
        weapon = {"hand": hand_pt, "tip": tip, "hand_name": hand_name}

    shield = None
    if has_shield:
        off = "right" if weapon_hand == "left" else "left"
        hand_pt = hand_r if off == "right" else hand_l
        shield = {"center": (hand_pt[0], hand_pt[1] - 0.015), "radius": 0.075, "hand_name": off}

    meta = {"weapon_type": weapon_type, "action": action, "lying": lying}
    return points, meta, weapon, shield


def _quadruped_joints(action, phase, t, idle_preset):
    s = math.sin(phase)
    c = math.cos(phase)
    ground = 0.86
    bob = 0.0
    lift = 0.0
    lunge = 0.0
    head_dy = 0.0
    wave = 0.0
    if action == "walk":
        bob = -0.012 * abs(s)
    elif action == "run":
        bob = -0.018 * abs(s)
        lunge = 0.03
    elif action == "jump":
        arc = math.sin(math.pi * min(1.0, t / 0.85)) if t < 0.9 else 0.0
        lift = 0.18 * arc
        bob = -0.01 * arc
    elif action == "attack":
        strike = math.sin(math.pi * t) if 0 <= t <= 1 else 0.0
        lunge = 0.10 * strike
        head_dy = -0.03 * strike
    elif action == "death":
        if t < 0.5:
            bob = 0.08 * (t / 0.5)
        else:
            bob = 0.08 + 0.10 * ((t - 0.5) / 0.5)
            lunge = -0.03
    elif action == "hurt":
        lunge = -0.05 * math.sin(math.pi * t)
    elif action == "idle":
        if idle_preset == "lively":
            bob = -0.015 * s
        elif idle_preset == "looking":
            head_dy = 0.02 * s
        elif idle_preset == "item":
            bob = -0.012 * s
        else:
            bob = -0.010 * s
    else:
        bob = -0.012 * abs(s)

    xc = 0.5 + lunge
    yc = 0.50 + bob - lift
    body_front = (xc + 0.13, yc)
    body_back = (xc - 0.13, yc)
    head = (xc + 0.24 + lunge * 0.3, yc - 0.11 + head_dy)
    neck = (xc + 0.17, yc - 0.06)
    tail_end = (xc - 0.28, yc - 0.06 + 0.03 * s + 0.06 * wave)

    def leg(hip_pt, dx, lift_amt):
        foot = (hip_pt[0] + dx, ground - lift_amt - lift * 0.9)
        knee = ((hip_pt[0] + foot[0]) / 2 - 0.015, (hip_pt[1] + foot[1]) / 2)
        return knee, foot

    fl_hip = (xc + 0.09, yc + 0.05)
    fr_hip = (xc + 0.07, yc + 0.05)
    rl_hip = (xc - 0.08, yc + 0.05)
    rr_hip = (xc - 0.10, yc + 0.05)
    swing = 0.07 if action in ("walk", "run") else 0.0
    lift_amt = (0.07 if action == "walk" else 0.10) if action in ("walk", "run") else 0.0
    fl_k, fl_f = leg(fl_hip, swing * s, max(0.0, c) * lift_amt)
    fr_k, fr_f = leg(fr_hip, -swing * s, max(0.0, -c) * lift_amt)
    rl_k, rl_f = leg(rl_hip, -swing * s, max(0.0, -c) * lift_amt)
    rr_k, rr_f = leg(rr_hip, swing * s, max(0.0, c) * lift_amt)

    points = {
        "head": head,
        "neck": neck,
        "body_front": body_front,
        "body_back": body_back,
        "tail_end": tail_end,
        "fl_hip": fl_hip, "fl_knee": fl_k, "fl_foot": fl_f,
        "fr_hip": fr_hip, "fr_knee": fr_k, "fr_foot": fr_f,
        "rl_hip": rl_hip, "rl_knee": rl_k, "rl_foot": rl_f,
        "rr_hip": rr_hip, "rr_knee": rr_k, "rr_foot": rr_f,
    }
    return points, {"action": action}


def _winged_joints(action, phase, t, idle_preset, weapon_hand, weapon_type, has_shield):
    points, meta, weapon, shield = _humanoid_joints(
        action=action,
        phase=phase,
        t=t,
        cyclic=True,
        idle_preset=idle_preset,
        weapon_hand=weapon_hand,
        weapon_type=weapon_type,
        has_shield=has_shield,
    )
    flap = math.sin(phase * 2.0) if action in ("idle", "walk", "run", "jump", "custom") else math.sin(phase)
    chest = points["chest"]
    spread = 0.28 + 0.06 * flap
    rise = -0.10 - 0.20 * flap
    points["wing_l_tip"] = (chest[0] - spread, chest[1] + rise)
    points["wing_r_tip"] = (chest[0] + spread, chest[1] + rise)
    points["wing_l_mid"] = (chest[0] - spread * 0.55, chest[1] - 0.10 + rise * 0.4)
    points["wing_r_mid"] = (chest[0] + spread * 0.55, chest[1] - 0.10 + rise * 0.4)
    return points, meta, weapon, shield


def _amorphous_joints(action, phase, t, idle_preset):
    s = math.sin(phase)
    c = math.cos(phase)
    cx, cy = 0.5, 0.55
    rx, ry = 0.17, 0.19
    if action == "idle":
        rx += 0.02 * s
        ry -= 0.02 * s
        cy -= 0.012 * s
    elif action in ("walk", "run"):
        amp = 0.10 if action == "run" else 0.06
        cx += amp * s
        cy -= 0.03 * abs(c)
        rx += 0.02 * c
    elif action == "jump":
        arc = math.sin(math.pi * min(1.0, t / 0.9)) if t < 0.95 else 0.0
        cy -= 0.20 * arc
        ry += 0.03 * arc
        rx -= 0.02 * arc
    elif action == "attack":
        strike = math.sin(math.pi * t)
        cx += 0.10 * strike
        rx += 0.05 * strike
        ry -= 0.03 * strike
    elif action == "death":
        cy = 0.55 + 0.20 * min(1.0, t / 0.7)
        rx = 0.17 + 0.10 * min(1.0, t / 0.7)
        ry = 0.19 - 0.09 * min(1.0, t / 0.7)
    elif action == "hurt":
        rec = math.sin(math.pi * t)
        cx -= 0.05 * rec
        rx -= 0.02 * rec
    else:
        cx += 0.03 * s
        ry -= 0.01 * c
    wobbles = [
        (cx + math.cos(phase + i * 1.1) * 0.02, cy + math.sin(phase + i * 0.9) * 0.015)
        for i in range(6)
    ]
    return {
        "center": (cx, cy),
        "rx": rx,
        "ry": ry,
        "wobble": wobbles,
    }, {"action": action}


def _serpentine_joints(action, phase, t, idle_preset):
    s = math.sin(phase)
    cx, cy = 0.55, 0.50
    lunge = 0.0
    lift = 0.0
    wave_amp = 0.09
    wave_speed = phase
    if action == "idle":
        wave_amp = 0.06
    elif action == "run":
        wave_amp = 0.11
        wave_speed = phase * 1.5
        lunge = 0.03
    elif action == "attack":
        strike = math.sin(math.pi * t)
        lunge = 0.14 * strike
        wave_amp = 0.05
    elif action == "jump":
        arc = math.sin(math.pi * min(1.0, t / 0.9)) if t < 0.95 else 0.0
        lift = 0.18 * arc
    elif action == "death":
        cy += 0.18 * min(1.0, t / 0.7)
        wave_amp = 0.03
    elif action == "hurt":
        lunge = -0.08 * math.sin(math.pi * t)
    elif action == "custom":
        wave_amp = 0.12
    chain = []
    for k in range(7):
        x = cx + 0.08 + lunge - k * 0.095
        y = cy + wave_amp * math.sin(wave_speed - k * 0.8) - lift * (1.0 - k * 0.06)
        if action == "death":
            y = cy + 0.06 * (k / 6.0)
        chain.append((x, y))
    return {
        "chain": chain,
        "head": chain[0],
        "tail": chain[-1],
    }, {"action": action}


def pose_for_frame(
    *,
    archetype: str,
    action: str,
    direction: str,
    frame_index: int,
    frame_count: int,
    fps: int = 12,
    idle_preset: str = "breath",
    custom_description: str = "",
    weapon_hand: str | None = None,
    weapon_type: str | None = None,
    has_shield: bool = False,
) -> dict[str, Any]:
    """Compute one normalized pose (joints + weapon/shield + meta)."""
    cyclic = action in ("idle", "walk", "run", "custom")
    phase = 2.0 * math.pi * frame_index / max(1, frame_count)
    t = frame_index / max(1, frame_count - 1) if frame_count > 1 else 0.0

    if archetype == "quadruped":
        points, meta = _quadruped_joints(action, phase, t, idle_preset)
        pose = {"archetype": archetype, "points": points, "weapon": None, "shield": None, "meta": meta}
    elif archetype == "winged":
        points, meta, weapon, shield = _winged_joints(
            action, phase, t, idle_preset, weapon_hand, weapon_type, has_shield
        )
        pose = {"archetype": archetype, "points": points, "weapon": weapon, "shield": shield, "meta": meta}
    elif archetype == "amorphous":
        points, meta = _amorphous_joints(action, phase, t, idle_preset)
        pose = {"archetype": archetype, "points": points, "weapon": None, "shield": None, "meta": meta}
    elif archetype == "serpentine":
        points, meta = _serpentine_joints(action, phase, t, idle_preset)
        pose = {"archetype": archetype, "points": points, "weapon": None, "shield": None, "meta": meta}
    else:  # humanoid_biped
        points, meta, weapon, shield = _humanoid_joints(
            action=action,
            phase=phase,
            t=t,
            cyclic=cyclic,
            idle_preset=idle_preset,
            weapon_hand=weapon_hand,
            weapon_type=weapon_type,
            has_shield=has_shield,
        )
        pose = {"archetype": "humanoid_biped", "points": points, "weapon": weapon, "shield": shield, "meta": meta}

    pose["meta"] = {
        **pose.get("meta", {}),
        "action": action,
        "direction": direction,
        "frame_index": frame_index,
        "frame_count": frame_count,
        "facing": "left" if direction in LEFT_DIRECTIONS else ("right" if direction not in ("up", "down") else "center"),
        "show_face": "up" not in direction,
        "phase": phase,
        "t": t,
        "idle_preset": idle_preset,
        "custom": custom_description,
        "mirrored": False,
    }
    if direction in LEFT_DIRECTIONS:
        pose = _mirror_pose(pose)
    return pose
