import os
import sys
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np
import torch

import MOE as m
from MOE import Feature


SCENARIO = "I"
WEATHER = "Heavy Rain"
SPEED_EPSILON = 1e-6
CURRENT_ROLES = ("current_front", "current_rear")
TARGET_ROLES = ("target_front", "target_rear")
PER_SEED = 20
EVENT_STEPS = 3
RSS_RESPONSE_TIME = 0.3
RSS_MAX_ACCELERATION = 2.0
RSS_REAR_BRAKING = 4.0
RSS_FRONT_BRAKING = 8.0

METRIC_UNITS = {
    "ULDC": "events/episode",
    "UGVC": "events/episode",
    "AS": "m/s",
    "AJ": "m/s^3",
    "TSR": "%",
    "NCTFR": "%",
    "CR": "%",
    "TTC Median": "s",
    "TTC P10": "s",
    "THW P10": "s",
    "RSS VR": "%",
}


class LongitudinalPair(NamedTuple):
    gap: float
    v_rear: float
    v_front: float


def net_gap(item):
    if "net_gap" in item:
        return float(item["net_gap"])
    if "center_distance" in item:
        distance = float(item["center_distance"])
        rear_length = float(item["rear_length"])
        front_length = float(item["front_length"])
        if not all(math.isfinite(x) and x > 0 for x in (rear_length, front_length)):
            raise ValueError("Expected positive projected vehicle lengths")
        if distance < 0:
            raise ValueError("Rear and front vehicle order is reversed")
        return distance - (rear_length + front_length) / 2.0
    return float(item["gap"])


def checked_pair(values):
    pair = LongitudinalPair(*map(float, values))
    if not all(math.isfinite(value) for value in pair):
        raise ValueError("Invalid longitudinal observation")
    if pair.v_rear < 0 or pair.v_front < 0:
        raise ValueError("RSS requires same-direction speed magnitudes")
    return pair


def longitudinal_pairs(info, executing=False):
    allowed = CURRENT_ROLES + TARGET_ROLES if executing else CURRENT_ROLES
    candidates = {}
    preselected = []
    for item in info["longitudinal_pairs"]:
        if not isinstance(item, dict):
            preselected.append(checked_pair(item))
            continue
        if not item.get("valid", True) or not item.get("same_direction", True):
            continue
        if not item.get("involves_ego", True):
            continue
        role = item.get("role")
        if role is not None and role not in allowed:
            continue
        pair = checked_pair((net_gap(item), item["v_rear"], item["v_front"]))
        if role is None:
            preselected.append(pair)
        elif role not in candidates or pair.gap < candidates[role][0].gap:
            candidates[role] = (pair, item.get("vehicle_id"))

    if preselected and candidates:
        raise ValueError("Do not mix preselected and role-labelled pairs")
    if preselected:
        yield from preselected
        return
    seen = set()
    for role in allowed:
        if role in candidates:
            pair, vehicle_id = candidates[role]
            if vehicle_id is not None:
                if vehicle_id in seen:
                    continue
                seen.add(vehicle_id)
            yield pair


def time_to_collision(pair):
    closing_speed = pair.v_rear - pair.v_front
    if pair.gap <= 0.0 or closing_speed <= SPEED_EPSILON:
        return None
    return pair.gap / closing_speed


def time_headway(pair):
    if pair.gap <= 0.0 or pair.v_rear <= SPEED_EPSILON:
        return None
    return pair.gap / pair.v_rear


def rss_safe_distance(v_rear, v_front):
    response_distance = (
        v_rear * RSS_RESPONSE_TIME
        + 0.5 * RSS_MAX_ACCELERATION * RSS_RESPONSE_TIME ** 2
    )
    speed_after_response = v_rear + RSS_MAX_ACCELERATION * RSS_RESPONSE_TIME
    rear_stopping_distance = speed_after_response ** 2 / (2.0 * RSS_REAR_BRAKING)
    front_stopping_distance = v_front ** 2 / (2.0 * RSS_FRONT_BRAKING)
    return max(0.0, response_distance + rear_stopping_distance - front_stopping_distance)


def violates_rss(pair):
    safe_distance = rss_safe_distance(pair.v_rear, pair.v_front)
    return pair.gap < safe_distance


class LaneChangeWindow:
    def __init__(self):
        self.active = False
        self.commanded = False

    def update(self, info):
        if "lane_change_active" in info:
            executing = bool(info["lane_change_active"])
        elif any(k in info for k in ("lane_change_started", "lane_change_ended", "lane_change_aborted")):
            executing = self.active or bool(info.get("lane_change_started"))
        else:
            raise KeyError("Missing lane-change execution signal")
        if info.get("lane_change_ended") or info.get("lane_change_aborted"):
            executing = False
        if not executing:
            self.commanded = False
        elif not self.active:
            self.commanded = bool(info.get("lane_change_commanded", True))
        elif info.get("lane_change_commanded"):
            self.commanded = True
        self.active = executing
        return self.commanded, self.active


class EventCounter:
    def __init__(self):
        self.count = 0
        self.violation_steps = 0
        self.recovery_steps = 0
        self.active = False

    def update(self, violation, recovered):
        if self.active:
            self.recovery_steps = self.recovery_steps + 1 if recovered else 0
            if self.recovery_steps >= EVENT_STEPS:
                self.active = False
                self.violation_steps = 0
                self.recovery_steps = 0
            return

        self.violation_steps = self.violation_steps + 1 if violation else 0
        if self.violation_steps >= EVENT_STEPS:
            self.count += 1
            self.active = True


def update_unintended_lane_deviation(counter, state, commanded, executing):
    center = float(state[Feature.LATERAL_POSITION])
    current_center = float(state[Feature.CURRENT_CENTER])
    target_center = float(state[Feature.TARGET_CENTER])
    lower = min(current_center, target_center) - m.LANE_WIDTH / 2.0
    upper = max(current_center, target_center) + m.LANE_WIDTH / 2.0
    outside = center < lower or center > upper
    inside = lower < center < upper
    unplanned = not commanded or not executing
    counter.update(outside and unplanned, inside)


def update_unsafe_gap_violation(counter, state, executing):
    front_gap = float(state[Feature.TARGET_FRONT])
    rear_gap = float(state[Feature.TARGET_REAR])
    violation = executing and min(front_gap, rear_gap) < m.GAP_LIMIT
    counter.update(violation, not violation)


@dataclass(frozen=True)
class EpisodeResult:
    outcome: str
    unintended_departures: int
    unsafe_gap_events: int
    average_speed: float
    average_jerk: float
    minimum_ttc: Optional[float]
    headways: Tuple[float, ...]
    rss_valid_steps: int
    rss_violation_steps: int


class EpisodeMetrics:
    def __init__(self):
        self.window = LaneChangeWindow()
        self.departures = EventCounter()
        self.gap_events = EventCounter()
        self.speed_sum = 0.0
        self.speed_samples = 0
        self.jerk_sum = 0.0
        self.jerk_samples = 0
        self.minimum_ttc = None
        self.headways = []
        self.rss_valid_steps = 0
        self.rss_violation_steps = 0

    def update_motion(self, speed, jerk):
        self.speed_sum += speed
        self.speed_samples += 1
        if jerk is not None:
            self.jerk_sum += jerk
            self.jerk_samples += 1

    def update_longitudinal_safety(self, pairs):
        has_pair = False
        has_violation = False
        for pair in pairs:
            has_pair = True
            ttc = time_to_collision(pair)
            if ttc is not None and (self.minimum_ttc is None or ttc < self.minimum_ttc):
                self.minimum_ttc = ttc
            headway = time_headway(pair)
            if headway is not None:
                self.headways.append(headway)
            if violates_rss(pair):
                has_violation = True

        if has_pair:
            self.rss_valid_steps += 1
            if has_violation:
                self.rss_violation_steps += 1

    def update(self, state, info, jerk):
        commanded, executing = self.window.update(info)
        update_unintended_lane_deviation(self.departures, state, commanded, executing)
        update_unsafe_gap_violation(self.gap_events, state, executing)
        self.update_motion(float(state[Feature.SPEED]), jerk)
        self.update_longitudinal_safety(longitudinal_pairs(info, executing))

    def finish(self, outcome):
        if outcome not in ("success", "collision", "timeout"):
            raise ValueError("Invalid episode outcome")
        if not self.speed_samples:
            raise ValueError("Empty episode")
        average_speed = self.speed_sum / self.speed_samples
        average_jerk = self.jerk_sum / self.jerk_samples if self.jerk_samples else math.nan
        return EpisodeResult(
            outcome=outcome,
            unintended_departures=self.departures.count,
            unsafe_gap_events=self.gap_events.count,
            average_speed=average_speed,
            average_jerk=average_jerk,
            minimum_ttc=self.minimum_ttc,
            headways=tuple(self.headways),
            rss_valid_steps=self.rss_valid_steps,
            rss_violation_steps=self.rss_violation_steps,
        )


def outcome_rates(episodes):
    total = len(episodes)
    successes = sum(item.outcome == "success" for item in episodes)
    timeouts = sum(item.outcome == "timeout" for item in episodes)
    collisions = sum(item.outcome == "collision" for item in episodes)
    if successes + timeouts + collisions != total:
        raise ValueError("Unclassified terminal event")
    return {
        "TSR": 100.0 * successes / total,
        "NCTFR": 100.0 * timeouts / total,
        "CR": 100.0 * collisions / total,
    }


def group_ttc(episodes):
    minima = [e.minimum_ttc for e in episodes if e.minimum_ttc is not None]
    if not minima:
        return math.nan, math.nan
    median, p10 = map(float, np.percentile(minima, [50, 10], method="linear"))
    return median, p10


def group_thw_p10(episodes):
    pooled = [value for episode in episodes for value in episode.headways]
    if not pooled:
        return math.nan
    return float(np.percentile(pooled, 10, method="linear"))


def group_rss_violation_rate(episodes):
    valid = sum(episode.rss_valid_steps for episode in episodes)
    violations = sum(episode.rss_violation_steps for episode in episodes)
    if valid == 0:
        return math.nan
    return 100.0 * violations / valid


def calculate_group_metrics(episodes):
    if len(episodes) != PER_SEED:
        raise ValueError("Incomplete evaluation group")
    median, ttc_p10 = group_ttc(episodes)
    return {
        "ULDC": math.fsum(e.unintended_departures for e in episodes) / PER_SEED,
        "UGVC": math.fsum(e.unsafe_gap_events for e in episodes) / PER_SEED,
        "AS": math.fsum(e.average_speed for e in episodes) / PER_SEED,
        "AJ": math.fsum(e.average_jerk for e in episodes) / PER_SEED,
        **outcome_rates(episodes),
        "TTC Median": median,
        "TTC P10": ttc_p10,
        "THW P10": group_thw_p10(episodes),
        "RSS VR": group_rss_violation_rate(episodes),
    }


def aggregate_groups(groups):
    if set(groups) != set(m.SEEDS):
        raise ValueError("Missing or duplicated evaluation group")
    summary = {}
    for metric in METRIC_UNITS:
        values = np.asarray([groups[seed][metric] for seed in m.SEEDS], dtype=np.float64)
        if not np.isfinite(values).all():
            summary[metric] = (None, None)
        else:
            mean = float(np.mean(values))
            sample_sd = float(np.std(values, ddof=1))
            summary[metric] = (mean, sample_sd)
    return summary


def unpack_sequential_actor(weights, expert):
    decoded = {}
    for source, dest in (("net.0", "fc1"), ("net.2", "fc2")):
        for key in ("weight", "bias"):
            decoded[dest + "." + key] = weights[source + "." + key]
    heads = {
        "DDPG": ("fc3",),
        "SAC": ("mean_linear", "log_std_linear"),
        "PPO": ("mu_head", "log_std_head"),
    }[expert]
    for key in ("weight", "bias"):
        outputs = weights["net.4." + key].split(m.ACTION_DIM, dim=0)
        if len(outputs) != len(heads):
            raise ValueError("Wrong actor output dimension")
        for name, chunk in zip(heads, outputs):
            decoded[name + "." + key] = chunk
    return decoded


def latest_complete_run(directory):
    first = directory / f"seed_{m.SEEDS[0]}"
    prefix = "ddpg_actor_"
    candidates = sorted(first.glob(prefix + "*.pth"), reverse=True)
    for candidate in candidates:
        timestamp = candidate.stem[len(prefix):]
        if not timestamp:
            continue
        if all(m.weight_path(directory, seed, component, timestamp).is_file()
               for seed in m.SEEDS for component in m.EXPERT_FILES):
            return timestamp
    raise FileNotFoundError("No complete five-seed training run")


def load_expert_weights(directory):
    timestamp = latest_complete_run(directory)
    policies = {}
    for seed in m.SEEDS:
        actors = {}
        for name in ("DDPG", "SAC", "PPO"):
            component = name.lower() + "_actor"
            file = m.weight_path(directory, seed, component, timestamp)
            actors[name] = torch.load(file, map_location="cpu", weights_only=True)
        dimensions = {weights["fc1.weight"].shape[1] for weights in actors.values()}
        if len(dimensions) != 1:
            raise ValueError("Inconsistent expert observation dimensions")
        policies[seed] = {"state_dim": dimensions.pop(), "actors": actors}
    if len({policy["state_dim"] for policy in policies.values()}) != 1:
        raise ValueError("Inconsistent observation dimensions across seeds")
    return {"format": "separate", "policies": policies, "timestamp": timestamp}


def load_checkpoint(path):
    if path.is_dir():
        return load_expert_weights(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] not in ("LE-MoE-v1", "LE-MoE-v2"):
        raise ValueError("Unsupported LE-MoE checkpoint")
    if set(checkpoint["policies"]) != set(m.SEEDS):
        raise ValueError("Incomplete seed set")
    if checkpoint["format"] == "LE-MoE-v2":
        if checkpoint["gate_steps"] != m.HOLD or checkpoint["decision_interval"] != m.DT:
            raise ValueError("Inconsistent policy timing")
        if checkpoint["action_dim"] != m.ACTION_DIM or checkpoint["hidden_dim"] != m.HIDDEN_DIM:
            raise ValueError("Inconsistent network dimensions")
    return checkpoint


class FrozenLEMoE:
    def __init__(self, checkpoint, seed):
        policy = checkpoint["policies"][seed]
        self.state_dim = policy["state_dim"]
        self.actors = {
            "DDPG": m.ActorDDPG(self.state_dim, m.ACTION_DIM),
            "SAC": m.ActorSAC(self.state_dim, m.ACTION_DIM),
            "PPO": m.ActorPPO(self.state_dim, m.ACTION_DIM),
        }
        if set(policy["actors"]) != set(self.actors):
            raise ValueError("Expected DDPG, SAC and PPO")
        for name, actor in self.actors.items():
            weights = policy["actors"][name]
            if checkpoint["format"] == "LE-MoE-v1":
                weights = unpack_sequential_actor(weights, name)
            actor.load_state_dict(weights, strict=True)
            actor.to(m.DEVICE).eval().requires_grad_(False)

    @torch.no_grad()
    def select_action(self, state, expert):
        if state.size != self.state_dim:
            raise ValueError("Invalid state dimension")
        inputs = m.tensor(m.encode(state)).unsqueeze(0)
        actor = self.actors[expert]
        if expert == "DDPG":
            output = actor(inputs)
        else:
            output = actor.deterministic(inputs)
        return output[0].cpu().numpy()


def evaluate_episode(env, model, seed, with_expert):
    state, info = m.reset(env, SCENARIO, WEATHER, seed)
    previous_acceleration = m.acceleration(info)
    gate = m.ExpertGate()
    metrics = EpisodeMetrics()
    for step in range(m.MAX_STEPS):
        expert = gate.select(env, info, step)
        action = model.select_action(state, expert)
        state, info, current_acceleration, jerk, result = m.advance(
            env, action, expert, step, previous_acceleration, with_expert
        )
        metrics.update(state, info, jerk)
        previous_acceleration = current_acceleration
        if result is not None:
            return metrics.finish(result)
    raise RuntimeError("Missing terminal event")


def evaluate_seed(checkpoint, seed):
    m.seed_all(seed)
    model = FrozenLEMoE(checkpoint, seed)
    env = m.make_env()
    try:
        with_expert = m.accepts_expert(env)
        episodes = []
        for trial in range(PER_SEED):
            reset_seed = 1_000_000_000 + seed * 10000 + trial
            result = evaluate_episode(env, model, reset_seed, with_expert)
            episodes.append(result)
        return calculate_group_metrics(episodes)
    finally:
        env.close()


def save_summary(checkpoint_path, run_name, summary):
    if checkpoint_path.is_dir():
        destination = checkpoint_path / "le_moe_scenario_I_heavy_rain.csv"
    else:
        destination = checkpoint_path.with_name(checkpoint_path.stem + "_scenario_I_heavy_rain.csv")
    temporary = destination.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Checkpoint", "Scenario", "Weather", "Metric", "Unit", "Mean", "Sample_SD"])
            for metric, unit in METRIC_UNITS.items():
                mean, sd = summary[metric]
                writer.writerow([
                    run_name,
                    SCENARIO,
                    WEATHER,
                    metric,
                    unit,
                    "NA" if mean is None else f"{mean:.2f}",
                    "NA" if sd is None else f"{sd:.2f}",
                ])
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def run_scenario_1_test(model_path=m.WEIGHTS):
    model_path = Path(model_path)
    checkpoint = load_checkpoint(model_path)
    groups = {}
    for seed in m.SEEDS:
        groups[seed] = evaluate_seed(checkpoint, seed)
    summary = aggregate_groups(groups)
    return save_summary(model_path, checkpoint.get("timestamp", model_path.name), summary)


if __name__ == "__main__":
    run_scenario_1_test(sys.argv[1] if len(sys.argv) > 1 else m.WEIGHTS)
