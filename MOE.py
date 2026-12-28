import os
import inspect
from enum import IntEnum
import math
import random
from copy import deepcopy
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WEIGHTS = Path("/root/autodl-tmp/LE-MoE/save_models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (17, 43, 73, 101, 137)
TRAIN_SCENARIOS = ("I", "II")
EPISODES_PER_SCENARIO = 1000
EPISODES = len(TRAIN_SCENARIOS) * EPISODES_PER_SCENARIO
SIM_HZ = 20
FRAME_SECONDS = 1.0 / SIM_HZ
FRAMES_PER_DECISION = 6
DT = FRAMES_PER_DECISION / SIM_HZ
HOLD = 20
GATE_SECONDS = HOLD * DT
MAX_STEPS = 600
MAX_EPISODE_SECONDS = MAX_STEPS * DT
LANE_WIDTH, GOAL = 3.5, 420.0
CLEAR = "Clear Day"
TRAIN_WEATHER = "Heavy Rain"
GAMMA, TAU, BATCH = 0.99, 0.005, 32
ALPHA, GAE_LAMBDA, CLIP, PPO_EPOCHS = 0.2, 0.95, 0.2, 10
RISK = {"DDPG": 0.8, "SAC": 0.4, "PPO": 0.1}
TASK = {"DDPG": (0.5, 0., 0.2), "SAC": (1., 0., 0.5), "PPO": (1.5, 1., 0.8)}
GAP_LIMIT = 10.0
BRAKE_THRESHOLD = 4.0
HIDDEN_DIM = 256
ACTION_DIM = 2
TOP_K = 5
N_THRESHOLD = 5
DELTA = 0.1

RISK_RULES = {
    "vehicle": (0.7, 0.2, 15.0),
    "person": (1.0, 0.7, 12.0),
    "obstacle": (1.0, 0.5, 10.0),
    "traffic_sign": (0.5, 0.5, None),
    "unknown": (0.8, 0.5, 12.0),
}

OBSTACLE_CLASSES = {
    "obstacle", "traffic cone", "barrier", "roadblock", "debris", "broken vehicle", "animal",
    "dog", "cat", "horse", "traffic barrel", "mailbox", "bench", "bus stop shelter"
}
PERSON_CLASSES = {
    "person", "pedestrian", "child", "pedestrian with stroller", "pedestrian with luggage",
    "pedestrian with umbrella", "pedestrian with shopping cart"
}
VEHICLE_CLASSES = {
    "car", "truck", "bus", "motorbike", "motorcycle", "bicycle", "van", "taxi",
    "vehicle", "ambulance", "fire truck", "police car", "trailer", "pickup", "suv",
    "minibus", "sports car"
}
TRAFFIC_SIGN_NUMBERS = {"30", "40", "50", "60", "70", "80", "90", "100", "110", "120"}
TRAFFIC_SIGN_KEYWORDS = {"traffic sign", "traffic light"}
WORDS_TO_NUM = {
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "one hundred": "100", "one hundred ten": "110",
    "one hundred twenty": "120"
}


def map_class_id(original_class, confidence):
    if confidence < 0.20:
        return "unknown"
    if original_class is None:
        return "unknown"
    label = str(original_class).strip().lower().replace("_", " ")
    cls = WORDS_TO_NUM.get(label, label)
    if cls in PERSON_CLASSES:
        return "person"
    if cls in OBSTACLE_CLASSES:
        return "obstacle"
    if cls in VEHICLE_CLASSES:
        return "vehicle"
    if cls in TRAFFIC_SIGN_KEYWORDS or cls in TRAFFIC_SIGN_NUMBERS:
        return "traffic_sign"
    return "unknown"


def calculate_risk_value(class_id, distance):
    near_risk, far_risk, threshold = RISK_RULES.get(class_id, RISK_RULES["unknown"])
    if threshold is None:
        return near_risk
    return near_risk if distance <= threshold else far_risk


def calculate_weight(class_id, distance):
    weight = 1.0
    if class_id != "traffic_sign" and distance <= 10.0:
        weight *= 1.5
    if class_id == "unknown":
        weight *= 1.2
    if class_id == "traffic_sign":
        weight *= 1.1
    return weight


class Feature(IntEnum):
    SPEED = 0
    CURRENT_FRONT = 1
    CURRENT_REAR = 2
    TARGET_FRONT = 3
    TARGET_REAR = 4
    CLOSING_CURRENT_FRONT = 5
    CLOSING_TARGET_FRONT = 6
    CLOSING_TARGET_REAR = 7
    LATERAL_POSITION = 8
    CURRENT_CENTER = 9
    TARGET_CENTER = 10
    PROGRESS = 11
    NEAREST = 12
    SPEED_LIMIT = 13
    CONTEXT = 14
    SEMANTIC_START = 15


def classify_risk(value):
    if value >= 0.7:
        return 2
    if value >= 0.4:
        return 1
    return 0


def calculate_risk_score(detections):
    levels = [[], [], []]
    for detection in detections:
        label = detection.get("class_id", detection.get("class", detection.get("label")))
        confidence = float(detection.get("confidence", detection.get("score", 1.0)))
        category = map_class_id(label, confidence)
        if category == "traffic_sign":
            distance = math.inf
        else:
            distance = float(detection["distance"])
            if distance < 0 or not math.isfinite(distance):
                raise ValueError("Invalid distance")
        risk = calculate_risk_value(category, distance)
        weight = calculate_weight(category, distance)
        levels[classify_risk(risk)].append((risk, weight))

    if levels[2] or levels[1]:
        candidates = levels[2] or levels[1]
        retained = sorted(candidates, key=lambda t: t[0] * t[1], reverse=True)[:TOP_K]
    else:
        retained = levels[0]
    if not retained:
        return 0.0

    count_factor = 1.0 + DELTA * max(0, len(retained) - N_THRESHOLD)
    minimum = min(risk for risk, _ in retained)
    total_weight = math.fsum(weight for _, weight in retained)
    residual = math.fsum(weight * (risk - minimum) for risk, weight in retained)
    return (minimum + residual / total_weight) / count_factor


class ExpertGate:
    def __init__(self):
        self.active = None

    def select(self, env, info, step, finish_ppo=None):
        if self.active is None or step % HOLD == 0:
            detections = info.get("detections")
            if detections is None:
                detections = env.detector.detect_objects(env)
            score = calculate_risk_score(detections)
            selected = ("PPO", "SAC", "DDPG")[classify_risk(score)]
            if self.active == "PPO" and selected != self.active and finish_ppo is not None:
                finish_ppo()
            self.active = selected
        return self.active


def calculate_risk_cost(state, collision_indicator, lane_width=LANE_WIDTH):
    state = np.asarray(state, dtype=np.float32)
    if state.shape[0] < 13:
        raise ValueError("State vector must contain at least 13 elements to evaluate the paper-defined risk cost.")
    y = float(state[8])
    y_cur = float(state[9])
    y_tar = float(state[10])
    d_min = float(state[12])
    y_min = min(y_cur, y_tar)
    y_max = max(y_cur, y_tar)
    y_bar = min(max(y, y_min), y_max)
    zeta_uld = min(1.0, abs(y - y_bar) / lane_width)
    proximity = max(0.0, 5.0 - d_min) / 5.0
    return float(collision_indicator) + 0.2 * zeta_uld + 0.8 * proximity


def extract_collision_indicator(info):
    keys = ("collision", "has_collision", "collision_occurred", "is_collision", "collision_count")
    signals = [info[k] for k in keys if k in info]
    if not signals:
        raise KeyError("collision")
    return any(signals)


def calculate_jerk(previous, current):
    if previous is None:
        return None
    delta_longitudinal = current[0] - previous[0]
    delta_lateral = current[1] - previous[1]
    return math.hypot(delta_longitudinal, delta_lateral) / DT


def smooth_hinge(value, sigma, reference):
    numerator = np.logaddexp(0.0, value / sigma)
    denominator = np.logaddexp(0.0, reference / sigma)
    return min(1.0, float(numerator / denominator))


def safe_speed_limit(speed_limit):
    if speed_limit <= 50.0 / 3.6:
        return speed_limit
    if speed_limit <= 80.0 / 3.6:
        return 0.8 * speed_limit
    return 65.0 / 3.6


def efficiency_reward(expert, current, previous):
    weight, alpha, beta = TASK[expert]
    progress = float(current[Feature.PROGRESS]) - float(previous[Feature.PROGRESS])
    return weight * (alpha * float(current[Feature.SPEED]) + beta * progress)


def unsafe_speed_penalty(state, weather):
    if weather == CLEAR:
        return 0.0
    safe = safe_speed_limit(float(state[Feature.SPEED_LIMIT]))
    overspeed = max(0.0, float(state[Feature.SPEED]) - safe)
    return -1.5 * min(1.0, overspeed / 4.0)


def unsafe_gap_penalty(state):
    front = float(state[Feature.TARGET_FRONT])
    rear = float(state[Feature.TARGET_REAR])
    return -1.5 * smooth_hinge(GAP_LIMIT - min(front, rear), 0.5, GAP_LIMIT)


def emergency_braking_penalty(state, longitudinal_acceleration):
    rear_gap = float(state[Feature.CURRENT_REAR])
    exposure = GAP_LIMIT / (rear_gap + GAP_LIMIT)
    braking = -longitudinal_acceleration - BRAKE_THRESHOLD
    return -1.5 * smooth_hinge(braking, 0.2, BRAKE_THRESHOLD) * exposure


def calculate_reward(expert, previous, current, collision, a_lon, jerk, weather):
    collision_penalty = -5.0 if collision else 0.0
    efficiency = efficiency_reward(expert, current, previous)
    comfort = -2.0 * jerk if jerk is not None else 0.0
    basic = collision_penalty + efficiency + comfort
    return (
        basic
        + unsafe_speed_penalty(current, weather)
        + unsafe_gap_penalty(current)
        + emergency_braking_penalty(current, a_lon)
    )


def make_env():
    import carla_env
    if hasattr(carla_env, "make_env"):
        return carla_env.make_env()
    if hasattr(carla_env, "DetectorWithDepth"):
        return carla_env.CarlaEnv(carla_env.DetectorWithDepth())
    return carla_env.CarlaEnv()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def state_vector(observation):
    x = np.asarray(observation, dtype=np.float32).reshape(-1).copy()
    if x.size < 16 or not np.isfinite(x).all():
        raise ValueError("State does not match Eq. (2)")
    if min(x[Feature.SPEED], x[Feature.CURRENT_REAR], x[Feature.NEAREST], x[Feature.SPEED_LIMIT]) < 0:
        raise ValueError("Expected a finite Eq. (2) vector in SI units")
    return x


def validate_timing(env, info):
    checks = (
        ("fixed_delta_seconds", FRAME_SECONDS),
        ("sim_frames_per_action", FRAMES_PER_DECISION),
        ("frames_per_decision", FRAMES_PER_DECISION),
        ("decision_interval", DT),
    )
    for field, expected in checks:
        actual = info.get(field, getattr(env, field, None))
        if actual is not None and not math.isclose(float(actual), expected, abs_tol=1e-7):
            raise ValueError(f"Unexpected {field}: {actual}")


def reset(env, scenario, weather, seed):
    params = inspect.signature(env.reset).parameters
    flexible = any(p.kind == p.VAR_KEYWORD for p in params.values())
    kwargs = {}
    if "seed" in params or flexible:
        kwargs["seed"] = seed
    elif hasattr(env, "seed"):
        env.seed(seed)
    options = {}
    for key, value in (("scenario", scenario), ("weather", weather)):
        if key in params:
            kwargs[key] = value
        elif hasattr(env, "set_" + key):
            getattr(env, "set_" + key)(value)
        elif "options" in params or flexible:
            options[key] = value
        else:
            raise TypeError("External environment must support " + key)
    if options:
        kwargs["options"] = options
    out = env.reset(**kwargs)
    obs, info = out if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) else (out, {})
    validate_timing(env, info)
    return state_vector(obs), info


def acceleration(info):
    for lon, lat in (("a_lon", "a_lat"), ("longitudinal_acceleration", "lateral_acceleration")):
        if lon in info and lat in info:
            pair = float(info[lon]), float(info[lat])
            if not all(map(math.isfinite, pair)):
                raise ValueError("Nonfinite acceleration")
            return pair
    return None


def advance(env, action, expert, step, prev_acc, with_expert):
    if action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.):
        raise FloatingPointError("Nonfinite action")
    out = env.step(action.copy(), expert) if with_expert else env.step(action.copy())
    if len(out) == 5:
        obs, _, terminated, truncated, info = out
        done = terminated or truncated
    else:
        obs, _, done, info = out
    if info.get("error"):
        raise RuntimeError(info["error"])
    if "frames_elapsed" in info and info["frames_elapsed"] != FRAMES_PER_DECISION:
        raise ValueError("Decision duration must be six simulation frames")
    state = state_vector(obs)
    acc = acceleration(info)
    if acc is None:
        raise KeyError("a_lon, a_lat")
    jerk = calculate_jerk(prev_acc, acc)
    if extract_collision_indicator(info):
        result = "collision"
    elif state[Feature.PROGRESS] >= GOAL or info.get("success_step") or info.get("reached_destination"):
        result = "success"
    elif step + 1 >= MAX_STEPS:
        result = "timeout"
    elif done:
        raise RuntimeError("Unexpected termination before destination, collision or horizon")
    else:
        result = None
    return state, info, acc, jerk, result


def accepts_expert(env):
    try:
        inspect.signature(env.step).bind(None, "PPO")
        return True
    except TypeError:
        return False


def encode(state):
    x = state.copy()
    x[:14] /= (30., 100., 100., 100., 100., 30., 30., 30., 100., 100., 100., GOAL, 100., 30.)
    return x


def tensor(data):
    return torch.as_tensor(np.asarray(data, dtype=np.float32), device=DEVICE)


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, capacity=100_000):
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.terminals = np.empty((capacity, 1), dtype=np.float32)
        self.costs = np.empty((capacity, 1), dtype=np.float32)

    def push(self, state, action, reward, next_state, done, cost):
        i = self.cursor
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminals[i] = done
        self.costs[i] = cost
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indexes = random.sample(range(self.size), batch_size)
        return (
            tensor(self.states[indexes]),
            tensor(self.actions[indexes]),
            tensor(self.rewards[indexes]),
            tensor(self.next_states[indexes]),
            tensor(self.terminals[indexes]),
            tensor(self.costs[indexes]),
        )

    def __len__(self):
        return self.size


def optimize(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 10., error_if_nonfinite=True)
    opt.step()


@torch.no_grad()
def soft_update(target, source):
    for p, q in zip(target.parameters(), source.parameters()):
        p.lerp_(q, TAU)


def squashed_log_probability(distribution, raw_action, max_action):
    log_jacobian = 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
    corrected = distribution.log_prob(raw_action) - log_jacobian - math.log(max_action)
    return corrected.sum(dim=-1, keepdim=True)


class StateActionNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, nonnegative=False):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.nonnegative = nonnegative

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.softplus(x) if self.nonnegative else x


class ActorDDPG(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, max_action=1.0):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.max_action * torch.tanh(self.fc3(x))


class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action=1.0, lr=1e-3, hidden_dim=HIDDEN_DIM):
        self.actor = ActorDDPG(state_dim, action_dim, hidden_dim, max_action).to(DEVICE)
        self.critic = StateActionNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.risk_model = StateActionNetwork(state_dim, action_dim, hidden_dim, nonnegative=True).to(DEVICE)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.risk_target = deepcopy(self.risk_model).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.risk_optimizer = torch.optim.Adam(self.risk_model.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.max_action = max_action
        self.noise_std = 0.1

    @torch.no_grad()
    def select_action(self, state):
        action = self.actor(tensor(state).unsqueeze(0))
        noise = self.noise_std * torch.randn_like(action)
        return (action + noise).clamp(-self.max_action, self.max_action)[0].cpu().numpy()

    @torch.no_grad()
    def compute_targets(self, rewards, costs, next_states, dones):
        next_actions = self.actor_target(next_states)
        continuation = GAMMA * (1.0 - dones)
        target_reward = rewards + continuation * self.critic_target(next_states, next_actions)
        target_cost = costs + continuation * self.risk_target(next_states, next_actions)
        return target_reward, target_cost

    def update_actor(self, states):
        self.critic.requires_grad_(False)
        self.risk_model.requires_grad_(False)
        try:
            actions = self.actor(states)
            base_loss = -self.critic(states, actions).mean()
            expected_cost = self.risk_model(states, actions).mean()
            actor_loss = base_loss + RISK["DDPG"] * expected_cost
            optimize(self.actor_optimizer, actor_loss)
        finally:
            self.critic.requires_grad_(True)
            self.risk_model.requires_grad_(True)

    def update(self, batch_size=BATCH):
        if len(self.replay_buffer) < batch_size:
            return
        states, actions, rewards, next_states, dones, costs = self.replay_buffer.sample(batch_size)
        target_reward, target_cost = self.compute_targets(rewards, costs, next_states, dones)
        reward_loss = F.mse_loss(self.critic(states, actions), target_reward)
        cost_loss = F.mse_loss(self.risk_model(states, actions), target_cost)
        optimize(self.critic_optimizer, reward_loss)
        optimize(self.risk_optimizer, cost_loss)
        self.update_actor(states)
        soft_update(self.actor_target, self.actor)
        soft_update(self.critic_target, self.critic)
        soft_update(self.risk_target, self.risk_model)

    def store(self, state, action, reward, next_state, done, cost):
        self.replay_buffer.push(state, action, reward, next_state, done, cost)


class ActorSAC(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, max_action=1.0, log_std_min=-20, log_std_max=2):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean_linear(x)
        log_std = torch.clamp(self.log_std_linear(x), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self(state)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw_action = distribution.rsample()
        action = self.max_action * torch.tanh(raw_action)
        log_prob = squashed_log_probability(distribution, raw_action, self.max_action)
        return action, log_prob

    def deterministic(self, state):
        mean, _ = self(state)
        return self.max_action * torch.tanh(mean)


class SACAgent:
    def __init__(self, state_dim, action_dim, max_action=1.0, lr=3e-4, hidden_dim=HIDDEN_DIM):
        self.actor = ActorSAC(state_dim, action_dim, hidden_dim, max_action).to(DEVICE)
        self.critic1 = StateActionNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.critic2 = StateActionNetwork(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.risk_model = StateActionNetwork(state_dim, action_dim, hidden_dim, nonnegative=True).to(DEVICE)
        self.critic1_target = deepcopy(self.critic1).requires_grad_(False)
        self.critic2_target = deepcopy(self.critic2).requires_grad_(False)
        self.risk_target = deepcopy(self.risk_model).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        self.risk_optimizer = torch.optim.Adam(self.risk_model.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)

    @torch.no_grad()
    def select_action(self, state):
        action, _ = self.actor.sample(tensor(state).unsqueeze(0))
        return action[0].cpu().numpy()

    @torch.no_grad()
    def compute_targets(self, rewards, costs, next_states, dones):
        actions, log_prob = self.actor.sample(next_states)
        continuation = GAMMA * (1.0 - dones)
        next_value = torch.minimum(
            self.critic1_target(next_states, actions),
            self.critic2_target(next_states, actions),
        )
        target_reward = rewards + continuation * (next_value - ALPHA * log_prob)
        target_cost = costs + continuation * self.risk_target(next_states, actions)
        return target_reward, target_cost

    def update_actor(self, states):
        critics = (self.critic1, self.critic2, self.risk_model)
        for network in critics:
            network.requires_grad_(False)
        try:
            actions, log_prob = self.actor.sample(states)
            action_value = torch.minimum(self.critic1(states, actions), self.critic2(states, actions))
            base_loss = (ALPHA * log_prob - action_value).mean()
            expected_cost = self.risk_model(states, actions).mean()
            actor_loss = base_loss + RISK["SAC"] * expected_cost
            optimize(self.actor_optimizer, actor_loss)
        finally:
            for network in critics:
                network.requires_grad_(True)

    def update(self, batch_size=BATCH):
        if len(self.replay_buffer) < batch_size:
            return
        states, actions, rewards, next_states, dones, costs = self.replay_buffer.sample(batch_size)
        target_reward, target_cost = self.compute_targets(rewards, costs, next_states, dones)
        critic1_loss = F.mse_loss(self.critic1(states, actions), target_reward)
        critic2_loss = F.mse_loss(self.critic2(states, actions), target_reward)
        risk_loss = F.mse_loss(self.risk_model(states, actions), target_cost)
        optimize(self.critic1_optimizer, critic1_loss)
        optimize(self.critic2_optimizer, critic2_loss)
        optimize(self.risk_optimizer, risk_loss)
        self.update_actor(states)
        soft_update(self.critic1_target, self.critic1)
        soft_update(self.critic2_target, self.critic2)
        soft_update(self.risk_target, self.risk_model)

    def store(self, state, action, reward, next_state, done, cost):
        self.replay_buffer.push(state, action, reward, next_state, done, cost)


class ActorPPO(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, max_action=1.0):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.mu_head(x), torch.clamp(self.log_std_head(x), -20, 2)

    def distribution(self, state):
        mean, log_std = self.forward(state)
        return torch.distributions.Normal(mean, log_std.exp())

    def sample(self, state):
        distribution = self.distribution(state)
        raw_action = distribution.sample()
        action = self.max_action * torch.tanh(raw_action)
        log_prob = squashed_log_probability(distribution, raw_action, self.max_action)
        return action, raw_action, log_prob

    def log_prob(self, state, raw_action):
        return squashed_log_probability(self.distribution(state), raw_action, self.max_action)

    def deterministic(self, state):
        mean, _ = self(state)
        return self.max_action * torch.tanh(mean)


class CriticPPO(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.v_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.v_head(x)


class PPOAgent:
    def __init__(self, state_dim, action_dim, max_action=1.0, lr=3e-4, hidden_dim=HIDDEN_DIM):
        self.actor = ActorPPO(state_dim, action_dim, hidden_dim, max_action).to(DEVICE)
        self.critic = CriticPPO(state_dim, hidden_dim).to(DEVICE)
        self.cost_critic = CriticPPO(state_dim, hidden_dim).to(DEVICE)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.cost_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=lr)
        self.memory = []

    @torch.no_grad()
    def select_action(self, state):
        action, raw_action, log_prob = self.actor.sample(tensor(state).unsqueeze(0))
        return action[0].cpu().numpy(), raw_action[0], log_prob[0]

    def store(self, state, action_raw, log_prob, reward, next_state, done, cost):
        self.memory.append((state, action_raw, log_prob, reward, next_state, done, cost))

    @staticmethod
    @torch.no_grad()
    def generalized_advantage(critic, states, next_states, signal, terminals):
        values = critic(states)
        next_values = critic(next_states)
        continuation = GAMMA * (1.0 - terminals)
        residuals = signal + continuation * next_values - values
        advantages = torch.empty_like(residuals)
        tail = torch.zeros_like(residuals[0])
        for t in reversed(range(len(residuals))):
            tail = residuals[t] + continuation[t] * GAE_LAMBDA * tail
            advantages[t] = tail
        returns = advantages + values
        return advantages, returns

    def update(self):
        if not self.memory:
            return
        states, raw, old, rewards, following, dones, costs = zip(*self.memory)
        states = tensor(states)
        next_states = tensor(following)
        terminals = tensor(dones).unsqueeze(1)
        raw_actions = torch.stack(raw)
        old_log_probs = torch.stack(old)
        reward_advantage, reward_targets = self.generalized_advantage(
            self.critic, states, next_states, tensor(rewards).unsqueeze(1), terminals
        )
        cost_advantage, cost_targets = self.generalized_advantage(
            self.cost_critic, states, next_states, tensor(costs).unsqueeze(1), terminals
        )
        advantage = reward_advantage - RISK["PPO"] * cost_advantage

        for _ in range(PPO_EPOCHS):
            log_probs = self.actor.log_prob(states, raw_actions)
            ratio = torch.exp(log_probs - old_log_probs)
            unclipped = ratio * advantage
            clipped = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * advantage
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            critic_loss = F.mse_loss(self.critic(states), reward_targets)
            risk_loss = F.mse_loss(self.cost_critic(states), cost_targets)
            optimize(self.actor_optimizer, actor_loss)
            optimize(self.critic_optimizer, critic_loss)
            optimize(self.cost_optimizer, risk_loss)
        self.memory.clear()


def train_mixed_expert(env, seed, max_episodes=EPISODES):
    with_expert = accepts_expert(env)
    agents = None
    state_dim = None
    for episode in range(max_episodes):
        scenario = TRAIN_SCENARIOS[episode % len(TRAIN_SCENARIOS)]
        reset_seed = seed * 10000 + episode
        state, info = reset(env, scenario, TRAIN_WEATHER, reset_seed)
        if agents is None:
            state_dim = state.size
            agents = {
                "DDPG": DDPGAgent(state_dim, ACTION_DIM),
                "SAC": SACAgent(state_dim, ACTION_DIM),
                "PPO": PPOAgent(state_dim, ACTION_DIM),
            }
        if state.size != state_dim:
            raise ValueError("Inconsistent observation dimension")

        previous_acceleration = acceleration(info)
        gate = ExpertGate()
        for step in range(MAX_STEPS):
            expert = gate.select(env, info, step, finish_ppo=agents["PPO"].update)

            agent = agents[expert]
            policy_state = encode(state)
            if expert == "PPO":
                action, raw_action, old_log_prob = agent.select_action(policy_state)
            else:
                action = agent.select_action(policy_state)

            next_state, info, current_acceleration, jerk, result = advance(
                env, action, expert, step, previous_acceleration, with_expert
            )
            if next_state.size != state_dim:
                raise ValueError("Inconsistent observation dimension")

            collision = result == "collision"
            done = result is not None
            reward = calculate_reward(
                expert, state, next_state, collision, current_acceleration[0], jerk, TRAIN_WEATHER
            )
            cost = calculate_risk_cost(next_state, collision)
            next_policy_state = encode(next_state)
            if expert == "PPO":
                agent.store(
                    policy_state, raw_action, old_log_prob, reward, next_policy_state, done, cost
                )
                if done:
                    agent.update()
            else:
                agent.store(policy_state, action, reward, next_policy_state, done, cost)
                agent.update()

            state = next_state
            previous_acceleration = current_acceleration
            if done:
                break

    return agents["DDPG"], agents["SAC"], agents["PPO"]


EXPERT_FILES = (
    "ddpg_actor", "ddpg_critic", "ddpg_risk_model",
    "sac_actor", "sac_critic1", "sac_critic2", "sac_risk_model",
    "ppo_actor", "ppo_critic", "ppo_risk_model",
)


def weight_path(directory, seed, component, timestamp):
    return Path(directory) / f"seed_{seed}" / f"{component}_{timestamp}.pth"


def save_models(ddpg, sac, ppo, directory, seed, timestamp):
    networks = {
        "ddpg_actor": ddpg.actor,
        "ddpg_critic": ddpg.critic,
        "ddpg_risk_model": ddpg.risk_model,
        "sac_actor": sac.actor,
        "sac_critic1": sac.critic1,
        "sac_critic2": sac.critic2,
        "sac_risk_model": sac.risk_model,
        "ppo_actor": ppo.actor,
        "ppo_critic": ppo.critic,
        "ppo_risk_model": ppo.cost_critic,
    }
    for component in EXPERT_FILES:
        target = weight_path(directory, seed, component, timestamp)
        target.parent.mkdir(parents=True, exist_ok=True)
        weights = networks[component].cpu().state_dict()
        if not all(torch.isfinite(value).all().item() for value in weights.values()):
            raise FloatingPointError("Nonfinite network parameters")
        temporary = target.with_suffix(".pth.tmp")
        try:
            torch.save(weights, temporary)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()


def train_seed(seed, directory, timestamp):
    seed_all(seed)
    env = make_env()
    try:
        ddpg, sac, ppo = train_mixed_expert(env, seed)
        save_models(ddpg, sac, ppo, directory, seed, timestamp)
    finally:
        env.close()


def train(path=WEIGHTS):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if any(weight_path(path, seed, name, timestamp).exists()
           for seed in SEEDS for name in EXPERT_FILES):
        raise FileExistsError(timestamp)
    for seed in SEEDS:
        train_seed(seed, path, timestamp)


if __name__ == "__main__":
    train()
