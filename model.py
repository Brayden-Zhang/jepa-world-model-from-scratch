"""
JEPA World Model from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_env_state
def init_env_state(room_size: int = 8, seed: int | None = None) -> torch.Tensor:
    # TODO: Initialize a random agent position state inside a square 2D room...
    
    
    if seed is not None:
        torch.manual_seed(seed)

    return torch.randint(0, room_size, (2,), dtype=torch.float32)

# Step 2 - apply_action
def apply_action(state: torch.Tensor, action: int, room_size: int = 8) -> torch.Tensor:
    next_state = state.clone()

    if action == 0:    # up: y - 1
        next_state[1] -= 1
    elif action == 1:  # down: y + 1
        next_state[1] += 1
    elif action == 2:  # left: x - 1
        next_state[0] -= 1
    elif action == 3:  # right: x + 1
        next_state[0] += 1

    return torch.clamp(next_state, 0, room_size - 1)

# Step 3 - render_observation
def render_observation(state: torch.Tensor, room_size: int = 8) -> torch.Tensor:
    # TODO: Render a (1, room_size, room_size) float32 obs with agent pixel 1.0...
    
    obs = torch.zeros((1, room_size, room_size), dtype = torch.float32)
    x = int(state[0].item())
    y = int(state[1].item())

    obs[0, y, x] = 1.0

    return obs

# Step 4 - env_reset
def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Reset the environment by sampling a new state and its observation.
    
    new_state = init_env_state(room_size, seed)
    
    new_obs = render_observation(new_state, room_size)

    return new_state, new_obs

# Step 5 - env_step
def env_step(state: torch.Tensor, action: int, room_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Advance the env by one action; return (next_state, next_observation).
    

    next_state = apply_action(state, action, room_size)
    next_observation = render_observation(next_state, room_size)

    return next_state, next_observation

# Step 6 - collect_random_transitions
import torch

def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    state, obs = env_reset(room_size=room_size, seed=seed)

    observations = []
    actions = []
    next_observations = []
    states = []
    next_states = []

    for _ in range(num_transitions):
        action = int(torch.randint(0, 4, (1,), generator=generator).item())
        next_state, next_obs = env_step(state, action, room_size=room_size)

        observations.append(obs)
        actions.append(action)
        next_observations.append(next_obs)
        states.append(state)
        next_states.append(next_state)

        state, obs = next_state, next_obs

    if num_transitions == 0:
        return {
            "observations": torch.empty((0, 1, room_size, room_size), dtype=torch.float32),
            "actions": torch.empty((0,), dtype=torch.long),
            "next_observations": torch.empty((0, 1, room_size, room_size), dtype=torch.float32),
            "states": torch.empty((0, 2), dtype=torch.float32),
            "next_states": torch.empty((0, 2), dtype=torch.float32),
        }

    return {
        "observations": torch.stack([torch.as_tensor(o, dtype=torch.float32) for o in observations]),
        "actions": torch.tensor(actions, dtype=torch.long),
        "next_observations": torch.stack([torch.as_tensor(o, dtype=torch.float32) for o in next_observations]),
        "states": torch.stack([torch.as_tensor(s, dtype=torch.float32) for s in states]),
        "next_states": torch.stack([torch.as_tensor(s, dtype=torch.float32) for s in next_states]),
    }

# Step 7 - build_transition_dataset
def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0) -> dict:
    # Build a JEPA training-ready transition dataset by collecting random transitions
    return collect_random_transitions(
        num_transitions=num_transitions,
        room_size=room_size,
        seed=seed,
    )

# Step 8 - init_encoder_params
def init_encoder_params(obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0) -> dict:
    # TODO: Initialize parameters of a small CNN encoder that maps pixel observations to latent embeddings.
    

    seed = torch.manual_seed(seed)

    h1 = (room_size + 2 * 1 - 3) // 1 + 1
    h2 = (h1 + 2*1-3)//2 + 1


    conv1_out = 16
    conv2_out = 32

    fc_in = conv2_out * h2 * h2

    def _weight(shape):
        return (torch.randn(shape) * 0.1).requires_grad_(True)

    def _bias(shape):
        return torch.zeros(shape, requires_grad=True)


    return {
        "conv1_w": _weight((conv1_out, obs_channels, 3, 3)), 
        "conv1_b": _bias((conv1_out,)),
        "conv2_w": _weight((conv2_out, conv1_out, 3, 3)),
        "conv2_b": _bias((conv2_out,)),
        "fc_w": _weight((latent_dim, fc_in)),
        "fc_b": _bias((latent_dim,)),
    }

# Step 9 - encoder_forward
def encoder_forward(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # TODO: Run a small two-layer CNN that maps pixel observations to latent embeddings.
    
    # obs: (b, c, h, w)

    conv1 = F.relu(
        F.conv2d(
            obs,
            encoder_params["conv1_w"],
            encoder_params["conv1_b"],
            stride=1,
            padding=1,
        )
    )
    conv2 = F.relu(
        F.conv2d(
            conv1,
            encoder_params["conv2_w"],
            encoder_params["conv2_b"],
            stride=2,
            padding=1,
        )
    )
    flat = conv2.flatten(start_dim=1)
    return F.linear(flat, encoder_params["fc_w"], encoder_params["fc_b"])

# Step 10 - init_target_encoder
def init_target_encoder(encoder_params: dict) -> dict:
    # TODO: Create the EMA target encoder by deep-copying the online encoder params.
    return {k: v.detach().clone() for k, v in encoder_params.items()}

# Step 11 - ema_update
def ema_update(target_params: dict, encoder_params: dict, tau: float = 0.99) -> dict:
    # TODO: Refresh target encoder params via EMA of the online encoder.
    
    # target_params = tau * target_params + (1-tau) * encoder_params
    
    updated = {}

    with torch.no_grad():
        for key in target_params:
            updated[key] = tau * target_params[key] + (1-tau) * encoder_params[key]

    return updated

# Step 12 - encode_batch
def encode_batch(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # TODO: Batch-encode observations into latent embeddings using encoder params.
    
    latent_embs = encoder_forward(obs, encoder_params)
    return latent_embs

# Step 13 - init_predictor_params
import torch

def init_predictor_params(
    latent_dim: int = 32,
    action_dim: int = 4,
    hidden_dim: int = 64,
    seed: int = 0,
) -> dict:
    # Initialize and return a dict of MLP predictor parameters.
    torch.manual_seed(seed)

    def _weights(shape):
        return (torch.randn(shape) * 0.02).requires_grad_(True)

    def _bias(shape):
        return torch.zeros(shape, requires_grad=True)

    return {
        "action_embed_w": _weights((action_dim, latent_dim)),
        "fc1_w": _weights((hidden_dim, 2 * latent_dim)),
        "fc1_b": _bias((hidden_dim,)),
        "fc2_w": _weights((latent_dim, hidden_dim)),
        "fc2_b": _bias((latent_dim,)),
    }

# Step 14 - embed_action (not yet solved)
# TODO: implement

# Step 15 - predictor_forward (not yet solved)
# TODO: implement

# Step 16 - predict_next_embedding (not yet solved)
# TODO: implement

# Step 17 - prediction_loss (not yet solved)
# TODO: implement

# Step 18 - variance_loss (not yet solved)
# TODO: implement

# Step 19 - covariance_loss (not yet solved)
# TODO: implement

# Step 20 - vicreg_regularizer (not yet solved)
# TODO: implement

# Step 21 - jepa_loss (not yet solved)
# TODO: implement

# Step 22 - collapse_metric (not yet solved)
# TODO: implement

# Step 23 - jepa_training_step (not yet solved)
# TODO: implement

# Step 24 - train_jepa (not yet solved)
# TODO: implement

# Step 25 - rollout_latent_dynamics (not yet solved)
# TODO: implement

# Step 26 - multi_step_prediction_error (not yet solved)
# TODO: implement

# Step 27 - init_linear_probe (not yet solved)
# TODO: implement

# Step 28 - train_linear_probe (not yet solved)
# TODO: implement

# Step 29 - probe_state_recovery (not yet solved)
# TODO: implement

# Step 30 - encode_goal (not yet solved)
# TODO: implement

# Step 31 - latent_cost (not yet solved)
# TODO: implement

# Step 32 - sample_action_sequences (not yet solved)
# TODO: implement

# Step 33 - score_action_sequences (not yet solved)
# TODO: implement

# Step 34 - select_best_plan (not yet solved)
# TODO: implement

# Step 35 - mpc_step (not yet solved)
# TODO: implement

# Step 36 - run_mpc_episode (not yet solved)
# TODO: implement

# Step 37 - evaluate_planner (not yet solved)
# TODO: implement

# Step 38 - jepa_world_model_experiment (not yet solved)
# TODO: implement

