import torch
import minari
import numpy as np
import cv2
from collections import deque
from decision_transformer_atari import GPTConfig, GPT
from utils import sample  # helper from repo

# --------------------------
# 1. Load pretrained model
# --------------------------
vocab_size = 4
block_size = 90
model_type = "reward_conditioned"
timesteps = 2654

mconf = GPTConfig(
    vocab_size,
    block_size,
    n_layer=6,
    n_head=8,
    n_embd=128,
    model_type=model_type,
    max_timestep=timesteps,
)
model = GPT(mconf)

checkpoint_path = "checkpoints/Breakout_123.pth"
checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
model.load_state_dict(checkpoint)
model.eval()

# --------------------------
# 2. Load dataset
# --------------------------
dataset = minari.load_dataset("atari/breakout/expert-v0", download=True)
episode = dataset[3]   # one trajectory
obs = episode.observations  # (T, 210, 160, 3)
actions = episode.actions   # (T,)
rewards = episode.rewards   # (T,)
print(actions[1:90])
print(actions.shape, rewards.shape, obs.shape)

# --------------------------
# 3. Preprocess states into stacked 4 grayscale frames
# --------------------------
def preprocess_frame(frame):
    # Convert RGB → grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    # Resize to 84x84
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return gray

processed_obs = np.array([preprocess_frame(f) for f in obs])  # (T, 84, 84)

# Stack 4 consecutive frames
stacked_states = []
for t in range(3, len(processed_obs)):
    stack = np.stack(processed_obs[t-3:t+1], axis=0)  # (4, 84, 84)
    stacked_states.append(stack)

stacked_states = np.array(stacked_states)  # (T-3, 4, 84, 84)

# --------------------------
# 3. Match block_size format
# --------------------------
T = min(89, len(stacked_states))

# States
states = stacked_states[:T]                        # (T, 4, 84, 84)
states = states.reshape(T, -1).copy()              # (T, 4*84*84) -> copy avoids negative stride
states = torch.tensor(states, dtype=torch.float32).unsqueeze(0)  # (1, T, 4*84*84)

# Actions + Targets
actions = np.array(actions[3:T+3]).copy()          # ensure positive stride
actions = torch.tensor(actions, dtype=torch.long).unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
targets = actions.clone()  # usually targets = shifted actions

# Reward-to-go
rtgs = np.flip(np.cumsum(np.flip(rewards[3:T+3], axis=0)), axis=0).copy()  # copy fixes stride issue
rtgs = torch.tensor(rtgs, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)  # (1, T, 1)

# Timesteps (start at 0..T-1)
timesteps = torch.arange(T, dtype=torch.long).unsqueeze(0).unsqueeze(-1)  # (1, T, 1)


# --------------------------
# Final shapes
# --------------------------
print("states:", states.shape)
print("actions:", actions.shape)
print("targets:", targets.shape)
print("rtgs:", rtgs.shape)
print("timesteps:", timesteps.shape)

# --------------------------
# 5. Run inference
# --------------------------
pred_action = sample(
    model,
    states,
    steps=1,            # predict next action
    temperature=1.0,
    sample=False,       # greedy decoding
    top_k=4,
    actions=actions,
    rtgs=rtgs,
    timesteps=timesteps
)

print("Predicted Action:", pred_action.item())
