from decision_transformer_atari import GPTConfig, GPT
import torch

# Model config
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

# Init model
model = GPT(mconf)

# Load checkpoint on CPU
checkpoint_path = "checkpoints/Breakout_123.pth"  # or Pong, Qbert, Seaquest
checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))

# Some checkpoints save as dict with "model" key, others just the state_dict
if isinstance(checkpoint, dict) and "model" in checkpoint:
    model.load_state_dict(checkpoint["model"])
else:
    model.load_state_dict(checkpoint)

# Put model on CPU and set to eval
device = torch.device("cpu")
model.to(device)
model.eval()

