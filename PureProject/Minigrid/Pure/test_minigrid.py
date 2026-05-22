import gymnasium as gym
import minigrid

env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="human")
obs, info = env.reset(seed=42)

for _ in range(50):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()