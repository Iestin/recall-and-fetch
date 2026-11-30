import gymnasium as gym

# Registering lets other code create the environment by name, with
# gym.make("RecallFetch/Recall-v0"), as with Gymnasium's built-in games.
gym.register(id="RecallFetch/Recall-v0", entry_point="recall_fetch.envs.recall:RecallEnv")
