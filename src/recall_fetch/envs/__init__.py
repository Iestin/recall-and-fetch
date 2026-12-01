import gymnasium as gym

# Registering lets other code create the environments by name, with
# gym.make("RecallFetch/Recall-v0"), as with Gymnasium's built-in games.
gym.register(id="RecallFetch/Recall-v0", entry_point="recall_fetch.envs.recall:RecallEnv")
gym.register(id="RecallFetch/Fetch-v0", entry_point="recall_fetch.envs.fetch:FetchEnv")
