import numpy as np
from gymnasium import ObservationWrapper, spaces


class GlobalPoolObs(ObservationWrapper):
    """
    Agrega (N_tiles, feat_dim) -> (feat_dim,) via média
    MLP baratinho
    """
    def __init__(self, env):
        super().__init__(env)
        feat_dim = env.feat_dim
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(feat_dim,), dtype=np.float32
        )

    def observation(self, obs):
        return obs.mean(axis=0, keepdims=False).astype(np.float32)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)
