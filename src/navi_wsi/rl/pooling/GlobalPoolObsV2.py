import numpy as np
from gymnasium import ObservationWrapper, spaces


class GlobalPoolObsV2(ObservationWrapper):
    """
    (N_tiles, d) -> concat([mean, std, min, max, q25, q75], visited_ratio) ->
    shape = 6*d + 1
    Assume que a 6a coluna do obs original (índice 5) é 'visited_flag' in [0,1]
    """
    def __init__(self, env):
        super().__init__(env)
        d = env.feat_dim  # ex.: 6
        self.out_dim = 6 * d + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.out_dim,), dtype=np.float32
        )

    def observation(self, obs):
        # obs: (N, d)
        obs = obs.astype(np.float32)
        mean = obs.mean(axis=0)
        std = obs.std(axis=0)
        mn = obs.min(axis=0)
        mx = obs.max(axis=0)
        q25 = np.quantile(obs, 0.25, axis=0)
        q75 = np.quantile(obs, 0.75, axis=0)
        visited_ratio = float(obs[:, 5].mean()) if obs.shape[1] > 5 else 0.0
        return np.concatenate(
            [
                mean, std, mn, mx, q25, q75,
                np.array([visited_ratio], dtype=np.float32)
            ], axis=0
        ).astype(np.float32)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)
