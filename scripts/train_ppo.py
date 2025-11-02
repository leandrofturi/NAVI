import os
import sys
import yaml
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
# from gymnasium.wrappers import TimeLimit
from navi_wsi.utils import list_wsis, ppo_folder_name
from navi_wsi.envs import WSIObservationEnv
from navi_wsi.rl.pooling import GlobalPoolObs


if __name__ == "__main__":

    config_file = Path("configs/default.yaml")
    if len(sys.argv) > 1:
        config_file = Path(sys.argv[1])

    if not config_file.is_file():
        raise FileNotFoundError(f"Arquivo {config_file} não encontrado.")

    with open(config_file, "r", encoding="utf-8") as f:
        CFG = yaml.safe_load(f)

    wsi_files = list_wsis(CFG["data"]["wsi_glob"])
    if not wsi_files:
        raise SystemExit("Nenhum arquivo encontrado. "
                         "Ajuste o caminho em wsi_glob.")

    output_path = Path(ppo_folder_name(
        CFG["exp"]["name"],
        env="WSIObservation",
        pool="GlobalPoolObs"
    ))
    output_path.mkdir(parents=True, exist_ok=True)
    current_directory = Path.cwd()
    os.chdir(str(output_path))

    def make_env(seed: int, rank: int):
        def _fn():
            env = WSIObservationEnv(
                wsi_files,
                **CFG["env"],
                auto_save_dir=f"steps-{rank+1}"
            )
            env = GlobalPoolObs(env)
            # env = TimeLimit(env, max_episode_steps=20)
            env.reset(seed=seed + rank)
            return env
        return _fn

    n_envs = CFG["vec"]["n_envs"]

    if n_envs == 1:
        env = make_env(seed=CFG["vec"]["seed"], rank=0)()
    else:
        env = SubprocVecEnv(
            [make_env(seed=CFG["vec"]["seed"], rank=i) for i in range(n_envs)]
        )
        env = VecMonitor(env, filename=None)
    model = PPO(
        "MlpPolicy", env,
        **CFG["ppo"]
    )
    model.learn(**CFG["learn"])

    obs, info = env.reset()
    ep_r = 0.0
    while True:
        # pega a ação mais provável / média (argmax em discreto
        # média da Gaussiana em contínuo)
        action, _ = model.predict(obs, deterministic=False)
        obs, r, term, trunc, _ = env.step(action)
        ep_r += r
        if term or trunc:
            break
    print("Recompensa do episódio (PPO):", ep_r)

    # Visualização da trajetória aprendida
    env.render(save_path="ppo_observation_path.png", overlay="reward")
    print("Figura salva em: ppo_observation_path.png")

    os.chdir(str(current_directory))

    env.close()
