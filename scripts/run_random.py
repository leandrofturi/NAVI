import os
import sys
import shutil
from pathlib import Path
from tqdm import tqdm
from navi_wsi.utils import list_wsis
from navi_wsi.envs import WSIObservationEnv


n_runs = 1

wsi_files = list_wsis(sys.argv[1])
if not wsi_files:
    raise SystemExit("Nenhum arquivo encontrado. Ajuste o caminho.")

# CSV de rótulos opcional: slide_path,label
labels_csv = None
if len(sys.argv) > 2:
    labels_csv = sys.argv[2]

output_path = Path("runs/random")
if os.path.exists(output_path):
    shutil.rmtree(output_path)
output_path.mkdir(parents=True, exist_ok=True)
current_directory = Path.cwd()


def main():
    os.chdir(str(output_path))

    env = WSIObservationEnv(
        wsi_files,
        scan_level=None,  # escolhe um nível intermediário automaticamente
        # tile_size=256,
        fixed_grid=[3, 3],
        max_steps=5,
        reward_mode="tissue",
        labels_csv=labels_csv,
        tissue_mask_only=False,
        initial_features=.0
    )

    for ep in range(n_runs):
        obs, info = env.reset()
        total_r = 0.0
        iter = 1
        with tqdm(total=env.max_steps) as pbar:
            while True:
                pbar.set_postfix_str(f"{iter}/{env.max_steps}")
                action = env.sample()
                obs, r, term, trunc, info = env.step(action)
                total_r += r
                if term or trunc:
                    break
                iter += 1
                pbar.update(1)

        print(f"[Episódio {ep+1}] slide={info['slide_path']} "
              f"label={info['label']} reward={total_r:.3f}")

        # Visualização do caminho (salva PNG por episódio)
        out_png = f"obs_path_ep{ep+1}.png"
        env.render(save_path=out_png)
        print(f"Figura salva em: {out_png}")

    os.chdir(str(current_directory))

    env.close()


if __name__ == "__main__":
    import cProfile
    import pstats
    import io

    pr = cProfile.Profile()
    pr.enable()

    main()

    # print()
    pr.disable()
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative")
    # ps.print_stats(40)  # top 40
    # print(s.getvalue())
