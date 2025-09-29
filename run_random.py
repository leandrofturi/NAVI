import os
from pathlib import Path
from wsi_env import WSIObservationEnv, list_svs


svs_files = list_svs("/home/lfurlam/Documentos/TCGA-SKCM/download/PKG-Biobank_CMB-MEL_v5/CMB-MEL/*.svs")
if not svs_files:
    raise SystemExit("Nenhum .svs encontrado. Ajuste o caminho em svs_files.")

# CSV de rótulos opcional: slide_path,label
labels_csv = None # "/home/lfurlam/Documentos/TCGA-SKCM/LABEL_LIST-fake.csv"

output_path = Path("random")
output_path.mkdir(parents=True, exist_ok=True)
current_directory = Path.cwd()
os.chdir(str(output_path))

env = WSIObservationEnv(
    svs_files,
    scan_level=None,  # escolhe um nível intermediário automaticamente
    tile_size=512,
    stride=None,  # None: stride = tile_size (sem overlap)
    obs_downsample=64,
    zoom_read_limit=(1024, 1024),
    max_steps=20,
    reward_mode="tissue",  # "tissue" | "final_label" | "mixed"
    labels_csv=labels_csv,  # habilite se tiver CSV de rótulos
    positive_labels=("1", "true", "pos", "positive"),
    tissue_reward_scale=1.0,
    label_reward_positive=1.0,
    label_reward_negative=-1.0,
    seed=42
)

for ep in range(2):
    obs, info = env.reset()
    total_r = 0.0
    while True:
        action = env.action_space.sample()  # pega uma ação aleatória, sem olhar o estado (obs)
        obs, r, term, trunc, _ = env.step(action)
        total_r += r
        if term or trunc:
            break

    print(f"[Episódio {ep+1}] slide={info['slide_path']} label={info['label']} reward={total_r:.3f}")

    # Visualização do caminho (salva PNG por episódio)
    out_png = f"obs_path_ep{ep+1}.png"
    env.render(mode="path", save_path=out_png)
    print(f"Figura salva em: {out_png}")

os.chdir(str(current_directory))

env.close()
