import os
import glob
import csv
from datetime import datetime
from pathlib import Path


def list_wsis(
    path_or_glob: str,
    recursive: bool = True,
    endswith: str = ".svs"
) -> list[str]:
    """
    Aceita:
      - caminho de pasta (lista *.svs dentro)
      - padrão glob (*.svs)
    Retorna lista ordenada de caminhos existentes.
    """
    if endswith[0] != '.':
        endswith = '.' + endswith

    paths = []
    if os.path.isdir(path_or_glob):
        if recursive:
            for root, _, files in os.walk(path_or_glob):
                for f in files:
                    if f.lower().endswith(endswith):
                        paths.append(os.path.join(root, f))
        else:
            paths = glob.glob(os.path.join(path_or_glob, f"*{endswith}"))
    else:
        paths = glob.glob(path_or_glob, recursive=recursive)
    return sorted(paths)


def load_labels_csv(labels_csv: str) -> dict[str, str]:
    """
    Lê CSV com colunas: slide_path,label
    Retorna dict que aceita lookup por path completo OU basename.
    """
    print(f"carregando '{Path(labels_csv).name}'...", end=" ", flush=True)
    labels_map = {}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert "slide_path" in reader.fieldnames and "label" in \
            reader.fieldnames, "CSV deve ter colunas: slide_path,label"
        for row in reader:
            sp = row["slide_path"]
            lb = row["label"]
            if sp:
                labels_map[sp] = lb
                labels_map[os.path.basename(sp)] = lb
    print("done!")
    return labels_map


def ppo_folder_name(exp="ppo", env="WSIObservation", pool="gpoolv2", tag=None):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"_{tag}" if tag else ""
    base = (f"runs/{exp}_{env}-{pool}{tag}_{ts}")
    return base


def show_banner():
    print(r"""

 ███╗   ██╗ █████╗ ██╗   ██╗██╗
 ████╗  ██║██╔══██╗██║   ██║██║
 ██╔██╗ ██║███████║██║   ██║██║
 ██║╚██╗██║██╔══██║╚██╗ ██╔╝██║
 ██║ ╚████║██║  ██║ ╚████╔╝ ██║
 ╚═╝  ╚═══╝╚═╝  ╚═╝  ╚═══╝  ╚═╝
 NAVI - Navigation for Attention-based Visual Insights
""")
