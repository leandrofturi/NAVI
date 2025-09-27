from datetime import datetime


def ppo_folder_name(exp="ppo", env="WSIObservation", pool="gpoolv2", tag=None):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"_{tag}" if tag else ""
    base = (f"{exp}_{env}-{pool}{tag}_{ts}")
    return base
