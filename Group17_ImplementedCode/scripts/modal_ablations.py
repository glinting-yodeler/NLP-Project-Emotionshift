"""Run the fixed EmotionShift ablations on Modal using the saved MELD CSVs."""
import modal

app = modal.App("emotionshift-ablations")
volume = modal.Volume.from_name("emotionshift-ablation-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("evidence/kaggle_executed_source/requirements.txt")
    .add_local_dir("evidence/kaggle_executed_source", remote_path="/workspace/project")
    .add_local_dir("data/raw", remote_path="/workspace/data")
    .add_local_dir("configs", remote_path="/workspace/configs")
)


@app.function(image=image, gpu="T4", timeout=86400, volumes={"/results": volume})
def train(variant: str):
    import subprocess

    configs = {
        "no_bypass": "/workspace/configs/modal_no_bypass.yaml",
        "no_speaker": "/workspace/configs/modal_no_speaker.yaml",
    }
    if variant not in configs:
        raise ValueError(variant)
    command = [
        "python", "-u", "/workspace/project/scripts/run_experiments.py",
        "--config", configs[variant],
        "--data-root", "/workspace/data",
        "--output", f"/results/{variant}",
    ]
    result = subprocess.run(command, check=False)
    volume.commit()
    if result.returncode:
        raise RuntimeError(f"{variant} training exited {result.returncode}")
    return f"/results/{variant}/emotionshift_handoff.zip"


@app.local_entrypoint()
def main(variant: str = "no_bypass"):
    print(train.remote(variant))
