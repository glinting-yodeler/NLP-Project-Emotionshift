"""Launch the matched-size LSTM experiment on Modal."""
import modal

app = modal.App("emotionshift-lstm")
volume = modal.Volume.from_name("emotionshift-ablation-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("evidence/kaggle_executed_source/requirements.txt")
    .add_local_dir("evidence/kaggle_executed_source", remote_path="/workspace/project")
    .add_local_dir("modal_lstm", remote_path="/workspace/modal_lstm")
    .add_local_dir("data/raw", remote_path="/workspace/data")
    .add_local_dir("configs", remote_path="/workspace/configs")
)


@app.function(image=image, gpu="T4", timeout=86400, volumes={"/results": volume})
def train_lstm():
    import subprocess

    command = ["python", "-u", "/workspace/modal_lstm/worker.py",
               "--config", "/workspace/configs/modal_lstm.yaml",
               "--data-root", "/workspace/data", "--output", "/results/lstm"]
    result = subprocess.run(command, check=False)
    volume.commit()
    if result.returncode:
        raise RuntimeError(f"LSTM training exited {result.returncode}")
    return "/results/lstm/emotionshift_handoff.zip"


@app.local_entrypoint()
def main():
    call = train_lstm.spawn()
    print(f"Spawned LSTM training: {call.object_id}")
