import json
from pathlib import Path
import subprocess

ROOT = Path("dist")
PACK = ROOT/"dllm_finetune_pack"
REMOTE = "gdrive:vit_cnn_dllm/dllm_finetune_pack"


def upload(remote=REMOTE):
    report = json.loads((ROOT/"qa_report.json").read_text())
    if report["passed"] != 6 or not (PACK/"ocr_error_profile.json").exists():
        raise ValueError("Upload requires six passing checks and ocr_error_profile.json")
    transfer(ROOT, remote)


def transfer(root, remote):
    pack = root/"dllm_finetune_pack"
    for name in ("qa_report.json", "mask_samples.txt"):
        subprocess.run(["rclone", "copyto", root/name, remote+"/"+name], check=True)
        subprocess.run(["rclone", "check", root, remote, "--include", "/"+name], check=True)
    subprocess.run(["rclone", "copy", pack, remote], check=True)
    subprocess.run(["rclone", "check", pack, remote, "--exclude", "/qa_report.json",
                    "--exclude", "/mask_samples.txt"], check=True)


if __name__ == "__main__":
    upload()
