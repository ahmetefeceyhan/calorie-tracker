"""scripts/issues.yaml → GitHub label, milestone ve issue'ları (gh CLI ile).

Kullanım:  gh auth login   (bir kez)
           python scripts/create_issues.py --repo ahmetefeceyhan/calorie-tracker --dry-run
           python scripts/create_issues.py --repo ahmetefeceyhan/calorie-tracker
Tekrar çalıştırılırsa aynı başlıklı issue'ları atlar.
"""
import argparse
import json
import subprocess
from pathlib import Path

import yaml


def gh(*args, check=True):
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=check).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((Path(__file__).parent / "issues.yaml").read_text(encoding="utf-8"))

    def run(*args, check=True):
        if a.dry_run:
            print("gh", *args)
            return "[]"
        return gh(*args, check=check)

    for lb in cfg["labels"]:
        run("label", "create", lb["name"], "--color", lb["color"], "--force", "-R", a.repo)

    existing_ms = {m["title"] for m in json.loads(run("api", f"repos/{a.repo}/milestones?state=all&per_page=100"))}
    for ms in cfg["milestones"]:
        if ms["title"] not in existing_ms:
            run("api", f"repos/{a.repo}/milestones", "-f", f"title={ms['title']}", "-f", f"due_on={ms['due']}T20:59:00Z")

    existing = {i["title"] for i in json.loads(run("issue", "list", "-R", a.repo, "--state", "all", "--limit", "500",
                                                   "--json", "title"))}
    for it in cfg["issues"]:
        if it["t"] in existing:
            continue
        args = ["issue", "create", "-R", a.repo, "--title", it["t"], "--body", it.get("b", "") or "-",
                "--milestone", it["m"]]
        for lb in it.get("l", []):
            args += ["--label", lb]
        run(*args)
    print(f"{len(cfg['issues'])} issue işlendi.")


if __name__ == "__main__":
    main()
