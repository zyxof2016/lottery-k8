"""Preserve post-upgrade records before returning to the prior JSON application."""
import os,subprocess
from pathlib import Path
root=Path('/data/apps/lottery-k8')
# Export through the running application's schema, atomically, before downgrade.
subprocess.run(['docker','exec','lotter-k8-web','python','-c',"import json; from src.play_store import load_play; from src.storage import atomic_write; from pathlib import Path; atomic_write(Path('data/play_predictions.json'), json.dumps([r.to_dict() for r in load_play()],ensure_ascii=False,indent=2))"],check=True)
for name in ('compose.yml','.env'):(root/name).write_bytes((root/'backups/pre-upgrade'/name).read_bytes())
previous=(root/'backups/pre-upgrade/previous-release.txt').read_text().strip()
link=root/'current.rollback';link.symlink_to(previous);os.replace(link,root/'current')
subprocess.run(['docker','compose','--env-file','.env','-f','compose.yml','up','-d','--no-build'],cwd=root,check=True)
print('Rolled back application; exported current SQLite records to JSON. HTTPS remains enabled.')
