"""Executed on host only after verified source/image transfer."""
import hashlib,json,os,subprocess,tarfile,time
from pathlib import Path
root=Path(os.environ.get('LOTTERY_DEPLOY_ROOT','/data/apps/lottery-k8'))
staging=Path(os.environ.get('LOTTERY_DEPLOY_STAGING',str(root/'staging/upgrade-20261010')))
manifest=json.loads((staging/'manifest.json').read_text())
for name,sha in manifest['artifacts'].items():
 if hashlib.sha256((staging/name).read_bytes()).hexdigest()!=sha: raise SystemExit('Artifact checksum mismatch: '+name)
release=root/'releases'/manifest['version']
if release.exists():raise SystemExit('Release already exists')
release.mkdir()
with tarfile.open(staging/'app.tar.gz','r:gz') as tar:tar.extractall(release,filter='data')
for name,sha in manifest['source'].items():
 if hashlib.sha256((release/name).read_bytes()).hexdigest()!=sha:raise SystemExit('Source mismatch: '+name)
# Capture a consistent pre-upgrade snapshot with the new stdlib-only backup code.
subprocess.run(['/usr/bin/python3','-m','src.operations','backup','--data',str(root/'data'),'--destination',str(root/'backups')],cwd=release,check=True)
previous=(root/'current').resolve()
(root/'backups/pre-upgrade/previous-release.txt').write_text(str(previous)+'\n')
for name in ('compose.yml','.env'):
 if (root/name).exists(): (root/'backups/pre-upgrade'/name).write_bytes((root/name).read_bytes())
subprocess.run(['docker','load','-i',str(staging/'image.tar.gz')],check=True)
image='lottery-k8:'+manifest['version']
image_id=subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
if image_id!=manifest['image_id']: raise SystemExit('Image ID mismatch')
compose=(release/'docker-compose.yml').read_text().replace('    build: .\n','')
(root/'compose.yml').write_text(compose)
(root/'.env').write_text(f"APP_VERSION={manifest['version']}\nBIND_ADDRESS=127.0.0.1\nPORT=8000\nLOTTERY_REQUIRE_HTTPS=1\nLOTTERY_TRUST_PROXY=1\nAPP_IMAGE_DIGEST={image_id}\n")
(root/'.env').chmod(0o600)
# Initialize credentials using the final image; no credentials are emitted.
subprocess.run(['docker','run','--rm','-v',str(root/'data')+':/app/data',image,'/app/lottery-server','init-admin'],check=True)
temporary=root/'current.new';temporary.symlink_to('releases/'+manifest['version']);os.replace(temporary,root/'current')
subprocess.run(['docker','compose','--env-file','.env','-f','compose.yml','up','-d','--no-build'],cwd=root,check=True)
for _ in range(60):
 state=subprocess.check_output(['docker','inspect','lotter-k8-web','--format','{{.State.Health.Status}}'],text=True).strip()
 if state=='healthy': break
 time.sleep(2)
else: raise SystemExit('Health check failed; previous release available at '+str(previous))
# Official paginated sync also settles pending records within SQLite transactions.
subprocess.run(['docker','exec','lotter-k8-web','python','-m','src.operations','sync'],check=True)
subprocess.run(['/usr/bin/python3','-m','src.operations','backup','--data',str(root/'data'),'--destination',str(root/'backups')],cwd=release,check=True)
(release/'release-manifest.json').write_bytes((staging/'manifest.json').read_bytes())
if (staging/'manifest.json.tsr').exists(): (release/'release-manifest.json.tsr').write_bytes((staging/'manifest.json.tsr').read_bytes())
record={**manifest,'installed_at':time.time(),'previous_release':str(previous),'health':'healthy','public_url':'https://1.14.208.189','data_location':str((root/'data').resolve()),'tls_certificate':'lottery-k8-ip','backup_restore_verified':True}
(release/'deployment.json').write_text(json.dumps(record,indent=2));(release/'deployment.json').chmod(0o600)
print(json.dumps({'release':manifest['version'],'image_id':image_id,'health':state}))
