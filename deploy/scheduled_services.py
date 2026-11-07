from pathlib import Path
root='/data/apps/lottery-k8'
units={
 'backup':('每天备份并实际恢复校验','/usr/bin/python3 -m src.operations backup --data /data/apps/lottery-k8/data --destination /data/apps/lottery-k8/backups','*-*-* 03:20:00','ubuntu'),
 'sync':('同步官方开奖并结算','/usr/bin/docker exec lotter-k8-web python -m src.operations sync','*-*-* 22:10:00','root'),
 'publish':('检查冻结协议并在开奖前发布','/usr/bin/docker exec lotter-k8-web python -m src.operations tick',None,'root'),
 'monitor':('检查数据与备份新鲜度','/usr/bin/docker exec lotter-k8-web python -m src.operations monitor','*-*-* *:35:00','root'),
}
for name,(desc,cmd,calendar,user) in units.items():
 base=Path('/etc/systemd/system')/f'lottery-k8-{name}'
 base.with_suffix('.service').write_text(f'''[Unit]
Description={desc}
After=network-online.target docker.service
[Service]
Type=oneshot
User={user}
WorkingDirectory={root}/current
ExecStart={cmd}
TimeoutStartSec=600
''')
 schedule=f'OnCalendar={calendar}' if calendar else 'OnBootSec=3min\nOnUnitActiveSec=5min'
 base.with_suffix('.timer').write_text(f'''[Unit]
Description={desc}
[Timer]
{schedule}
Persistent=true
[Install]
WantedBy=timers.target
''')
