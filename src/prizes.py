"""Issue-versioned base awards; promotional eligibility is deliberately separate."""
import math
import re
from pathlib import Path

SETTLEMENT_VERSION = 2
CHANGE_ISSUE = '2025350'
LEGACY = {
    1:{1:4.6}, 2:{2:19.}, 3:{3:53.,2:3.}, 4:{4:100.,3:5.,2:3.},
    5:{5:1000.,4:21.,3:3.}, 6:{6:3000.,5:30.,4:10.,3:3.},
    7:{7:10000.,6:288.,5:28.,4:4.,0:2.},
    8:{8:50000.,7:800.,6:88.,5:10.,4:3.,0:2.},
    9:{9:300000.,8:2000.,7:200.,6:20.,5:5.,4:3.,0:2.},
    10:{9:8000.,8:800.,7:80.,6:5.,5:3.,0:2.}}
CURRENT = {
    1:{1:4.5}, 2:{2:19.}, 3:{3:52.,2:3.}, 4:{4:93.,3:5.,2:3.},
    5:{5:1000.,4:20.,3:3.}, 6:{6:2880.,5:30.,4:10.,3:3.},
    7:{7:8500.,6:300.,5:30.,4:4.,0:2.},
    8:{8:50000.,7:800.,6:80.,5:10.,4:3.,0:2.},
    9:{8:2000.,7:225.,6:22.,5:5.,4:3.,0:2.},
    10:{9:8000.,8:720.,7:80.,6:5.,5:3.,0:2.}}
NOTICE_URL = 'https://www.swlc.net.cn/article/ed9ba644-7fb1-4495-b9e5-919cac4da899.html'
RULES_URL = 'https://mzt.hunan.gov.cn/mzt/fc/xwzxfc/tzggfc/202512/33876806/files/063f93b6de584c4b9784235575bb304a.pdf'
RULES_SHA256 = 'dc01710ec60a3b691007f62370696e4e27ce44f6ac138db276b112c58f5fb0f9'


def current_rules(issue=None):
    if issue is not None and (not isinstance(issue,str) or not re.fullmatch(r'\d{7}',issue)):
        raise ValueError('奖表期号须为7位数字')
    return issue is None or issue >= CHANGE_ISSUE


def fixed_table(issue=None):
    return CURRENT if current_rules(issue) else LEGACY


def floating_plays(issue=None):
    return (9,10) if current_rules(issue) else (10,)


def rules_metadata(issue=None):
    return {'settlement_version':SETTLEMENT_VERSION,
            'version':'kl8_from_2025350' if current_rules(issue) else 'kl8_through_2025349',
            'issue':issue, 'effective_from':CHANGE_ISSUE if current_rules(issue) else None,
            'floating_plays':list(floating_plays(issue)), 'notice_url':NOTICE_URL,
            'rules_url':RULES_URL if current_rules(issue) else 'https://ncga.nc.gov.cn/ncsmzj/flcp/202111/84bbd9d905bd4079b2f6afbdd812e2f7.shtml',
            'rules_pdf_sha256':RULES_SHA256 if current_rules(issue) else None,
            'scope':'基础奖；不含需要实体票金额、倍投及购买凭证核验的额外派奖'}


def award(pick_n, hits, issue=None, official=None):
    floating = hits == pick_n and pick_n in floating_plays(issue)
    fixed = fixed_table(issue)[pick_n].get(hits, 0.)
    tier = None
    if official:
        if official['payload']['issue'] != issue:
            raise ValueError('官方奖额期号不匹配')
        tier = official['payload']['grades'].get(f'{pick_n}:{hits}')
        if tier is not None and tier['amount'] is not None and not floating:
            fixed = tier['amount']
    floating_amount = (tier['amount'] if tier and tier['amount'] is not None and tier['amount'] > 0 else None) if floating else 0.
    return {'fixed_prize':fixed,'floating_prize':floating_amount,
            'total_prize':None if floating_amount is None else fixed+floating_amount,
            'is_floating':floating,'official_verified':official is not None}


def cache_official_prizes(raw, directory):
    """Store the original official response plus checked, complete base award tiers."""
    from src.fetcher import CWL_API, parse_draw_record
    from src.research.audit import read_checked, write_new
    draw=parse_draw_record(raw)
    if not raw.get('prizegrades'):
        return None
    expected={f'{n}:{h}' for n,tiers in fixed_table(draw.issue).items() for h in tiers}
    expected.update(f'{n}:{n}' for n in floating_plays(draw.issue))
    grades={}
    for grade in raw['prizegrades']:
        match=re.fullmatch(r'x(\d+)z(\d+)',grade['type'])
        if not match: raise ValueError('官方奖级标识异常')
        n,h=map(int,match.groups());key=f'{n}:{h}'
        winners=int(grade['typenum'])
        raw_amount=str(grade['typemoney']).strip().replace(',','')
        amount=None if not raw_amount and winners==0 else float(raw_amount)
        if key in grades or (amount is not None and (not math.isfinite(amount) or amount < 0)) or winners < 0:
            raise ValueError('官方奖额或中奖注数异常')
        grades[key]={'amount':amount,'winners':winners}
    if set(grades)!=expected:
        raise ValueError('官方奖级不完整或与期号奖表不一致')
    payload={'schema_version':1,'issue':draw.issue,'date':draw.draw_date.isoformat(),
             'draw_numbers':draw.sorted_numbers(),'grades':grades,'source_url':CWL_API,
             'source_response':raw,'rules':rules_metadata(draw.issue)}
    path=Path(directory)/f'{draw.issue}.json'
    if path.exists():
        old=read_checked(path)
        if any(old['payload'][k]!=payload[k] for k in ('issue','date','draw_numbers','grades')):
            raise ValueError('官方奖额与已有缓存冲突，需核验，禁止覆盖')
        return old
    try:
        return write_new(path,payload)
    except FileExistsError:
        return cache_official_prizes(raw,directory)


def load_official_prizes(data, issue, draw=None):
    from src.research.audit import read_checked
    current_rules(issue)
    path=Path(data)/'official_prizes'/f'{issue}.json'
    if not path.exists(): return None
    result=read_checked(path);p=result['payload']
    if p['issue']!=issue or (draw and (p['draw_numbers']!=draw.sorted_numbers() or p['date']!=draw.draw_date.isoformat())):
        raise ValueError('官方奖额缓存与开奖不匹配')
    return result
