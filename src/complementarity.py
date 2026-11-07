"""Experimental complement selection; target outcomes are not an input."""
import numpy as np


def complementary_order(named_pools, fusion_ranking, core=30, method='balanced', limit=50):
    if (len(fusion_ranking) != 80 or any(type(n) is not int for n in fusion_ranking)
            or set(fusion_ranking) != set(range(1, 81))):
        raise ValueError('须有完整的冻结融合排名')
    if type(core) is not int or core not in (0, 20, 30) or type(limit) is not int or not max(core, 1) <= limit <= 70:
        raise ValueError('核心池或补号上限无效')
    if method not in ('balanced', 'round_robin'):
        raise ValueError('未知互补规则')
    base = set(named_pools['fusion_adaptive'])
    experts = [set(named_pools[n]) for n in sorted(named_pools) if n.startswith('single:')]
    if len(base) != 30 or len(experts) != 7:
        raise ValueError('此实验要求原融合30号及七个单模型池')
    if any(type(n) is not int or not 1 <= n <= 80 for pool in [base, *experts] for n in pool):
        raise ValueError('池中号码无效')
    selected = [n for n in fusion_ranking if n in base][:core]
    membership = np.array([[int(n in p) for p in experts] for n in fusion_ranking], float)
    mask = np.array([n in selected for n in fusion_ranking])
    covered = membership[mask].sum(axis=0)
    while len(selected) < limit:
        if method == 'round_robin':
            progress = False
            for pool in experts:
                n = next((n for n in fusion_ranking if n in pool and n not in selected), None)
                if n is not None:
                    selected.append(n); progress = True
                if len(selected) == limit: break
            if not progress:
                selected.extend(n for n in fusion_ranking if n not in selected)
                return selected[:limit]
        else:
            score = (membership / (1 + covered)).sum(axis=1)
            score[mask] = -1
            index = int(np.argmax(score))
            mask[index] = True
            covered += membership[index]
            selected.append(fusion_ranking[index])
    return selected
