"""Re-run the rule-based baseline (cheap) and replace its rows in results/metrics.jsonl."""
import json
from run_experiments import job

rows = [json.loads(l) for l in open('results/metrics.jsonl')]
keep = [r for r in rows if r['ctrl'] not in ('RBC', 'RBC-ruralworld')]
seeds = sorted({int(r['seed']) for r in rows})
new = [job((c, 'RBC', s)) for s in seeds for c in ('A', 'B')]
new += [job(('A', 'RBC-ruralworld', s)) for s in seeds]
with open('results/metrics.jsonl', 'w') as f:
    for r in keep + new:
        f.write(json.dumps(r) + '\n')
print(len(keep), len(new))
