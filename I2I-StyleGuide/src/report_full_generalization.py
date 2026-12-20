import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from PIL import Image

parser = argparse.ArgumentParser(description="Verify and summarize the completed full generalization experiment")
parser.add_argument("--source", type=Path, default=Path("outputs/full_generalization"))
output = parser.parse_args().source
groups={
    'wikiart': ('ukiyo_e','pointillism','art_nouveau','romanticism'),
    'watercolor2k': ('watercolor2k',),
    'comic2k': ('comic2k',),
    'domainnet_sketch': ('domainnet_sketch',),
}
methods=('Original','Prefix Only','QiKi 0.4','Fusion A','Fusion B','Fusion C')
seeds=(42,123,777)
prompts=range(1,16)
styles=sum(groups.values(),())
with (output/'scores.csv').open(newline='') as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames
    rows=list(reader)
records={(int(r['seed']),int(r['prompt_number']),r['style'],r['method']):r for r in rows}
assert len(records)==len(rows)==1890
assert set(records)==set(product(seeds,prompts,styles,methods))
assert all((r['decision']=='abstain') == (float(r['top_score'])<50 or float(r['score_margin'])<10)
           for r in rows)
images=sorted(output.glob('prompt*_seed*.jpg'))
assert {p.name for p in images}=={f'prompt{i:02d}_seed{s}.jpg' for s,i in product(seeds,prompts)}
assert not list(output.rglob('*.png'))
for path in images:
    with Image.open(path) as image:
        assert image.format=='JPEG' and image.size==(1920,2848)
        image.verify()

def write(path, table, columns=None):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns or list(table[0]))
        writer.writeheader()
        writer.writerows(table)

def summarize(dataset_styles):
    summaries=[]
    paired=[]
    for s,m in product(dataset_styles,methods):
        group=[records[seed,i,s,m] for seed,i in product(seeds,prompts)]
        entry=dict(style=s,method=m,n=len(group),seeds=len(seeds),prompts=len(prompts))
        for k in ('style_score','dino_error'):
            seed_means=[mean(float(records[seed,i,s,m][k]) for i in prompts) for seed in seeds]
            entry.update({k:mean(seed_means),f'{k}_seed_sd':stdev(seed_means)})
        entry['abstained']=sum(r['decision']=='abstain' for r in group)
        entry['target_decisions']=sum(r['decision']==s for r in group)
        summaries.append(entry)
        if not m.startswith('Fusion'):
            continue
        for baseline in methods[1:3]:
            delta=[(float(records[seed,i,s,m]['style_score'])-float(records[seed,i,s,baseline]['style_score']),
                    float(records[seed,i,s,m]['dino_error'])-float(records[seed,i,s,baseline]['dino_error']))
                    for seed,i in product(seeds,prompts)]
            style_diff,dino_diff=zip(*delta)
            paired.append(dict(style=s,method=m,baseline=baseline,n=len(delta),
                               style_score_diff=mean(style_diff),dino_error_diff=mean(dino_diff),
                               style_wins=sum(x>0 for x in style_diff),dino_wins=sum(x<0 for x in dino_diff),
                               both_wins=sum(x>0 and y<0 for x,y in delta)))
    return summaries,paired

summary,paired=summarize(styles)
write(output/'aggregate.csv',summary)
write(output/'paired.csv',paired)
for dataset,dataset_styles in groups.items():
    summary,paired=summarize(dataset_styles)
    folder=output/dataset
    write(folder/'summary.csv',summary)
    write(folder/'paired.csv',paired)
    write(folder/'scores.csv',[r for r in rows if r['style'] in dataset_styles],fields)
print(f'Verified {len(images)} JPEGs, {sum(p.stat().st_size for p in images):,} bytes, {len(rows)} measurements.')
