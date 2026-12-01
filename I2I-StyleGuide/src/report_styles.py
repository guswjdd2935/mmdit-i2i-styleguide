"""Summarize the matched seed-42 run and build 5×6 comparison sheets."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STYLES = {"ukiyoe": ("Ukiyo-e", "ukiyo-e"), "impressionism": ("Impressionism", "impressionist"),
          "expressionism": ("Expressionism", "expressionist")}
LABELS = ("Original", "Prefix Only", "QiKi 0.4", "Fusion A", "Fusion B", "Fusion C")
METRICS = ("style_score", "dino_error")
SEED = 42
NUMBERS = range(1, 16)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_results(source, style, prompts):
    rows = {}
    for number in NUMBERS:
        stem = f"prompt{number:02d}_seed{SEED}"
        with (source / (stem + ".csv")).open() as file:
            entries = list(csv.DictReader(file))
        assert [r["method"] for r in entries] == list(LABELS)
        with Image.open(source / (stem + ".jpg")) as sheet:
            assert sheet.size == (6*512, 572)
            sheet.verify()
        for entry in entries:
            method = entry["method"]
            assert int(entry["prompt_number"]) == number and int(entry["seed"]) == SEED
            content = prompts[number-1]
            assert entry["style"] == style and entry["content"] == content
            target = content if method == "Original" else f"in {STYLES[style][1]} style, {content}"
            assert entry["target_prompt"] == target
            for metric in METRICS:
                entry[metric] = float(entry[metric])
            assert 0 <= entry["style_score"] <= 100 and 0 <= entry["dino_error"] < float("inf")
            if method == "Original":
                assert entry["dino_error"] == 0
            rows[number, method] = entry
    return rows


def draw_sheet(path, rows, source, numbers, title, ranked=False):
    fontdir = Path(get_data_path()) / "fonts/ttf"
    def font(size, bold=False):
        return ImageFont.truetype(str(fontdir/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
    titlefont, small, rowfont, scorefont = font(33,True), font(24), font(26,True), font(22)
    canvas = Image.new("RGB", (3148,3162), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((18,4),title,font=small,fill="#344455")
    for col,method in enumerate(LABELS):
        x = 18+520*col+256
        draw.text((x,57),method,font=titlefont,fill="#172635",anchor="mm")
        if col >= 3:
            draw.text((x,93),f"I2I 0.4 · λ{2*(col-2)}",font=small,fill="#455567",anchor="mm")
    for j,number in enumerate(numbers):
        y = 118+608*j
        draw.rectangle((18,y,3129,y+39),fill="#ecf0f3")
        draw.text((28,y+20),f"{number:02d}   {rows[number,'Original']['content']}",font=rowfont,fill="#172635",anchor="lm")
        if ranked:
            delta = rows[number,"Fusion C"]["style_score"]-rows[number,"QiKi 0.4"]["style_score"]
            draw.text((3118,y+20),f"Fusion C − QiKi 0.4   {delta:+.2f}",font=small,fill="#24394a",anchor="rm")
        with Image.open(source/f"prompt{number:02d}_seed{SEED}.jpg") as sheet:
            for col,method in enumerate(LABELS):
                r = rows[number,method]
                x = 18+520*col
                canvas.paste(sheet.crop((512*col,0,512*(col+1),512)),(x,y+42))
                draw.text((x+256,y+574),f"Style {r['style_score']:.2f}   ·   DINO error {r['dino_error']:.3f}",
                          font=scorefont,fill="#283747",anchor="mm")
    canvas.save(path,quality=96,subsampling=0,optimize=True)


def write_overview(tables, figures, summaries, paired):
    korean = {"ukiyoe":"우키요에", "impressionism":"인상주의", "expressionism":"표현주의"}
    means = {(r["style"],r["method"]): r for r in summaries}
    width = len(NUMBERS)
    lines = ["# 세 화풍 비교 · 시드 42", "",
             f"동일한 콘텐츠 {width}개, 시드 42, 512×512, 28스텝, CFG 7. 표에는 목표 화풍의 CLIP–ArtBench 분류 점수(↑)와 원본 대비 DINO 구조오차(↓)를 함께 표시했다. Fusion A/B/C는 처음 11스텝에 같은 I2I 제어를 적용하고 스타일 계수만 2/4/6으로 달리했다.", "",
             "| 조건 | 우키요에 · 스타일 / DINO | 인상주의 · 스타일 / DINO | 표현주의 · 스타일 / DINO |",
             "|---|---:|---:|---:|"]
    for method in LABELS:
        row = [means[style,method] for style in STYLES]
        cells = [f"{r['style_score']:.2f} / {r['dino_error']:.3f}" for r in row]
        lines.append("| " + " | ".join([method,*cells]) + " |")
    lines += ["", "## Fusion C와 QiKi 0.4의 대응 비교", "",
              "| 화풍 | 스타일 차이 | DINO 차이 | 스타일 상승 | 구조오차 감소 | 두 지표 동시 개선 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in paired:
        if r["method"]=="Fusion C" and r["baseline"]=="QiKi 0.4":
            lines.append(f"| {korean[r['style']]} | {r['style_delta']:+.2f} | {r['dino_delta']:+.3f} | {r['style_wins']}/{width} | {r['dino_wins']}/{width} | {r['both_wins']}/{width} |")
    lines += ["", "## 비교 그림", "",
              "각 행은 같은 프롬프트이고, 열은 Original, Prefix Only, QiKi 0.4, Fusion A, B, C 순서다. 각 화풍의 상위 5개는 같은 15개 중 Fusion C − QiKi 0.4 스타일 점수 차이로 별도 선정했다. 평균 표에는 15개 모두가 들어간다.", "",
              "| 화풍 | 전체 프롬프트 | 스타일 상승폭 상위 5개 |","|---|---|---|"]
    for style in STYLES:
        folder = figures if style=="ukiyoe" else figures/style
        path = Path(os.path.relpath(folder,tables)).as_posix()
        links = [f"[{a}–{a+4}]({path}/{style}_s42_prompts_{a:02d}-{a+4:02d}.jpg)" for a in (1,6,11)]
        lines.append(f"| {korean[style]} | {' · '.join(links)} | [상위 5개]({path}/{style}_s42_top5_fusion_c_gain_vs_qiki04.jpg) |")
    lines += ["", "[전체 실측값](scores.csv) · [조건별 평균](summary.csv) · [대응 차이](paired.csv) · [화풍별 상위 5개](top5.csv)",
              "", "평균은 시드 42에서 15개 프롬프트에 걸쳐 계산했다. 스타일 점수는 각 화풍에 대한 분류기 확률 × 100이며, 다른 시드에서의 변동은 이번 표의 측정 범위 밖이다."]
    (tables/"README.md").write_text("\n".join(lines)+"\n")


def report(source, tables, figures):
    prompts = json.loads((ROOT/"prompts.json").read_text())
    tables.mkdir(parents=True,exist_ok=True)
    scores, summaries, paired, leaders = [], [], [], []
    for style,(name,_) in STYLES.items():
        rows = read_results(source/style,style,prompts)
        scores.extend(rows.values())
        for label in LABELS:
            selected = [rows[i,label] for i in NUMBERS]
            summaries.append(dict(style=style,method=label,n=len(selected),
                                  **{k:mean(r[k] for r in selected) for k in METRICS}))
        for label in LABELS[3:]:
            for baseline in ["QiKi 0.4","Prefix Only"]:
                ds = [rows[i,label]["style_score"]-rows[i,baseline]["style_score"] for i in NUMBERS]
                de = [rows[i,label]["dino_error"]-rows[i,baseline]["dino_error"] for i in NUMBERS]
                paired.append(dict(style=style,method=label,baseline=baseline,n=len(ds),
                                   style_delta=mean(ds),dino_delta=mean(de),style_wins=sum(x>0 for x in ds),
                                   dino_wins=sum(x<0 for x in de),both_wins=sum(x>0 and y<0 for x,y in zip(ds,de))))
        order = sorted(NUMBERS,key=lambda i:rows[i,"Fusion C"]["style_score"]-rows[i,"QiKi 0.4"]["style_score"],reverse=True)
        folder = figures if style=="ukiyoe" else figures/style
        folder.mkdir(parents=True,exist_ok=True)
        for start in (1,6,11):
            draw_sheet(folder/f"{style}_s42_prompts_{start:02d}-{start+4:02d}.jpg",rows,source/style,
                       range(start,start+5),f"{name}   /   Seed 42   /   Prompts {start:02d}–{start+4:02d}")
        draw_sheet(folder/f"{style}_s42_top5_fusion_c_gain_vs_qiki04.jpg",rows,source/style,order[:5],
                   f"{name}   /   Seed 42   /   Top 5 style score gains: Fusion C vs QiKi 0.4",True)
        for rank,n in enumerate(order[:5],1):
            q,c = rows[n,"QiKi 0.4"],rows[n,"Fusion C"]
            leaders.append(dict(style=style,rank=rank,prompt_number=n,content=c["content"],
                                qiki_style=q["style_score"],fusion_c_style=c["style_score"],
                                style_delta=c["style_score"]-q["style_score"],qiki_dino=q["dino_error"],fusion_c_dino=c["dino_error"]))
    for filename,entries in [("scores",scores),("summary",summaries),("paired",paired),("top5",leaders)]:
        write_csv(tables/(filename+".csv"),entries)
    write_overview(tables,figures,summaries,paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"outputs/three_styles")
    parser.add_argument("--tables",type=Path,default=ROOT/"results/seed42")
    parser.add_argument("--figures",type=Path,default=ROOT/"final_images")
    args=parser.parse_args()
    report(args.source,args.tables,args.figures)
