"""Generate and score the six fixed conditions for matched content prompts."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms as T
from transformers import CLIPModel, ViTModel

from guidance import ROOT, SIDE, encode, fusion, load_pipeline, render

LABELS = ("Original", "Prefix Only", "QiKi 0.4", "Fusion A", "Fusion B", "Fusion C")


STYLE_WORDS = {"ukiyoe": "ukiyo-e", "impressionism": "impressionist", "expressionism": "expressionist"}


class Metrics:
    def __init__(self, clip_dir, dino_dir):
        self.clip = CLIPModel.from_pretrained(clip_dir or "openai/clip-vit-base-patch32",
            revision=None if clip_dir else "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").cuda().eval()
        self.dino = ViTModel.from_pretrained(dino_dir or "facebook/dino-vits16", add_pooling_layer=False,
            revision=None if dino_dir else "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd").cuda().eval()
        self.dino.encoder.layer[-1].attention.attention.key.register_forward_hook(self.capture_keys)
        self.probe = joblib.load(ROOT / "assets/clip_artbench_style_classifier.joblib")
        self.clip_pre = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224), T.ToTensor(), T.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
        self.dino_pre = T.Compose([T.Resize((224,224)), T.ToTensor(),
            T.Normalize((.485,.456,.406),(.229,.224,.225))])

    def capture_keys(self, module, args, output):
        self.keys = torch.nn.functional.normalize(output[:,1:].float(), dim=-1)

    @torch.inference_mode()
    def score(self, images, style_name="ukiyoe"):
        features = self.clip.get_image_features(pixel_values=torch.stack([self.clip_pre(im) for im in images]).cuda())
        norm = torch.nn.functional.normalize(features, dim=-1).cpu().numpy()
        style = self.probe.predict_proba(norm)[:,list(self.probe.classes_).index(style_name)] * 100
        self.dino(torch.stack([self.dino_pre(im) for im in images]).cuda())
        gram = (self.keys @ self.keys.transpose(1,2)).cpu().numpy()
        return style, 100*np.mean((gram-gram[0])**2, axis=(1,2))


@torch.no_grad()
def run(opts):
    contents = json.loads((ROOT/"prompts.json").read_text())
    if not 1 <= opts.start <= opts.end <= len(contents):
        raise ValueError(f"Prompt numbers must satisfy 1 <= start <= end <= {len(contents)}")
    pipe = load_pipeline(opts.model)
    native = pipe.transformer.attn_processors
    metrics = Metrics(opts.clip_dir, opts.dino_dir)
    output = opts.output
    if output is None:
        output = ROOT / "outputs" if opts.style == "ukiyoe" else ROOT / "outputs" / opts.style
    output.mkdir(parents=True, exist_ok=True)
    for number in range(opts.start,opts.end+1):
        content = contents[number-1]
        prompts = [content, f"in {STYLE_WORDS[opts.style]} style, {content}"]
        args = (pipe, native, prompts, encode(pipe,prompts))
        original, prefix = render(*args,True,qiki_fraction=0.0,seed=opts.seed)
        source, qiki = render(*args,True,qiki_fraction=0.4,seed=opts.seed)
        assert np.array_equal(source,original)
        images = [original,prefix,qiki]
        for scale in (2,4,6):
            source, edited = fusion(args,opts.seed,0.4,scale)
            assert np.array_equal(source,original)
            images.append(edited)
        styles, errors = metrics.score(images, opts.style)
        stem = f"prompt{number:02d}_seed{opts.seed}"
        sheet = Image.new("RGB",(SIDE*6,SIDE+60),"white")
        draw = ImageDraw.Draw(sheet)
        with (output/(stem+".csv")).open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["prompt_number","content","seed","method","style_score","dino_error","style","target_prompt"])
            for i,(method,im,style,error) in enumerate(zip(LABELS,images,styles,errors,strict=True)):
                sheet.paste(im,(i*SIDE,0))
                draw.text((i*SIDE+8,SIDE+2),method,fill="black",font_size=20)
                draw.text((i*SIDE+8,SIDE+30),f"Style {style:.2f} | DINO error {error:.3f}",fill="black",font_size=18)
                writer.writerow([number,content,opts.seed,method,float(style),float(error),opts.style,content if i == 0 else prompts[1]])
        sheet.save(output/(stem+".jpg"),quality=94)
        print(stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",help="Optional local SD3.5 Medium snapshot directory")
    parser.add_argument("--clip-dir",help="Optional local CLIP ViT-B/32 snapshot directory")
    parser.add_argument("--dino-dir",help="Optional local DINO ViT-S/16 snapshot directory")
    parser.add_argument("--start",type=int,default=1,help="First prompt number (inclusive)")
    parser.add_argument("--end",type=int,default=15,help="Last prompt number (inclusive)")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--style", choices=STYLE_WORDS, default="ukiyoe")
    parser.add_argument("--output",type=Path,help="Output directory for this style")
    run(parser.parse_args())
