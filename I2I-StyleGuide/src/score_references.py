"""Score generated images against content-matched reference sets with CLIP."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from evaluate import GENERALIZATION_PREFIXES, LABELS


def read_references(manifest):
    groups = {}
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["style"], int(row["prompt_number"]))
            if key[0] not in GENERALIZATION_PREFIXES:
                raise ValueError(f"Unknown reference domain: {key[0]}")
            image_path = (manifest.parent / row["image"]).resolve(strict=True)
            groups.setdefault(key, set()).add(image_path)
    if not groups:
        raise ValueError("Reference manifest is empty")
    return groups


@torch.inference_mode()
def embed(paths, model, processor, device):
    batches = []
    for start in range(0, len(paths), 32):
        images = []
        for path in paths[start:start + 32]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        vectors = model.get_image_features(pixel_values=inputs.pixel_values.to(device))
        batches.append(torch.nn.functional.normalize(vectors.float(), dim=-1).cpu())
    return torch.cat(batches)


def score(args):
    references = read_references(args.references)
    runs = []
    for style in GENERALIZATION_PREFIXES:
        for path in sorted((args.source / style).glob("prompt*_seed*.csv")):
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if [row["method"] for row in rows] != list(LABELS):
                raise ValueError(f"Expected six comparison conditions in {path}")
            key = (style, int(rows[0]["prompt_number"]))
            if key not in references:
                raise ValueError(f"No references for {key}")
            image_paths = [path.with_suffix("") / f"{i}.png" for i in range(len(rows))]
            runs.append((key, rows, image_paths))
    if not runs:
        raise ValueError(f"No generated comparison runs under {args.source}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = args.clip_dir or "openai/clip-vit-base-patch32"
    revision = None if args.clip_dir else "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    means = {}
    scored = []
    for key, rows, paths in runs:
        if key not in means:
            means[key] = embed(sorted(references[key]), model, processor, device).mean(dim=0)
        similarities = embed(paths, model, processor, device) @ means[key]
        for row, similarity in zip(rows, similarities.tolist(), strict=True):
            scored.append(dict(row, reference_n=len(references[key]),
                               reference_cosine=similarity,
                               reference_delta=float(similarity - similarities[0])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip-dir")
    score(parser.parse_args())
