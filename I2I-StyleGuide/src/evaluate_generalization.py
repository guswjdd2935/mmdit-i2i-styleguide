"""Compare target styles using a shared CLIP linear classifier."""
import argparse
import csv
import json
import random
from itertools import product
from collections import defaultdict
from statistics import mean
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from transformers import CLIPImageProcessor, CLIPModel

from evaluate import GENERALIZATION_PREFIXES, LABELS, Metrics, ROOT, generate_conditions
from guidance import load_pipeline

STYLE_SETS = {
    "domainnet-pencil": {
        "domainnet_sketch": GENERALIZATION_PREFIXES["domainnet_sketch"],
    },
    "graphite-sketch": {
        "graphite_sketch": "as a monochrome graphite pencil sketch on paper, with fine pencil lines and light hatching",
    },
    "watercolor-comic": {
        "watercolor2k": GENERALIZATION_PREFIXES["watercolor2k"],
        "comic2k": "as a comic book illustration with bold ink outlines and cel shading",
    },
    "wikiart-5": {
        "ukiyo_e": "in ukiyo-e style",
        "pointillism": "in Pointillism style",
        "art_nouveau": "in Art Nouveau style",
        "rococo": "in Rococo style",
        "romanticism": "in Romanticism style",
    },
    "original": {"ukiyoe": "in ukiyo-e style", **GENERALIZATION_PREFIXES},
    "wikiart-clipart": {
        "ukiyoe": "in ukiyo-e style",
        "cubism": "in cubist style, with angular planes and multiple viewpoints",
        "watercolor2k": GENERALIZATION_PREFIXES["watercolor2k"],
        "clipart": "as flat-color clip art with clean outlines",
    },
}
STYLE_SETS["wikiart-4"] = {style: prefix for style, prefix in STYLE_SETS["wikiart-5"].items()
                            if style != "rococo"}
MIN_CONFIDENCE = 0.50
MIN_MARGIN = 0.10
STYLE_SETS["watercolor-comic-independent"] = STYLE_SETS["watercolor-comic"]
DECISION_FIELDS = ("top_style", "top_score", "score_margin", "decision")
STYLE_SETS["full-generalization"] = {
    **STYLE_SETS["wikiart-4"],
    **STYLE_SETS["watercolor-comic"],
    **STYLE_SETS["domainnet-pencil"],
}
FIELDS = ("prompt_number", "content", "seed", "style", "method", "style_score", "dino_error")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@torch.inference_mode()
def encode_images(images, model, processor, device):
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
    features = model.get_image_features(pixel_values=pixels)
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()


def image_features(images, model, processor, device, multiview, auxiliary=None):
    center = encode_images(images, model, processor, device)
    features = [center]
    if multiview:
        full_images = [ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC,
                                   color="white") for image in images]
        features.append(encode_images(full_images, model, processor, device))
    primary = np.concatenate(features, axis=1) / np.float32(np.sqrt(len(features)))
    if auxiliary is None:
        return primary
    other_model, other_processor = auxiliary
    other = image_features(images, other_model, other_processor, device, multiview)
    return np.concatenate((primary, other), axis=1) / np.float32(np.sqrt(2))


def write_csv(path, fields, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def reference_split(paths, held_out_from):
    rng = random.Random(42)
    if held_out_from is None:
        per_style = min(map(len, paths.values()))
        if per_style < 20:
            raise ValueError("At least 20 images per dataset are required for the train/test split")
        samples = [(style, path) for style, group in paths.items()
                   for path in rng.sample(group, per_style)]
        labels = [style for style, _ in samples]
        train, test = train_test_split(np.arange(len(samples)), test_size=.25,
                                       random_state=42, stratify=labels)
        return samples, train, test

    with held_out_from.open(newline="") as stream:
        held_out = {(row["style"], row["filename"]) for row in csv.DictReader(stream)
                    if row["split"] == "test"}
    test_samples = [(style, path) for style, group in paths.items() for path in group
                    if (style, path.name) in held_out]
    if len(held_out) != len(test_samples) or {style for style, _ in test_samples} != set(paths):
        raise ValueError("The reference folders must contain all held-out images for all styles")
    candidates = {style: [path for path in group if (style, path.name) not in held_out]
                  for style, group in paths.items()}
    per_style = min(map(len, candidates.values()))
    if per_style < 5:
        raise ValueError("At least five non-held-out images per style are required")
    training = [(style, path) for style, group in candidates.items()
                for path in rng.sample(group, per_style)]
    return training + test_samples, np.arange(len(training)), np.arange(
        len(training), len(training) + len(test_samples)
    )


def classify_with_abstention(probabilities, classes):
    order = np.argsort(-probabilities, axis=1, kind="stable")
    top = order[:, 0]
    confidence = probabilities[np.arange(len(probabilities)), top]
    margin = confidence - probabilities[np.arange(len(probabilities)), order[:, 1]]
    labels = classes[top]
    accept = (confidence >= MIN_CONFIDENCE) & (margin >= MIN_MARGIN)
    return labels, confidence, margin, np.where(accept, labels, "abstain")


def train_probe(reference_dir, model, processor, device, output, styles,
                held_out_from=None, multiview=False, auxiliary=None, abstain=False):
    paths = {
        style: sorted(path for path in (reference_dir / style).iterdir()
                      if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        for style in styles
    }
    samples, train, test = reference_split(paths, held_out_from)
    labels = np.array([style for style, _ in samples])
    features = []
    for start in range(0, len(samples), 32):
        images = []
        for _, path in samples[start:start+32]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        features.append(image_features(images, model, processor, device, multiview, auxiliary))
    features = np.concatenate(features)
    probe = LogisticRegression(max_iter=1000)
    if held_out_from is not None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(probe, {"C": [0.1, 1, 10, 100]}, scoring="f1_macro", cv=cv)
        search.fit(features[train], labels[train])
        probe = search.best_estimator_
        print(f"Train-only cross-validation macro F1: {search.best_score_:.4f}, C={probe.C:g}")
    else:
        probe.fit(features[train], labels[train])
    if held_out_from is not None:
        joblib.dump({"classifier": probe, "multiview": multiview, "clip": model.name_or_path,
                     "auxiliary_clip": auxiliary[0].name_or_path if auxiliary else None},
                    output / "classifier.joblib", compress=3)
    predictions = probe.predict(features[test])
    report = classification_report(labels[test], predictions, labels=list(styles),
                                   output_dict=True, zero_division=0)
    if abstain:
        _, _, _, decisions = classify_with_abstention(probe.predict_proba(features[test]), probe.classes_)
        accepted = decisions != "abstain"
        accepted_count = int(accepted.sum())
        correct = int((decisions[accepted] == labels[test][accepted]).sum())
        report["abstention"] = dict(min_confidence=MIN_CONFIDENCE, min_margin=MIN_MARGIN,
                                    total=len(test), accepted=accepted_count,
                                    abstained=len(test)-accepted_count, correct_accepted=correct,
                                    coverage=accepted_count/len(test),
                                    accepted_accuracy=correct/accepted_count if accepted_count else None)
    (output / "classifier_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    test_ids = set(test)
    write_csv(output / "classifier_samples.csv", ("style", "filename", "split"),
              [dict(style=style, filename=path.name, split="test" if i in test_ids else "train")
               for i, (style, path) in enumerate(samples)])
    return probe


def draw_sheet(path, strips, number, content, seed):
    tile = 192 if len(strips) > 10 else 320
    header, footer = 34, 48
    row_height = header + tile + footer
    sheet = Image.new("RGB", (tile * len(LABELS), header + row_height * len(strips)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), f"{number:02d} | {content} | seed {seed}", fill="black", font_size=18)
    for index, (style, images, rows) in enumerate(strips):
        y = header + index * row_height
        draw.text((8, y + 5), style.replace("_", " "), fill="black", font_size=18)
        for column, (image, row) in enumerate(zip(images, rows, strict=True)):
            x = tile * column
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y + header))
            baseline = y + header + tile
            label = row["method"]
            if row.get("decision") == "abstain":
                label += " | Abstain"
            draw.text((x + 8, baseline + 2), label, fill="black", font_size=15)
            draw.text((x + 8, baseline + 22),
                      f"Class {row['style_score']:.1f} | DINO {row['dino_error']:.3f}",
                      fill="black", font_size=14)
    pending = path.with_suffix(".tmp")
    sheet.save(pending, format="JPEG", quality=80, optimize=True)
    pending.replace(path)


def write_summary(path, scores):
    groups = defaultdict(list)
    for row in scores:
        groups[int(row["seed"]), row["style"], row["method"]].append(row)
    rows = []
    for (seed, style, method), group in groups.items():
        rows.append(dict(seed=seed, style=style, method=method, n=len(group),
                         style_score=mean(float(row["style_score"]) for row in group),
                         dino_error=mean(float(row["dino_error"]) for row in group)))
        if "decision" in group[0]:
            rows[-1].update(abstained=sum(row["decision"] == "abstain" for row in group),
                            target_decisions=sum(row["decision"] == style for row in group))
    fields = ("seed", "style", "method", "n", "style_score", "dino_error")
    if rows and "abstained" in rows[0]:
        fields += ("abstained", "target_decisions")
    write_csv(path, fields, rows)


def run(args):
    prefixes = STYLE_SETS[args.style_set]
    prompt_file = {
        "full-generalization": "prompts_wikiart_clipart.json",
        "domainnet-pencil": "prompts_watercolor_comic.json",
        "graphite-sketch": "prompts_watercolor_comic.json",
        "watercolor-comic": "prompts_watercolor_comic.json",
        "watercolor-comic-independent": "prompts_watercolor_comic.json",
        "wikiart-5": "prompts_wikiart_5.json",
        "wikiart-4": "prompts_wikiart_5.json",
        "wikiart-clipart": "prompts_wikiart_clipart.json",
    }.get(args.style_set, "prompts.json")
    contents = json.loads((ROOT / prompt_file).read_text())
    limit = min(15, len(contents))
    end = args.end if args.end is not None else limit
    if not 1 <= args.start <= end <= limit:
        raise ValueError(f"Expected 1 <= start <= end <= {limit}")
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed values must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "scores.csv"
    if destination.exists():
        with destination.open(newline="") as stream:
            scores = list(csv.DictReader(stream))
    else:
        scores = []
    if scores and {row["style"] for row in scores} != set(prefixes):
        raise ValueError("Existing scores use a different style set. Choose another output directory.")
    independent = args.style_set in ("watercolor-comic-independent", "graphite-sketch", "domainnet-pencil")
    full = args.style_set == "full-generalization"
    abstain = full or independent or args.style_set in ("wikiart-4", "watercolor-comic")
    fields = FIELDS + DECISION_FIELDS if abstain else FIELDS
    if scores and set(scores[0]) != set(fields):
        raise ValueError("Existing scores use a different schema. Choose another output directory.")
    if full:
        wikiart = tuple(STYLE_SETS["wikiart-4"])
        groups = {"wikiart": wikiart,
                  **{style: (style, "other") for style in prefixes if style not in wikiart}}
    elif independent:
        groups = {style: (style, "other") for style in prefixes}
    else:
        groups = {"": tuple(prefixes)}
    required = [args.references / group / label for group, labels in groups.items() for label in labels]
    missing = [str(path.relative_to(args.references)) for path in required if not path.is_dir()]
    if missing:
        raise ValueError(f"Missing reference folders under {args.references}: {', '.join(missing)}")
    device = torch.device("cuda")
    model_id = args.clip_dir or "openai/clip-vit-base-patch32"
    revision = None if args.clip_dir else "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    clip = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(model_id, revision=revision)
    auxiliary = None
    if args.aux_clip_dir:
        auxiliary = (CLIPModel.from_pretrained(args.aux_clip_dir).to(device).eval(),
                     CLIPImageProcessor.from_pretrained(args.aux_clip_dir))
    probes = {}
    for group, labels in groups.items():
        output = args.output / group
        output.mkdir(exist_ok=True)
        reference_dir = args.references / group
        manifest = reference_dir / "reference_sources.csv" if group else args.held_out_from
        probe = train_probe(reference_dir, clip, processor, device, output, labels, manifest,
                            args.multiview, auxiliary, abstain)
        probes.update({style: probe for style in labels if style in prefixes})
    if args.classifier_only:
        return
    pipe = load_pipeline(args.model)
    native = pipe.transformer.attn_processors
    metrics = Metrics(None, args.dino_dir, artbench=False)
    for seed, number in product(seeds, range(args.start, end + 1)):
        path = args.output / f"prompt{number:02d}_seed{seed}.jpg"
        matches = [row for row in scores if int(row["prompt_number"]) == number
                   and int(row["seed"]) == seed]
        if path.is_file() and len(matches) == len(prefixes) * len(LABELS):
            continue
        content = contents[number-1]
        strips = []
        for style, prefix in prefixes.items():
            images = generate_conditions(pipe, native, [content, f"{prefix}, {content}"], seed)
            if strips and images[0].tobytes() != strips[0][1][0].tobytes():
                raise RuntimeError(f"Original differs across styles for prompt {number}")
            features = image_features(images, clip, processor, device, args.multiview, auxiliary)
            probe = probes[style]
            target = list(probe.classes_).index(style)
            all_probabilities = probe.predict_proba(features)
            probabilities = 100 * all_probabilities[:, target]
            errors = metrics.structure_error(images)
            rows = [dict(prompt_number=number, content=content, seed=seed, style=style,
                         method=method, style_score=float(score), dino_error=float(error))
                    for method, score, error in zip(LABELS, probabilities, errors, strict=True)]
            if abstain:
                top, confidence, margin, decisions = classify_with_abstention(
                    all_probabilities, probe.classes_
                )
                for row, label, score, gap, decision in zip(rows, top, confidence, margin, decisions, strict=True):
                    row.update(top_style=label, top_score=float(100*score),
                               score_margin=float(100*gap), decision=decision)
            strips.append((style, images, rows))
            if full or independent or args.style_set in ("wikiart-4", "wikiart-5", "watercolor-comic"):
                print(f"Seed {seed}, prompt {number}/{end}: {len(strips)}/{len(prefixes)} styles ({style})",
                      flush=True)
        draw_sheet(path, strips, number, content, seed)
        scores = [row for row in scores if row not in matches]
        scores.extend(row for _, _, rows in strips for row in rows)
        write_csv(destination, fields, scores)
        write_summary(args.output / "summary.csv", scores)
        print(path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style-set", choices=STYLE_SETS, default="original")
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seed", type=int, default=42)
    seed_options.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--held-out-from", type=Path,
                        help="Keep the test images listed in an earlier classifier_samples.csv")
    parser.add_argument("--classifier-only", action="store_true")
    parser.add_argument("--multiview", action="store_true",
                        help="Use both a center crop and a full-image view for classification")
    parser.add_argument("--model")
    parser.add_argument("--clip-dir")
    parser.add_argument("--aux-clip-dir", help="Optional second CLIP snapshot for feature fusion")
    parser.add_argument("--dino-dir")
    run(parser.parse_args())
