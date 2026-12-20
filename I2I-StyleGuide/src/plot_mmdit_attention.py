"""Plot a measured SD3.5 joint-attention matrix and its I2I PCA."""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F

from guidance import ROOT, STEPS, encode, load_pipeline, render


@torch.no_grad()
def capture(args, prompts):
    pipeline = load_pipeline(args.model)
    native = pipeline.transformer.attn_processors
    target = f"transformer_blocks.{args.block}"
    matrices = []

    def configure(controller):
        def attention(q, k, v, block, scale):
            heads = controller.num_heads
            shape = (q.shape[0] // heads, heads, *q.shape[1:])
            q, k, v = (x.reshape(shape) for x in (q, k, v))
            if controller.cur_step == args.step and block == target:
                # SD3 CFG batches are [empty original, empty edit, original, edit].
                assert q.shape[0] == 4
                logits = (q[2:].float() @ k[2:].float().transpose(-2, -1)) * scale
                matrices.append(logits.softmax(dim=-1).mean(dim=1).cpu().numpy())
            controller.cur_att_layer += 1
            return F.scaled_dot_product_attention(q, k, v, scale=scale)

        controller.region_attention = attention

    images = render(pipeline, native, prompts, encode(pipeline, prompts), True,
                    qiki_fraction=0.0, seed=args.seed, controller_method="I2I",
                    configure_controller=configure)
    if len(matrices) != 1:
        raise RuntimeError(f"Expected one joint-attention capture, got {len(matrices)}")
    result = matrices[0]
    np.testing.assert_allclose(result.sum(axis=-1), 1, atol=1e-5)
    return images, result


def draw_figure(args, content, images, matrices):
    image_tokens = 32 * 32
    token_count = matrices.shape[-1]
    assert token_count > image_tokens
    i2i = matrices[:, :image_tokens, :image_tokens]
    profiles = i2i.reshape(-1, image_tokens)
    pca = PCA(n_components=3, svd_solver="randomized", random_state=42)
    scores = pca.fit_transform(profiles)
    low, high = np.percentile(scores, [2, 98], axis=0)
    colors = np.clip((scores - low) / np.maximum(high - low, 1e-12), 0, 1)
    maps = colors.reshape(2, 32, 32, 3)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.9))
    fig.subplots_adjust(left=.125, right=.975, top=.83, bottom=.178, wspace=.35, hspace=.30)
    fig.text(.055, .964, "Figure 2 | MM-DiT attention and I2I PCA", fontsize=20, weight="bold")
    fig.text(.055, .929, textwrap.shorten(content, width=106, placeholder="…"), fontsize=11)
    fig.text(.055, .901,
             f"SD3.5 Medium   ·   Seed {args.seed}   ·   Denoising step {args.step + 1}/{STEPS}"
             f"   ·   Transformer block {args.block + 1}", fontsize=10, color="#4b5563")
    for ax, title in zip(axes[0], ("Generated image", "Joint attention", "I2I principal components"),
                         strict=True):
        ax.set_title(title, fontsize=12, weight="bold", pad=16)
    lower, upper = np.quantile(matrices, [.03, .997])
    norm = LogNorm(vmin=max(float(lower), 1e-9), vmax=float(upper))
    centers = ((image_tokens - 1) / 2, (image_tokens + token_count - 1) / 2)
    for row, label in enumerate(("Original", "Ukiyo-e\nPrefix Only")):
        image_ax, matrix_ax, pca_ax = axes[row]
        image_ax.imshow(images[row])
        image_ax.axis("off")
        image_ax.text(-.15, .5, label, transform=image_ax.transAxes, va="center",
                      ha="right", fontsize=9, weight="bold")
        heatmap = matrix_ax.imshow(matrices[row], cmap="magma", norm=norm,
                                   interpolation="nearest", rasterized=True)
        for line in (matrix_ax.axhline, matrix_ax.axvline):
            line(image_tokens - .5, color="white", linewidth=.75, linestyle="--")
        matrix_ax.set_xticks(centers, ("Image", "Text"), fontsize=8)
        matrix_ax.set_yticks(centers, ("Image", "Text"), fontsize=8)
        matrix_ax.tick_params(length=0)
        matrix_ax.set_xlabel("Key tokens", fontsize=8, labelpad=2)
        matrix_ax.set_ylabel("Query tokens", fontsize=8, labelpad=2)
        matrix_ax.text(.035, .95, "I2I", transform=matrix_ax.transAxes, color="white",
                       fontsize=9, va="top", weight="bold")
        pca_ax.imshow(maps[row], interpolation="nearest")
        pca_ax.axis("off")
    bar_ax = fig.add_axes([.45, .068, .20, .014])
    fig.colorbar(heatmap, cax=bar_ax, orientation="horizontal").ax.tick_params(labelsize=8)
    fig.text(.55, .096, "Head-averaged attention probability", ha="center", fontsize=8)
    variance = " / ".join(f"{v:.1%}" for v in pca.explained_variance_ratio_)
    fig.text(.055, .035, f"Shared PCA on I2I query rows · RGB = PC1 / PC2 / PC3 · Explained variance: {variance}",
             fontsize=8, color="#374151")
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"figure2_mmdit_attention_pca.{extension}", dpi=220)
    plt.close(fig)
    print(f"Joint matrix: {token_count} × {token_count}; I2I: {image_tokens} × {image_tokens}; PCA: {variance}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--prompt", type=int, default=9, help="One-based shared prompt index")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block", type=int, default=11, help="Zero-based transformer block")
    parser.add_argument("--step", type=int, default=5, help="Zero-based denoising step")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/full_generalization_report")
    args = parser.parse_args()
    contents = json.loads((ROOT / "prompts_wikiart_clipart.json").read_text())
    if not (1 <= args.prompt <= len(contents) and 0 <= args.block < 24 and 0 <= args.step < STEPS):
        parser.error("Prompt, block or step is out of range")
    content = contents[args.prompt - 1]
    images, matrices = capture(args, [content, f"in ukiyo-e style, {content}"])
    draw_figure(args, content, images, matrices)
