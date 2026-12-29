"""Exact verified 100/100 ImageNet-100 label -> ImageNet-1K class index (0..999) mapping."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from timm.data.imagenet_info import ImageNetInfo


def build_in100_to_in1k_map(data_dir: str | Path) -> tuple[list[int], list[str]]:
    """Parse HF imagenet-100 README.md YAML and match all 100 classes 1-to-1 to ImageNet-1K indices."""
    readme_path = Path(data_dir) / "README.md"
    if not readme_path.exists():
        raise FileNotFoundError(f"Expected ImageNet-100 README.md at {readme_path}")

    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    parts = text.split("---")
    if len(parts) < 3:
        raise ValueError(f"Could not find YAML frontmatter in {readme_path}")
    meta = yaml.safe_load(parts[1])

    names_dict = None
    for feat in meta["dataset_info"]["features"]:
        if feat.get("name") == "label":
            names_dict = feat["dtype"]["class_label"]["names"]
            break
    if names_dict is None or len(names_dict) != 100:
        raise ValueError("Failed to parse 100 class names from README.md")

    in_info = ImageNetInfo()
    in1k_descs = [in_info.index_to_description(i) for i in range(1000)]

    in100_to_in1k: list[int] = []
    class_names: list[str] = []
    for k in range(100):
        name = names_dict[str(k)] if str(k) in names_dict else names_dict[k]
        class_names.append(name)
        matched = None
        # Exact match first
        for i, d in enumerate(in1k_descs):
            if d.lower() == name.lower():
                matched = i
                break
        # Alias-set match fallback (e.g. comma-separated WordNet lemmas)
        if matched is None:
            name_toks = {t.strip().lower() for t in name.split(",")}
            for i, d in enumerate(in1k_descs):
                d_toks = {t.strip().lower() for t in d.split(",")}
                if name_toks & d_toks:
                    matched = i
                    break
        if matched is None:
            raise ValueError(f"Unmatched ImageNet-100 class {k}: {name!r}")
        in100_to_in1k.append(matched)

    if len(set(in100_to_in1k)) != 100:
        raise ValueError("Duplicate ImageNet-1K mapping detected in ImageNet-100!")
    return in100_to_in1k, class_names
