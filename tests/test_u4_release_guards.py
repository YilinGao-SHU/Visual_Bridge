"""Release-gate negative tests & audit guards (VB6-01 through VB6-06)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from _u4_helpers import load_karpathy_split_ids, validate_head_metadata
from eval_universal_head_ft_suite import load_universal_bridge
from train_universal_5task_v4_pure import build_isolated_val_selection_split


def test_eval_only_requires_head_ckpt_all_runners():
    """Negative test: --eval-only without --head-ckpt must fail immediately in all 3 eval entrypoints."""
    cmds = [
        [sys.executable, str(REPO / "tools/eval_universal_head_ft_suite.py"), "--task", "deit", "--ckpt", "x.pth", "--eval-only"],
        [sys.executable, str(REPO / "tools/run_u4_detr_ft.py"), "--bridge-type", "u4_pure", "--ckpt", "x.pth", "--eval-only"],
        [sys.executable, str(REPO / "tools/run_depth_f3_ft.py"), "--bridge-type", "u4_pure", "--ckpt", "x.pth", "--eval-only"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode != 0, f"Expected non-zero exit for {cmd}"
        assert "--head-ckpt" in (proc.stderr + proc.stdout), f"Missing clear --head-ckpt error: {proc.stderr}"


def test_wrong_bridge_type_rejected_by_cli():
    """Negative test: invalid --bridge-type must be rejected by DETR and Depth F3 CLIs."""
    for script in ("tools/run_u4_detr_ft.py", "tools/run_depth_f3_ft.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO / script), "--bridge-type", "invalid_bridge", "--ckpt", "x.pth", "--eval-only", "--head-ckpt", "h.pth"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "invalid choice" in (proc.stderr + proc.stdout).lower()


def test_native_v4_checkpoint_rejected_with_clear_export_hint(tmp_path: Path):
    """Negative test: passing a native V4 checkpoint to eval_universal_head_ft_suite raises ValueError with export hint."""
    native = tmp_path / "native.pth"
    torch.save({"bridge_v4_state_dict": {}, "config": {}}, native)
    with pytest.raises(ValueError, match="export_u4_dit_compat.py"):
        load_universal_bridge(str(native), torch.device("cpu"))


def test_validate_head_metadata_rejects_mismatches_and_records_step_override():
    """Negative tests: wrong task, bridge_sha256, bridge_type, or retrieval_split must raise ValueError."""
    good_head = {
        "task": "clip_table4",
        "bridge_type": "u4_pure",
        "bridge_sha256": "aaa111",
        "retrieval_split": "karpathy_test",
        "num_steps": 2,
    }
    # Matching metadata succeeds and records num_steps_override=False
    meta = validate_head_metadata(
        good_head,
        expected_task="clip_table4",
        actual_bridge_sha256="aaa111",
        expected_bridge_type="u4_pure",
        expected_retrieval_split="karpathy_test",
        eval_num_steps=2,
    )
    assert meta["num_steps_override"] is False

    # Changing eval_num_steps is allowed but explicitly recorded
    meta_ov = validate_head_metadata(
        good_head,
        expected_task="clip_table4",
        actual_bridge_sha256="aaa111",
        expected_bridge_type="u4_pure",
        expected_retrieval_split="karpathy_test",
        eval_num_steps=10,
    )
    assert meta_ov["num_steps_override"] is True
    assert meta_ov["head_trained_num_steps"] == 2 and meta_ov["eval_num_steps"] == 10

    # Wrong bridge_sha256 raises
    with pytest.raises(ValueError, match="bridge_sha256"):
        validate_head_metadata(good_head, expected_task="clip_table4", actual_bridge_sha256="bbb222")

    # Wrong bridge_type raises
    with pytest.raises(ValueError, match="bridge_type"):
        validate_head_metadata(good_head, expected_task="clip_table4", expected_bridge_type="v3_dit")

    # Wrong retrieval_split raises
    with pytest.raises(ValueError, match="retrieval_split"):
        validate_head_metadata(good_head, expected_task="clip_table4", expected_retrieval_split="val2017_derived")

    # Wrong task raises
    with pytest.raises(ValueError, match="task"):
        validate_head_metadata(good_head, expected_task="deit_table1")


def test_karpathy_loader_raises_when_missing_or_incomplete(tmp_path: Path):
    """Negative test: load_karpathy_split_ids must raise RuntimeError when parquet is missing or incomplete."""
    empty_dir = tmp_path / "missing_karpathy"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="Karpathy|missing|parquet|test"):
        load_karpathy_split_ids(str(empty_dir), "test", expected_count=5000)


def test_val_selection_only_strict_zero_overlap():
    """Verify --val-selection-only selection split excludes all Karpathy test IDs with zero overlap."""
    coco_rows = [{"image_id": i} for i in range(1, 2501)]
    ktest_ids = set(range(1, 1001))
    sel_rows, audit = build_isolated_val_selection_split(coco_rows, ktest_ids, max_items=1000)
    assert len(sel_rows) == 1000
    assert audit["overlap_coco_sel_karpathy_test"] == 0
    assert audit["kitti_used_for_selection"] is False
    assert audit["nyuv2_test_used_for_selection"] is False
    assert not ({r["image_id"] for r in sel_rows} & ktest_ids)


def test_depth_f3_eval_only_branches_before_training_datasets():
    """Verify run_depth_f3_ft.py branches --eval-only BEFORE initializing NYUv2TrainDataset or UnlabeledDepthMixDS."""
    src = (REPO / "tools/run_depth_f3_ft.py").read_text()
    idx_eval = src.index("if args.eval_only:")
    idx_nyu_tr = src.index("NYUv2TrainDataset(")
    idx_unlab = src.index("UnlabeledDepthMixDS(")
    assert idx_eval < idx_nyu_tr and idx_eval < idx_unlab


def test_detr_cli_uses_ft_epochs_not_epochs():
    """Verify tools/run_u4_detr_ft.py exposes --ft-epochs (and README does not pass --epochs to it)."""
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools/run_u4_detr_ft.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--ft-epochs" in proc.stdout
    readme = (REPO / "README.md").read_text()
    for block in re.findall(r"```bash\n(.*?)```", readme, flags=re.S):
        # Join backslash-continued lines into individual commands
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            if "run_u4_detr_ft.py" in line and not line.strip().startswith("#"):
                assert "--epochs " not in line, f"README passed deprecated --epochs to run_u4_detr_ft.py: {line}"


def test_zero_internal_paths_in_tracked_files():
    """Verify zero internal server paths or usernames leak in tracked repo files."""
    forbidden = ("/data/" + "cloud_disk_3", "klein" + "gao")
    for p in REPO.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO)
        if any(part in (".git", "checkpoints", "__pycache__", ".pytest_cache") for part in rel.parts):
            continue
        if p.suffix in (".pth", ".pt", ".png", ".jpg", ".pyc"):
            continue
        txt = p.read_text(errors="ignore")
        for needle in forbidden:
            assert needle not in txt, f"Internal leak ({needle}) in {rel}"


def test_readme_documents_all_7_u4_checkpoints():
    """Verify README.md documents all 7 local U4 checkpoint filenames without public release links."""
    readme = (REPO / "README.md").read_text()
    expected = (
        "u4_bridge_final.pth",
        "u4_dit_compat.pth",
        "u4_head_deit.pth",
        "u4_head_clip.pth",
        "u4_head_ade20k.pth",
        "u4_head_detr.pth",
        "u4_head_depth_f3.pth",
    )
    for fn in expected:
        assert fn in readme, f"Missing checkpoint {fn} in README.md"
    for forbidden in ("releases/tag/", "releases/download/"):
        assert forbidden not in readme, f"Unexpected release link ({forbidden}) in README.md"


def test_karpathy_train_captions_refuses_test_overlap(tmp_path: Path):
    """Negative test: load_karpathy_train_captions must refuse any overlap with excluded test IDs."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from _u4_helpers import load_karpathy_train_captions

    pq.write_table(
        pa.table({
            "cocoid": [101, 102, 201],
            "split": ["train", "restval", "test"],
            "sentences": [["a cat"], ["a dog"], ["a test bird"]],
        }),
        tmp_path / "coco.parquet",
    )
    caps = load_karpathy_train_captions(str(tmp_path), allowed_splits=("train", "restval"), exclude_ids={201})
    assert set(caps.keys()) == {101, 102}
    with pytest.raises(RuntimeError, match="hygiene violation"):
        load_karpathy_train_captions(str(tmp_path), allowed_splits=("train", "restval"), exclude_ids={101})
