"""LangGraph run, checkpointed resume and reproducibility on a small SYNTHETIC configuration."""

import os

import pytest

from lgi.pipeline import run_pipeline

OVERRIDES = {
    "data": {"source": "synthetic", "synthetic_days": 200},
    "walk_forward": {"train_months": 2, "test_months": 1, "step_months": 1, "min_train_bars": 200},
    "search": {"max_iters": 1, "max_evals": 20, "patience": 1},
    "individual": {"max_strategies": 3},
    "groups": ["A"],
}


@pytest.fixture()
def project_paths(tmp_path):
    return {
        "project": {
            "run_root": str(tmp_path / "results"),
            "checkpoint_db": str(tmp_path / "ckpt.sqlite"),
            "experiment_db": str(tmp_path / "exp.sqlite"),
        }
    }


def test_full_run_completes_and_writes_labelled_outputs(project_paths):
    ov = {**OVERRIDES, **project_paths}
    out = run_pipeline(run_id="e2e_one", overrides=ov)
    state = out["state"]
    assert state["stage"] == "complete"
    assert state["folds"], "expected at least one walk-forward fold"
    run_dir = out["run_dir"]
    for name in ["final_report.md", "data_quality.md", "individual_leaderboard.csv",
                 "group_oos_leaderboard.csv", "leaderboards.xlsx", "catalogue_report.json"]:
        assert os.path.exists(os.path.join(run_dir, name)), name
    with open(os.path.join(run_dir, "final_report.md"), encoding="utf-8") as fh:
        assert "SYNTHETIC" in fh.read()
    assert os.path.exists(os.path.join(run_dir, "config_used.yaml"))


def test_resume_reuses_stored_folds_and_does_not_duplicate(project_paths):
    ov = {**OVERRIDES, **project_paths}
    first = run_pipeline(run_id="e2e_resume", overrides=ov)
    n_folds = len(first["state"]["folds"])
    second = run_pipeline(run_id="e2e_resume", resume=True, overrides=ov)
    assert second["state"]["stage"] == "complete"
    assert second["state"]["folds"] and len(second["state"]["folds"]) == n_folds
    from lgi.storage.store import RunStore
    store = RunStore(project_paths["project"]["experiment_db"], first["run_dir"], "e2e_resume")
    assert len(store.load_folds("A")) == n_folds
    store.close()


def test_existing_run_id_is_refused_without_resume(project_paths):
    ov = {**OVERRIDES, **project_paths}
    run_pipeline(run_id="e2e_dup", overrides=ov)
    with pytest.raises(FileExistsError):
        run_pipeline(run_id="e2e_dup", overrides=ov)
