"""ST1: Label Trust threshold tuning."""

from __future__ import annotations

import numpy as np

from starter.label_trust import (
    filter_label_trust,
    audit_filter_quality,
)


BASELINE_IOU = 0.60
BASELINE_SCORE = 0.55
MIN_CLEAN_PRECISION = 0.98

# Grid 0.00, 0.05, ..., 1.00
THRESHOLDS = tuple(
    i / 100.0 for i in range(0, 101, 5)
)


def evaluate_threshold(
    gen_pack: dict,
    min_iou: float,
    min_score: float,
) -> dict:
    """Evaluate one Label Trust configuration."""

    keep, report = filter_label_trust(
        gen_pack,
        min_iou=min_iou,
        min_score=min_score,
        max_ghosts=0,
    )

    audit_mask = np.asarray(
        gen_pack["audit_mask"],
        dtype=bool,
    )

    audit_clean = np.asarray(
        gen_pack["audit_is_clean"],
        dtype=bool,
    )

    quality = audit_filter_quality(
        keep,
        audit_mask,
        audit_clean,
    )

    kept_audit = keep[audit_mask]

    clean_kept = int(
        np.sum(kept_audit & audit_clean)
    )

    dirty_kept = int(
        np.sum(kept_audit & ~audit_clean)
    )

    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "total": int(report["total"]),
        "kept": int(report["kept"]),
        "retention_rate": float(
            report["retention_rate"]
        ),
        "dropped_missing": int(
            report["dropped_missing"]
        ),
        "dropped_low_iou": int(
            report["dropped_low_iou"]
        ),
        "dropped_ghost": int(
            report["dropped_ghost"]
        ),
        "clean_kept_in_audit": clean_kept,
        "dirty_kept_in_audit": dirty_kept,
        **quality,
    }


def tune_trust_thresholds(
    gen_pack: dict,
    iou_grid=THRESHOLDS,
    score_grid=THRESHOLDS,
    min_clean_precision: float = MIN_CLEAN_PRECISION,
) -> dict:
    """Search for feasible Label Trust thresholds."""

    if not 0.0 <= min_clean_precision <= 1.0:
        raise ValueError(
            "min_clean_precision must be in [0, 1]"
        )

    iou_grid = tuple(
        sorted(set(map(float, iou_grid)))
    )

    score_grid = tuple(
        sorted(set(map(float, score_grid)))
    )

    if not iou_grid or not score_grid:
        raise ValueError(
            "Threshold grids must not be empty"
        )

    if any(
        not 0.0 <= v <= 1.0
        for v in (*iou_grid, *score_grid)
    ):
        raise ValueError(
            "Thresholds must be in [0, 1]"
        )

    # Baseline configuration
    baseline = evaluate_threshold(
        gen_pack,
        BASELINE_IOU,
        BASELINE_SCORE,
    )

    # Evaluate all threshold combinations
    rows = []

    for min_iou in iou_grid:

        for min_score in score_grid:

            row = evaluate_threshold(
                gen_pack,
                min_iou,
                min_score,
            )

            row["feasible"] = bool(
                row["kept_in_audit"] > 0
                and row["clean_precision_kept"]
                >= min_clean_precision
            )

            rows.append(row)

    # Retain only feasible configurations
    feasible = [
        row for row in rows
        if row["feasible"]
    ]

    # Do not silently relax the precision constraint
    if not feasible:
        raise RuntimeError(
            "No feasible threshold configuration "
            "satisfies the clean precision constraint"
        )

    def ranking_key(row):

        # Distance to the original configuration
        distance = round(
            abs(row["min_iou"] - BASELINE_IOU)
            + abs(row["min_score"] - BASELINE_SCORE),
            12,
        )

        return (
            -row["kept_in_audit"],
            -row["clean_precision_kept"],
            -row["kept"],
            distance,
            row["min_iou"],
            row["min_score"],
        )

    # Deterministic selection
    selected = min(
        feasible,
        key=ranking_key,
    )

    max_audit_kept = max(
        row["kept_in_audit"]
        for row in feasible
    )

    return {
        "min_clean_precision": float(
            min_clean_precision
        ),
        "n_configurations": len(rows),
        "n_feasible": len(feasible),
        "n_infeasible": len(rows) - len(feasible),
        "max_audit_kept": int(max_audit_kept),
        "baseline": baseline,
        "selected": selected,
        "retained_gain": int(
            selected["kept"] - baseline["kept"]
        ),
        "retention_gain_pp": float(
            100.0 * (
                selected["retention_rate"]
                - baseline["retention_rate"]
            )
        ),
        "sweep": rows,
    }

# ============================================================
# ST1.3B: CP5 downstream evaluation
# ============================================================

from starter import (
    audit,
    curation,
    sim_adapt,
    mixing,
)

from lib.model import train_detector_head


ALPHAS = (
    0.00,
    0.10,
    0.20,
    0.30,
    0.45,
    0.65,
    0.85,
)

MAX_DAY_DROP = 0.04
MAX_DAY_FPR = 0.05
DR_SEED = 12


def prepare_experiment(pack) -> dict:
    """Prepare shared real and simulation data."""

    R = pack.real
    S = pack.sim

    # Honest train / validation split
    hv = R["honest_val_mask"].astype(bool)

    X_tr = R["emb"][~hv]
    y_tr = R["label"][~hv]

    X_va = R["emb"][hv]
    y_va = R["label"][hv]
    sl_va = R["slice_id"][hv]

    # Sanitize simulation pool
    sim_X, sim_y, sim_report = (
        sim_adapt.sanitize_sim_pool(
            S["emb"],
            S["label"],
            max_abs=20.0,
        )
    )

    # Estimate target domain gap
    gap_stats = sim_adapt.estimate_real_gap(
        sim_X,
        R["unlabeled_night_rain_emb"],
    )

    # Targeted Domain Randomization
    sim_dr = sim_adapt.apply_targeted_dr(
        sim_X,
        gap_stats,
        seed=DR_SEED,
    )

    return {
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_va": X_va,
        "y_va": y_va,
        "sl_va": sl_va,
        "sim_dr": sim_dr,
        "sim_y": sim_y,
        "sim_report": sim_report,
        "dropout_p": float(
            gap_stats["dropout_p"]
        ),
        "mean_l2_gap": float(
            gap_stats["mean_l2_gap"]
        ),
        "training_budget": len(y_tr),
    }


def run_cp5_experiment(
    gen_pack: dict,
    shared: dict,
    min_iou: float,
    min_score: float,
) -> dict:
    """Evaluate CP5 using one Label Trust configuration."""

    X_tr = shared["X_tr"]
    y_tr = shared["y_tr"]

    X_va = shared["X_va"]
    y_va = shared["y_va"]
    sl_va = shared["sl_va"]

    # 1. Label Trust
    trust_keep, trust_report = filter_label_trust(
        gen_pack,
        min_iou=min_iou,
        min_score=min_score,
        max_ghosts=0,
    )

    trust_quality = audit_filter_quality(
        trust_keep,
        gen_pack["audit_mask"],
        gen_pack["audit_is_clean"],
    )

    # 2. Deduplication and decontamination
    gen_keep, dedup_report = (
        curation.dedup_and_decontaminate(
            gen_pack["emb"],
            trust_keep,
            X_va,
        )
    )

    # 3. Combine curated generated data
    #    with adapted simulation data
    cur_X = np.vstack([
        gen_pack["emb"][gen_keep],
        shared["sim_dr"],
    ])

    cur_y = np.concatenate([
        gen_pack["label"][gen_keep],
        shared["sim_y"],
    ])

    # 4. Same-budget alpha sweep
    sweep = []
    heads = {}

    for alpha in ALPHAS:

        Xm, ym, wm = mixing.make_same_budget_mix(
            X_tr,
            y_tr,
            cur_X,
            cur_y,
            alpha,
        )

        assert np.isclose(
            wm.sum(),
            shared["training_budget"],
        )

        head = train_detector_head(
            Xm,
            ym,
            wm,
        )

        heads[alpha] = head

        probs = head.predict_proba(X_va)

        sm = audit.slice_metrics(
            y_va,
            probs,
            sl_va,
        )

        per_slice = sm["per_slice"]

        sweep.append({
            "alpha": float(alpha),

            "night_rain_recall": float(
                per_slice["night_rain"]["recall"]
            ),

            "night_rain_f1": float(
                per_slice["night_rain"]["f1"]
            ),

            "day_clear_recall": float(
                per_slice["day_clear"]["recall"]
            ),

            "day_clear_f1": float(
                per_slice["day_clear"]["f1"]
            ),

            "day_occluded_recall": float(
                per_slice["day_occluded"]["recall"]
            ),

            "macro_recall": float(
                sm["macro_recall"]
            ),

            "ece": float(
                mixing.expected_calibration_error(
                    y_va,
                    probs,
                )
            ),

            "weight_sum": float(wm.sum()),
        })

    # 5. Select alpha
    selection = mixing.select_mix_ratio(
        sweep,
        max_day_drop=MAX_DAY_DROP,
    )

    selected_alpha = selection["selected_alpha"]

    best_head = heads[selected_alpha]

    best_probs = best_head.predict_proba(X_va)

    # 6. Metrics before calibration
    before_cal = audit.slice_metrics(
        y_va,
        best_probs,
        sl_va,
        threshold=0.50,
    )

    # 7. Threshold calibration
    calibration = mixing.calibrate_decision_threshold(
        y_va,
        best_probs,
        sl_va,
        max_day_fpr=MAX_DAY_FPR,
    )

    threshold = calibration["threshold"]

    # 8. Metrics after calibration
    after_cal = audit.slice_metrics(
        y_va,
        best_probs,
        sl_va,
        threshold=threshold,
    )

    # 9. Return experiment results
    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),

        "trust_report": trust_report,
        "trust_quality": trust_quality,
        "dedup_report": dedup_report,

        "generated_after_trust": int(
            trust_keep.sum()
        ),

        "generated_after_curation": int(
            gen_keep.sum()
        ),

        "adapted_sim_samples": int(
            len(shared["sim_dr"])
        ),

        "combined_synthetic_samples": int(
            len(cur_y)
        ),

        "synthetic_positive": int(
            np.sum(cur_y == 1)
        ),

        "synthetic_negative": int(
            np.sum(cur_y == 0)
        ),

        "training_budget": int(
            shared["training_budget"]
        ),

        "sweep": sweep,
        "selection": selection,
        "selected_alpha": selected_alpha,
        "calibration": calibration,

        "before_calibration": before_cal,
        "after_calibration": after_cal,

        "ece": float(
            mixing.expected_calibration_error(
                y_va,
                best_probs,
            )
        ),
    }

def run_st1(pack) -> dict:
    """Run the complete ST1 experiment."""

    G = pack.gen

    # 1. Threshold tuning
    tuning = tune_trust_thresholds(G)
    selected = tuning["selected"]

    # 2. Shared real and simulation data
    shared = prepare_experiment(pack)

    # 3. Baseline CP5
    baseline = run_cp5_experiment(
        G,
        shared,
        min_iou=BASELINE_IOU,
        min_score=BASELINE_SCORE,
    )

    # 4. Tuned CP5
    tuned = run_cp5_experiment(
        G,
        shared,
        min_iou=selected["min_iou"],
        min_score=selected["min_score"],
    )

    # 5. Inspect changed samples
    baseline_keep, _ = filter_label_trust(
        G,
        min_iou=BASELINE_IOU,
        min_score=BASELINE_SCORE,
    )

    tuned_keep, _ = filter_label_trust(
        G,
        min_iou=selected["min_iou"],
        min_score=selected["min_score"],
    )

    added_indices = np.flatnonzero(
        tuned_keep & ~baseline_keep
    )

    removed_indices = np.flatnonzero(
        baseline_keep & ~tuned_keep
    )

    # 6. Compare downstream metrics
    b_before = baseline[
        "before_calibration"
    ]["per_slice"]

    t_before = tuned[
        "before_calibration"
    ]["per_slice"]

    b_after = baseline[
        "after_calibration"
    ]["per_slice"]

    t_after = tuned[
        "after_calibration"
    ]["per_slice"]

    comparison = {
        "retained_gain": (
            tuned["generated_after_trust"]
            - baseline["generated_after_trust"]
        ),

        "curated_gain": (
            tuned["generated_after_curation"]
            - baseline["generated_after_curation"]
        ),

        "night_rain_recall_gain_before_pp": (
            100.0 * (
                t_before["night_rain"]["recall"]
                - b_before["night_rain"]["recall"]
            )
        ),

        "night_rain_recall_gain_after_pp": (
            100.0 * (
                t_after["night_rain"]["recall"]
                - b_after["night_rain"]["recall"]
            )
        ),

        "night_rain_f1_gain_after_pp": (
            100.0 * (
                t_after["night_rain"]["f1"]
                - b_after["night_rain"]["f1"]
            )
        ),

        "day_clear_f1_gain_after_pp": (
            100.0 * (
                t_after["day_clear"]["f1"]
                - b_after["day_clear"]["f1"]
            )
        ),

        "ece_change_pp": (
            100.0 * (
                tuned["ece"] - baseline["ece"]
            )
        ),
    }

    return {
        "mshv": pack.meta.get("mshv"),
        "tuning": tuning,
        "baseline_cp5": baseline,
        "tuned_cp5": tuned,
        "comparison": comparison,

        "added_indices": added_indices.tolist(),
        "removed_indices": removed_indices.tolist(),

        "shared_config": {
            "alphas": list(ALPHAS),
            "max_day_drop": MAX_DAY_DROP,
            "max_day_fpr": MAX_DAY_FPR,
            "dr_seed": DR_SEED,
            "training_budget": shared[
                "training_budget"
            ],
        },
    }


# ============================================================
# ST1.3C: Command-line interface
# ============================================================

def main():
    """Command-line entry point for ST1."""

    import argparse
    import json
    from pathlib import Path

    from lib.io import load_pack, check_hashes

    parser = argparse.ArgumentParser(
        description="ST1: Label Trust threshold tuning"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/my_data"),
        help="Dataset directory",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path inside stretch/",
    )

    args = parser.parse_args()

    # Validate output path
    output = None

    if args.output is not None:

        output = args.output.resolve()
        stretch_root = Path(__file__).resolve().parent

        if not output.is_relative_to(stretch_root):
            parser.error(
                "--output must be inside stretch/"
            )

        if output.suffix.lower() != ".json":
            parser.error(
                "--output must be a JSON file"
            )

    # Verify dataset integrity
    bad_files = check_hashes(args.data)

    if bad_files:
        raise RuntimeError(
            f"Invalid data hashes: {bad_files}"
        )

    pack = load_pack(args.data)

    # Run experiment
    result = run_st1(pack)

    baseline = result["baseline_cp5"]
    tuned = result["tuned_cp5"]

    print("===== ST1 LABEL TRUST TUNING =====")
    print("Dataset:", args.data)
    print("MSHV:", result["mshv"])
    print("Data integrity: PASS")

    print(
        "Configurations:",
        result["tuning"]["n_configurations"]
    )

    print(
        "Feasible:",
        result["tuning"]["n_feasible"]
    )

    print("\n===== BASELINE VS TUNED =====")

    keys = [
        "min_iou",
        "min_score",
        "generated_after_trust",
        "generated_after_curation",
        "adapted_sim_samples",
        "combined_synthetic_samples",
        "training_budget",
        "selected_alpha",
        "ece",
    ]

    print(
        f"{'Metric':35s}"
        f"{'Baseline':>14s}"
        f"{'Tuned':>14s}"
    )

    for key in keys:
        print(
            f"{key:35s}"
            f"{baseline[key]:14.6f}"
            f"{tuned[key]:14.6f}"
        )

    print("\n===== AUDIT QUALITY =====")
    print("Baseline:", baseline["trust_quality"])
    print("Tuned:", tuned["trust_quality"])

    print("\n===== ALPHA SWEEP =====")

    print(
        f"{'Alpha':>6s}"
        f"{'Base Night R':>15s}"
        f"{'Tuned Night R':>15s}"
        f"{'Base Day F1':>15s}"
        f"{'Tuned Day F1':>15s}"
    )

    for b, t in zip(
        baseline["sweep"],
        tuned["sweep"],
    ):
        print(
            f"{b['alpha']:6.2f}"
            f"{b['night_rain_recall']:15.4f}"
            f"{t['night_rain_recall']:15.4f}"
            f"{b['day_clear_f1']:15.4f}"
            f"{t['day_clear_f1']:15.4f}"
        )

    print("\n===== CALIBRATION =====")
    print("Baseline:", baseline["calibration"])
    print("Tuned:", tuned["calibration"])

    print("\n===== DOWNSTREAM COMPARISON =====")

    for key, value in result["comparison"].items():
        print(f"{key:40s}: {value}")

    print("\n===== CHANGED SAMPLES =====")
    print("Added:", result["added_indices"])
    print("Removed:", result["removed_indices"])

    # Optional JSON output
    if output is not None:

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            f.write("\n")

        print("\nSaved:", output)

    print("\n===== ST1 COMPLETE =====")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
