"""ST2: Hard-example curation at a fixed synthetic budget."""

from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from starter import audit, curation, mixing
from starter.label_trust import filter_label_trust

from stretch.tune_trust import prepare_experiment


# ============================================================
# Experimental configuration
# ============================================================

MIN_IOU = 0.60
MIN_SCORE = 0.55
MAX_GHOSTS = 0

SELECTION_RATIO = 0.50
RANDOM_SEEDS = (0, 1, 2, 3, 4)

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


# ============================================================
# ST2.3C.1 - Prepare cleaned synthetic pool
# ============================================================

def prepare_clean_pool(pack) -> dict:
    """Prepare the same synthetic pool as baseline CP5."""

    shared = prepare_experiment(pack)

    G = pack.gen

    # 1. Default Label Trust configuration
    trust_keep, trust_report = filter_label_trust(
        G,
        min_iou=MIN_IOU,
        min_score=MIN_SCORE,
        max_ghosts=MAX_GHOSTS,
    )

    # 2. Deduplication and decontamination
    gen_keep, dedup_report = (
        curation.dedup_and_decontaminate(
            G["emb"],
            trust_keep,
            shared["X_va"],
        )
    )

    gen_X = G["emb"][gen_keep]
    gen_y = G["label"][gen_keep]

    sim_X = shared["sim_dr"]
    sim_y = shared["sim_y"]

    # 3. Combine generated and adapted simulation
    synth_X = np.vstack([
        gen_X,
        sim_X,
    ])

    synth_y = np.concatenate([
        gen_y,
        sim_y,
    ])

    # Source identifier:
    # 0 = generated
    # 1 = adapted simulation
    source = np.concatenate([
        np.zeros(len(gen_y), dtype=int),
        np.ones(len(sim_y), dtype=int),
    ])

    if len(synth_y) == 0:
        raise ValueError(
            "Clean synthetic pool is empty"
        )

    if not np.isfinite(synth_X).all():
        raise ValueError(
            "Synthetic embeddings must be finite"
        )

    return {
        "shared": shared,

        "synth_X": synth_X,
        "synth_y": synth_y,
        "source": source,

        "generated_indices": np.flatnonzero(
            gen_keep
        ),

        "trust_report": trust_report,
        "dedup_report": dedup_report,

        "generated_after_trust": int(
            trust_keep.sum()
        ),

        "generated_after_curation": int(
            gen_keep.sum()
        ),

        "adapted_sim_samples": int(
            len(sim_y)
        ),

        "total_synthetic": int(
            len(synth_y)
        ),
    }


# ============================================================
# ST2.3C.1 - Probability validation
# ============================================================

def validate_probabilities(
    probabilities: np.ndarray,
) -> np.ndarray:
    """Validate a one-dimensional probability array."""

    p = np.asarray(
        probabilities,
        dtype=float,
    )

    if p.ndim != 1:
        raise ValueError(
            "Probabilities must be one-dimensional"
        )

    if not np.isfinite(p).all():
        raise ValueError(
            "Probabilities must be finite"
        )

    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError(
            "Probabilities must be in [0, 1]"
        )

    return p


# ============================================================
# ST2.3C.1 - Hardness score
# ============================================================

def compute_hardness(
    probabilities: np.ndarray,
) -> np.ndarray:
    """Return distance to decision boundary p=0.5."""

    p = validate_probabilities(
        probabilities
    )

    return np.abs(p - 0.5)


# ============================================================
# ST2.3C.1 - Selection budget
# ============================================================

def selection_budget(
    n_samples: int,
    ratio: float = SELECTION_RATIO,
) -> int:
    """Return floor(ratio * n_samples)."""

    if not isinstance(
        n_samples,
        (int, np.integer),
    ):
        raise ValueError(
            "n_samples must be an integer"
        )

    if n_samples < 0:
        raise ValueError(
            "n_samples must be non-negative"
        )

    if (
        not np.isfinite(ratio)
        or not 0.0 <= ratio <= 1.0
    ):
        raise ValueError(
            "ratio must be in [0, 1]"
        )

    return int(
        np.floor(n_samples * ratio)
    )


# ============================================================
# ST2.3C.1 - Hard-example selection
# ============================================================

def select_hard_examples(
    probabilities: np.ndarray,
    ratio: float = SELECTION_RATIO,
) -> np.ndarray:
    """Select samples nearest to p=0.5.

    Returns a Boolean mask.

    Tie-breaking:
    1. Smaller distance.
    2. Smaller original sample index.
    """

    distance = compute_hardness(
        probabilities
    )

    n_samples = len(distance)

    k = selection_budget(
        n_samples,
        ratio,
    )

    keep = np.zeros(
        n_samples,
        dtype=bool,
    )

    if k == 0:
        return keep

    indices = np.arange(
        n_samples
    )

    order = np.lexsort((
        indices,
        distance,
    ))

    keep[order[:k]] = True

    return keep


# ============================================================
# ST2.3C.1 - Random selection
# ============================================================

def select_random_examples(
    n_samples: int,
    ratio: float = SELECTION_RATIO,
    seed: int = 0,
) -> np.ndarray:
    """Select a fixed number of samples without replacement."""

    k = selection_budget(
        n_samples,
        ratio,
    )

    keep = np.zeros(
        n_samples,
        dtype=bool,
    )

    if k == 0:
        return keep

    rng = np.random.default_rng(
        seed
    )

    selected = rng.choice(
        n_samples,
        size=k,
        replace=False,
    )

    keep[selected] = True

    return keep


# ============================================================
# ST2.3C.1 - Selection statistics
# ============================================================

def summarize_selection(
    probabilities: np.ndarray,
    labels: np.ndarray,
    source: np.ndarray,
    keep_mask: np.ndarray,
) -> dict:
    """Summarize selected samples without changing inputs."""

    p = validate_probabilities(
        probabilities
    )

    y = np.asarray(labels)
    src = np.asarray(source)
    keep = np.asarray(keep_mask)

    if (
        y.shape != p.shape
        or src.shape != p.shape
        or keep.shape != p.shape
    ):
        raise ValueError(
            "Selection inputs must have matching shapes"
        )

    if keep.dtype != np.dtype(bool):
        raise ValueError(
            "keep_mask must be Boolean"
        )

    distance = compute_hardness(p)
    uncertainty = 1.0 - 2.0 * distance

    n_total = len(p)
    n_selected = int(keep.sum())

    selected_distance = distance[keep]
    selected_uncertainty = uncertainty[keep]

    return {
        "total_samples": n_total,

        "selected_samples": n_selected,

        "selection_ratio": (
            n_selected / n_total
            if n_total > 0 else 0.0
        ),

        "positive_samples": int(
            np.sum(y[keep] == 1)
        ),

        "negative_samples": int(
            np.sum(y[keep] == 0)
        ),

        "generated_samples": int(
            np.sum(src[keep] == 0)
        ),

        "simulation_samples": int(
            np.sum(src[keep] == 1)
        ),

        "mean_distance": (
            float(selected_distance.mean())
            if n_selected > 0 else None
        ),

        "median_distance": (
            float(np.median(selected_distance))
            if n_selected > 0 else None
        ),

        "max_distance": (
            float(selected_distance.max())
            if n_selected > 0 else None
        ),

        "mean_uncertainty": (
            float(selected_uncertainty.mean())
            if n_selected > 0 else None
        ),

        "selected_indices": (
            np.flatnonzero(keep).tolist()
        ),
    }


# ============================================================
# ST2.3C.2 - Same-budget alpha sweep
# ============================================================

def run_alpha_sweep(
    shared: dict,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
) -> dict:
    """Train and evaluate one synthetic selection strategy."""

    X_tr = shared["X_tr"]
    y_tr = shared["y_tr"]

    X_va = shared["X_va"]
    y_va = shared["y_va"]
    sl_va = shared["sl_va"]

    synth_X = np.asarray(synth_X)
    synth_y = np.asarray(synth_y)

    if synth_X.ndim != 2:
        raise ValueError(
            "Synthetic embeddings must be two-dimensional"
        )

    if synth_y.ndim != 1:
        raise ValueError(
            "Synthetic labels must be one-dimensional"
        )

    if len(synth_X) != len(synth_y):
        raise ValueError(
            "Synthetic embedding-label mismatch"
        )

    if len(synth_y) == 0:
        raise ValueError(
            "Selected synthetic pool is empty"
        )

    if synth_X.shape[1] != X_tr.shape[1]:
        raise ValueError(
            "Embedding dimension mismatch"
        )

    if not np.isfinite(synth_X).all():
        raise ValueError(
            "Synthetic embeddings must be finite"
        )

    if not np.all(np.isin(synth_y, [0, 1])):
        raise ValueError(
            "Synthetic labels must be binary"
        )

    budget = float(
        shared["training_budget"]
    )

    if budget != len(y_tr):
        raise ValueError(
            "Inconsistent real training budget"
        )

    sweep = []
    heads = {}

    for alpha in ALPHAS:

        # --------------------------------------------
        # 1. Construct fixed-weight-budget mixture
        # --------------------------------------------

        Xm, ym, wm = mixing.make_same_budget_mix(
            X_tr,
            y_tr,
            synth_X,
            synth_y,
            alpha,
        )

        real_weight = float(
            wm[:len(y_tr)].sum()
        )

        synthetic_weight = float(
            wm[len(y_tr):].sum()
        )

        total_weight = float(
            wm.sum()
        )

        if not np.isclose(
            total_weight,
            budget,
        ):
            raise RuntimeError(
                "Total weight budget mismatch"
            )

        if not np.isclose(
            real_weight,
            (1.0 - alpha) * budget,
        ):
            raise RuntimeError(
                "Real weight budget mismatch"
            )

        if not np.isclose(
            synthetic_weight,
            alpha * budget,
        ):
            raise RuntimeError(
                "Synthetic weight budget mismatch"
            )

        # --------------------------------------------
        # 2. Train detector head
        # --------------------------------------------

        head = train_detector_head(
            Xm,
            ym,
            wm,
        )

        heads[alpha] = head

        # --------------------------------------------
        # 3. Evaluate honest validation at threshold 0.5
        # --------------------------------------------

        probs = head.predict_proba(X_va)

        metrics = audit.slice_metrics(
            y_va,
            probs,
            sl_va,
            threshold=0.50,
        )

        per_slice = metrics["per_slice"]

        sweep.append({
            "alpha": float(alpha),

            "night_rain_recall": float(
                per_slice["night_rain"]["recall"]
            ),

            "night_rain_precision": float(
                per_slice["night_rain"]["precision"]
            ),

            "night_rain_f1": float(
                per_slice["night_rain"]["f1"]
            ),

            "day_clear_recall": float(
                per_slice["day_clear"]["recall"]
            ),

            "day_clear_precision": float(
                per_slice["day_clear"]["precision"]
            ),

            "day_clear_f1": float(
                per_slice["day_clear"]["f1"]
            ),

            "day_occluded_recall": float(
                per_slice["day_occluded"]["recall"]
            ),

            "macro_recall": float(
                metrics["macro_recall"]
            ),

            "ece": float(
                mixing.expected_calibration_error(
                    y_va,
                    probs,
                )
            ),

            "real_weight": real_weight,

            "synthetic_weight": synthetic_weight,

            "weight_sum": total_weight,

            "training_samples": int(
                len(ym)
            ),
        })

    # --------------------------------------------
    # 4. Select alpha with day performance guard
    # --------------------------------------------

    selection = mixing.select_mix_ratio(
        sweep,
        max_day_drop=MAX_DAY_DROP,
    )

    selected_alpha = float(
        selection["selected_alpha"]
    )

    best_head = heads[selected_alpha]

    best_probs = best_head.predict_proba(
        X_va
    )

    # --------------------------------------------
    # 5. Before threshold calibration
    # --------------------------------------------

    before_calibration = audit.slice_metrics(
        y_va,
        best_probs,
        sl_va,
        threshold=0.50,
    )

    # --------------------------------------------
    # 6. Threshold calibration
    # --------------------------------------------

    calibration = (
        mixing.calibrate_decision_threshold(
            y_va,
            best_probs,
            sl_va,
            max_day_fpr=MAX_DAY_FPR,
        )
    )

    # --------------------------------------------
    # 7. After threshold calibration
    # --------------------------------------------

    after_calibration = audit.slice_metrics(
        y_va,
        best_probs,
        sl_va,
        threshold=calibration["threshold"],
    )

    return {
        "selected_synthetic_samples": int(
            len(synth_y)
        ),

        "training_budget": int(
            budget
        ),

        "sweep": sweep,

        "selection": selection,

        "selected_alpha": selected_alpha,

        "calibration": calibration,

        "before_calibration": before_calibration,

        "after_calibration": after_calibration,

        "ece": float(
            mixing.expected_calibration_error(
                y_va,
                best_probs,
            )
        ),
    }


# ============================================================
# ST2.3C.2 - Random experiment aggregation
# ============================================================

SWEEP_METRICS = (
    "night_rain_recall",
    "night_rain_precision",
    "night_rain_f1",
    "day_clear_recall",
    "day_clear_precision",
    "day_clear_f1",
    "day_occluded_recall",
    "macro_recall",
    "ece",
)


def summarize_values(values) -> dict:
    """Return descriptive statistics across random seeds."""

    x = np.asarray(
        values,
        dtype=float,
    )

    if x.ndim != 1 or len(x) == 0:
        raise ValueError(
            "Expected a non-empty one-dimensional array"
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "Metric values must be finite"
        )

    return {
        "n": int(len(x)),

        "mean": float(
            x.mean()
        ),

        "std": float(
            x.std(ddof=1)
            if len(x) > 1 else 0.0
        ),

        "min": float(
            x.min()
        ),

        "max": float(
            x.max()
        ),
    }


def aggregate_random_results(
    random_results: list[dict],
) -> dict:
    """Aggregate fixed-alpha curves and selected operating points."""

    if len(random_results) == 0:
        raise ValueError(
            "No random experiments to aggregate"
        )

    seeds = [
        int(result["seed"])
        for result in random_results
    ]

    if len(set(seeds)) != len(seeds):
        raise ValueError(
            "Duplicate random seeds"
        )

    experiments = [
        result["experiment"]
        for result in random_results
    ]

    # Verify matching experimental conditions.

    expected_budget = (
        experiments[0]["training_budget"]
    )

    expected_count = (
        experiments[0]["selected_synthetic_samples"]
    )

    for exp in experiments:

        if exp["training_budget"] != expected_budget:
            raise ValueError(
                "Random training budgets differ"
            )

        if (
            exp["selected_synthetic_samples"]
            != expected_count
        ):
            raise ValueError(
                "Random selection counts differ"
            )

        alpha_grid = [
            row["alpha"]
            for row in exp["sweep"]
        ]

        if alpha_grid != list(ALPHAS):
            raise ValueError(
                "Random alpha grids differ"
            )

    # --------------------------------------------
    # 1. Aggregate metrics at each fixed alpha
    # --------------------------------------------

    sweep = []

    for index, alpha in enumerate(ALPHAS):

        row = {
            "alpha": float(alpha),
        }

        for metric in SWEEP_METRICS:

            values = [
                exp["sweep"][index][metric]
                for exp in experiments
            ]

            row[metric] = summarize_values(
                values
            )

        sweep.append(row)

    # --------------------------------------------
    # 2. Aggregate selected alpha and threshold
    # --------------------------------------------

    selected_alpha = summarize_values([
        exp["selected_alpha"]
        for exp in experiments
    ])

    threshold = summarize_values([
        exp["calibration"]["threshold"]
        for exp in experiments
    ])

    alpha_frequency = {
        f"{alpha:.2f}": sum(
            exp["selected_alpha"] == alpha
            for exp in experiments
        )
        for alpha in ALPHAS
    }

    # --------------------------------------------
    # 3. Aggregate before/after calibration
    # --------------------------------------------

    operating_points = {}

    for phase in (
        "before_calibration",
        "after_calibration",
    ):

        metrics = {}

        for slice_name in (
            "day_clear",
            "day_occluded",
            "night_clear",
            "night_rain",
        ):

            metrics[slice_name] = {}

            for metric in (
                "recall",
                "precision",
                "f1",
            ):

                values = [
                    exp[phase]["per_slice"][
                        slice_name
                    ][metric]
                    for exp in experiments
                ]

                metrics[slice_name][metric] = (
                    summarize_values(values)
                )

        operating_points[phase] = {
            "per_slice": metrics,

            "macro_recall": summarize_values([
                exp[phase]["macro_recall"]
                for exp in experiments
            ]),
        }

    # --------------------------------------------
    # 4. Calibration and FPR guard statistics
    # --------------------------------------------

    fpr_values = [
        exp["calibration"]["day_clear_fpr"]
        for exp in experiments
    ]

    return {
        "n_seeds": len(seeds),

        "seeds": seeds,

        "selected_synthetic_samples": (
            expected_count
        ),

        "training_budget": expected_budget,

        "sweep": sweep,

        "selected_alpha": selected_alpha,

        "selected_alpha_frequency": (
            alpha_frequency
        ),

        "calibrated_threshold": threshold,

        "before_calibration": (
            operating_points["before_calibration"]
        ),

        "after_calibration": (
            operating_points["after_calibration"]
        ),

        "day_clear_fpr": summarize_values(
            fpr_values
        ),

        "fpr_guard_pass_count": sum(
            value <= MAX_DAY_FPR + 1e-12
            for value in fpr_values
        ),

        "ece": summarize_values([
            exp["ece"]
            for exp in experiments
        ]),
    }


# ============================================================
# ST2.3C.2 - Hard versus random comparison
# ============================================================

def compare_hard_random(
    hard_result: dict,
    random_aggregate: dict,
) -> dict:
    """Compare hard mining against mean random performance."""

    if (
        hard_result["selected_synthetic_samples"]
        != random_aggregate[
            "selected_synthetic_samples"
        ]
    ):
        raise ValueError(
            "Hard and random sample budgets differ"
        )

    if (
        hard_result["training_budget"]
        != random_aggregate["training_budget"]
    ):
        raise ValueError(
            "Hard and random training budgets differ"
        )

    hard_grid = [
        row["alpha"]
        for row in hard_result["sweep"]
    ]

    random_grid = [
        row["alpha"]
        for row in random_aggregate["sweep"]
    ]

    if hard_grid != random_grid:
        raise ValueError(
            "Hard and random alpha grids differ"
        )

    # --------------------------------------------
    # 1. Compare at identical alpha values
    # --------------------------------------------

    sweep_comparison = []

    for hard_row, random_row in zip(
        hard_result["sweep"],
        random_aggregate["sweep"],
    ):

        row = {
            "alpha": hard_row["alpha"],
        }

        for metric in SWEEP_METRICS:

            hard_value = hard_row[metric]

            random_mean = (
                random_row[metric]["mean"]
            )

            row[metric] = {
                "hard": hard_value,

                "random_mean": random_mean,

                "random_std": (
                    random_row[metric]["std"]
                ),

                "delta_pp": (
                    100.0
                    * (hard_value - random_mean)
                ),
            }

        sweep_comparison.append(row)

    # --------------------------------------------
    # 2. Compare separately selected operating points
    # --------------------------------------------

    operating_point_comparison = {}

    for phase in (
        "before_calibration",
        "after_calibration",
    ):

        comparison = {}

        for slice_name in (
            "night_rain",
            "day_clear",
        ):

            comparison[slice_name] = {}

            for metric in (
                "recall",
                "precision",
                "f1",
            ):

                hard_value = (
                    hard_result[phase]["per_slice"][
                        slice_name
                    ][metric]
                )

                random_stats = (
                    random_aggregate[phase][
                        "per_slice"
                    ][slice_name][metric]
                )

                comparison[slice_name][metric] = {
                    "hard": hard_value,

                    "random_mean": (
                        random_stats["mean"]
                    ),

                    "random_std": (
                        random_stats["std"]
                    ),

                    "delta_pp": (
                        100.0 * (
                            hard_value
                            - random_stats["mean"]
                        )
                    ),
                }

        hard_macro = (
            hard_result[phase]["macro_recall"]
        )

        random_macro = (
            random_aggregate[phase]["macro_recall"]
        )

        comparison["macro_recall"] = {
            "hard": hard_macro,

            "random_mean": random_macro["mean"],

            "random_std": random_macro["std"],

            "delta_pp": (
                100.0 * (
                    hard_macro
                    - random_macro["mean"]
                )
            ),
        }

        operating_point_comparison[phase] = (
            comparison
        )

    return {
        "sweep": sweep_comparison,

        "operating_points": (
            operating_point_comparison
        ),

        "day_clear_fpr_delta_pp": (
            100.0 * (
                hard_result["calibration"][
                    "day_clear_fpr"
                ]
                - random_aggregate[
                    "day_clear_fpr"
                ]["mean"]
            )
        ),

        "ece_delta_pp": (
            100.0 * (
                hard_result["ece"]
                - random_aggregate["ece"]["mean"]
            )
        ),
    }


# ============================================================
# ST2.3C.3 - Integrated experiment
# ============================================================

def run_st2(pack) -> dict:
    """Run full, hard-mining and random-selection experiments."""

    pool = prepare_clean_pool(pack)

    shared = pool["shared"]
    X = pool["synth_X"]
    y = pool["synth_y"]
    source = pool["source"]

    # Train det-v1 using honest real training only.
    det_v1 = train_detector_head(
        shared["X_tr"],
        shared["y_tr"],
    )

    probabilities = det_v1.predict_proba(X)

    distance = compute_hardness(probabilities)

    # Full synthetic reference.
    full_mask = np.ones(len(y), dtype=bool)

    full_result = {
        "selection_stats": summarize_selection(
            probabilities,
            y,
            source,
            full_mask,
        ),
        "experiment": run_alpha_sweep(
            shared,
            X,
            y,
        ),
    }

    # Hard-mining selection.
    hard_mask = select_hard_examples(
        probabilities,
        ratio=SELECTION_RATIO,
    )

    hard_result = {
        "selection_stats": summarize_selection(
            probabilities,
            y,
            source,
            hard_mask,
        ),
        "experiment": run_alpha_sweep(
            shared,
            X[hard_mask],
            y[hard_mask],
        ),
    }

    # Random-selection controls.
    random_results = []

    for seed in RANDOM_SEEDS:

        random_mask = select_random_examples(
            len(y),
            ratio=SELECTION_RATIO,
            seed=seed,
        )

        random_results.append({
            "seed": int(seed),

            "selection_stats": summarize_selection(
                probabilities,
                y,
                source,
                random_mask,
            ),

            "experiment": run_alpha_sweep(
                shared,
                X[random_mask],
                y[random_mask],
            ),
        })

    random_aggregate = aggregate_random_results(
        random_results
    )

    comparison = compare_hard_random(
        hard_result["experiment"],
        random_aggregate,
    )

    selection_metrics = (
        "mean_distance",
        "median_distance",
        "max_distance",
        "mean_uncertainty",
        "positive_samples",
        "negative_samples",
        "generated_samples",
        "simulation_samples",
    )

    random_selection_summary = {
        metric: summarize_values([
            row["selection_stats"][metric]
            for row in random_results
        ])
        for metric in selection_metrics
    }

    # Compare hard mining against the full reference.
    hard_exp = hard_result["experiment"]
    full_exp = full_result["experiment"]

    hard_after = hard_exp[
        "after_calibration"
    ]["per_slice"]

    full_after = full_exp[
        "after_calibration"
    ]["per_slice"]

    hard_vs_full = {
        "sample_reduction_percent": (
            100.0 * (
                1.0 - hard_mask.sum() / len(y)
            )
        ),

        "night_rain_recall_delta_pp": (
            100.0 * (
                hard_after["night_rain"]["recall"]
                - full_after["night_rain"]["recall"]
            )
        ),

        "night_rain_f1_delta_pp": (
            100.0 * (
                hard_after["night_rain"]["f1"]
                - full_after["night_rain"]["f1"]
            )
        ),

        "day_clear_f1_delta_pp": (
            100.0 * (
                hard_after["day_clear"]["f1"]
                - full_after["day_clear"]["f1"]
            )
        ),

        "day_clear_fpr_delta_pp": (
            100.0 * (
                hard_exp["calibration"]["day_clear_fpr"]
                - full_exp["calibration"]["day_clear_fpr"]
            )
        ),

        "ece_delta_pp": (
            100.0 * (
                hard_exp["ece"]
                - full_exp["ece"]
            )
        ),
    }

    # Integrated consistency checks.
    expected_k = selection_budget(
        len(y),
        SELECTION_RATIO,
    )

    experiments = [
        full_exp,
        hard_exp,
    ] + [
        row["experiment"]
        for row in random_results
    ]

    checks = {
        "hard_sample_budget": bool(
            hard_mask.sum() == expected_k
        ),

        "random_sample_budgets": all(
            row["selection_stats"]["selected_samples"]
            == expected_k
            for row in random_results
        ),

        "hard_boundary_optimality": bool(
            distance[hard_mask].max()
            <= distance[~hard_mask].min()
        ),

        "hard_uncertainty_dominance": all(
            hard_result["selection_stats"]["mean_uncertainty"]
            >= row["selection_stats"]["mean_uncertainty"]
            - 1e-12
            for row in random_results
        ),

        "same_alpha_grid": all(
            [row["alpha"] for row in exp["sweep"]]
            == list(ALPHAS)
            for exp in experiments
        ),

        "same_training_budget": all(
            exp["training_budget"]
            == shared["training_budget"]
            for exp in experiments
        ),

        "weight_conservation": all(
            np.isclose(
                row["weight_sum"],
                shared["training_budget"],
            )
            for exp in experiments
            for row in exp["sweep"]
        ),

        "real_only_baseline_invariant": all(
            exp["sweep"][0] == full_exp["sweep"][0]
            for exp in experiments
        ),

        "selected_alphas_eligible": all(
            exp["selected_alpha"]
            in exp["selection"]["eligible_alphas"]
            for exp in experiments
        ),

        "random_seed_count": (
            random_aggregate["n_seeds"]
            == len(RANDOM_SEEDS)
        ),
    }

    checks = {
        name: bool(value)
        for name, value in checks.items()
    }

    if not all(checks.values()):
        failed = [
            name for name, passed in checks.items()
            if not passed
        ]

        raise RuntimeError(
            f"ST2 consistency checks failed: {failed}"
        )

    return {
        "mshv": str(pack.meta["mshv"]),

        "config": {
            "min_iou": MIN_IOU,
            "min_score": MIN_SCORE,
            "max_ghosts": MAX_GHOSTS,
            "selection_ratio": SELECTION_RATIO,
            "random_seeds": list(RANDOM_SEEDS),
            "alphas": list(ALPHAS),
            "max_day_drop": MAX_DAY_DROP,
            "max_day_fpr": MAX_DAY_FPR,
            "dr_seed": DR_SEED,
            "training_budget": shared["training_budget"],
        },

        "pool": {
            "generated_after_trust":
                pool["generated_after_trust"],

            "generated_after_curation":
                pool["generated_after_curation"],

            "adapted_sim_samples":
                pool["adapted_sim_samples"],

            "total_synthetic":
                pool["total_synthetic"],

            "selected_budget": expected_k,

            "trust_report": pool["trust_report"],

            "dedup_report": pool["dedup_report"],
        },

        "selection_boundary": {
            "max_selected_distance": float(
                distance[hard_mask].max()
            ),

            "min_rejected_distance": float(
                distance[~hard_mask].min()
            ),
        },

        "full": full_result,

        "hard": hard_result,

        "random": random_results,

        "random_aggregate": random_aggregate,

        "random_selection_summary":
            random_selection_summary,

        "hard_vs_random": comparison,

        "hard_vs_full": hard_vs_full,

        "consistency_checks": checks,
    }


# ============================================================
# ST2.3C.3 - Visualization
# ============================================================

def plot_st2(result: dict, output) -> None:
    """Plot alpha sweeps and random-seed variability."""

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    full = result["full"]["experiment"]["sweep"]
    hard = result["hard"]["experiment"]["sweep"]
    random = result["random_aggregate"]["sweep"]

    alphas = np.array([
        row["alpha"] for row in full
    ])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        constrained_layout=True,
    )

    panels = (
        ("night_rain_recall", "Night Rain Recall"),
        ("day_clear_f1", "Day Clear F1"),
        ("macro_recall", "Macro Recall"),
        ("ece", "Expected Calibration Error"),
    )

    for ax, (metric, title) in zip(
        axes.ravel(),
        panels,
    ):

        full_values = np.array([
            row[metric] for row in full
        ])

        hard_values = np.array([
            row[metric] for row in hard
        ])

        random_mean = np.array([
            row[metric]["mean"]
            for row in random
        ])

        random_std = np.array([
            row[metric]["std"]
            for row in random
        ])

        ax.plot(
            alphas,
            100 * full_values,
            marker="o",
            label="Full synthetic 100%",
        )

        ax.plot(
            alphas,
            100 * hard_values,
            marker="s",
            label="Hard mining 50%",
        )

        ax.plot(
            alphas,
            100 * random_mean,
            marker="^",
            label="Random 50% (mean)",
        )

        ax.fill_between(
            alphas,
            100 * np.clip(
                random_mean - random_std,
                0,
                1,
            ),
            100 * np.clip(
                random_mean + random_std,
                0,
                1,
            ),
            alpha=0.18,
            label="Random mean +/- 1 SD",
        )

        if metric == "day_clear_f1":

            guard = (
                full[0]["day_clear_f1"]
                - result["config"]["max_day_drop"]
            )

            ax.axhline(
                100 * guard,
                linestyle="--",
                color="gray",
                label="Day F1 guard",
            )

        ax.set_title(title)
        ax.set_xlabel("Synthetic mixing alpha")
        ax.set_ylabel("Percent (%)")
        ax.set_xticks(alphas)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"ST2 - Hard-example curation | {result['mshv']}",
        fontsize=14,
    )

    fig.savefig(
        output,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# ST2.3C.3 - Command-line interface
# ============================================================

def main():

    import argparse
    import json

    from pathlib import Path
    from lib.io import load_pack, check_hashes

    parser = argparse.ArgumentParser(
        description="ST2 hard-example curation"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/my_data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output inside stretch/",
    )

    parser.add_argument(
        "--figure",
        type=Path,
        default=None,
        help="Optional PNG output inside stretch/",
    )

    args = parser.parse_args()

    stretch_root = Path(
        __file__
    ).resolve().parent

    # Restrict generated artifacts to stretch/.
    for path, suffix in (
        (args.output, ".json"),
        (args.figure, ".png"),
    ):

        if path is None:
            continue

        resolved = path.resolve()

        if (
            not resolved.is_relative_to(stretch_root)
            or resolved.suffix.lower() != suffix
        ):
            parser.error(
                f"Output must be a {suffix} file inside stretch/"
            )

    errors = check_hashes(args.data)

    if errors:
        raise RuntimeError(
            f"Data integrity failed: {errors}"
        )

    pack = load_pack(args.data)

    print("===== ST2 HARD-EXAMPLE CURATION =====")
    print("Dataset:", args.data)
    print("MSHV:", pack.meta["mshv"])
    print("Data integrity: PASS")

    result = run_st2(pack)

    print("\n===== CLEAN POOL =====")

    for key, value in result["pool"].items():

        if isinstance(value, dict):
            continue

        print(f"{key:32s}: {value}")

    print("\n===== SELECTION STATISTICS =====")

    hard_stats = result["hard"]["selection_stats"]

    random_stats = result[
        "random_selection_summary"
    ]

    for metric in (
        "mean_distance",
        "mean_uncertainty",
        "positive_samples",
        "negative_samples",
        "generated_samples",
        "simulation_samples",
    ):

        print(
            f"{metric:25s}: "
            f"Hard={hard_stats[metric]:.6f} "
            f"Random={random_stats[metric]['mean']:.6f} "
            f"+/- {random_stats[metric]['std']:.6f}"
        )

    full = result["full"]["experiment"]
    hard = result["hard"]["experiment"]
    random = result["random_aggregate"]

    for metric in (
        "night_rain_recall",
        "day_clear_f1",
        "macro_recall",
        "ece",
    ):

        print(f"\n===== ALPHA SWEEP: {metric} =====")

        print(
            f"{'Alpha':>6s}"
            f"{'Full':>12s}"
            f"{'Hard':>12s}"
            f"{'Random Mean':>15s}"
            f"{'Random Std':>14s}"
            f"{'Delta pp':>12s}"
        )

        for f, h, r in zip(
            full["sweep"],
            hard["sweep"],
            random["sweep"],
        ):

            print(
                f"{h['alpha']:6.2f}"
                f"{f[metric]:12.4f}"
                f"{h[metric]:12.4f}"
                f"{r[metric]['mean']:15.4f}"
                f"{r[metric]['std']:14.4f}"
                f"{100*(h[metric]-r[metric]['mean']):12.4f}"
            )

    print("\n===== SELECTED OPERATING POINTS =====")

    experiments = [
        ("Full", full),
        ("Hard", hard),
    ] + [
        (
            f"Random-{row['seed']}",
            row["experiment"],
        )
        for row in result["random"]
    ]

    print(
        f"{'Method':12s}"
        f"{'Alpha':>8s}"
        f"{'Thresh':>9s}"
        f"{'Night R':>11s}"
        f"{'Night F1':>11s}"
        f"{'Day F1':>11s}"
        f"{'Day FPR':>11s}"
        f"{'ECE':>10s}"
    )

    for name, exp in experiments:

        after = exp["after_calibration"][
            "per_slice"
        ]

        print(
            f"{name:12s}"
            f"{exp['selected_alpha']:8.2f}"
            f"{exp['calibration']['threshold']:9.2f}"
            f"{after['night_rain']['recall']:11.4f}"
            f"{after['night_rain']['f1']:11.4f}"
            f"{after['day_clear']['f1']:11.4f}"
            f"{exp['calibration']['day_clear_fpr']:11.4f}"
            f"{exp['ece']:10.4f}"
        )

    print("\n===== HARD VS RANDOM =====")

    after = result["hard_vs_random"][
        "operating_points"
    ]["after_calibration"]

    for slice_name in (
        "night_rain",
        "day_clear",
    ):

        for metric in (
            "recall",
            "precision",
            "f1",
        ):

            row = after[slice_name][metric]

            print(
                f"{slice_name + '_' + metric:30s}: "
                f"{row['delta_pp']:+.4f} pp"
            )

    print("\n===== HARD VS FULL =====")

    for key, value in result[
        "hard_vs_full"
    ].items():

        print(f"{key:35s}: {value:+.6f}")

    print("\n===== CONSISTENCY CHECKS =====")

    checks = result["consistency_checks"]

    for key, passed in checks.items():

        print(
            f"{key:35s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "Passed:",
        sum(checks.values()),
        "/",
        len(checks),
    )

    print("\n===== PERFORMANCE GUARDRAILS =====")

    for name, exp in experiments:

        fpr = exp["calibration"][
            "day_clear_fpr"
        ]

        passed = fpr <= MAX_DAY_FPR + 1e-12

        print(
            f"{name:12s}: "
            f"FPR={fpr:.6f} "
            f"({'PASS' if passed else 'FAIL'})"
        )

    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open(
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

        print("\nSaved JSON:", args.output.resolve())

    if args.figure is not None:

        args.figure.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        plot_st2(
            result,
            args.figure,
        )

        print("Saved figure:", args.figure.resolve())

    print("\n===== ST2 COMPLETE =====")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
