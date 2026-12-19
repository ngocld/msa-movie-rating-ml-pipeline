"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script runs multiple experiments with different configurations
(``pipeline.config.EXPERIMENT_CONFIGS``), logs all results to MLflow for
comparison, generates a markdown report with comparison charts and finally
registers the best model in the MLflow Model Registry.

Every experiment uses the same data (same fingerprint), the same train/test
split and the same CV folds, so the results are directly comparable and the
whole study is reproducible. Cross-validation runs on the training split only:
the hold-out test set is never used inside CV, so CV and hold-out are two
independent estimates.

Usage:
    python -m experiments.run_experiments
    python -m experiments.run_experiments --cv-folds 0      # faster, no CV
    python -m experiments.run_experiments --no-register     # do not register
    python -m experiments.run_experiments --limit 3         # quick smoke run
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend

import matplotlib.pyplot as plt  # noqa: E402

from pipeline.config import (  # noqa: E402
    CV_FOLDS,
    EXPERIMENT_CONFIGS,
    MLFLOW_TUNING_EXPERIMENT_NAME,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    TEST_SIZE,
)
from pipeline.data_ingestion import (  # noqa: E402
    build_dataset,
    load_ratings,
    split_data,
    trainset_to_dataset,
)
from pipeline.evaluation import (  # noqa: E402
    cross_validate_config,
    evaluate_model,
    evaluate_train_fit,
)
from pipeline.exceptions import PipelineError  # noqa: E402
from pipeline.preprocessing import clean_ratings  # noqa: E402
from pipeline.registry import compare_runs, register_best_model  # noqa: E402
from pipeline.training import setup_mlflow, train_model  # noqa: E402
from pipeline.utils import flatten_params, set_global_seed, write_json  # noqa: E402
from pipeline.validation import ensure_valid, validate_ratings  # noqa: E402

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model family shown in the report (KNN variants are one family)
FAMILIES = {"svd": "SVD", "nmf": "NMF", "knn": "KNN", "knn_baseline": "KNN",
            "baseline": "Baseline"}
# Validated colorblind-safe colors (dataviz reference palette, slots 1-3) and
# a neutral dark gray for the reference model. Marker shapes double-encode
# the family, so identity never depends on color alone.
FAMILY_STYLE = {
    "SVD": {"color": "#257de0", "marker": "o"},
    "NMF": {"color": "#f47230", "marker": "s"},
    "KNN": {"color": "#00b894", "marker": "D"},
    "Baseline": {"color": "#4a4a4a", "marker": "^"},
}
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"

SHORT_PARAM_NAMES = {"sim_options.name": "sim", "sim_options.user_based": "user_based"}


# =============================================================================
# Running experiments
# =============================================================================
def make_run_name(config: Dict[str, Any]) -> str:
    """
    Build a descriptive, unique MLflow run name from a configuration.

    Example: ``knn_k=40_sim=pearson_user_based=True``
    """
    params = {k: v for k, v in config.items() if k != "model_type"}
    parts = [f"{SHORT_PARAM_NAMES.get(k, k)}={v}" for k, v in flatten_params(params).items()]
    return "_".join([config["model_type"], *parts])


def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = MLFLOW_TUNING_EXPERIMENT_NAME,
    data: Optional[Any] = None,
    cv_folds: int = 0,
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.

    1. Sets the MLflow experiment
    2. Extracts model_type from config
    3. Trains the model using train_model()
    4. Evaluates the model on the hold-out test set using evaluate_model()
    5. Logs the train RMSE and the generalization gap (test - train RMSE)
       using evaluate_train_fit(), to diagnose over- / underfitting
    6. Optionally cross-validates the configuration (``cv_folds`` >= 2)

    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment
        data: Full Surprise Dataset (required for cross-validation)
        cv_folds: Number of CV folds (0 = no cross-validation)
        extra_params: Extra run parameters (data fingerprint, split settings)

    Returns:
        Dictionary with experiment results:
        {
            'config': dict,
            'run_id': str,
            'run_name': str,
            'metrics': dict,
            'cv_rmse_folds': list
        }

    Raises:
        PipelineError: Training / evaluation failed
    """
    import mlflow

    mlflow.set_experiment(experiment_name)

    config_copy = dict(config)
    model_type = config_copy.pop("model_type")
    run_name = make_run_name(config)

    # Train model
    model, run_id = train_model(
        trainset,
        model_type=model_type,
        run_name=run_name,
        extra_params=extra_params,
        tags={"model_family": FAMILIES.get(model_type, model_type),
              "experiment_type": "hyperparameter_tuning"},
        **config_copy
    )

    # Evaluate model (+ training time logged by train_model)
    metrics = evaluate_model(model, testset, run_id)
    train_metrics = mlflow.MlflowClient().get_run(run_id).data.metrics
    metrics["train_time_sec"] = train_metrics.get("train_time_sec")
    # Train RMSE and generalization gap: overfitting vs underfitting
    metrics.update(evaluate_train_fit(model, trainset, metrics["rmse"], run_id))
    cv_rmse_folds: List[float] = []
    if cv_folds and cv_folds >= 2 and data is not None:
        cv_metrics = cross_validate_config(data, model_type, config_copy, cv_folds, run_id)
        cv_rmse_folds = cv_metrics.pop("cv_rmse_folds")
        metrics.update(cv_metrics)

    return {
        "config": config,
        "run_id": run_id,
        "run_name": run_name,
        "metrics": metrics,
        "cv_rmse_folds": cv_rmse_folds,
    }


def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = MLFLOW_TUNING_EXPERIMENT_NAME,
    cv_folds: int = CV_FOLDS,
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs.

    The data is loaded, validated, cleaned and split once (efficiency and
    identical test set for every experiment). A failing configuration is
    recorded with its error and does not stop the remaining experiments.

    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment
        cv_folds: Number of cross-validation folds (0 disables CV)

    Returns:
        List of experiment results (failed ones contain 'error' instead of 'metrics')
    """
    logger.info(f"Running {len(configs)} experiments (cv_folds={cv_folds})...")
    set_global_seed(RANDOM_STATE)

    # Load data once
    raw_df, data_meta = load_ratings()
    ensure_valid(validate_ratings(raw_df))
    clean_df, _ = clean_ratings(raw_df)
    data = build_dataset(clean_df)
    trainset, testset = split_data(data, TEST_SIZE, RANDOM_STATE)
    # CV folds come from the training split only -> the hold-out test set is
    # never seen during model comparison (independent final check).
    cv_data = trainset_to_dataset(trainset) if cv_folds and cv_folds >= 2 else None
    extra_params = {
        "data_hash": data_meta["data_hash"],
        "test_size": TEST_SIZE,
        "split_random_state": RANDOM_STATE,
        "n_train_ratings": trainset.n_ratings,
        "n_test_ratings": len(testset),
        "cv_scope": "train_split",
    }

    results = []
    for i, config in enumerate(configs):
        logger.info(f"\nExperiment {i+1}/{len(configs)}: {config}")
        try:
            result = run_single_experiment(
                trainset, testset, config, experiment_name,
                data=cv_data, cv_folds=cv_folds, extra_params=extra_params,
            )
            results.append(result)
            logger.info(f"  RMSE: {result['metrics']['rmse']:.4f}")
        except (PipelineError, ValueError) as e:
            logger.error(f"  Failed: {e}")
            results.append({"config": config, "run_name": make_run_name(config),
                            "error": str(e)})

    return results


# =============================================================================
# Report
# =============================================================================
def _family(result: Dict[str, Any]) -> str:
    return FAMILIES.get(result["config"]["model_type"], result["config"]["model_type"])


def _style_axes(ax: Any) -> None:
    """Recessive axes: light grid behind the data, no top/right spines."""
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)


def _family_legend(ax: Any, families: List[str], **kwargs) -> None:
    handles = [
        plt.Line2D([], [], linestyle="none", markersize=8,
                   markeredgecolor="white", markeredgewidth=1, **FAMILY_STYLE[f], label=f)
        for f in families
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=TEXT_COLOR, **kwargs)


def create_comparison_charts(results: List[Dict[str, Any]], figures_dir: Path) -> Dict[str, Path]:
    """
    Create the experiment comparison charts.

    1. ``rmse_by_experiment.png`` - dot plot of hold-out RMSE per experiment
       (ranked), with the individual CV fold RMSEs as small dots and the
       CV mean +/- std as a whisker -> shows whether differences are real.
    2. ``rmse_vs_cost.png`` - accuracy / cost trade-off: RMSE vs training
       time and vs prediction time (two panels, log time axes).

    Args:
        results: Successful experiment results
        figures_dir: Output folder

    Returns:
        {chart name: file path}
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(results, key=lambda r: r["metrics"]["rmse"])
    families = [f for f in FAMILY_STYLE if any(_family(r) == f for r in ranked)]
    paths: Dict[str, Path] = {}

    # --- Chart 1: RMSE per experiment ---------------------------------------
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(ranked) + 1.6))
    for y, r in enumerate(ranked):
        style = FAMILY_STYLE[_family(r)]
        folds = r.get("cv_rmse_folds") or []
        if folds:
            mean, std = r["metrics"]["cv_rmse_mean"], r["metrics"]["cv_rmse_std"]
            ax.plot([mean - std, mean + std], [y, y], color=style["color"],
                    linewidth=2, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.scatter(folds, [y] * len(folds), s=12, color=style["color"],
                       alpha=0.45, linewidths=0, zorder=2)
        ax.scatter(r["metrics"]["rmse"], y, s=64, color=style["color"],
                   marker=style["marker"], edgecolors="white", linewidths=2, zorder=3)
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels([r["run_name"] for r in ranked], fontsize=8)
    ax.invert_yaxis()  # best at the top
    ax.set_xlabel("RMSE (lower is better)", color=TEXT_COLOR)
    title = "Hold-out RMSE per experiment"
    if any(r.get("cv_rmse_folds") for r in ranked):
        title += "  (small dots: CV folds, bar: CV mean ± std)"
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=11)
    best = ranked[0]
    ax.annotate(f"best {best['metrics']['rmse']:.4f}", (best["metrics"]["rmse"], 0),
                xytext=(0, 9), textcoords="offset points", ha="center",
                fontsize=8, color=TEXT_COLOR)
    _style_axes(ax)
    _family_legend(ax, families, loc="upper right")
    fig.tight_layout()
    paths["rmse_by_experiment"] = figures_dir / "rmse_by_experiment.png"
    fig.savefig(paths["rmse_by_experiment"], dpi=150)
    plt.close(fig)

    # --- Chart 2: accuracy vs cost (training time | prediction time) --------
    # Two panels sharing the RMSE axis (small multiples, never a dual axis).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    panels = (("train_time_sec", "Training time (s, log scale)"),
              ("predict_time_sec", "Prediction time for the test set (s, log scale)"))
    for ax, (metric, label) in zip(axes, panels, strict=True):
        # Draw the largest family first so smaller families stay visible on top
        for r in sorted(ranked, key=lambda r: _family(r) != "SVD"):
            style = FAMILY_STYLE[_family(r)]
            ax.scatter(max(r["metrics"].get(metric) or 0.0, 1e-3), r["metrics"]["rmse"],
                       s=64, color=style["color"], marker=style["marker"],
                       edgecolors="white", linewidths=2, zorder=3)
        # Direct labels only for the best run of each family (selective labelling)
        offsets = {"SVD": (10, -14), "KNN": (10, 8), "NMF": (10, 8), "Baseline": (10, -4)}
        for family in families:
            best_of_family = next(r for r in ranked if _family(r) == family)
            ax.annotate(f"{family} best {best_of_family['metrics']['rmse']:.4f}",
                        (max(best_of_family["metrics"].get(metric) or 0.0, 1e-3),
                         best_of_family["metrics"]["rmse"]),
                        xytext=offsets.get(family, (8, 0)), textcoords="offset points",
                        fontsize=8, color=TEXT_COLOR, va="center")
        ax.set_xscale("log")
        ax.set_xlabel(label, color=TEXT_COLOR)
        _style_axes(ax)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axes[0].margins(y=0.08)  # room for the labels of the lowest points
    axes[0].set_ylabel("Hold-out RMSE (lower is better)", color=TEXT_COLOR)
    axes[0].set_title("Accuracy vs cost", color=TEXT_COLOR, loc="left", fontsize=11)
    _family_legend(axes[1], families, loc="upper right")
    fig.tight_layout()
    paths["rmse_vs_cost"] = figures_dir / "rmse_vs_cost.png"
    fig.savefig(paths["rmse_vs_cost"], dpi=150)
    plt.close(fig)

    return paths


def regenerate_report(results_json: Path, output_path: Path) -> str:
    """Rebuild the report and charts from a saved results JSON (no retraining)."""
    with open(results_json, encoding="utf-8") as f:
        results = json.load(f)
    return generate_experiment_report(results, str(output_path))


def _params_str(config: Dict[str, Any]) -> str:
    params = flatten_params({k: v for k, v in config.items() if k != "model_type"})
    return ", ".join(f"{SHORT_PARAM_NAMES.get(k, k)}={v}" for k, v in params.items()) or "-"


def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: str = str(REPORTS_DIR / "experiment_results.md"),
    figures_dir: Optional[Path] = None,
) -> str:
    """
    Generate a markdown report from experiment results.

    Content:
        1. Summary statistics (total / successful / failed)
        2. Results table of all experiments (sorted by RMSE)
        3. Best model per family and improvement over the baseline
        4. Comparison charts
        5. Best performing model details and recommendation

    The raw results are also saved as JSON next to the report, so the report
    can be regenerated without retraining.

    Args:
        results: List of experiment results
        output_path: Path to save the report
        figures_dir: Folder for the charts (default: ``<report dir>/figures``)

    Returns:
        Report content as string
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(figures_dir) if figures_dir else output_path.parent / "figures"

    successful = [r for r in results if "metrics" in r]
    failed = [r for r in results if "metrics" not in r]
    ranked = sorted(successful, key=lambda r: r["metrics"]["rmse"])
    has_cv = any("cv_rmse_mean" in r["metrics"] for r in ranked)
    has_fit = any("train_rmse" in r["metrics"] for r in ranked)

    report = ["# Experiment Results (auto-generated)",
              f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
              "Source: `python -m experiments.run_experiments`\n"]

    # Summary
    report.append("## Summary\n")
    report.append(f"- Total experiments: {len(results)}")
    report.append(f"- Successful: {len(successful)}")
    report.append(f"- Failed: {len(failed)}")
    if ranked:
        report.append(f"- Hold-out test set: {int(ranked[0]['metrics']['n_predictions'])} "
                      f"ratings (test_size={TEST_SIZE}, random_state={RANDOM_STATE})")
    if has_cv:
        report.append("- Cross-validation: "
                      f"{len(ranked[0].get('cv_rmse_folds', []))}-fold on the training split "
                      "only (hold-out never used), same folds for every run")
    if has_fit:
        report.append("- Train RMSE: error on the training split itself; Gap = hold-out RMSE "
                      "- train RMSE (large gap: overfitting, high train RMSE: underfitting)")
    report.append("")

    # Results table
    report.append("## Results\n")
    header = "| Rank | Model | Parameters | RMSE | MAE |"
    sep = "|---:|---|---|---:|---:|"
    if has_cv:
        header += " CV RMSE (mean ± std) |"
        sep += "---:|"
    if has_fit:
        header += " Train RMSE | Gap |"
        sep += "---:|---:|"
    header += " Train time (s) | MLflow run |"
    sep += "---:|---|"
    report += [header, sep]
    for rank, r in enumerate(ranked, start=1):
        m = r["metrics"]
        row = (f"| {rank} | {r['config']['model_type']} | {_params_str(r['config'])} | "
               f"{m['rmse']:.4f} | {m['mae']:.4f} |")
        if has_cv:
            row += (f" {m['cv_rmse_mean']:.4f} ± {m['cv_rmse_std']:.4f} |"
                    if "cv_rmse_mean" in m else " - |")
        if has_fit:
            row += (f" {m['train_rmse']:.4f} | {m['generalization_gap']:+.4f} |"
                    if "generalization_gap" in m else " - | - |")
        row += f" {m.get('train_time_sec', 0):.2f} | `{r['run_id'][:8]}` |"
        report.append(row)
    for r in failed:
        report.append(f"\n- FAILED `{r['run_name']}`: {r['error']}")

    # Best per family
    if ranked:
        baseline = next((r for r in ranked if r["config"]["model_type"] == "baseline"), None)
        report.append("\n## Best configuration per model family\n")
        report.append("| Family | Best run | RMSE | MAE |"
                      + (" vs baseline |" if baseline else ""))
        report.append("|---|---|---:|---:|" + ("---:|" if baseline else ""))
        seen = set()
        for r in ranked:
            family = _family(r)
            if family in seen:
                continue
            seen.add(family)
            line = (f"| {family} | `{r['run_name']}` | {r['metrics']['rmse']:.4f} | "
                    f"{r['metrics']['mae']:.4f} |")
            if baseline:
                gain = (1 - r["metrics"]["rmse"] / baseline["metrics"]["rmse"]) * 100
                line += f" {gain:+.2f}% |"
            report.append(line)

        # Charts
        charts = create_comparison_charts(ranked, figures_dir)
        report.append("\n## Charts\n")
        for name, path in charts.items():
            rel = Path(path).relative_to(output_path.parent).as_posix()
            report.append(f"![{name}]({rel})\n")

        # Best model
        best = ranked[0]
        report.append("## Best Model\n")
        report.append(f"- Run name: `{best['run_name']}`")
        report.append(f"- Configuration: `{json.dumps(best['config'])}`")
        report.append(f"- RMSE: {best['metrics']['rmse']:.4f}")
        report.append(f"- MAE: {best['metrics']['mae']:.4f}")
        if "cv_rmse_mean" in best["metrics"]:
            report.append(f"- CV RMSE: {best['metrics']['cv_rmse_mean']:.4f} "
                          f"± {best['metrics']['cv_rmse_std']:.4f}")
        report.append(f"- Run ID: `{best['run_id']}`")

        # Recommendation: if the runner-up is within one CV std, mention it
        report.append("\n## Recommendation\n")
        report.append(f"Register `{best['run_name']}` as the Production model "
                      f"(`{REGISTERED_MODEL_NAME}`).")
        if len(ranked) > 1 and "cv_rmse_std" in best["metrics"]:
            runner_up = ranked[1]
            gap = runner_up["metrics"]["rmse"] - best["metrics"]["rmse"]
            if gap < best["metrics"]["cv_rmse_std"]:
                report.append(
                    f"\nNote: the runner-up `{runner_up['run_name']}` is only {gap:.4f} "
                    f"RMSE behind, which is less than one CV standard deviation "
                    f"({best['metrics']['cv_rmse_std']:.4f}); prefer the cheaper of the "
                    f"two if training cost matters."
                )

    content = "\n".join(report) + "\n"

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)
    write_json(results, output_path.with_suffix(".json"))
    logger.info(f"Report saved to {output_path}")

    return content


# =============================================================================
# Main Execution
# =============================================================================
def main(argv: Optional[list] = None) -> int:
    """Run all experiments, generate the report and register the best model."""
    parser = argparse.ArgumentParser(description="Run hyperparameter tuning experiments")
    parser.add_argument("--experiment-name", default=MLFLOW_TUNING_EXPERIMENT_NAME)
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS,
                        help="Cross-validation folds per experiment (0 = off)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N configurations (smoke test)")
    parser.add_argument("--report", default=str(REPORTS_DIR / "experiment_results.md"))
    parser.add_argument("--no-register", action="store_true",
                        help="Do not register the best model")
    parser.add_argument("--report-only", action="store_true",
                        help="Only rebuild the report from <report>.json (no training)")
    args = parser.parse_args(argv)

    if args.report_only:
        regenerate_report(Path(args.report).with_suffix(".json"), Path(args.report))
        return 0

    logger.info("=" * 60)
    logger.info("Starting Experiment Runner")
    logger.info("=" * 60)

    try:
        # Setup MLflow
        setup_mlflow(experiment_name=args.experiment_name)

        # Run experiments
        configs = EXPERIMENT_CONFIGS[:args.limit] if args.limit else EXPERIMENT_CONFIGS
        results = run_all_experiments(configs=configs, experiment_name=args.experiment_name,
                                      cv_folds=args.cv_folds)

        # Generate report
        generate_experiment_report(results, args.report)

        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("Experiment Summary")
        logger.info("=" * 60)

        successful = [r for r in results if 'metrics' in r]
        if not successful:
            logger.error("All experiments failed")
            return 1
        best = min(successful, key=lambda x: x['metrics'].get('rmse', float('inf')))
        logger.info(f"Total experiments: {len(results)}")
        logger.info(f"Successful: {len(successful)}")
        logger.info(f"Best RMSE: {best['metrics']['rmse']:.4f}")
        logger.info(f"Best config: {best['config']}")

        # Compare top runs
        logger.info("\nTop 5 runs:")
        top_runs = compare_runs(experiment_name=args.experiment_name, metric="rmse", top_n=5)
        for i, run in enumerate(top_runs, 1):
            logger.info(f"  {i}. RMSE={run['metrics'].get('rmse', float('nan')):.4f} "
                        f"- {run['params']}")

        # Register the best model (champion / challenger)
        if not args.no_register:
            registration = register_best_model(experiment_name=args.experiment_name)
            logger.info(f"\nRegistry: {registration['action']} "
                        f"{registration['model_name']} v{registration['version']} "
                        f"({registration['reason']})")
    except PipelineError as e:
        logger.error(f"Experiment runner failed: {e}")
        return 1

    logger.info(f"\nReport saved to: {args.report}")
    logger.info("View experiments in MLflow UI: http://localhost:5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
