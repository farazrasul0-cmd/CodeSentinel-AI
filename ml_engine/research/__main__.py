"""Command-line interface for empirical research workflows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ml_engine.research.data.acquisition import (
    fetch_dataset,
    import_local_dataset,
    verify_dataset,
)
from ml_engine.research.data.audit import audit_dataset, generate_comparative_outputs
from ml_engine.research.data.partitioning import prepare_dataset_partitions
from ml_engine.research.data.provenance import ResearchPaths, load_manifest
from ml_engine.research.data.registry import DATASET_REGISTRY
from ml_engine.research.effort import run_effort_and_shap_experiment
from ml_engine.research.effort_viz import generate_phase07_figures
from ml_engine.research.experiments import (
    compare_deterministic_runs,
    run_comparison_experiment,
)
from ml_engine.research.rules import (
    compare_deterministic_rule_runs,
    run_rules_experiment,
)
from ml_engine.research.rules_viz import generate_phase06_figures
from ml_engine.research.visualization import generate_phase05_figures


def _resolve_datasets(name: str) -> list[str]:
    if name.strip().lower() == "all":
        return list(DATASET_REGISTRY.keys())
    return [name.strip().lower()]


def _cmd_data(args: argparse.Namespace) -> int:
    paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
    datasets = _resolve_datasets(args.dataset)

    if args.data_action == "fetch":
        for ds in datasets:
            manifest = fetch_dataset(ds, paths=paths, force=args.force)
            print(
                f"[FETCHED] {manifest.dataset_id} (OpenML ID {manifest.openml_id} v{manifest.dataset_version}) "
                f"rows={manifest.row_count} features={manifest.feature_count} sha256={manifest.local_sha256}"
            )
        return 0

    if args.data_action == "import":
        if len(datasets) != 1:
            raise ValueError("import requires a single --dataset (kc1 or jm1)")
        manifest = import_local_dataset(
            datasets[0],
            source_path=Path(args.path),
            paths=paths,
            expected_sha256=args.sha256,
            verify_upstream_md5=not args.skip_md5,
            force=args.force,
        )
        print(
            f"[IMPORTED] {manifest.dataset_id} rows={manifest.row_count} "
            f"features={manifest.feature_count} sha256={manifest.local_sha256}"
        )
        return 0

    if args.data_action == "verify":
        for ds in datasets:
            report = verify_dataset(ds, paths=paths, verify_upstream_md5=not args.skip_md5)
            print(
                f"[VERIFIED] {report.dataset_id} (OpenML ID {report.openml_id} v{report.dataset_version}) "
                f"rows={report.row_count} features={report.feature_count} sha256={report.local_sha256}"
            )
        return 0

    if args.data_action == "inspect":
        for ds in datasets:
            manifest = load_manifest(paths.manifest_path(ds))
            print(json.dumps(manifest.to_dict(), indent=2))
        return 0

    if args.data_action == "audit":
        reports = []
        for ds in datasets:
            rep = audit_dataset(ds, paths=paths, write_outputs=True)
            reports.append(rep)
            acct = rep["observation_accounting"]
            cls = rep["class_distribution"]
            dup = rep["duplicate_and_conflict_analysis"]
            print(
                f"[AUDITED] {rep['dataset_id']} total={acct['total_original_observations']} "
                f"valid={acct['valid_labeled_observations']} pos={cls['defective_observations']} "
                f"({cls['defect_prevalence']*100:.2f}%) missing_cells={rep['schema_and_quality']['total_missing_feature_cells']} "
                f"distinct_groups={dup['distinct_predictor_vectors']} conflicts={dup['conflicting_label_groups']} "
                f"({dup['conflicting_label_rows']} rows)"
            )
        if args.figures_dir:
            generated = generate_comparative_outputs(reports, Path(args.figures_dir))
            print(f"[FIGURES] Generated {len(generated)} outputs in {args.figures_dir}")
        return 0

    raise ValueError(f"Unsupported data action: {args.data_action}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml_engine.research",
        description="CodeSentinel AI Academic Research CLI",
    )
    parser.add_argument(
        "--research-root",
        default=None,
        help="Override research directory root (defaults to <repo>/research)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="Dataset acquisition and auditing commands")
    data_sub = data_parser.add_subparsers(dest="data_action", required=True)

    for action in ("fetch", "verify", "inspect", "audit"):
        p = data_sub.add_parser(action, help=f"{action.capitalize()} research dataset(s)")
        p.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
        if action == "fetch":
            p.add_argument("--force", action="store_true", help="Allow replacing existing raw file")
        if action == "verify":
            p.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check (for synthetic fixtures)")
        if action == "audit":
            p.add_argument("--figures-dir", default=None, help="Directory for comparative PNG figures and CSVs")

    imp = data_sub.add_parser("import", help="Import local ARFF file offline")
    imp.add_argument("--dataset", required=True, help="Dataset ID (kc1 or jm1)")
    imp.add_argument("--path", required=True, help="Path to local ARFF file")
    imp.add_argument("--sha256", default=None, help="Optional expected SHA-256 hex digest")
    imp.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check (for synthetic fixtures)")
    imp.add_argument("--force", action="store_true", help="Allow replacing existing raw file")

    prep = subparsers.add_parser("prepare", help="Freeze leakage-safe partitions for Phase 04")
    prep.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
    prep.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    prep.add_argument("--protocol", default=None, help="Optional path to protocol JSON")
    prep.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check (for synthetic fixtures)")

    cmp_p = subparsers.add_parser("compare", help="Run Phase 05 comparative supervised learning")
    cmp_p.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
    cmp_p.add_argument("--run-id", default="phase05-dev", help="Immutable experiment run ID")
    cmp_p.add_argument("--protocol", default=None, help="Optional path to protocol JSON")
    cmp_p.add_argument("--figures-dir", default=None, help="Directory for PNG/SVG figures and CSVs")
    cmp_p.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check")
    cmp_p.add_argument("--repro-run-id", default=None, help="Optional second run ID to verify determinism")

    rules_p = subparsers.add_parser("rules", help="Run Phase 06 association rule mining and validation")
    rules_p.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
    rules_p.add_argument("--run-id", default="phase06-dev", help="Immutable rules run ID")
    rules_p.add_argument("--config", default=None, help="Optional path to rules config JSON")
    rules_p.add_argument("--figures-dir", default=None, help="Directory for PNG/SVG figures and CSVs")
    rules_p.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check")
    rules_p.add_argument("--repro-run-id", default=None, help="Optional second run ID to verify determinism")

    eff_p = subparsers.add_parser("effort", help="Run Phase 07 review-effort and TreeSHAP")
    eff_p.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
    eff_p.add_argument("--run-id", default="phase07-dev", help="Immutable effort run ID")
    eff_p.add_argument("--oof-run-id", default="phase05-dev-v2", help="Source Phase 05 OOF run ID")
    eff_p.add_argument("--config", default=None, help="Optional path to effort config JSON")
    eff_p.add_argument("--figures-dir", default=None, help="Directory for PNG/SVG figures and CSVs")
    eff_p.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check")
    eff_p.add_argument("--reuse-shap-run-id", default=None, help="Reuse verified SHAP artifacts from an earlier run")

    clu_p = subparsers.add_parser("cluster", help="Run Phase 08 exploratory clustering")
    clu_p.add_argument("--dataset", required=True, help="Dataset ID (kc1, jm1, or all)")
    clu_p.add_argument("--run-id", default="phase08-dev", help="Immutable clustering run ID")
    clu_p.add_argument("--config", default=None, help="Optional path to clustering config JSON")
    clu_p.add_argument("--figures-dir", default=None, help="Directory for PNG/SVG figures and CSVs")
    clu_p.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check")
    clu_p.add_argument("--repro-run-id", default=None, help="Optional second run ID to verify determinism")
    clu_p.add_argument("--supersedes-run-id", default=None, help="Optional prior run ID superseded by this run")

    wh_p = subparsers.add_parser("warehouse", help="Phase 09 SQLite analytical warehouse commands")
    wh_sub = wh_p.add_subparsers(dest="warehouse_action", required=True)
    for wh_act in ("ingest", "rebuild"):
        p_in = wh_sub.add_parser(wh_act, help=f"{wh_act.capitalize()} a verified collection into SQLite")
        p_in.add_argument("--collection-id", default="dev-v1", help="Collection identifier")
        p_in.add_argument("--phase05-run", default="phase05-dev-v2", help="Phase 05 run ID")
        p_in.add_argument("--phase06-run", default="phase06-dev", help="Phase 06 run ID")
        p_in.add_argument("--phase07-run", default="phase07-dev-v2", help="Phase 07 run ID")
        p_in.add_argument("--phase08-run", default="phase08-dev-v2", help="Phase 08 run ID (or 'none')")
        p_in.add_argument("--db-path", default=None, help="Optional target SQLite database path")
        p_in.add_argument("--skip-md5", action="store_true", help="Skip upstream MD5 check")
        if wh_act == "rebuild":
            p_in.add_argument("--replace", action="store_true", help="Explicitly replace existing verified warehouse after temp build succeeds")
    p_ver = wh_sub.add_parser("verify", help="Verify an ingested warehouse collection")
    p_ver.add_argument("--collection-id", default="dev-v1", help="Collection identifier")
    p_ver.add_argument("--db-path", default=None, help="Optional SQLite database path")
    p_rec = wh_sub.add_parser("reconcile", help="Run Source vs SQL vs FastAPI reconciliation")
    p_rec.add_argument("--collection-id", default="dev-v1", help="Collection identifier")
    p_rec.add_argument("--db-path", default=None, help="Optional SQLite database path")
    p_rec.add_argument("--out", default=None, help="Output CSV path for reconciliation table")

    p_frz = subparsers.add_parser("freeze", help="Freeze Phase 11 protocol without opening holdout")
    p_frz.add_argument("--out-config", default=None, help="Output freeze JSON path")
    p_frz.add_argument("--out-rationale", default=None, help="Output freeze rationale markdown path")
    p_frz.add_argument("--skip-md5", action="store_true", help="Skip OpenML upstream MD5 verification")

    p_fin = subparsers.add_parser("finalize", help="Execute authorized one-time Phase 11 final holdout evaluation")
    p_fin.add_argument("--protocol", required=True, help="Frozen Phase 11 JSON path")
    p_fin.add_argument("--expected-freeze-sha256", required=True, help="Expected SHA-256 of frozen JSON")
    p_fin.add_argument("--confirm-unlock", required=True, help="Must equal YES_EVALUATE_FINAL_HOLDOUT")
    p_fin.add_argument("--run-id", default="phase11-final-v1", help="Output run ID")
    p_fin.add_argument("--skip-md5", action="store_true", help="Skip OpenML upstream MD5 verification")

    p_fv = subparsers.add_parser("finalize-verify", help="Independently verify saved Phase 11 final run")
    p_fv.add_argument("--run-dir", required=True, help="Completed Phase 11 run directory")

    p_fr = subparsers.add_parser("finalize-reproduce", help="Cleanly reproduce Phase 11 final run in isolated directory")
    p_fr.add_argument("--official-dir", required=True, help="Completed official Phase 11 run directory")
    p_fr.add_argument("--out-dir", required=True, help="Isolated reproduction output directory")
    p_fr.add_argument("--protocol", required=True, help="Frozen Phase 11 JSON path")
    p_fr.add_argument("--skip-md5", action="store_true", help="Skip OpenML upstream MD5 verification")

    p_fw = subparsers.add_parser("final-warehouse", help="Ingest verified Phase 11 final run into separate SQLite store")
    p_fw.add_argument("--run-dir", required=True, help="Completed official Phase 11 run directory")
    p_fw.add_argument("--db-path", default=None, help="Optional final SQLite path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "data":
        return _cmd_data(args)
    if args.command == "prepare":
        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        proto = Path(args.protocol) if args.protocol else None
        for ds in _resolve_datasets(args.dataset):
            m = prepare_dataset_partitions(
                ds,
                seed=args.seed,
                paths=paths,
                protocol_path=proto,
                verify_upstream_md5=not args.skip_md5,
            )
            ps = m["primary_split"]
            cv = m["development_group_cv"]
            ov = m["conventional_stratified_cv_comparator"]["overlap_audit"]
            print(
                f"[PREPARED] {m['dataset_id']} seed={m['seed']} "
                f"dev={ps['development']['observations']} ({ps['actual_proportions']['development_pct']}%) "
                f"holdout_LOCKED={ps['final_holdout_LOCKED']['observations']} ({ps['actual_proportions']['holdout_pct']}%) "
                f"group_cv_k={cv['actual_n_splits']} (overlap=0) "
                f"conv_cv_leaking_groups={ov['leaking_groups_crossing_folds']} "
                f"({ov['leaking_observations_in_crossing_groups']} obs, {ov['pct_dev_obs_in_leaking_groups']}%)"
            )
        return 0
    if args.command == "compare":
        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        proto = Path(args.protocol) if args.protocol else None
        datasets = _resolve_datasets(args.dataset)
        manifest = run_comparison_experiment(
            datasets=datasets,
            run_id=args.run_id,
            paths=paths,
            protocol_path=proto,
            verify_upstream_md5=not args.skip_md5,
        )
        print(
            f"[COMPARED] run_id={manifest['run_id']} fits={manifest['counts']['total_fits']} "
            f"oof={manifest['counts']['total_oof_predictions']} status={manifest['status']}"
        )
        if args.figures_dir:
            figs = generate_phase05_figures(paths.runs_dir / args.run_id, Path(args.figures_dir))
            print(f"[FIGURES] Generated {len(figs)} outputs in {args.figures_dir}")
        if args.repro_run_id:
            run_comparison_experiment(
                datasets=datasets,
                run_id=args.repro_run_id,
                paths=paths,
                protocol_path=proto,
                verify_upstream_md5=not args.skip_md5,
            )
            repro = compare_deterministic_runs(
                paths.runs_dir / args.run_id,
                paths.runs_dir / args.repro_run_id,
            )
            print(f"[REPRO-OK] {json.dumps(repro)}")
        return 0
    if args.command == "rules":
        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        cfg_p = Path(args.config) if args.config else None
        datasets = _resolve_datasets(args.dataset)
        manifest = run_rules_experiment(
            datasets=datasets,
            run_id=args.run_id,
            paths=paths,
            config_path=cfg_p,
            verify_upstream_md5=not args.skip_md5,
        )
        print(
            f"[RULES] run_id={manifest['run_id']} pairs={manifest['counts']['dataset_fold_pairs']} "
            f"parity={manifest['counts']['all_pairs_exact_parity']} "
            f"fold_rules={manifest['counts']['total_fold_rules']} "
            f"patterns={manifest['counts']['distinct_patterns']}"
        )
        if args.figures_dir:
            figs = generate_phase06_figures(paths.runs_dir / args.run_id, Path(args.figures_dir))
            print(f"[FIGURES] Generated {len(figs)} outputs in {args.figures_dir}")
        if args.repro_run_id:
            run_rules_experiment(
                datasets=datasets,
                run_id=args.repro_run_id,
                paths=paths,
                config_path=cfg_p,
                verify_upstream_md5=not args.skip_md5,
            )
            repro = compare_deterministic_rule_runs(
                paths.runs_dir / args.run_id,
                paths.runs_dir / args.repro_run_id,
            )
            print(f"[REPRO-OK] {json.dumps(repro)}")
        return 0
    if args.command == "effort":
        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        cfg_p = Path(args.config) if args.config else None
        datasets = _resolve_datasets(args.dataset)
        manifest = run_effort_and_shap_experiment(
            datasets=datasets,
            run_id=args.run_id,
            paths=paths,
            config_path=cfg_p,
            oof_run_id=args.oof_run_id,
            verify_upstream_md5=not args.skip_md5,
            reuse_shap_run_id=args.reuse_shap_run_id,
        )
        v = manifest["verification"]
        print(
            f"[EFFORT+SHAP] run_id={manifest['run_id']} score_repro_diff={v['max_score_reproduction_diff']:.2e} "
            f"shap_add_diff={v['max_shap_additivity_diff']:.2e} exclusions={v['exclusions_count']}"
        )
        if args.figures_dir:
            figs = generate_phase07_figures(paths.runs_dir / args.run_id, Path(args.figures_dir))
            print(f"[FIGURES] Generated {len(figs)} outputs in {args.figures_dir}")
        return 0
    if args.command == "cluster":
        from ml_engine.research.clustering import (
            compare_deterministic_clustering_runs,
            run_clustering_experiment,
        )
        from ml_engine.research.clustering_viz import generate_phase08_figures

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        cfg_p = Path(args.config) if args.config else None
        datasets = _resolve_datasets(args.dataset)
        manifest = run_clustering_experiment(
            datasets=datasets,
            run_id=args.run_id,
            paths=paths,
            config_path=cfg_p,
            verify_upstream_md5=not args.skip_md5,
            supersedes_run_id=args.supersedes_run_id,
        )
        for ds_id, ds_info in manifest["datasets"].items():
            km = ds_info["kmeans"]
            db = ds_info["dbscan"]
            print(
                f"[CLUSTER] {ds_id} dev_rows={ds_info['n_dev_rows']} "
                f"km_k={km['selected_k']} km_seed={km['selected_seed']} "
                f"db_sel={'yes' if db['selected_record'] else 'no'}"
            )
        if args.figures_dir:
            figs = generate_phase08_figures(paths.runs_dir / args.run_id, Path(args.figures_dir))
            print(f"[FIGURES] Generated {len(figs)} outputs in {args.figures_dir}")
        if args.repro_run_id:
            run_clustering_experiment(
                datasets=datasets,
                run_id=args.repro_run_id,
                paths=paths,
                config_path=cfg_p,
                verify_upstream_md5=not args.skip_md5,
                supersedes_run_id=args.supersedes_run_id,
            )
            repro = compare_deterministic_clustering_runs(
                paths.runs_dir / args.run_id,
                paths.runs_dir / args.repro_run_id,
            )
            print(f"[REPRO-OK] {json.dumps(repro)}")
        return 0
    if args.command == "warehouse":
        from ml_engine.research.warehouse import (
            ingest_collection,
            rebuild_warehouse_collection,
            verify_warehouse_collection,
        )

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        db_p = Path(args.db_path) if args.db_path else None
        if args.warehouse_action == "ingest":
            p08_id = None if str(args.phase08_run).lower() == "none" else args.phase08_run
            res = ingest_collection(
                collection_id=args.collection_id,
                phase05_run_id=args.phase05_run,
                phase06_run_id=args.phase06_run,
                phase07_run_id=args.phase07_run,
                phase08_run_id=p08_id,
                paths=paths,
                db_path=db_p,
                verify_upstream_md5=not args.skip_md5,
            )
            print(f"[WAREHOUSE-{res['status'].upper()}] {json.dumps(res)}")
            return 0
        if args.warehouse_action == "rebuild":
            p08_id = None if str(args.phase08_run).lower() == "none" else args.phase08_run
            res = rebuild_warehouse_collection(
                collection_id=args.collection_id,
                phase05_run_id=args.phase05_run,
                phase06_run_id=args.phase06_run,
                phase07_run_id=args.phase07_run,
                phase08_run_id=p08_id,
                paths=paths,
                db_path=db_p,
                replace=bool(args.replace),
                verify_upstream_md5=not args.skip_md5,
            )
            print(f"[WAREHOUSE-REBUILT] {json.dumps(res)}")
            return 0
        if args.warehouse_action == "verify":
            ver = verify_warehouse_collection(args.collection_id, db_path=db_p, paths=paths)
            print(f"[WAREHOUSE-VERIFIED] {json.dumps(ver)}")
            return 0
        if args.warehouse_action == "reconcile":
            from ml_engine.research.reconcile import run_source_sql_api_reconciliation

            out_p = Path(args.out) if args.out else None
            rep = run_source_sql_api_reconciliation(
                collection_id=args.collection_id,
                db_path=db_p,
                paths=paths,
                out_csv=out_p,
            )
            print(f"[WAREHOUSE-RECONCILED] {json.dumps(rep)}")
            return 0
    if args.command == "freeze":
        from ml_engine.research.final_eval import prepare_freeze

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        res = prepare_freeze(
            paths=paths,
            out_config=Path(args.out_config) if args.out_config else None,
            out_rationale=Path(args.out_rationale) if args.out_rationale else None,
            verify_upstream_md5=not args.skip_md5,
        )
        print(f"[FROZEN] {json.dumps(res)}")
        return 0
    if args.command == "finalize":
        from ml_engine.research.final_eval import finalize_evaluation

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        res = finalize_evaluation(
            freeze_path=Path(args.protocol),
            expected_freeze_sha256=args.expected_freeze_sha256,
            confirm_unlock=args.confirm_unlock,
            run_id=args.run_id,
            paths=paths,
            verify_upstream_md5=not args.skip_md5,
        )
        print(f"[FINALIZED] {json.dumps(res)}")
        return 0
    if args.command == "finalize-verify":
        from ml_engine.research.final_eval import verify_final_run

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        res = verify_final_run(Path(args.run_dir), paths=paths)
        print(f"[FINAL-VERIFIED] {json.dumps(res)}")
        return 0
    if args.command == "finalize-reproduce":
        from ml_engine.research.final_eval import reproduce_final_run

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        res = reproduce_final_run(
            official_dir=Path(args.official_dir),
            repro_dir=Path(args.out_dir),
            freeze_path=Path(args.protocol),
            paths=paths,
            verify_upstream_md5=not args.skip_md5,
        )
        print(f"[FINAL-REPRODUCED] {json.dumps(res)}")
        return 0
    if args.command == "final-warehouse":
        from ml_engine.research.final_warehouse import ingest_final_run_to_warehouse

        paths = ResearchPaths(root=Path(args.research_root)) if args.research_root else ResearchPaths.default()
        res = ingest_final_run_to_warehouse(
            run_dir=Path(args.run_dir),
            db_path=Path(args.db_path) if args.db_path else None,
            paths=paths,
        )
        print(f"[FINAL-WAREHOUSE] {json.dumps(res)}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
