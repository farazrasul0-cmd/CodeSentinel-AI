import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../app/App";
import { AssociationRulesView } from "../features/research/components/AssociationRulesView";
import { DataQualityView } from "../features/research/components/DataQualityView";
import { EffortView } from "../features/research/components/EffortView";
import { ExplanationsView } from "../features/research/components/ExplanationsView";
import { ClusteringView } from "../features/research/components/ClusteringView";
import { FinalTestView } from "../features/research/components/FinalTestView";
import {
  buildEffortConclusion,
  buildResearchCsv,
  buildResearchJson,
  computeExactRandom20Pct,
  formatCount,
  formatPercent,
  formatRatio,
} from "../features/research/utils/exportUtils";
import { ResearchApiError, researchApi } from "../shared/api/researchClient";
import {
  ClustersResponse,
  EffortResponse,
  ExplanationsResponse,
  FinalTestSummaryResponse,
  ProvenanceResponse,
  RulesResponse,
} from "../shared/types/research";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Research API boundary & error handling", () => {
  it("rejects incompatible research-warehouse-v1.0 schema", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({ schema_version: "research-warehouse-v1.0", collections: [] }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );
    await expect(researchApi.listCollections()).rejects.toMatchObject({
      code: "WAREHOUSE_UNAVAILABLE",
    });
  });

  it("rejects non-development evidence_scope or holdout_excluded=false", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          schema_version: "research-warehouse-v1.1",
          collections: [
            {
              collection_id: "bad",
              collection_version: "1",
              status: "completed",
              evidence_scope: "final_holdout",
              holdout_excluded: false,
              has_clustering: false,
              manifest_sha256: "abc",
              created_at: "2026-12-23",
              description: "bad",
              component_runs: [],
            },
          ],
        }),
        { status: 200 }
      )
    );
    await expect(researchApi.listCollections()).rejects.toBeInstanceOf(ResearchApiError);
  });

  it("maps 503 and 404 responses to typed errors and supports AbortSignal cancellation", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Warehouse missing" }), { status: 503 })
    );
    await expect(researchApi.listCollections()).rejects.toMatchObject({
      code: "WAREHOUSE_UNAVAILABLE",
      status: 503,
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Collection not found" }), { status: 404 })
    );
    await expect(researchApi.getProvenance("missing")).rejects.toMatchObject({
      code: "NOT_FOUND",
      status: 404,
    });

    const controller = new AbortController();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementationOnce((_url, init) => {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });
    const pending = researchApi.getEffort("dev-v1", "kc1", controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it("clamps OOF and cluster pagination limits to 500", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(
        JSON.stringify({
          collection_id: "dev-v1",
          evidence_scope: "development_only",
          total: 0,
          limit: 500,
          offset: 0,
          predictions: [],
          available: false,
          reason: "absent",
          kmeans_by_k: [],
          kmeans_per_fit: [],
          dbscan_grid: [],
          profiles: [],
          pca_total: 0,
          pca_coords: [],
          membership_total: 0,
          memberships: [],
        }),
        { status: 200 }
      )
    );
    await researchApi.getOofPredictions("dev-v1", "kc1", "group_cv", "M5_RandomForest", 0, 9999, 0);
    expect(String(fetchSpy.mock.calls[0][0])).toContain("limit=500");

    await researchApi.getClusters("dev-v1", "kc1", { limit: 2000, offset: 200 });
    expect(String(fetchSpy.mock.calls[1][0])).toContain("limit=500");
    expect(String(fetchSpy.mock.calls[1][0])).toContain("offset=200");
  });

  it("rejects curve point model/protocol/curve_type mismatch and echoed pagination mismatch", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          collection_id: "dev-v1",
          evidence_scope: "development_only",
          points: [
            {
              dataset_id: "kc1",
              protocol_id: "group_cv",
              model_id: "M0_DummyPrior",
              curve_type: "pr",
              point_index: 0,
              x_val: 0,
              y_val: 1,
            },
          ],
        }),
        { status: 200 }
      )
    );
    await expect(
      researchApi.getModelCurves("dev-v1", "kc1", "group_cv", "M5_RandomForest", "pr")
    ).rejects.toMatchObject({ code: "VALIDATION_ERROR" });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          collection_id: "dev-v1",
          evidence_scope: "development_only",
          total: 100,
          limit: 25,
          offset: 0,
          predictions: [],
        }),
        { status: 200 }
      )
    );
    await expect(
      researchApi.getOofPredictions("dev-v1", "kc1", "group_cv", "M5_RandomForest", 0, 25, 25)
    ).rejects.toMatchObject({ code: "VALIDATION_ERROR" });
  });

  it("rejects mismatched collection_id, mismatched dataset_id, and pooled_recall > 1.0", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          collection_id: "wrong-col",
          evidence_scope: "development_only",
          units: {},
          summaries: [],
          fold_results: [],
          curves: [],
          random_fold_details: [],
        }),
        { status: 200 }
      )
    );
    await expect(researchApi.getEffort("dev-v1", "kc1")).rejects.toMatchObject({
      code: "VALIDATION_ERROR",
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          collection_id: "dev-v1",
          evidence_scope: "development_only",
          units: {},
          summaries: [
            {
              collection_id: "dev-v1",
              run_id: "r1",
              dataset_id: "jm1",
              policy: "rf_score_per_loc",
              fold_recall_mean: 0.3,
              fold_recall_std: 0.1,
              pooled_recall_at_20pct_loc: 0.3,
              pooled_modules_reviewed: 10,
              pooled_eligible_modules: 100,
              pooled_spent_loc: 100,
              pooled_eligible_loc: 500,
              pooled_found_defective: 5,
              pooled_eligible_defective: 20,
            },
          ],
          fold_results: [],
          curves: [],
          random_fold_details: [],
        }),
        { status: 200 }
      )
    );
    await expect(researchApi.getEffort("dev-v1", "kc1")).rejects.toMatchObject({
      code: "VALIDATION_ERROR",
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          collection_id: "dev-v1",
          evidence_scope: "development_only",
          units: {},
          summaries: [
            {
              collection_id: "dev-v1",
              run_id: "r1",
              dataset_id: "kc1",
              policy: "rf_score_per_loc",
              fold_recall_mean: 0.3,
              fold_recall_std: 0.1,
              pooled_recall_at_20pct_loc: 1.5,
              pooled_modules_reviewed: 10,
              pooled_eligible_modules: 100,
              pooled_spent_loc: 100,
              pooled_eligible_loc: 500,
              pooled_found_defective: 5,
              pooled_eligible_defective: 20,
            },
          ],
          fold_results: [],
          curves: [],
          random_fold_details: [],
        }),
        { status: 200 }
      )
    );
    await expect(researchApi.getEffort("dev-v1", "kc1")).rejects.toMatchObject({
      code: "VALIDATION_ERROR",
    });
  });

  it("collects all rule pages past 500 and detects mid-page failure then retry", async () => {
    const makeRow = (i: number) => ({
      collection_id: "dev-v1",
      run_id: "phase06-dev",
      dataset_id: "jm1",
      fold: i % 10,
      pattern_id: "ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1",
      exact_rule_id: `rule_${i}`,
      antecedent_size: 3,
      is_redundant: false,
      train_n: 7800,
      train_positives: 1500,
      train_count_x: 1000,
      train_count_x_pos: 380,
      train_coverage: 0.128,
      train_support: 0.048,
      train_confidence: 0.38,
      train_lift: 1.9,
      train_conf_gain: 0.18,
      train_covered_groups: 900,
      train_largest_group_frac: 0.01,
      val_n: 870,
      val_positives: 168,
      val_count_x: 149,
      val_count_x_pos: 57,
      val_coverage: 0.17,
      val_support: 0.065,
      val_confidence: 0.382,
      val_lift: 1.98,
      val_conf_gain: 0.19,
      val_covered_groups: 130,
      val_largest_group_frac: 0.02,
      val_undefined_reason: null,
    });
    const page1 = Array.from({ length: 500 }, (_, i) => makeRow(i));
    const page2 = Array.from({ length: 10 }, (_, i) => makeRow(500 + i));

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            collection_id: "dev-v1",
            evidence_scope: "development_only",
            shortlist: [],
            stability: [],
            itemset_parity: [],
            runtime_summary: [],
            fold_evaluations_total: 510,
            fold_evaluations_limit: 500,
            fold_evaluations_offset: 0,
            fold_evaluations: page1,
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Temporary error" }), { status: 503 }));

    await expect(researchApi.getAllRulesForDataset("dev-v1", "jm1")).rejects.toMatchObject({
      code: "WAREHOUSE_UNAVAILABLE",
    });

    fetchSpy
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            collection_id: "dev-v1",
            evidence_scope: "development_only",
            shortlist: [],
            stability: [],
            itemset_parity: [],
            runtime_summary: [],
            fold_evaluations_total: 510,
            fold_evaluations_limit: 500,
            fold_evaluations_offset: 0,
            fold_evaluations: page1,
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            collection_id: "dev-v1",
            evidence_scope: "development_only",
            shortlist: [],
            stability: [],
            itemset_parity: [],
            runtime_summary: [],
            fold_evaluations_total: 510,
            fold_evaluations_limit: 500,
            fold_evaluations_offset: 500,
            fold_evaluations: page2,
          }),
          { status: 200 }
        )
      );

    const full = await researchApi.getAllRulesForDataset("dev-v1", "jm1");
    expect(full.fold_evaluations).toHaveLength(510);
    expect(full.fold_evaluations_total).toBe(510);
  });
});

describe("Zero vs null formatting and CSV/JSON exports", () => {
  it("keeps zero distinct from null/unavailable", () => {
    expect(formatRatio(0, 4)).toBe("0.0000");
    expect(formatRatio(null, 4)).toBe("Unavailable");
    expect(formatPercent(0, 2)).toBe("0.00%");
    expect(formatPercent(undefined, 2)).toBe("Unavailable");
    expect(formatCount(0)).toBe("0");
    expect(formatCount(null)).toBe("Unavailable");
  });

  it("preserves full precision, nulls, and page_only provenance in CSV/JSON exports", () => {
    const rows = [
      { row_id: "kc1_1", score: 0.123456789, note: null },
      { row_id: "kc1_2", score: 0, note: "zero" },
    ];
    const meta = {
      collection_id: "dev-v1",
      dataset_id: "kc1",
      stage: "phase05",
      protocol_id: "group_cv",
      units: "ratio_0_to_1",
      aggregation: "per_row_oof",
      evidence_scope: "development_only",
      holdout_excluded: true,
      page_only: true,
      filters: { fold: 0 },
      exported_at: "2026-12-24T00:00:00Z",
      row_count: 2,
    };
    const csv = buildResearchCsv(rows, meta);
    expect(csv).toContain("# page_only=true");
    expect(csv).toContain("# collection_id=dev-v1");
    expect(csv).toContain("0.123456789");
    expect(csv).toContain("kc1_2,0,zero");

    const parsed = JSON.parse(buildResearchJson(rows, meta));
    expect(parsed.metadata.page_only).toBe(true);
    expect(parsed.rows[0].note).toBeNull();
    expect(parsed.rows[1].score).toBe(0);
  });

  it("computes exact random expectation across 10 folds, rejects incomplete folds, and derives dynamic effort conclusions", () => {
    const tenFolds = Array.from({ length: 10 }, (_, fold) => ({
      collection_id: "dev-v1",
      run_id: "phase07-dev-v2",
      dataset_id: "kc1",
      fold,
      loc_fraction: 0.2,
      n_permutations: 1000,
      eligible_defective_modules: 26,
      perm_found_sum: 5141.9,
      fold_mean_recall: 0.19701,
      empirical_min_recall: 0.1,
      empirical_max_recall: 0.3,
    }));
    const ok = computeExactRandom20Pct(tenFolds, 10);
    expect(ok.expectedFound).toBeCloseTo(51.419, 6);
    expect(ok.permutationsPerFold).toBe(1000);
    expect(ok.errorReason).toBeNull();

    const incomplete = computeExactRandom20Pct(tenFolds.slice(0, 9), 10);
    expect(incomplete.expectedFound).toBeNull();
    expect(incomplete.errorReason).toContain("Incomplete random folds");

    const reversedSummaries = [
      {
        collection_id: "dev-v1",
        run_id: "r",
        dataset_id: "kc1",
        policy: "rf_score_per_loc",
        fold_recall_mean: 0.25,
        fold_recall_std: 0.05,
        pooled_recall_at_20pct_loc: 0.25,
        pooled_modules_reviewed: 400,
        pooled_eligible_modules: 1687,
        pooled_spent_loc: 6679.1,
        pooled_eligible_loc: 34456.1,
        pooled_found_defective: 65,
        pooled_eligible_defective: 261,
      },
      {
        collection_id: "dev-v1",
        run_id: "r",
        dataset_id: "kc1",
        policy: "smallest_first",
        fold_recall_mean: 0.4,
        fold_recall_std: 0.05,
        pooled_recall_at_20pct_loc: 0.4,
        pooled_modules_reviewed: 900,
        pooled_eligible_modules: 1687,
        pooled_spent_loc: 6800,
        pooled_eligible_loc: 34456.1,
        pooled_found_defective: 104,
        pooled_eligible_defective: 261,
      },
    ];
    const msg = buildEffortConclusion("kc1", reversedSummaries, 51.419);
    expect(msg).toContain("KC1 trade-off");
    expect(msg).toContain("104/261");
    expect(msg).toContain("65/261");
  });
});

describe("Research views & Fixture Demo separation", () => {
  it("renders Research and Fixture Demo as separate navigation destinations in App", () => {
    const html = renderToStaticMarkup(<App />);
    expect(html).toContain("Research");
    expect(html).toContain("Fixture Demo");
    expect(html).toContain("Scanner");
    expect(html).toContain("Live Scorecard");
  });

  it("renders exact random expected count and stops before overflow in EffortView", () => {
    const effortData: EffortResponse = {
      collection_id: "dev-v1",
      evidence_scope: "development_only",
      units: { budget_fraction: 0.2 },
      summaries: [
        {
          collection_id: "dev-v1",
          run_id: "phase07-dev-v2",
          dataset_id: "kc1",
          policy: "rf_score_per_loc",
          fold_recall_mean: 0.371083,
          fold_recall_std: 0.11,
          pooled_recall_at_20pct_loc: 97 / 261,
          pooled_modules_reviewed: 482,
          pooled_eligible_modules: 1687,
          pooled_spent_loc: 7000,
          pooled_eligible_loc: 35000,
          pooled_found_defective: 97,
          pooled_eligible_defective: 261,
        },
        {
          collection_id: "dev-v1",
          run_id: "phase07-dev-v2",
          dataset_id: "kc1",
          policy: "random_baseline",
          fold_recall_mean: 0.19701,
          fold_recall_std: 0.01,
          pooled_recall_at_20pct_loc: 51.419 / 261,
          pooled_modules_reviewed: 0,
          pooled_eligible_modules: 1687,
          pooled_spent_loc: 7000,
          pooled_eligible_loc: 35000,
          pooled_found_defective: 51.419,
          pooled_eligible_defective: 261,
        },
      ],
      fold_results: [],
      curves: [
        {
          collection_id: "dev-v1",
          run_id: "phase07-dev-v2",
          dataset_id: "kc1",
          policy: "rf_score_per_loc",
          loc_fraction: 0.2,
          mean_recall: 0.371083,
          std_recall: 0.11,
          null_reason: null,
        },
      ],
      random_fold_details: Array.from({ length: 10 }, (_, fold) => ({
        collection_id: "dev-v1",
        run_id: "phase07-dev-v2",
        dataset_id: "kc1",
        fold,
        loc_fraction: 0.2,
        n_permutations: 1000,
        eligible_defective_modules: 26,
        perm_found_sum: 5141.9,
        fold_mean_recall: 0.19701,
        empirical_min_recall: 0.1,
        empirical_max_recall: 0.3,
      })),
    };
    const html = renderToStaticMarkup(
      <EffortView collectionId="dev-v1" datasetId="kc1" data={effortData} />
    );
    expect(html).toContain("97 / 261");
    expect(html).toContain("482 / 1,687");
    expect(html).toContain("51.419 / 261");
    expect(html).toContain("Stop-before-overflow rule");
  });

  it("renders complete 10-fold rule detail and observed fold counts in AssociationRulesView", () => {
    const rulesData: RulesResponse = {
      collection_id: "dev-v1",
      evidence_scope: "development_only",
      shortlist: [
        {
          dataset_id: "kc1",
          shortlist_rank: 1,
          pattern_id: "ev(g)=HIGH & loc=HIGH => defects=1",
          details: {},
        },
      ],
      stability: [
        {
          collection_id: "dev-v1",
          run_id: "phase06-dev",
          dataset_id: "kc1",
          pattern_id: "ev(g)=HIGH & loc=HIGH => defects=1",
          antecedent_size: 2,
          training_fold_count: 10,
          evaluable_val_folds: 10,
          non_redundant_folds: 10,
          median_val_confidence: 0.4107,
          median_val_lift: 2.5,
          sum_val_matches: 216,
          sum_val_pos_matches: 81,
          pooled_val_confidence: 81 / 216,
        },
      ],
      itemset_parity: [],
      runtime_summary: [],
      fold_evaluations_total: 10,
      fold_evaluations_limit: 10,
      fold_evaluations_offset: 0,
      fold_evaluations: Array.from({ length: 10 }, (_, fold) => ({
        collection_id: "dev-v1",
        run_id: "phase06-dev",
        dataset_id: "kc1",
        fold,
        pattern_id: "ev(g)=HIGH & loc=HIGH => defects=1",
        exact_rule_id: `ev(g):HIGH(1.0,+inf) & loc:HIGH(18.0,+inf) #${fold}`,
        antecedent_size: 2,
        is_redundant: false,
        train_n: 1517,
        train_positives: 234,
        train_count_x: 200,
        train_count_x_pos: 75,
        train_coverage: 0.13,
        train_support: 0.049,
        train_confidence: 0.375,
        train_lift: 2.4,
        train_conf_gain: 0.22,
        train_covered_groups: 190,
        train_largest_group_frac: 0.025,
        val_n: 170,
        val_positives: 27,
        val_count_x: fold === 0 ? 13 : 22,
        val_count_x_pos: fold === 0 ? 6 : 8,
        val_coverage: 0.1,
        val_support: 0.04,
        val_confidence: 0.4,
        val_lift: 2.5,
        val_conf_gain: 0.24,
        val_covered_groups: 15,
        val_largest_group_frac: 0.05,
        val_undefined_reason: null,
      })),
    };
    const html = renderToStaticMarkup(
      <AssociationRulesView collectionId="dev-v1" datasetId="kc1" data={rulesData} />
    );
    expect(html).toContain("Observed 10 / 10 folds");
    expect(html).toContain("81 / 216");
    expect(html).toContain("37.50%");
    expect(html).toContain("41.07%");
    expect(html).toContain("Show Cut Points (exact_rule_id)");
  });

  it("renders unavailable audit cells without converting null to zero and handles absent clustering/SHAP", () => {
    const prov: ProvenanceResponse = {
      collection_id: "dev-v1",
      evidence_scope: "development_only",
      holdout_excluded: true,
      has_clustering: false,
      component_runs: [],
      datasets: [
        {
          dataset_id: "kc1",
          dataset_name: "KC1",
          openml_id: 1067,
          dataset_version: 1,
          raw_sha256: "abc",
          raw_row_count: 2109,
          valid_row_count: 2109,
          dev_row_count: 1687,
          dev_positive_count: 261,
          dev_group_count: 955,
          holdout_locked_row_count: 422,
          partition_manifest_git_sha256: null,
          partition_manifest_disk_sha256: "def",
          protocol_sha256: "ghi",
          audit_missing_cells: null,
          audit_repeated_group_rows: 1094,
          audit_conflicting_groups: null,
          audit_availability_reason: "Audit summary intentionally omitted in test fixture",
        },
      ],
      protocols: [],
      artifact_digests: [],
    };
    const provHtml = renderToStaticMarkup(
      <DataQualityView collectionId="dev-v1" datasetId="kc1" provenance={prov} />
    );
    expect(provHtml).toContain("Unavailable");
    expect(provHtml).toContain("1,094");
    expect(provHtml).toContain("Audit summary intentionally omitted in test fixture");

    const absentClusters: ClustersResponse = {
      collection_id: "dev-v1",
      evidence_scope: "development_only",
      available: false,
      reason: "Phase 08 clustering omitted in this collection",
      kmeans_by_k: [],
      kmeans_per_fit: [],
      dbscan_grid: [],
      profiles: [],
      pca_total: 0,
      pca_coords: [],
      membership_total: 0,
      memberships: [],
    };
    const qc = new QueryClient();
    const clustHtml = renderToStaticMarkup(
      <QueryClientProvider client={qc}>
        <ClusteringView collectionId="dev-v1" datasetId="kc1" data={absentClusters} />
      </QueryClientProvider>
    );
    expect(clustHtml).toContain("Exploratory Clustering Unavailable");
    expect(clustHtml).toContain("Phase 08 clustering omitted in this collection");

    const partialShap: ExplanationsResponse = {
      collection_id: "dev-v1",
      evidence_scope: "development_only",
      non_causal_note: "Non-causal credit",
      global_importance: [],
      fold_importance: [],
      local_examples: [],
    };
    const shapHtml = renderToStaticMarkup(
      <ExplanationsView collectionId="dev-v1" datasetId="kc1" data={partialShap} />
    );
    expect(shapHtml).toContain("Unavailable for KC1 in this collection.");
  });

  it("validates getFinalSummary dataset match and renders FinalTestView", async () => {
    const mockFinalPayload: FinalTestSummaryResponse = {
      schema_version: "final-test-warehouse-v1.0",
      evidence_scope: "final_holdout",
      dataset_id: "kc1",
      run_meta: {
        run_id: "phase11-final-v1",
        schema_version: "final-test-warehouse-v1.0",
        status: "completed",
        evidence_scope: "final_holdout",
        freeze_sha256: "fb96f0e0",
        freeze_git_commit: "192853d5",
        manifest_sha256: "abc123",
        created_at_utc: "2026-12-24T00:00:00Z",
      },
      models: [
        {
          run_id: "phase11-final-v1",
          dataset_id: "kc1",
          model_id: "M5_RandomForest",
          display_name: "Random Forest",
          score_type: "predict_proba",
          is_selected_model: true,
          n_samples: 422,
          positive_count: 65,
          negative_count: 357,
          positive_prevalence: 65 / 422,
          tp: 23,
          fp: 18,
          tn: 339,
          fn: 42,
          average_precision: 0.471181,
          roc_auc: 0.8351,
          accuracy: 0.8578,
          balanced_accuracy: 0.6517,
          precision: 0.560976,
          recall: 0.353846,
          f1: 0.433962,
          mcc: 0.369819,
          fit_time_s: 0.12,
          pred_time_s: 0.01,
        },
      ],
      rules: [
        {
          run_id: "phase11-final-v1",
          dataset_id: "kc1",
          shortlist_rank: 1,
          pattern_id: "ev(g)=HIGH & loc=HIGH => defects=1",
          exact_rule_id: "exact#1",
          status: "evaluated",
          status_reason: "ok",
          dev_count_x: 216,
          dev_count_x_pos: 81,
          dev_confidence: 0.375,
          dev_lift: 2.42,
          test_n: 422,
          test_positives: 65,
          test_count_x: 45,
          test_count_x_pos: 15,
          test_coverage: 45 / 422,
          test_support: 15 / 422,
          test_confidence: 15 / 45,
          test_lift: 2.1641,
          test_largest_group_frac: 0.0889,
          test_undefined_reason: "",
        },
      ],
      effort_summaries: [
        {
          run_id: "phase11-final-v1",
          dataset_id: "kc1",
          policy: "rf_score_per_loc",
          eligible_modules: 422,
          excluded_nonpositive_loc: 0,
          eligible_loc: 1000,
          budget_loc: 200,
          eligible_defective_modules: 65,
          modules_reviewed: 101,
          spent_loc: 198,
          found_defective_modules: 28,
          recall_at_20pct_loc: 28 / 65,
        },
      ],
      effort_curves: [
        {
          run_id: "phase11-final-v1",
          dataset_id: "kc1",
          policy: "rf_score_per_loc",
          loc_fraction: 0.2,
          recall: 28 / 65,
        },
      ],
      bootstrap: [
        {
          run_id: "phase11-final-v1",
          dataset_id: "kc1",
          metric_name: "selected_minus_dummy_ap",
          point_estimate: 0.317153,
          ci_low_95: 0.1849,
          ci_high_95: 0.455,
          attempted_draws: 1000,
          valid_draws: 1000,
          invalid_reasons: "",
        },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(mockFinalPayload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    const fetched = await researchApi.getFinalSummary("kc1");
    expect(fetched.dataset_id).toBe("kc1");

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ ...mockFinalPayload, dataset_id: "jm1" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    await expect(researchApi.getFinalSummary("kc1")).rejects.toThrow(/dataset/i);

    const finalHtml = renderToStaticMarkup(
      <FinalTestView datasetId="kc1" data={mockFinalPayload} />
    );
    expect(finalHtml).toContain("Phase 11 Final Hold-Out Evaluation");
    expect(finalHtml).toContain("Designated final-holdout evaluation");
    expect(finalHtml).toContain("Random Forest");
    expect(finalHtml).toContain("0.4712");
    expect(finalHtml).toContain("43.08%");
    expect(finalHtml).toContain("15 / 45");

    const noSelectedHtml = renderToStaticMarkup(
      <FinalTestView
        datasetId="kc1"
        data={{
          ...mockFinalPayload,
          models: mockFinalPayload.models.map((m) => ({ ...m, is_selected_model: false })),
        }}
      />
    );
    expect(noSelectedHtml).toContain("Unavailable (no selected model flagged)");

    const multiSelectedHtml = renderToStaticMarkup(
      <FinalTestView
        datasetId="kc1"
        data={{
          ...mockFinalPayload,
          models: [
            mockFinalPayload.models[0],
            { ...mockFinalPayload.models[0], model_id: "M6_AdaBoost", display_name: "AdaBoost", is_selected_model: true },
          ],
        }}
      />
    );
    expect(multiSelectedHtml).toContain("Ambiguous (2 models flagged)");
  });
});
