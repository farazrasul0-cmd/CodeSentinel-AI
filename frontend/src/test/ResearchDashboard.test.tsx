import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../app/App";
import { DataQualityView } from "../features/research/components/DataQualityView";
import { EffortView } from "../features/research/components/EffortView";
import { ExplanationsView } from "../features/research/components/ExplanationsView";
import { ClusteringView } from "../features/research/components/ClusteringView";
import {
  buildResearchCsv,
  buildResearchJson,
  formatCount,
  formatPercent,
  formatRatio,
} from "../features/research/utils/exportUtils";
import { ResearchApiError, researchApi } from "../shared/api/researchClient";
import {
  ClustersResponse,
  EffortResponse,
  ExplanationsResponse,
  ProvenanceResponse,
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
      random_fold_details: [
        {
          collection_id: "dev-v1",
          run_id: "phase07-dev-v2",
          dataset_id: "kc1",
          fold: 0,
          loc_fraction: 0.2,
          n_permutations: 1000,
          eligible_defective_modules: 261,
          perm_found_sum: 51419,
          fold_mean_recall: 0.19701,
          empirical_min_recall: 0.1,
          empirical_max_recall: 0.3,
        },
      ],
    };
    const html = renderToStaticMarkup(
      <EffortView collectionId="dev-v1" datasetId="kc1" data={effortData} />
    );
    expect(html).toContain("97 / 261");
    expect(html).toContain("482 / 1,687");
    expect(html).toContain("51.419 / 261");
    expect(html).toContain("Stop-before-overflow rule");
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
});
