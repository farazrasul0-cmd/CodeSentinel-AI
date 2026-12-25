import {
  ClassificationCurvesResponse,
  ClustersResponse,
  CollectionsListResponse,
  EffortResponse,
  ExplanationsResponse,
  FinalTestSummaryResponse,
  ModelComparisonResponse,
  ModelFoldsResponse,
  OofPredictionsResponse,
  ProvenanceResponse,
  RuleFoldEvaluationRow,
  RulesResponse,
} from "../types/research";

export const EXPECTED_WAREHOUSE_SCHEMA_VERSION = "research-warehouse-v1.1";
export const EXPECTED_FINAL_SCHEMA_VERSION = "final-test-warehouse-v1.0";

export type ResearchErrorCode =
  | "WAREHOUSE_UNAVAILABLE"
  | "NOT_FOUND"
  | "VALIDATION_ERROR"
  | "HTTP_ERROR"
  | "NETWORK_ERROR";

export class ResearchApiError extends Error {
  readonly code: ResearchErrorCode;
  readonly status?: number;

  constructor(code: ResearchErrorCode, message: string, status?: number) {
    super(message);
    this.name = "ResearchApiError";
    this.code = code;
    this.status = status;
  }
}

function assertDevelopmentScope(payload: Record<string, unknown>, context: string): void {
  if (payload.evidence_scope !== "development_only") {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `${context}: expected evidence_scope='development_only', got '${String(payload.evidence_scope)}'`
    );
  }
}

function assertCollectionMatch(
  payload: Record<string, unknown>,
  expectedCollectionId: string,
  context: string
): void {
  if (payload.collection_id !== expectedCollectionId) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `${context}: expected collection_id='${expectedCollectionId}', got '${String(payload.collection_id)}'`
    );
  }
}

function assertDatasetRowsMatch(
  rows: Array<{ dataset_id?: unknown }>,
  expectedDatasetId: string,
  context: string
): void {
  for (const row of rows) {
    if (row.dataset_id !== expectedDatasetId) {
      throw new ResearchApiError(
        "VALIDATION_ERROR",
        `${context}: expected dataset_id='${expectedDatasetId}', got '${String(row.dataset_id)}'`
      );
    }
  }
}

function assertFiniteNumber(value: unknown, fieldName: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `Expected finite number for '${fieldName}', got '${String(value)}'`
    );
  }
  return value;
}

function assertBoundedNumber(
  value: unknown,
  min: number,
  max: number,
  fieldName: string
): number {
  const num = assertFiniteNumber(value, fieldName);
  if (num < min || num > max) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `Expected '${fieldName}' within [${min}, ${max}], got ${num}`
    );
  }
  return num;
}

function assertPageMeta(
  total: unknown,
  limit: unknown,
  offset: unknown,
  returnedCount: number,
  context: string
): void {
  const t = assertFiniteNumber(total, `${context}.total`);
  const l = assertFiniteNumber(limit, `${context}.limit`);
  const o = assertFiniteNumber(offset, `${context}.offset`);
  if (t < 0 || l < 1 || o < 0) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `${context}: invalid pagination metadata total=${t}, limit=${l}, offset=${o}`
    );
  }
  if (returnedCount > l) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `${context}: returned ${returnedCount} rows exceeding limit=${l}`
    );
  }
  if (returnedCount > 0 && o + returnedCount > t) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `${context}: offset=${o} + count=${returnedCount} exceeds total=${t}`
    );
  }
}

async function fetchResearchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ResearchApiError(
      "NETWORK_ERROR",
      err instanceof Error ? err.message : "Network error reaching research API"
    );
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // keep default HTTP status message
    }
    if (res.status === 503) {
      throw new ResearchApiError("WAREHOUSE_UNAVAILABLE", detail, 503);
    }
    if (res.status === 404) {
      throw new ResearchApiError("NOT_FOUND", detail, 404);
    }
    throw new ResearchApiError("HTTP_ERROR", detail, res.status);
  }

  try {
    return (await res.json()) as T;
  } catch {
    throw new ResearchApiError("VALIDATION_ERROR", "Research API returned invalid JSON");
  }
}

const BASE = "/api/v1/research";

export const researchApi = {
  async listCollections(signal?: AbortSignal): Promise<CollectionsListResponse> {
    const data = await fetchResearchJson<CollectionsListResponse>(`${BASE}/collections`, signal);
    if (data.schema_version !== EXPECTED_WAREHOUSE_SCHEMA_VERSION) {
      throw new ResearchApiError(
        "WAREHOUSE_UNAVAILABLE",
        `Incompatible warehouse schema version '${String(data.schema_version)}'; expected '${EXPECTED_WAREHOUSE_SCHEMA_VERSION}'`
      );
    }
    if (!Array.isArray(data.collections)) {
      throw new ResearchApiError("VALIDATION_ERROR", "Collections payload missing 'collections' array");
    }
    for (const col of data.collections) {
      assertDevelopmentScope(col as unknown as Record<string, unknown>, `collection ${col.collection_id}`);
      if (col.holdout_excluded !== true) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `Collection '${col.collection_id}' must have holdout_excluded=true`
        );
      }
    }
    return data;
  },

  async getProvenance(collectionId: string, signal?: AbortSignal): Promise<ProvenanceResponse> {
    const data = await fetchResearchJson<ProvenanceResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/provenance`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "provenance");
    assertDevelopmentScope(rec, "provenance");
    if (data.holdout_excluded !== true) {
      throw new ResearchApiError("VALIDATION_ERROR", "Provenance must have holdout_excluded=true");
    }
    for (const ds of data.datasets) {
      assertFiniteNumber(ds.dev_row_count, "dev_row_count");
      assertFiniteNumber(ds.dev_positive_count, "dev_positive_count");
      if (ds.dev_positive_count < 0 || ds.dev_positive_count > ds.dev_row_count) {
        throw new ResearchApiError("VALIDATION_ERROR", `Invalid dev_positive_count for ${ds.dataset_id}`);
      }
    }
    return data;
  },

  async getEffort(
    collectionId: string,
    datasetId: string,
    signal?: AbortSignal
  ): Promise<EffortResponse> {
    const params = new URLSearchParams({ dataset_id: datasetId });
    const data = await fetchResearchJson<EffortResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/effort?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "effort");
    assertDevelopmentScope(rec, "effort");
    assertDatasetRowsMatch(data.summaries, datasetId, "effort.summaries");
    assertDatasetRowsMatch(data.fold_results, datasetId, "effort.fold_results");
    assertDatasetRowsMatch(data.curves, datasetId, "effort.curves");
    assertDatasetRowsMatch(data.random_fold_details, datasetId, "effort.random_fold_details");
    for (const row of data.summaries) {
      assertBoundedNumber(row.pooled_recall_at_20pct_loc, 0, 1, "pooled_recall_at_20pct_loc");
      assertBoundedNumber(row.fold_recall_mean, 0, 1, "fold_recall_mean");
      assertFiniteNumber(row.fold_recall_std, "fold_recall_std");
      assertFiniteNumber(row.pooled_found_defective, "pooled_found_defective");
      assertFiniteNumber(row.pooled_eligible_defective, "pooled_eligible_defective");
      if (row.pooled_found_defective < 0 || row.pooled_found_defective > row.pooled_eligible_defective + 1e-6) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `effort.summaries: pooled_found_defective (${row.pooled_found_defective}) exceeds eligible (${row.pooled_eligible_defective})`
        );
      }
    }
    return data;
  },

  async getModelComparison(
    collectionId: string,
    datasetId: string,
    protocolId: string,
    signal?: AbortSignal
  ): Promise<ModelComparisonResponse> {
    const params = new URLSearchParams({ dataset_id: datasetId, protocol_id: protocolId });
    const data = await fetchResearchJson<ModelComparisonResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/comparison?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "models/comparison");
    assertDevelopmentScope(rec, "models/comparison");
    assertDatasetRowsMatch(data.summaries, datasetId, "models/comparison.summaries");
    for (const s of data.summaries) {
      if (s.protocol_id !== protocolId) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `models/comparison: expected protocol_id='${protocolId}', got '${s.protocol_id}'`
        );
      }
      assertBoundedNumber(s.average_precision_mean, 0, 1, "average_precision_mean");
      assertBoundedNumber(s.pooled_recall, 0, 1, "pooled_recall");
      assertBoundedNumber(s.mcc_mean, -1, 1, "mcc_mean");
    }
    return data;
  },

  async getModelFolds(
    collectionId: string,
    datasetId: string,
    protocolId: string,
    modelId: string,
    limit = 100,
    offset = 0,
    signal?: AbortSignal
  ): Promise<ModelFoldsResponse> {
    const safeLimit = Math.min(Math.max(1, limit), 500);
    const safeOffset = Math.max(0, offset);
    const params = new URLSearchParams({
      dataset_id: datasetId,
      protocol_id: protocolId,
      model_id: modelId,
      limit: String(safeLimit),
      offset: String(safeOffset),
    });
    const data = await fetchResearchJson<ModelFoldsResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/folds?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "models/folds");
    assertDevelopmentScope(rec, "models/folds");
    assertPageMeta(data.total, data.limit, data.offset, data.folds.length, "models/folds");
    if (data.limit !== safeLimit || data.offset !== safeOffset) {
      throw new ResearchApiError(
        "VALIDATION_ERROR",
        `models/folds: expected echoed limit=${safeLimit}, offset=${safeOffset}; got limit=${data.limit}, offset=${data.offset}`
      );
    }
    assertDatasetRowsMatch(data.folds, datasetId, "models/folds");
    for (const f of data.folds) {
      if (f.protocol_id !== protocolId || f.model_id !== modelId) {
        throw new ResearchApiError("VALIDATION_ERROR", "models/folds: fold row protocol/model mismatch");
      }
    }
    return data;
  },

  async getModelCurves(
    collectionId: string,
    datasetId: string,
    protocolId: string,
    modelId: string,
    curveType: "pr" | "roc",
    signal?: AbortSignal
  ): Promise<ClassificationCurvesResponse> {
    const params = new URLSearchParams({
      dataset_id: datasetId,
      protocol_id: protocolId,
      model_id: modelId,
      curve_type: curveType,
    });
    const data = await fetchResearchJson<ClassificationCurvesResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/curves?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "models/curves");
    assertDevelopmentScope(rec, "models/curves");
    assertDatasetRowsMatch(data.points, datasetId, "models/curves");
    for (const pt of data.points) {
      if (pt.model_id !== modelId || pt.protocol_id !== protocolId || pt.curve_type !== curveType) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `models/curves: point mismatch (expected ${modelId}/${protocolId}/${curveType}, got ${pt.model_id}/${pt.protocol_id}/${pt.curve_type})`
        );
      }
    }
    return data;
  },

  async getOofPredictions(
    collectionId: string,
    datasetId: string,
    protocolId: string,
    modelId: string,
    fold: number,
    limit = 50,
    offset = 0,
    signal?: AbortSignal
  ): Promise<OofPredictionsResponse> {
    const safeLimit = Math.min(Math.max(1, limit), 500);
    const safeOffset = Math.max(0, offset);
    const params = new URLSearchParams({
      dataset_id: datasetId,
      protocol_id: protocolId,
      model_id: modelId,
      fold: String(fold),
      limit: String(safeLimit),
      offset: String(safeOffset),
    });
    const data = await fetchResearchJson<OofPredictionsResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/oof?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "models/oof");
    assertDevelopmentScope(rec, "models/oof");
    assertPageMeta(data.total, data.limit, data.offset, data.predictions.length, "models/oof");
    if (data.limit !== safeLimit || data.offset !== safeOffset) {
      throw new ResearchApiError(
        "VALIDATION_ERROR",
        `models/oof: expected echoed limit=${safeLimit}, offset=${safeOffset}; got limit=${data.limit}, offset=${data.offset}`
      );
    }
    assertDatasetRowsMatch(data.predictions, datasetId, "models/oof");
    for (const p of data.predictions) {
      if (p.protocol_id !== protocolId || p.model_id !== modelId || p.fold !== fold) {
        throw new ResearchApiError("VALIDATION_ERROR", "models/oof: prediction metadata mismatch");
      }
      assertFiniteNumber(p.positive_score, "positive_score");
    }
    return data;
  },

  async getRules(
    collectionId: string,
    datasetId: string,
    options: { patternId?: string; fold?: number; limit?: number; offset?: number } = {},
    signal?: AbortSignal
  ): Promise<RulesResponse> {
    const safeLimit = Math.min(Math.max(1, options.limit ?? 100), 500);
    const safeOffset = Math.max(0, options.offset ?? 0);
    const params = new URLSearchParams({
      dataset_id: datasetId,
      limit: String(safeLimit),
      offset: String(safeOffset),
    });
    if (options.patternId !== undefined) {
      params.set("pattern_id", options.patternId);
    }
    if (options.fold !== undefined) {
      params.set("fold", String(options.fold));
    }
    const data = await fetchResearchJson<RulesResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/rules?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "rules");
    assertDevelopmentScope(rec, "rules");
    assertPageMeta(
      data.fold_evaluations_total,
      data.fold_evaluations_limit,
      data.fold_evaluations_offset,
      data.fold_evaluations.length,
      "rules.fold_evaluations"
    );
    if (data.fold_evaluations_limit !== safeLimit || data.fold_evaluations_offset !== safeOffset) {
      throw new ResearchApiError(
        "VALIDATION_ERROR",
        `rules: expected echoed limit=${safeLimit}, offset=${safeOffset}; got limit=${data.fold_evaluations_limit}, offset=${data.fold_evaluations_offset}`
      );
    }
    assertDatasetRowsMatch(data.stability, datasetId, "rules.stability");
    assertDatasetRowsMatch(data.shortlist, datasetId, "rules.shortlist");
    assertDatasetRowsMatch(data.itemset_parity, datasetId, "rules.itemset_parity");
    assertDatasetRowsMatch(data.runtime_summary, datasetId, "rules.runtime_summary");
    assertDatasetRowsMatch(data.fold_evaluations, datasetId, "rules.fold_evaluations");
    return data;
  },

  async getAllRulesForDataset(
    collectionId: string,
    datasetId: string,
    signal?: AbortSignal
  ): Promise<RulesResponse> {
    const pageLimit = 500;
    const first = await researchApi.getRules(
      collectionId,
      datasetId,
      { limit: pageLimit, offset: 0 },
      signal
    );
    const expectedTotal = first.fold_evaluations_total;
    const allEvaluations: RuleFoldEvaluationRow[] = [];
    const seenKeys = new Set<string>();

    const appendPage = (page: RulesResponse) => {
      if (page.fold_evaluations_total !== expectedTotal) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `rules: fold_evaluations_total changed across pages (${expectedTotal} vs ${page.fold_evaluations_total})`
        );
      }
      for (const row of page.fold_evaluations) {
        const key = `${row.dataset_id}::${row.fold}::${row.pattern_id}::${row.exact_rule_id}`;
        if (seenKeys.has(key)) {
          throw new ResearchApiError("VALIDATION_ERROR", `rules: duplicate fold evaluation key ${key}`);
        }
        seenKeys.add(key);
        allEvaluations.push({ ...row });
      }
    };

    appendPage(first);
    let offset = first.fold_evaluations.length;
    while (offset < expectedTotal) {
      const next = await researchApi.getRules(
        collectionId,
        datasetId,
        { limit: pageLimit, offset },
        signal
      );
      if (next.fold_evaluations_offset !== offset) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `rules: expected offset=${offset}, got ${next.fold_evaluations_offset}`
        );
      }
      if (next.fold_evaluations.length === 0) {
        throw new ResearchApiError(
          "VALIDATION_ERROR",
          `rules: stalled pagination at offset=${offset} of total=${expectedTotal}`
        );
      }
      appendPage(next);
      offset += next.fold_evaluations.length;
    }

    if (allEvaluations.length !== expectedTotal) {
      throw new ResearchApiError(
        "VALIDATION_ERROR",
        `rules: truncated fold_evaluations (${allEvaluations.length} of ${expectedTotal})`
      );
    }

    return {
      collection_id: first.collection_id,
      evidence_scope: first.evidence_scope,
      shortlist: first.shortlist.map((s) => ({ ...s, details: { ...s.details } })),
      stability: first.stability.map((s) => ({ ...s })),
      itemset_parity: first.itemset_parity.map((p) => ({ ...p })),
      runtime_summary: first.runtime_summary.map((r) => ({ ...r })),
      fold_evaluations_total: expectedTotal,
      fold_evaluations_limit: expectedTotal,
      fold_evaluations_offset: 0,
      fold_evaluations: allEvaluations,
    };
  },

  async getExplanations(
    collectionId: string,
    datasetId: string,
    signal?: AbortSignal
  ): Promise<ExplanationsResponse> {
    const params = new URLSearchParams({ dataset_id: datasetId });
    const data = await fetchResearchJson<ExplanationsResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/explanations?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "explanations");
    assertDevelopmentScope(rec, "explanations");
    assertDatasetRowsMatch(data.global_importance, datasetId, "explanations.global_importance");
    assertDatasetRowsMatch(data.fold_importance, datasetId, "explanations.fold_importance");
    assertDatasetRowsMatch(data.local_examples, datasetId, "explanations.local_examples");
    for (const ex of data.local_examples) {
      assertFiniteNumber(ex.rf_score, "rf_score");
      assertFiniteNumber(ex.base_value, "base_value");
      assertFiniteNumber(ex.shap_sum, "shap_sum");
    }
    return data;
  },

  async getClusters(
    collectionId: string,
    datasetId: string,
    options: {
      includePca?: boolean;
      includeMemberships?: boolean;
      limit?: number;
      offset?: number;
    } = {},
    signal?: AbortSignal
  ): Promise<ClustersResponse> {
    const safeLimit = Math.min(Math.max(1, options.limit ?? 200), 500);
    const safeOffset = Math.max(0, options.offset ?? 0);
    const params = new URLSearchParams({
      dataset_id: datasetId,
      include_pca: String(Boolean(options.includePca)),
      include_memberships: String(Boolean(options.includeMemberships)),
      limit: String(safeLimit),
      offset: String(safeOffset),
    });
    const data = await fetchResearchJson<ClustersResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/clusters?${params.toString()}`,
      signal
    );
    const rec = data as unknown as Record<string, unknown>;
    assertCollectionMatch(rec, collectionId, "clusters");
    assertDevelopmentScope(rec, "clusters");
    if (data.available) {
      assertDatasetRowsMatch(data.kmeans_by_k, datasetId, "clusters.kmeans_by_k");
      assertDatasetRowsMatch(data.dbscan_grid, datasetId, "clusters.dbscan_grid");
      assertDatasetRowsMatch(data.profiles, datasetId, "clusters.profiles");
      assertDatasetRowsMatch(data.pca_coords, datasetId, "clusters.pca_coords");
      assertDatasetRowsMatch(data.memberships, datasetId, "clusters.memberships");
      if (options.includeMemberships) {
        assertPageMeta(
          data.membership_total,
          safeLimit,
          safeOffset,
          data.memberships.length,
          "clusters.memberships"
        );
      }
    }
    return data;
  },

  async getFinalSummary(
    datasetId: string,
    signal?: AbortSignal
  ): Promise<FinalTestSummaryResponse> {
    const params = new URLSearchParams({ dataset_id: datasetId });
    const data = await fetchResearchJson<FinalTestSummaryResponse>(
      `${BASE}/final/summary?${params.toString()}`,
      signal
    );
    if (data.schema_version !== EXPECTED_FINAL_SCHEMA_VERSION) {
      throw new ResearchApiError(
        "WAREHOUSE_UNAVAILABLE",
        `Incompatible final warehouse schema '${String(data.schema_version)}'; expected '${EXPECTED_FINAL_SCHEMA_VERSION}'`
      );
    }
    if (data.evidence_scope !== "final_holdout" || data.run_meta?.status !== "completed") {
      throw new ResearchApiError("VALIDATION_ERROR", "Final test summary must be completed with evidence_scope='final_holdout'");
    }
    if (data.dataset_id !== datasetId) {
      throw new ResearchApiError("VALIDATION_ERROR", `final/summary: expected dataset_id='${datasetId}', got '${data.dataset_id}'`);
    }
    if (!Array.isArray(data.models) || data.models.length === 0 || !Array.isArray(data.effort_summaries) || data.effort_summaries.length === 0) {
      throw new ResearchApiError("VALIDATION_ERROR", "final/summary: missing model or effort summary rows");
    }
    assertDatasetRowsMatch(data.models, datasetId, "final/summary.models");
    assertDatasetRowsMatch(data.rules, datasetId, "final/summary.rules");
    assertDatasetRowsMatch(data.effort_summaries, datasetId, "final/summary.effort_summaries");
    assertDatasetRowsMatch(data.bootstrap, datasetId, "final/summary.bootstrap");
    return data;
  },
};
