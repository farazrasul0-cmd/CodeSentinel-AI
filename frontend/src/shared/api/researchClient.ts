import {
  ClassificationCurvesResponse,
  ClustersResponse,
  CollectionsListResponse,
  EffortResponse,
  ExplanationsResponse,
  ModelComparisonResponse,
  ModelFoldsResponse,
  OofPredictionsResponse,
  ProvenanceResponse,
  RulesResponse,
} from "../types/research";

export const EXPECTED_WAREHOUSE_SCHEMA_VERSION = "research-warehouse-v1.1";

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

function assertFiniteNumber(value: unknown, fieldName: string): void {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ResearchApiError(
      "VALIDATION_ERROR",
      `Expected finite number for '${fieldName}', got '${String(value)}'`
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
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "provenance");
    if (data.holdout_excluded !== true) {
      throw new ResearchApiError("VALIDATION_ERROR", "Provenance must have holdout_excluded=true");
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
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "effort");
    for (const row of data.summaries) {
      assertFiniteNumber(row.pooled_recall_at_20pct_loc, "pooled_recall_at_20pct_loc");
      assertFiniteNumber(row.pooled_found_defective, "pooled_found_defective");
      assertFiniteNumber(row.pooled_eligible_defective, "pooled_eligible_defective");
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
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "models/comparison");
    for (const s of data.summaries) {
      assertFiniteNumber(s.average_precision_mean, "average_precision_mean");
      assertFiniteNumber(s.pooled_recall, "pooled_recall");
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
    const params = new URLSearchParams({
      dataset_id: datasetId,
      protocol_id: protocolId,
      model_id: modelId,
      limit: String(limit),
      offset: String(offset),
    });
    const data = await fetchResearchJson<ModelFoldsResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/folds?${params.toString()}`,
      signal
    );
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "models/folds");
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
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "models/curves");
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
    const params = new URLSearchParams({
      dataset_id: datasetId,
      protocol_id: protocolId,
      model_id: modelId,
      fold: String(fold),
      limit: String(safeLimit),
      offset: String(offset),
    });
    const data = await fetchResearchJson<OofPredictionsResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/models/oof?${params.toString()}`,
      signal
    );
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "models/oof");
    return data;
  },

  async getRules(
    collectionId: string,
    datasetId: string,
    fold?: number,
    limit = 100,
    offset = 0,
    signal?: AbortSignal
  ): Promise<RulesResponse> {
    const params = new URLSearchParams({
      dataset_id: datasetId,
      limit: String(Math.min(Math.max(1, limit), 500)),
      offset: String(Math.max(0, offset)),
    });
    if (fold !== undefined) {
      params.set("fold", String(fold));
    }
    const data = await fetchResearchJson<RulesResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/rules?${params.toString()}`,
      signal
    );
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "rules");
    return data;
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
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "explanations");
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
    const params = new URLSearchParams({
      dataset_id: datasetId,
      include_pca: String(Boolean(options.includePca)),
      include_memberships: String(Boolean(options.includeMemberships)),
      limit: String(Math.min(Math.max(1, options.limit ?? 200), 500)),
      offset: String(Math.max(0, options.offset ?? 0)),
    });
    const data = await fetchResearchJson<ClustersResponse>(
      `${BASE}/collections/${encodeURIComponent(collectionId)}/clusters?${params.toString()}`,
      signal
    );
    assertDevelopmentScope(data as unknown as Record<string, unknown>, "clusters");
    return data;
  },
};
