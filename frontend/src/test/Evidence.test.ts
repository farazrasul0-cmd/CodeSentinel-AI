import { expect, it } from "vitest";
import { displayScore, evidenceLabel } from "../shared/evidence";

it("keeps one decimal for stored scores, including zero", () => {
  expect([52.5, 51.7, 0].map(displayScore)).toEqual(["52.5", "51.7", "0.0"]);
});

it("identifies the file model and the heuristic score separately", () => {
  const model = { evidence_type: "synthetic_demo", version: "rf-v1" };
  const label = evidenceLabel({ id: "live", summary_metadata: { model } });
  expect(label).toContain("Synthetic demonstration");
  expect(label).toContain("rf-v1");
  expect(label).toContain("Heuristic estimate");
});

it("marks unknown and preset reports explicitly", () => {
  expect(evidenceLabel({ id: "old", summary_metadata: {} })).toBe("Unverified legacy result");
  expect(evidenceLabel({ id: "demo-report-test", summary_metadata: {} })).toContain("Illustrative preset");
});
