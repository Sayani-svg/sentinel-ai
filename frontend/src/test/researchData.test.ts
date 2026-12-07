import { describe, expect, it } from 'vitest';
import { researchReport, validationReport } from '../data/research';

describe('saved research artifacts', () => {
  it('exposes the full saved Day 4 validation evidence', () => {
    expect(researchReport.test_partition_used).toBe(false);
    expect(researchReport.metrics.per_class).toHaveLength(8);
    expect(researchReport.metrics.confusion_matrix.matrix).toHaveLength(8);
    expect(researchReport.metrics.confusion_matrix.matrix.every((row) => row.length === 8)).toBe(true);
    expect(researchReport.reproducibility.feature_order).toEqual([
      'flow_duration',
      'total_bytes',
      'total_packets',
      'avg_packet_size',
      'packet_rate',
    ]);
    expect(Number.isFinite(researchReport.metrics.accuracy)).toBe(true);
    expect(researchReport.metrics.permutation_importance.features).toHaveLength(5);
    expect(validationReport.artifact_metadata.classes).toHaveLength(8);
    expect(validationReport.training_metadata.rows_trained).toBeGreaterThan(0);
  });
});
