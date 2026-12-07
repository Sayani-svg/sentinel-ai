import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../services/api', () => ({
  api: {
    uploadLog: vi.fn(),
    predict: vi.fn(),
  },
}));

vi.mock('../data/localHistory', () => ({
  appendLocalPrediction: vi.fn((prediction) => ({ ...prediction, recordedAt: '2026-01-01T00:00:00Z' })),
}));

import { api } from '../services/api';
import { appendLocalPrediction } from '../data/localHistory';
import {
  EMPTY_FEATURES,
  featureValuesToCsv,
  runDetection,
  validateFeatureValues,
  type FeatureValues,
} from '../services/detectionService';

const valid: FeatureValues = {
  flow_duration: '100',
  total_bytes: '2000',
  total_packets: '10',
  avg_packet_size: '200',
  packet_rate: '5.5',
};

describe('detection workflow', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('writes the five features in trained model order', () => {
    expect(featureValuesToCsv(valid)).toBe(
      'flow_duration,total_bytes,total_packets,avg_packet_size,packet_rate\n100,2000,10,200,5.5\n',
    );
  });

  it('rejects non-finite and negative feature values before any request', () => {
    const errors = validateFeatureValues({ ...EMPTY_FEATURES, total_bytes: 'NaN', packet_rate: '-1' });
    expect(errors.total_bytes).toBe('Enter a finite number');
    expect(errors.packet_rate).toBe('Must be zero or greater');
    expect(errors.flow_duration).toBe('Required');
  });

  it('uploads the generated CSV, predicts with the returned id, and records the real response', async () => {
    const upload = { id: 42, upload_status: 'completed' } as never;
    const prediction = { id: 9, attack_type: 'Benign' } as never;
    vi.mocked(api.uploadLog).mockResolvedValue(upload);
    vi.mocked(api.predict).mockResolvedValue(prediction);

    const result = await runDetection(valid);

    expect(api.uploadLog).toHaveBeenCalledTimes(1);
    expect(api.predict).toHaveBeenCalledWith(42);
    expect(appendLocalPrediction).toHaveBeenCalledWith(prediction);
    expect(result).toEqual({ upload, prediction });
  });
});
