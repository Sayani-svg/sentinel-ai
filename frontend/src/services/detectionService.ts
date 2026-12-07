import { api } from './api';
import { appendLocalPrediction } from '../data/localHistory';
import { FEATURES } from '../utils/constants';
import type { PredictionResponse, UploadResponse } from '../types';

export type FeatureValues = Record<(typeof FEATURES)[number]['key'], string>;

export const EMPTY_FEATURES: FeatureValues = {
  flow_duration: '',
  total_bytes: '',
  total_packets: '',
  avg_packet_size: '',
  packet_rate: '',
};

export function validateFeatureValues(values: FeatureValues): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const feature of FEATURES) {
    const raw = values[feature.key].trim();
    if (!raw) {
      errors[feature.key] = 'Required';
      continue;
    }
    const number = Number(raw);
    if (!Number.isFinite(number)) {
      errors[feature.key] = 'Enter a finite number';
      continue;
    }
    if (number < 0) {
      errors[feature.key] = 'Must be zero or greater';
    }
  }
  return errors;
}

export function featureValuesToCsv(values: FeatureValues): string {
  const header = FEATURES.map((feature) => feature.key).join(',');
  const row = FEATURES.map((feature) => Number(values[feature.key].trim()).toString()).join(',');
  return `${header}\n${row}\n`;
}

export async function runDetection(values: FeatureValues): Promise<{
  upload: UploadResponse;
  prediction: PredictionResponse;
}> {
  const errors = validateFeatureValues(values);
  if (Object.keys(errors).length > 0) {
    throw new Error('Enter valid values for all five model features.');
  }

  const csv = featureValuesToCsv(values);
  const file = new File([csv], 'sentinel-flow.csv', { type: 'text/csv' });
  const upload = await api.uploadLog(file);
  if (upload.upload_status !== 'completed') {
    throw new Error(`Upload ${upload.id} is '${upload.upload_status}' and cannot be classified.`);
  }
  const prediction = await api.predict(upload.id);
  appendLocalPrediction(prediction);
  return { upload, prediction };
}
