import type { LocalPrediction, PredictionResponse } from '../types';

const STORAGE_KEY = 'sentinel-ai.local-predictions';
const MAX_RECORDS = 100;

export function readLocalPredictions(): LocalPrediction[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw) as LocalPrediction[];
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .filter((record) => typeof record?.id === 'number' && typeof record?.attack_type === 'string')
      .sort((a, b) => b.id - a.id);
  } catch {
    return [];
  }
}

export function appendLocalPrediction(prediction: PredictionResponse): LocalPrediction {
  const record: LocalPrediction = { ...prediction, recordedAt: new Date().toISOString() };
  const next = [record, ...readLocalPredictions().filter((item) => item.id !== record.id)].slice(
    0,
    MAX_RECORDS,
  );
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    return record;
  }
  return record;
}

export function clearLocalPredictions(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    return;
  }
}
