// Vendored snapshots of the ML research outputs. They live inside the frontend
// so a Vercel deployment whose project root is "frontend" can build without
// reading files from the parent repository. Refresh them from the canonical
// ml/outputs reports with `npm run sync:research-data`.
import researchJson from './rf_day4_research_report.json';
import validationJson from './rf_baseline_validation_report.json';
import type { ResearchReport, ValidationReport } from '../types';

export const researchReport = researchJson as unknown as ResearchReport;
export const validationReport = validationJson as unknown as ValidationReport;

export const researchSources = [
  { label: 'Day 4 research report', file: 'rf_day4_research_report.json' },
  { label: 'Baseline validation report', file: 'rf_baseline_validation_report.json' },
];

export const researchArtifactSha256 = researchReport.reproducibility.artifact_sha256;
