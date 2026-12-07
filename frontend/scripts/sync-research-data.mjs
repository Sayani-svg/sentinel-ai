#!/usr/bin/env node
// Copies the canonical ML research reports into the frontend data directory.
//
// The committed copies keep Vercel builds working when the project root is set
// to "frontend", which cannot read files from the parent repository. Run this
// script after regenerating the reports so the snapshots stay in sync.

import { existsSync } from 'node:fs';
import { copyFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = dirname(fileURLToPath(import.meta.url));
const frontendDir = resolve(scriptDir, '..');
const sourceDir = resolve(frontendDir, '..', 'ml', 'outputs');
const targetDir = resolve(frontendDir, 'src', 'data');

const reports = ['rf_day4_research_report.json', 'rf_baseline_validation_report.json'];

if (!existsSync(sourceDir)) {
  console.warn(`Source directory not found: ${sourceDir}. Keeping committed snapshots.`);
  process.exit(0);
}

await mkdir(targetDir, { recursive: true });
for (const report of reports) {
  const source = resolve(sourceDir, report);
  if (!existsSync(source)) {
    console.warn(`Missing source report: ${source}. Skipping.`);
    continue;
  }
  await copyFile(source, resolve(targetDir, report));
  console.log(`Synced ${report}`);
}
