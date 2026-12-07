export type UserRole = 'Viewer' | 'Analyst' | 'Admin';

export interface User {
  id: number;
  name: string;
  email: string;
  role: UserRole;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: 'bearer';
  expires_in: number;
}

export interface LogColumnInfo {
  name: string;
  value_type: string;
  null_count: number;
}

export interface LogPreview {
  file_format: string;
  columns: LogColumnInfo[];
  row_count: number;
  column_count: number;
  truncated: boolean;
  sample_rows: Record<string, string | number | boolean | null>[];
}

export interface UploadResponse {
  id: number;
  filename: string;
  upload_status: 'processing' | 'completed' | 'failed';
  uploaded_by: number;
  created_at: string;
  preview: LogPreview;
}

export type AttackType =
  | 'Benign'
  | 'DoS'
  | 'DDoS'
  | 'PortScan'
  | 'Bot'
  | 'BruteForce'
  | 'WebAttack'
  | 'Infiltration'
  | 'Unknown';

export type Severity = 'Critical' | 'High' | 'Medium' | 'Low';

export interface PredictionResponse {
  id: number;
  upload_id: number;
  attack_type: AttackType;
  confidence: number;
  severity: Severity;
  created_at: string;
  records_analysed: number;
  prediction_source: 'model' | 'rules_fallback';
  model_status: 'loaded' | 'unavailable';
  model_name: string | null;
  model_version: string | null;
  model_artifact: string | null;
  model_sha256: string | null;
  class_probabilities: Record<string, number> | null;
  confidence_caveat: string | null;
  fallback_reason: string | null;
  matched_rules: string[];
}

export interface LocalPrediction extends PredictionResponse {
  recordedAt: string;
}

export interface PerClassMetric {
  class: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
  false_negatives: number;
  false_negative_rate: number;
  roc_auc_ovr: number;
  pr_auc_average_precision: number;
}

export interface ConfusionMatrix {
  class_order: string[];
  row_label: string;
  column_label: string;
  total: number;
  row_totals: number[];
  column_totals: number[];
  matrix: number[][];
}

export interface PermutationFeature {
  feature: string;
  mean_macro_f1_drop: number;
  std_macro_f1_drop: number;
  min_macro_f1_drop: number;
  max_macro_f1_drop: number;
}

export interface ResearchReport {
  evaluation_data: string;
  experiment: string;
  test_partition_used: boolean;
  shap: { status: string; reason: string };
  fit_isolation: Record<string, number | boolean>;
  limitations: string[];
  metrics: {
    accuracy: number;
    evaluation_split: string;
    rows: number;
    macro_f1: number;
    weighted_f1: number;
    per_class: PerClassMetric[];
    confusion_matrix: ConfusionMatrix;
    ranking: {
      all_classes_have_both_outcomes: boolean;
      roc_auc_ovr_macro: number;
      roc_auc_ovr_weighted: number;
      pr_auc_macro: number;
      per_class: Record<string, { baseline_prevalence: number; pr_auc_average_precision: number; roc_auc_ovr: number }>;
    };
    permutation_importance: {
      scoring: string;
      n_repeats: number;
      random_state: number;
      ranking: string[];
      features: PermutationFeature[];
    };
    macro_weighted_gap: {
      analysis: string;
      dominant_class: string;
      dominant_class_support: number;
      rarest_class: string;
      rarest_class_support: number;
      support_ratio_max_over_min: number;
      weighted_minus_macro: number;
      support_shares: Record<string, number>;
    };
  };
  reproducibility: {
    artifact_sha256: string;
    baseline_report_sha256: string;
    created_at: string;
    feature_order: string[];
    model_config: Record<string, string | number>;
    model_name: string;
    seed: number;
    runtime_versions: Record<string, string>;
  };
}

export interface ValidationReport {
  experiment: string;
  model_name: string;
  seed: number;
  validation_rows: number;
  test_partition_used: boolean;
  artifact_metadata: {
    classes: string[];
    class_to_index: Record<string, number>;
    feature_order: string[];
    model_config: Record<string, string | number>;
    model_name: string;
    training_rows: number;
    version: string;
  };
  training_metadata: {
    rows_trained: number;
    trained_at: string;
    class_counts: Record<string, number>;
    dataset_complete: boolean;
    incomplete_reasons: string[];
    versions: Record<string, string>;
  };
  split_report: {
    row_counts: Record<string, number>;
    proportions: Record<string, number>;
    class_counts: Record<string, Record<string, number>>;
  };
  validation_metrics: {
    accuracy: number;
    macro_f1: number;
    weighted_f1: number;
    total_rows: number;
  };
}
