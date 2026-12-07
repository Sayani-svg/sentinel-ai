import type { PermutationFeature } from '../../types';
import { formatDecimal } from '../../utils/format';

export function PermutationImportance({
  features,
  ranking,
}: {
  features: PermutationFeature[];
  ranking: string[];
}) {
  const ordered = ranking
    .map((name) => features.find((feature) => feature.feature === name))
    .filter((feature): feature is PermutationFeature => Boolean(feature));
  const max = Math.max(...ordered.map((feature) => feature.mean_macro_f1_drop), 0.0001);

  return (
    <div className="importance-chart">
      {ordered.map((feature) => (
        <div className="importance-row" key={feature.feature}>
          <div className="importance-head">
            <code>{feature.feature}</code>
            <span>
              {formatDecimal(feature.mean_macro_f1_drop)} ± {formatDecimal(feature.std_macro_f1_drop, 4)}
            </span>
          </div>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(feature.mean_macro_f1_drop / max) * 100}%` }} />
          </div>
          <small>
            observed range {formatDecimal(feature.min_macro_f1_drop)} – {formatDecimal(feature.max_macro_f1_drop)}
          </small>
        </div>
      ))}
    </div>
  );
}
