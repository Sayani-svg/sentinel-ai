import { SourceTag } from '../common/SourceTag';
import { formatNumber } from '../../utils/format';

interface ThreatCardProps {
  flows: number;
  benign: number;
  attacks: number;
  hasRecords: boolean;
}

export function ThreatCards({ flows, benign, attacks, hasRecords }: ThreatCardProps) {
  const value = (number: number) => (hasRecords ? formatNumber(number) : '—');
  return (
    <div>
      <div className="section-heading">
        <div>
          <h2>Recorded runs in this browser</h2>
          <p>Counts come only from real /api/v1/predict responses stored locally.</p>
        </div>
        <SourceTag tone="actual">Actual API responses</SourceTag>
      </div>
      <div className="metric-grid">
        <div className="metric-card">
          <span className="metric-label">Flows analysed</span>
          <strong className="metric-value">{value(flows)}</strong>
          <span className="metric-hint">Sum of records_analysed</span>
        </div>
        <div className="metric-card metric-card--positive">
          <span className="metric-label">Benign classifications</span>
          <strong className="metric-value">{value(benign)}</strong>
          <span className="metric-hint">Predicted class = Benign</span>
        </div>
        <div className="metric-card metric-card--danger">
          <span className="metric-label">Non-benign classifications</span>
          <strong className="metric-value">{value(attacks)}</strong>
          <span className="metric-hint">All other predicted classes</span>
        </div>
      </div>
      {!hasRecords ? (
        <p className="inline-note">
          No dashboard history endpoint is available yet, so no global totals are shown. Run a
          detection to create a locally recorded entry.
        </p>
      ) : null}
    </div>
  );
}
