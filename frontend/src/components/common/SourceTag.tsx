type Tone = 'actual' | 'research' | 'missing' | 'neutral';

export function SourceTag({ tone, children }: { tone: Tone; children: React.ReactNode }) {
  return <span className={`source-tag source-tag--${tone}`}>{children}</span>;
}
