export interface FeatureDefinition {
  key: 'flow_duration' | 'total_bytes' | 'total_packets' | 'avg_packet_size' | 'packet_rate';
  label: string;
  hint: string;
}

export const FEATURES: FeatureDefinition[] = [
  { key: 'flow_duration', label: 'Flow duration', hint: 'Microseconds' },
  { key: 'total_bytes', label: 'Total bytes', hint: 'Bytes transferred' },
  { key: 'total_packets', label: 'Total packets', hint: 'Packets in the flow' },
  { key: 'avg_packet_size', label: 'Average packet size', hint: 'Bytes per packet' },
  { key: 'packet_rate', label: 'Packet rate', hint: 'Packets per second' },
];

export const NAV_ITEMS = [
  { path: '/', label: 'Overview', description: 'Recorded runs and research reference' },
  { path: '/detection', label: 'Detection', description: 'Classify one flow observation' },
  { path: '/analytics', label: 'Attack analytics', description: 'Distribution and local history' },
  { path: '/performance', label: 'Research performance', description: 'Day 4 validation evidence' },
  { path: '/history', label: 'Detection history', description: 'Locally recorded predictions' },
  { path: '/model', label: 'Model information', description: 'Artifact identity and limits' },
] as const;
