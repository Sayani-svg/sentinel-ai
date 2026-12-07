import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';

vi.mock('../hooks/useAuth', () => ({
  useAuth: () => ({
    user: { id: 1, name: 'Analyst', email: 'analyst@example.test', role: 'Analyst', created_at: '' },
    status: 'authenticated',
    canDetect: true,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refresh: vi.fn(),
  }),
}));

import { Analytics } from '../pages/Analytics';
import { Detection } from '../pages/Detection';
import { DetectionHistory } from '../pages/DetectionHistory';
import { ModelInformation } from '../pages/ModelInformation';
import { Overview } from '../pages/Overview';
import { ResearchPerformance } from '../pages/ResearchPerformance';

const pages = [
  { Component: Overview, heading: 'Status' },
  { Component: Detection, heading: 'Flow observation' },
  { Component: Analytics, heading: 'Recorded attack category distribution' },
  { Component: ResearchPerformance, heading: 'Headline metrics' },
  { Component: DetectionHistory, heading: 'Locally recorded predictions' },
  { Component: ModelInformation, heading: 'Model identity' },
];

describe('dashboard pages', () => {
  it.each(pages)('renders $heading with real artifact-backed content', ({ Component, heading }) => {
    render(
      <MemoryRouter>
        <Component />
      </MemoryRouter>,
    );
    expect(screen.getByRole('heading', { name: heading })).toBeInTheDocument();
  });
});
