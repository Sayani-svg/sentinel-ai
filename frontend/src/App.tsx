import { Navigate, Route, Routes } from 'react-router-dom';
import { MainLayout } from './components/layout/MainLayout';
import { ProtectedRoute } from './components/common/ProtectedRoute';
import { Analytics } from './pages/Analytics';
import { Detection } from './pages/Detection';
import { DetectionHistory } from './pages/DetectionHistory';
import { Login } from './pages/Login';
import { ModelInformation } from './pages/ModelInformation';
import { Overview } from './pages/Overview';
import { ResearchPerformance } from './pages/ResearchPerformance';

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        element={
          <ProtectedRoute>
            <MainLayout />
          </ProtectedRoute>
        }
      >
        <Route path="/" element={<Overview />} />
        <Route path="/detection" element={<Detection />} />
        <Route path="/analytics" element={<Analytics />} />
        <Route path="/performance" element={<ResearchPerformance />} />
        <Route path="/history" element={<DetectionHistory />} />
        <Route path="/model" element={<ModelInformation />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
