import React, { useEffect, useState } from 'react';
import Layout from './components/Layout';
import OverviewPage    from './pages/OverviewPage';
import WorkloadPage    from './pages/WorkloadPage';
import PowerPage       from './pages/PowerPage';
import TelemetryPage   from './pages/TelemetryPage';
import ForecastingPage from './pages/ForecastingPage';
import ExplorerPage    from './pages/ExplorerPage';
import InsightsPage    from './pages/InsightsPage';
import ReportsPage     from './pages/ReportsPage';
import { apiGet } from './api';

const PAGE_MAP = {
  overview:    OverviewPage,
  workload:    WorkloadPage,
  power:       PowerPage,
  telemetry:   TelemetryPage,
  forecasting: ForecastingPage,
  explorer:    ExplorerPage,
  insights:    InsightsPage,
  reports:     ReportsPage,
};

export default function App() {
  const [page,           setPage]           = useState('overview');
  const [cacheTimestamp, setCacheTimestamp] = useState('');
  const [backendOnline,  setBackendOnline]  = useState(null);

  useEffect(() => {
    apiGet('/api/health')
      .then(d => {
        setCacheTimestamp(d.cache_generated_at || '');
        setBackendOnline(true);
      })
      .catch(() => setBackendOnline(false));
  }, []);

  const PageComponent = PAGE_MAP[page] || PAGE_MAP.overview;

  return (
    <Layout
      activePage={page}
      onNavigate={setPage}
      cacheTimestamp={cacheTimestamp}
      backendOnline={backendOnline}
    >
      <PageComponent onNavigate={setPage} />
    </Layout>
  );
}
