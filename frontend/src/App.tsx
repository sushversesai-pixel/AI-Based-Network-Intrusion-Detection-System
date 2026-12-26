import { Component, type ErrorInfo, type ReactNode } from "react";
import { BrowserRouter, Link, Route, Routes, useParams } from "react-router-dom";
import { Compass, Home, RefreshCw } from "lucide-react";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { EventsProvider } from "./context/EventsContext";
import { ThemeProvider } from "./context/ThemeContext";
import { ToastProvider } from "./context/ToastContext";
import { Layout } from "./components/Layout";
import { FlowInspectorPage } from "./components/FlowInspector";
import { AuthPage } from "./pages/AuthPage";
import { OverviewPage } from "./pages/OverviewPage";
import { TrafficPage } from "./pages/TrafficPage";
import { AlertsPage } from "./pages/AlertsPage";
import { AlertDetailPage } from "./pages/AlertDetailPage";
import { IncidentsPage } from "./pages/IncidentsPage";
import { IncidentDetailPage } from "./pages/IncidentDetailPage";
import { TopologyPage } from "./pages/TopologyPage";
import { SimulationPage } from "./pages/SimulationPage";
import { ModelsPage } from "./pages/ModelsPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { ReportsPage } from "./pages/ReportsPage";
import { LogsPage } from "./pages/LogsPage";
import { SettingsPage } from "./pages/SettingsPage";

function FlowInspectorRoute() {
  const { flowId } = useParams<{ flowId: string }>();
  if (!flowId) return <NotFoundPage />;
  // Remount when the flow id changes so drawer/fetch state never leaks between flows.
  return <FlowInspectorPage key={flowId} flowId={flowId} />;
}

function NotFoundPage() {
  return (
    <div className="mx-auto flex max-w-lg flex-col items-center justify-center rounded-xl border border-line bg-panel px-6 py-14 text-center">
      <div className="grid h-12 w-12 place-items-center rounded-xl border border-line bg-raised text-accent">
        <Compass size={22} />
      </div>
      <h1 className="mt-4 text-lg font-semibold text-ink">Page not found</h1>
      <p className="mt-1.5 text-sm leading-relaxed text-muted">
        The page you were looking for does not exist in NIDS Sentinel. Check the address, or return to the Overview dashboard.
      </p>
      <Link to="/" className="btn btn-primary mt-5">
        <Home size={15} /> Back to Overview
      </Link>
    </div>
  );
}

class AppErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // Surface rendering errors in the browser console for local debugging.
    console.error("NIDS Sentinel UI error:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-app p-6 text-ink">
          <div className="panel w-full max-w-lg p-6">
            <h1 className="text-lg font-semibold text-ink">Something went wrong in the interface</h1>
            <p className="mt-2 text-sm leading-relaxed text-muted">
              An unexpected rendering error occurred. Your data is not affected — detection runs on the backend. Reload the page to continue; if the problem persists, check the browser console and the backend logs.
            </p>
            <pre className="mono mt-3 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-line bg-panel2 p-3 text-[11px] text-rose-600 dark:text-rose-300">
              {this.state.error.message}
            </pre>
            <button type="button" className="btn btn-primary mt-4" onClick={() => window.location.reload()}>
              <RefreshCw size={14} /> Reload application
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function AuthenticatedApp() {
  return (
    <EventsProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/traffic" element={<TrafficPage />} />
          <Route path="/flows/:flowId" element={<FlowInspectorRoute />} />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route path="/alerts/:alertId" element={<AlertDetailPage />} />
          <Route path="/incidents" element={<IncidentsPage />} />
          <Route path="/incidents/:incidentId" element={<IncidentDetailPage />} />
          <Route path="/topology" element={<TopologyPage />} />
          <Route path="/simulation" element={<SimulationPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="/logs" element={<LogsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </EventsProvider>
  );
}

function AppRoutes() {
  const { status } = useAuth();
  if (status !== "authed") return <AuthPage />;
  return <AuthenticatedApp />;
}

export default function App() {
  return (
    <ThemeProvider>
      <ToastProvider>
        <AuthProvider>
          <BrowserRouter>
            <AppErrorBoundary>
              <AppRoutes />
            </AppErrorBoundary>
          </BrowserRouter>
        </AuthProvider>
      </ToastProvider>
    </ThemeProvider>
  );
}
