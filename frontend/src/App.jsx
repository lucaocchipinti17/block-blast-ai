import { useEffect } from 'react';
import { BrowserRouter as Router, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { AuthProvider, useAuth } from '@/lib/AuthContext';
import PageNotFound from '@/lib/PageNotFound';
import Landing from '@/pages/Landing';
import Login from '@/pages/Login';
import DashboardOverview from '@/pages/DashboardOverview';
import DashboardLicenses from '@/pages/DashboardLicenses';
import DashboardPurchase from '@/pages/DashboardPurchase';
import DashboardDownload from '@/pages/DashboardDownload';
import DashboardLayout from '@/components/dashboard/DashboardLayout';
import Admin from '@/pages/Admin';
import { trackEvent } from '@/lib/backendApi';

const FullScreenLoader = () => (
  <div className="fixed inset-0 flex items-center justify-center bg-obsidian">
    <div className="text-center">
      <div className="w-8 h-8 border-2 border-signal/30 border-t-signal rounded-full animate-spin mx-auto mb-4" />
      <p className="text-xs text-muted-foreground tracking-[0.2em] font-mono">INITIALIZING SYSTEM...</p>
    </div>
  </div>
);

const ProtectedRoute = ({ children }) => {
  const { isAuthenticated, isLoadingAuth } = useAuth();

  if (isLoadingAuth) {
    return <FullScreenLoader />;
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }

  return children;
};

const PublicOnlyRoute = ({ children }) => {
  const { isAuthenticated, isLoadingAuth } = useAuth();

  if (isLoadingAuth) {
    return <FullScreenLoader />;
  }

  if (isAuthenticated) {
    return <Navigate to="/dashboard" replace />;
  }

  return children;
};

const AppRoutes = () => (
  <Routes>
    <Route path="/" element={<Landing />} />
    <Route
      path="/login"
      element={(
        <PublicOnlyRoute>
          <Login />
        </PublicOnlyRoute>
      )}
    />
    <Route
      path="/dashboard"
      element={(
        <ProtectedRoute>
          <DashboardLayout />
        </ProtectedRoute>
      )}
    >
      <Route index element={<DashboardOverview />} />
      <Route path="licenses" element={<DashboardLicenses />} />
      <Route path="purchase" element={<DashboardPurchase />} />
      <Route path="download" element={<DashboardDownload />} />
    </Route>
    <Route
      path="/admin"
      element={(
        <ProtectedRoute>
          <Admin />
        </ProtectedRoute>
      )}
    />
    <Route path="*" element={<PageNotFound />} />
  </Routes>
);

const PageViewTracker = () => {
  const location = useLocation();

  useEffect(() => {
    trackEvent('page_view', { pathname: location.pathname }).catch(() => undefined);
  }, [location.pathname]);

  return null;
};

export default function App() {
  return (
    <AuthProvider>
      <Router>
        <PageViewTracker />
        <AppRoutes />
      </Router>
    </AuthProvider>
  );
}
