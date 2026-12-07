import {
  createElement,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { getAccessToken } from '../services/api';
import {
  fetchCurrentUser,
  login as loginRequest,
  logout as logoutRequest,
  register as registerRequest,
} from '../services/authService';
import type { User } from '../types';

type AuthStatus = 'loading' | 'authenticated' | 'unauthenticated';

interface AuthContextValue {
  user: User | null;
  status: AuthStatus;
  canDetect: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (name: string, email: string, password: string) => Promise<void>;
  logout: () => void;
  refresh: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [status, setStatus] = useState<AuthStatus>(() =>
    getAccessToken() ? 'loading' : 'unauthenticated',
  );

  const refresh = useCallback(async () => {
    const current = await fetchCurrentUser();
    setUser(current);
    setStatus('authenticated');
  }, []);

  useEffect(() => {
    if (!getAccessToken()) {
      setStatus('unauthenticated');
      return;
    }
    let active = true;
    refresh()
      .catch(() => {
        if (!active) {
          return;
        }
        logoutRequest();
        setUser(null);
        setStatus('unauthenticated');
      });
    return () => {
      active = false;
    };
  }, [refresh]);

  const login = useCallback(
    async (email: string, password: string) => {
      await loginRequest(email, password);
      await refresh();
    },
    [refresh],
  );

  const register = useCallback(async (name: string, email: string, password: string) => {
    await registerRequest(name, email, password);
  }, []);

  const logout = useCallback(() => {
    logoutRequest();
    setUser(null);
    setStatus('unauthenticated');
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      status,
      canDetect: user?.role === 'Analyst' || user?.role === 'Admin',
      login,
      register,
      logout,
      refresh,
    }),
    [user, status, login, register, logout, refresh],
  );

  return createElement(AuthContext.Provider, { value }, children);
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return context;
}
