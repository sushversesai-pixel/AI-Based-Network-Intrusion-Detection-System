/* eslint-disable react-refresh/only-export-components -- provider and its hook are exported together by design */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { ApiError, api, errorMessage, getToken, onTokenChange, setToken } from "../lib/api";

export interface User {
  id: number;
  username: string;
  email?: string | null;
  full_name?: string | null;
  role: "admin" | "analyst";
  is_active: boolean;
  created_at?: string;
  last_login_at?: string | null;
}

export type AuthStatus = "loading" | "setup" | "login" | "authed" | "offline";

export interface PasswordPolicy {
  min_length: number;
  max_bytes?: number;
  requirements: string[];
}

interface AuthContextValue {
  status: AuthStatus;
  user: User | null;
  backendError: string | null;
  passwordPolicy: PasswordPolicy;
  isAdmin: boolean;
  authenticate: (token: string, user: User) => void;
  logout: () => void;
  refreshUser: () => Promise<void>;
  retry: () => void;
}

const DEFAULT_POLICY: PasswordPolicy = {
  min_length: 10,
  requirements: [
    "At least 10 characters",
    "At least one lowercase letter",
    "At least one uppercase letter",
    "At least one digit",
  ],
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<User | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [passwordPolicy, setPasswordPolicy] = useState<PasswordPolicy>(DEFAULT_POLICY);
  const [tick, setTick] = useState(0);

  const bootstrap = useCallback(async () => {
    setStatus("loading");
    setBackendError(null);
    try {
      const setup = await api<{ setup_required: boolean; password_policy?: PasswordPolicy }>("/auth/setup-status", {
        anonymous: true,
      });
      if (setup.password_policy) setPasswordPolicy(setup.password_policy);
      if (setup.setup_required) {
        setUser(null);
        setStatus("setup");
        return;
      }
      if (!getToken()) {
        setUser(null);
        setStatus("login");
        return;
      }
      try {
        const me = await api<{ user: User; password_policy?: PasswordPolicy }>("/auth/me");
        setUser(me.user);
        if (me.password_policy) setPasswordPolicy(me.password_policy);
        setStatus("authed");
      } catch (err) {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          setToken(null);
          setUser(null);
          setStatus("login");
        } else {
          setBackendError(errorMessage(err));
          setStatus("offline");
        }
      }
    } catch (err) {
      setBackendError(errorMessage(err));
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap, tick]);

  // The API layer clears the token on 401 and notifies us; return to the login screen.
  useEffect(() => {
    return onTokenChange(() => {
      if (!getToken()) {
        setUser(null);
        setStatus((s) => (s === "setup" || s === "offline" ? s : "login"));
      }
    });
  }, []);

  const authenticate = useCallback((token: string, nextUser: User) => {
    setToken(token);
    setUser(nextUser);
    setBackendError(null);
    setStatus("authed");
  }, []);

  const logout = useCallback(() => {
    setToken(null);
    setUser(null);
    setStatus("login");
  }, []);

  const refreshUser = useCallback(async () => {
    try {
      const me = await api<{ user: User; password_policy?: PasswordPolicy }>("/auth/me");
      setUser(me.user);
      if (me.password_policy) setPasswordPolicy(me.password_policy);
    } catch {
      /* the API layer handles 401 by clearing the token */
    }
  }, []);

  const retry = useCallback(() => setTick((t) => t + 1), []);

  const value = useMemo<AuthContextValue>(
    () => ({
      status,
      user,
      backendError,
      passwordPolicy,
      isAdmin: user?.role === "admin",
      authenticate,
      logout,
      refreshUser,
      retry,
    }),
    [status, user, backendError, passwordPolicy, authenticate, logout, refreshUser, retry],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
