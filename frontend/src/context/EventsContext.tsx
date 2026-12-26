/* eslint-disable react-refresh/only-export-components -- provider and its hooks are exported together by design */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { eventsUrl, getToken } from "../lib/api";
import { useAuth } from "./AuthContext";

export const EVENT_TYPES = [
  "flows",
  "alerts",
  "training",
  "models",
  "datasets",
  "simulation",
  "analysis",
  "capture",
  "settings",
  "rules",
  "incidents",
] as const;

export interface StreamEvent {
  type: string;
  ts?: string;
  data?: any;
}

interface Subscription {
  types: string[] | "*";
  cb: (event: StreamEvent) => void;
}

interface EventsContextValue {
  /** True while the SSE stream is open (a `ready` event was received and no error since). */
  connected: boolean;
  lastEventAt: number | null;
  lastEvent: StreamEvent | null;
  subscribe: (types: string[] | "*", cb: (event: StreamEvent) => void) => () => void;
}

const EventsContext = createContext<EventsContextValue | null>(null);

/**
 * Maintains the authenticated SSE connection (/events?token=...).
 * EventSource reconnects automatically (the server sends `retry: 3000`).
 * Components use `useSseVersion` to refresh on matching events and fall back
 * to polling via `usePollMs` while the stream is not connected.
 */
export function EventsProvider({ children }: { children: ReactNode }) {
  const { status } = useAuth();
  const [connected, setConnected] = useState(false);
  const [lastEventAt, setLastEventAt] = useState<number | null>(null);
  const [lastEvent, setLastEvent] = useState<StreamEvent | null>(null);
  const listenersRef = useRef<Set<Subscription>>(new Set());

  useEffect(() => {
    if (status !== "authed") {
      setConnected(false);
      return;
    }
    const token = getToken();
    if (!token) return;

    let closed = false;
    let source: EventSource | null = null;
    try {
      source = new EventSource(eventsUrl(token));
    } catch {
      setConnected(false);
      return;
    }

    const emit = (type: string, raw: MessageEvent) => {
      let payload: StreamEvent = { type };
      try {
        const parsed = JSON.parse(String(raw.data ?? "{}"));
        if (parsed && typeof parsed === "object" && typeof (parsed as StreamEvent).type === "string") {
          payload = parsed as StreamEvent;
        } else {
          payload = { type, data: parsed };
        }
      } catch {
        payload = { type, data: String(raw.data ?? "") };
      }
      if (closed) return;
      setLastEvent(payload);
      setLastEventAt(Date.now());
      listenersRef.current.forEach((sub) => {
        if (sub.types === "*" || sub.types.includes(payload.type)) {
          try {
            sub.cb(payload);
          } catch {
            /* a listener error must never break the stream */
          }
        }
      });
    };

    source.addEventListener("ready", () => {
      if (!closed) setConnected(true);
    });
    source.onopen = () => {
      if (!closed) setConnected(true);
    };
    for (const type of EVENT_TYPES) {
      source.addEventListener(type, (evt) => emit(type, evt as MessageEvent));
    }
    source.onerror = () => {
      if (!closed) setConnected(false);
    };

    return () => {
      closed = true;
      source?.close();
      setConnected(false);
    };
  }, [status]);

  const subscribe = useCallback((types: string[] | "*", cb: (event: StreamEvent) => void) => {
    const entry: Subscription = { types, cb };
    listenersRef.current.add(entry);
    return () => {
      listenersRef.current.delete(entry);
    };
  }, []);

  const value = useMemo<EventsContextValue>(
    () => ({ connected, lastEventAt, lastEvent, subscribe }),
    [connected, lastEventAt, lastEvent, subscribe],
  );

  return <EventsContext.Provider value={value}>{children}</EventsContext.Provider>;
}

export function useEvents(): EventsContextValue {
  const ctx = useContext(EventsContext);
  if (!ctx) throw new Error("useEvents must be used inside EventsProvider");
  return ctx;
}

/**
 * Returns a counter that increments (throttled) whenever the server publishes
 * one of the given event types. Include it in `useApi` deps to refresh.
 */
export function useSseVersion(types: string[] | "*", throttleMs = 1200): number {
  const { subscribe } = useEvents();
  const [version, setVersion] = useState(0);
  const typesKey = types === "*" ? "*" : types.join(",");

  useEffect(() => {
    let timer: number | null = null;
    let pending = false;
    const selected = typesKey === "*" ? "*" : typesKey.split(",");
    const unsubscribe = subscribe(selected, () => {
      if (timer !== null) {
        pending = true;
        return;
      }
      setVersion((v) => v + 1);
      timer = window.setTimeout(() => {
        timer = null;
        if (pending) {
          pending = false;
          setVersion((v) => v + 1);
        }
      }, throttleMs);
    });
    return () => {
      unsubscribe();
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [subscribe, typesKey, throttleMs]);

  return version;
}

/**
 * Polling interval for useApi: full polling while SSE is disconnected, and a
 * slow safety-net interval while it is connected (covers missed events).
 */
export function usePollMs(disconnectedMs = 6000, connectedMs = 45000): number {
  const { connected } = useEvents();
  return connected ? connectedMs : disconnectedMs;
}
