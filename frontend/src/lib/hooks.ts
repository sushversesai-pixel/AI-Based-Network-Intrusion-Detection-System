import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage } from "./api";

export interface ApiState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  reload: () => void;
  setData: (updater: T | null | ((prev: T | null) => T | null)) => void;
}

/**
 * Load data from the API with optional polling.
 *
 * The fetcher is read through a ref so callers do not need to memoise it; the
 * effect re-runs when `deps` change, when polling fires via `reload()`, or when
 * `enabled`/`intervalMs` change. In-flight requests are aborted on cleanup.
 */
export function useApi<T>(
  fetcher: (signal: AbortSignal) => Promise<T>,
  deps: unknown[],
  opts: { intervalMs?: number; enabled?: boolean } = {},
): ApiState<T> {
  const enabled = opts.enabled !== false;
  const intervalMs = opts.intervalMs ?? 0;
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>({
    data: null,
    error: null,
    loading: enabled,
  });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!enabled) {
      setState((s) => ({ ...s, loading: false }));
      return;
    }
    const controller = new AbortController();
    let stopped = false;
    let first = true;
    const run = async () => {
      if (first) setState((s) => ({ ...s, loading: true }));
      try {
        const data = await fetcherRef.current(controller.signal);
        if (!stopped) setState({ data, error: null, loading: false });
      } catch (err) {
        if (stopped || (err as Error)?.name === "AbortError") return;
        setState((s) => ({ data: s.data, error: errorMessage(err), loading: false }));
      }
      first = false;
    };
    void run();
    const id = intervalMs > 0 ? window.setInterval(() => void run(), intervalMs) : undefined;
    return () => {
      stopped = true;
      controller.abort();
      if (id !== undefined) window.clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, intervalMs, tick, ...deps]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const setData = useCallback((updater: T | null | ((prev: T | null) => T | null)) => {
    setState((s) => ({
      ...s,
      data: typeof updater === "function" ? (updater as (prev: T | null) => T | null)(s.data) : updater,
    }));
  }, []);
  return { data: state.data, error: state.error, loading: state.loading, reload, setData };
}

/** Debounce a rapidly changing value (search boxes). */
export function useDebounced<T>(value: T, delayMs = 300): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = window.setTimeout(() => setDebounced(value), delayMs);
    return () => window.clearTimeout(id);
  }, [value, delayMs]);
  return debounced;
}

/** Track a boolean while mounted or while key is held (for "hold to confirm" style UX). */
export function useMountedRef(): React.MutableRefObject<boolean> {
  const ref = useRef(true);
  useEffect(() => {
    ref.current = true;
    return () => {
      ref.current = false;
    };
  }, []);
  return ref;
}

/** Format a number from an input string, returning null for blank/invalid. */
export function toNumber(raw: string): number | null {
  if (raw.trim() === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}
