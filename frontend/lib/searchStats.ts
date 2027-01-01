"use client";

import { useEffect, useState } from "react";
import { API_BASE_URL } from "./apiClient";

interface SearchSplit {
  train: number;
  validation: number;
  test: number | null;
}

type LabelCounts = Record<string, number>;
type EntityCounts = { post: number; comment: number };

export interface SearchStats {
  corpus_version: string;
  visible_counts: EntityCounts;
  raw_counts?: EntityCounts | null;
  outside_counts?: EntityCounts | null;
  splits: { post: SearchSplit; comment: SearchSplit };
  visible_groups: number;
  group_overlap: number;
  label_counts: {
    post: { topic: LabelCounts; sentiment: LabelCounts; is_spam: LabelCounts };
    comment: { comment_role: LabelCounts; sentiment: LabelCounts; is_spam: LabelCounts };
  };
  test_locked: true;
}

type SearchStatsState =
  | { status: "loading" | "unavailable"; data: null }
  | { status: "ready"; data: SearchStats };

export function useSearchStats(): SearchStatsState {
  const [state, setState] = useState<SearchStatsState>({ status: "loading", data: null });

  useEffect(() => {
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]);
    async function load() {
      try {
        const response = await fetch(`${API_BASE_URL}/v5/search-stats`, { signal, cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data: SearchStats = await response.json();
        if (!controller.signal.aborted) setState({ status: "ready", data });
      } catch {
        if (!controller.signal.aborted) setState({ status: "unavailable", data: null });
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  return state;
}
