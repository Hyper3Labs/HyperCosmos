"use client";

import { useEffect, useMemo, useState } from "react";
import { BarChart3, Filter } from "lucide-react";
import { fetchCurationStats } from "@/lib/api";
import type { CurationFilterRequest, CurationStats, HistogramBin } from "@/types";
import { useStore } from "@/store/useStore";
import { Panel } from "./Panel";
import { PanelHeader } from "./PanelHeader";

interface CurationPanelProps {
  className?: string;
}

function Histogram({ bins }: { bins: HistogramBin[] }) {
  const maxCount = useMemo(() => {
    let value = 0;
    for (const bin of bins) value = Math.max(value, bin.count);
    return value;
  }, [bins]);

  if (bins.length === 0 || maxCount <= 0) {
    return <div className="text-[11px] text-muted-foreground">No score data available.</div>;
  }

  return (
    <div className="flex items-end gap-1 h-16">
      {bins.map((bin) => (
        <div
          key={`${bin.start}-${bin.end}`}
          className="flex-1 bg-primary/60 rounded-sm"
          style={{ height: `${Math.max(6, (bin.count / maxCount) * 100)}%` }}
          title={`${bin.start.toFixed(1)} - ${bin.end.toFixed(1)}: ${bin.count}`}
        />
      ))}
    </div>
  );
}

function scoreLabel(value: number): string {
  return value.toFixed(1);
}

export function CurationPanel({ className = "" }: CurationPanelProps) {
  const {
    datasetInfo,
    curationFilters,
    setCurationFilters,
    setCurationQuery,
    resetCurationFilters,
  } = useStore();

  const [stats, setStats] = useState<CurationStats | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError(null);

    fetchCurationStats()
      .then((data) => {
        if (cancelled) return;
        setStats(data);
      })
      .catch((err) => {
        if (cancelled) return;
        setStats(null);
        setError(err instanceof Error ? err.message : "Failed to load curation stats");
      })
      .finally(() => {
        if (cancelled) return;
        setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [datasetInfo?.name]);

  const applyFilters = () => {
    const request: CurationFilterRequest = {
      min_aesthetic_score:
        curationFilters.minAestheticScore > 0 ? curationFilters.minAestheticScore : undefined,
      min_motion_score:
        curationFilters.minMotionScore > 0 ? curationFilters.minMotionScore : undefined,
      max_cosine_similarity:
        curationFilters.maxCosineSimilarity < 1
          ? curationFilters.maxCosineSimilarity
          : undefined,
      caption_query: curationFilters.captionQuery.trim() || undefined,
      dedup_status:
        curationFilters.dedupStatus === "all" ? undefined : curationFilters.dedupStatus,
    };
    setCurationQuery(request);
  };

  const clearFilters = () => {
    resetCurationFilters();
    setCurationQuery(null);
  };

  return (
    <Panel className={className}>
      <PanelHeader title="Curation" icon={<BarChart3 className="h-3.5 w-3.5" />} />

      <div className="flex-1 overflow-auto panel-scroll px-3 py-2 space-y-4 text-xs">
        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Dataset</div>
          {isLoading ? (
            <div className="text-muted-foreground">Loading curation stats…</div>
          ) : error ? (
            <div className="text-destructive">{error}</div>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded bg-muted px-2 py-1">samples: {stats?.total_samples ?? 0}</div>
              <div className="rounded bg-muted px-2 py-1">with video: {stats?.with_video ?? 0}</div>
              <div className="rounded bg-muted px-2 py-1">with caption: {stats?.with_caption ?? 0}</div>
              <div className="rounded bg-muted px-2 py-1">
                dedup kept: {stats?.dedup_counts?.kept ?? 0}
              </div>
            </div>
          )}
        </section>

        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Aesthetic score</div>
          <Histogram bins={stats?.aesthetic_histogram ?? []} />
          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">min score</span>
            <input
              type="range"
              min={0}
              max={10}
              step={0.1}
              value={curationFilters.minAestheticScore}
              onChange={(event) =>
                setCurationFilters({ minAestheticScore: Number(event.target.value) })
              }
              className="flex-1 accent-primary"
            />
            <span className="font-mono tabular-nums w-10 text-right">
              {scoreLabel(curationFilters.minAestheticScore)}
            </span>
          </div>
        </section>

        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Motion score</div>
          <Histogram bins={stats?.motion_histogram ?? []} />
          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">min score</span>
            <input
              type="range"
              min={0}
              max={10}
              step={0.1}
              value={curationFilters.minMotionScore}
              onChange={(event) =>
                setCurationFilters({ minMotionScore: Number(event.target.value) })
              }
              className="flex-1 accent-primary"
            />
            <span className="font-mono tabular-nums w-10 text-right">
              {scoreLabel(curationFilters.minMotionScore)}
            </span>
          </div>
        </section>

        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Dedup + Caption</div>

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">max sim</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={curationFilters.maxCosineSimilarity}
              onChange={(event) =>
                setCurationFilters({ maxCosineSimilarity: Number(event.target.value) })
              }
              className="flex-1 accent-primary"
            />
            <span className="font-mono tabular-nums w-10 text-right">
              {curationFilters.maxCosineSimilarity.toFixed(2)}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">dedup</span>
            <select
              value={curationFilters.dedupStatus}
              onChange={(event) =>
                setCurationFilters({
                  dedupStatus: event.target.value as "all" | "kept" | "removed" | "unknown",
                })
              }
              className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
            >
              <option value="all">all</option>
              <option value="kept">kept</option>
              <option value="removed">removed</option>
              <option value="unknown">unknown</option>
            </select>
          </div>

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">caption</span>
            <input
              value={curationFilters.captionQuery}
              onChange={(event) =>
                setCurationFilters({ captionQuery: event.target.value })
              }
              placeholder="e.g. pedestrian"
              className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
            />
          </div>
        </section>
      </div>

      <div className="border-t border-border px-3 py-2 flex items-center gap-2">
        <button
          type="button"
          className="h-7 px-2 rounded bg-primary text-primary-foreground hover:opacity-90 flex items-center gap-1"
          onClick={applyFilters}
        >
          <Filter className="h-3.5 w-3.5" />
          Apply
        </button>
        <button
          type="button"
          className="h-7 px-2 rounded bg-muted text-foreground hover:bg-muted/80"
          onClick={clearFilters}
        >
          Clear
        </button>
      </div>
    </Panel>
  );
}
