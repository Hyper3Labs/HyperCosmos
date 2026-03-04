"use client";

import { useEffect, useMemo, useState } from "react";
import { BarChart3, Filter } from "lucide-react";
import { fetchCurationStats, postSampleTags } from "@/lib/api";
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
    selectedIds,
    datasetInfo,
    curationFilters,
    setCurationFilters,
    setCurationQuery,
    resetCurationFilters,
    applySampleTags,
    setSampleTagCounts,
  } = useStore();

  const [stats, setStats] = useState<CurationStats | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tagDraft, setTagDraft] = useState("");
  const [tagMode, setTagMode] = useState<"add" | "remove">("add");
  const [isApplyingTags, setIsApplyingTags] = useState(false);
  const [tagError, setTagError] = useState<string | null>(null);

  const selectedCount = selectedIds.size;

  const tagTopList = useMemo(() => {
    if (!stats) return [];
    return Object.entries(stats.tag_counts)
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 12);
  }, [stats]);

  const parseTagInput = (rawValue: string): string[] => {
    return rawValue
      .split(",")
      .map((token) => token.trim().toLowerCase().replace(/\s+/g, " "))
      .filter((token, index, array) => token.length > 0 && array.indexOf(token) === index);
  };

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError(null);

    fetchCurationStats()
      .then((data) => {
        if (cancelled) return;
        setStats(data);
        setSampleTagCounts(data.tag_counts ?? {});
      })
      .catch((err) => {
        if (cancelled) return;
        setStats(null);
        setSampleTagCounts({});
        setError(err instanceof Error ? err.message : "Failed to load curation stats");
      })
      .finally(() => {
        if (cancelled) return;
        setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [datasetInfo?.name, setSampleTagCounts]);

  const applyFilters = () => {
    const includeTagsAny = parseTagInput(curationFilters.includeTagsAny);
    const includeTagsAll = parseTagInput(curationFilters.includeTagsAll);
    const excludeTagsAny = parseTagInput(curationFilters.excludeTagsAny);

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
      include_tags_any: includeTagsAny.length > 0 ? includeTagsAny : undefined,
      include_tags_all: includeTagsAll.length > 0 ? includeTagsAll : undefined,
      exclude_tags_any: excludeTagsAny.length > 0 ? excludeTagsAny : undefined,
    };
    setCurationQuery(request);
  };

  const clearFilters = () => {
    resetCurationFilters();
    setCurationQuery(null);
  };

  const applyTagsToSelection = async () => {
    setTagError(null);
    const tags = parseTagInput(tagDraft);

    if (selectedCount === 0) {
      setTagError("Select clips first to apply tags.");
      return;
    }

    if (tags.length === 0) {
      setTagError("Enter at least one tag.");
      return;
    }

    setIsApplyingTags(true);
    try {
      const response = await postSampleTags({
        sample_ids: Array.from(selectedIds),
        add_tags: tagMode === "add" ? tags : undefined,
        remove_tags: tagMode === "remove" ? tags : undefined,
      });

      applySampleTags(response.sample_tags);
      setSampleTagCounts(response.tag_counts);
      setTagDraft("");

      setStats((previous) => {
        if (!previous) {
          return {
            total_samples: 0,
            with_video: 0,
            with_caption: 0,
            tagged_samples: response.tagged_samples,
            tracked_car_samples: 0,
            car_tracks: 0,
            tag_counts: response.tag_counts,
            dedup_counts: { kept: 0, removed: 0, unknown: 0 },
            score_summary: {
              aesthetic: { count: 0, min: null, max: null, avg: null },
              motion: { count: 0, min: null, max: null, avg: null },
            },
            aesthetic_histogram: [],
            motion_histogram: [],
          };
        }

        return {
          ...previous,
          tagged_samples: response.tagged_samples,
          tag_counts: response.tag_counts,
        };
      });
    } catch (err) {
      setTagError(err instanceof Error ? err.message : "Failed to apply tags");
    } finally {
      setIsApplyingTags(false);
    }
  };

  return (
    <Panel className={className}>
      <PanelHeader title="Cosmos Curate" icon={<BarChart3 className="h-3.5 w-3.5" />} />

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
              <div className="rounded bg-muted px-2 py-1">
                tagged: {stats?.tagged_samples ?? 0}
              </div>
              <div className="rounded bg-muted px-2 py-1">
                tracked cars: {stats?.tracked_car_samples ?? 0}
              </div>
              <div className="rounded bg-muted px-2 py-1">car tracks: {stats?.car_tracks ?? 0}</div>
            </div>
          )}
        </section>

        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Tagging</div>
          <div className="rounded border border-border bg-muted/40 px-2 py-2 space-y-2">
            <div className="text-[11px] text-muted-foreground">
              Apply tags to current selection: <span className="font-mono">{selectedCount}</span>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={tagMode}
                onChange={(event) => setTagMode(event.target.value as "add" | "remove")}
                className="h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                <option value="add">add</option>
                <option value="remove">remove</option>
              </select>
              <input
                value={tagDraft}
                onChange={(event) => setTagDraft(event.target.value)}
                placeholder="needs-review, ood, duplicate"
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
              />
              <button
                type="button"
                className="h-7 px-2 rounded bg-primary text-primary-foreground hover:opacity-90 disabled:opacity-50"
                onClick={applyTagsToSelection}
                disabled={isApplyingTags}
              >
                {isApplyingTags ? "Applying…" : "Apply"}
              </button>
            </div>

            {tagError && <div className="text-[11px] text-destructive">{tagError}</div>}

            {tagTopList.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {tagTopList.map(([tag, count]) => (
                  <button
                    key={tag}
                    type="button"
                    className="h-6 rounded border border-border bg-background px-2 text-[11px] hover:bg-muted"
                    title={`tagged on ${count} samples`}
                    onClick={() =>
                      setCurationFilters({
                        includeTagsAny: curationFilters.includeTagsAny
                          ? `${curationFilters.includeTagsAny}, ${tag}`
                          : tag,
                      })
                    }
                  >
                    {tag} ({count})
                  </button>
                ))}
              </div>
            )}
          </div>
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
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Dedup + Caption + Tags</div>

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

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">tags any</span>
            <input
              value={curationFilters.includeTagsAny}
              onChange={(event) => setCurationFilters({ includeTagsAny: event.target.value })}
              placeholder="needs-review, duplicate"
              className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
            />
          </div>

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">tags all</span>
            <input
              value={curationFilters.includeTagsAll}
              onChange={(event) => setCurationFilters({ includeTagsAll: event.target.value })}
              placeholder="needs-review, occlusion"
              className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
            />
          </div>

          <div className="flex items-center gap-2">
            <span className="w-28 text-muted-foreground">exclude tags</span>
            <input
              value={curationFilters.excludeTagsAny}
              onChange={(event) => setCurationFilters({ excludeTagsAny: event.target.value })}
              placeholder="approved"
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
