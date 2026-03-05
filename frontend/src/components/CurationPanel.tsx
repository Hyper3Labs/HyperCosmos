"use client";

import { useEffect, useMemo, useState } from "react";
import { Filter, Play, WandSparkles } from "lucide-react";
import {
  fetchCosmosCurateOptions,
  fetchCurationStats,
  postCosmosCurateSubmit,
  postSampleTags,
} from "@/lib/api";
import type {
  CosmosCurateOptionsResponse,
  CosmosCurateSubmitRequest,
  CosmosCurateSubmitResponse,
  CurationFilterRequest,
  CurationStats,
  HistogramBin,
} from "@/types";
import { useStore } from "@/store/useStore";
import { Panel } from "./Panel";

interface CurationPanelProps {
  className?: string;
}

const DEFAULT_PIPELINE_REQUEST: CosmosCurateSubmitRequest = {
  raw_videos_dir: "/config/cookoff/raw_videos/",
  split_output_dir: "/config/cookoff/split_output/",
  dedup_output_dir: "/config/cookoff/dedup_output/",
  captioning_algorithm: "cosmos_r2",
  embedding_algorithm: "cosmos-embed1-448p",
  splitting_algorithm: "transnetv2",
  split_limit: 0,
  dedup_eps: 0.01,
  dedup_clusters: 64,
  transnetv2_threshold: 0.4,
  transnetv2_min_length_s: 2,
  transnetv2_max_length_s: 60,
  motion_filter: "disable",
  qwen_filter: "disable",
  captioning_max_output_tokens: 512,
  generate_previews: true,
  split_extra_args: "",
  dedup_extra_args: "",
};

const FALLBACK_CAPTION_CHOICES = [
  "cosmos_r1",
  "cosmos_r2",
  "gemini",
  "nemotron",
  "phi4",
  "qwen",
  "qwen3_vl_30b",
  "qwen3_vl_30b_fp8",
  "qwen3_vl_235b",
  "qwen3_vl_235b_fp8",
];

const FALLBACK_EMBEDDING_CHOICES = [
  "cosmos-embed1-224p",
  "cosmos-embed1-336p",
  "cosmos-embed1-448p",
  "internvideo2",
];

const FALLBACK_SPLITTING_CHOICES = ["fixed-stride", "transnetv2"];
const FALLBACK_FILTER_CHOICES = ["disable", "enable", "score-only"];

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

function parseNumber(rawValue: string, fallback: number): number {
  const parsed = Number(rawValue);
  return Number.isFinite(parsed) ? parsed : fallback;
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
  const [pipelineOptions, setPipelineOptions] = useState<CosmosCurateOptionsResponse | null>(null);
  const [pipelineConfig, setPipelineConfig] = useState<CosmosCurateSubmitRequest>(
    DEFAULT_PIPELINE_REQUEST
  );
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [isPipelineSubmitting, setIsPipelineSubmitting] = useState(false);
  const [pipelineSubmitError, setPipelineSubmitError] = useState<string | null>(null);
  const [pipelineSubmitResult, setPipelineSubmitResult] =
    useState<CosmosCurateSubmitResponse | null>(null);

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

  const buildCurationRequest = (filters: typeof curationFilters): CurationFilterRequest => {
    const includeTagsAny = parseTagInput(filters.includeTagsAny);
    const includeTagsAll = parseTagInput(filters.includeTagsAll);
    const excludeTagsAny = parseTagInput(filters.excludeTagsAny);

    return {
      min_aesthetic_score: filters.minAestheticScore > 0 ? filters.minAestheticScore : undefined,
      min_motion_score: filters.minMotionScore > 0 ? filters.minMotionScore : undefined,
      max_cosine_similarity: filters.maxCosineSimilarity < 1 ? filters.maxCosineSimilarity : undefined,
      caption_query: filters.captionQuery.trim() || undefined,
      dedup_status: filters.dedupStatus === "all" ? undefined : filters.dedupStatus,
      include_tags_any: includeTagsAny.length > 0 ? includeTagsAny : undefined,
      include_tags_all: includeTagsAll.length > 0 ? includeTagsAll : undefined,
      exclude_tags_any: excludeTagsAny.length > 0 ? excludeTagsAny : undefined,
    };
  };

  const activeIncludeTagsAny = useMemo(
    () => new Set(parseTagInput(curationFilters.includeTagsAny)),
    [curationFilters.includeTagsAny]
  );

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

  useEffect(() => {
    let cancelled = false;

    fetchCosmosCurateOptions()
      .then((options) => {
        if (cancelled) return;
        setPipelineOptions(options);
        setPipelineConfig((previous) => ({
          ...previous,
          ...options.defaults,
        }));
      })
      .catch((err) => {
        if (cancelled) return;
        setPipelineOptions(null);
        setPipelineError(err instanceof Error ? err.message : "Failed to load Cosmos-Curate options");
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const applyFilters = () => {
    setCurationQuery(buildCurationRequest(curationFilters));
  };

  const toggleTopTagFilter = (tag: string) => {
    const normalized = tag.trim().toLowerCase();
    if (!normalized) return;

    const nextTags = new Set(parseTagInput(curationFilters.includeTagsAny));
    if (nextTags.has(normalized)) {
      nextTags.delete(normalized);
    } else {
      nextTags.add(normalized);
    }

    const includeTagsAny = Array.from(nextTags).join(", ");
    const nextFilters = {
      ...curationFilters,
      includeTagsAny,
    };

    setCurationFilters({ includeTagsAny });
    setCurationQuery(buildCurationRequest(nextFilters));
  };

  const clearFilters = () => {
    resetCurationFilters();
    setCurationQuery(null);
  };

  const applyNuScenesPreset = () => {
    if (!pipelineOptions) return;
    const recommended = pipelineOptions.recommended_for_nuscenes;
    setPipelineConfig((previous) => {
      const currentSplitArgs = previous.split_extra_args ?? "";
      const hasAestheticThreshold = /(^|\s)--aesthetic-threshold(\s|=)/.test(currentSplitArgs);
      const splitArgs = hasAestheticThreshold
        ? currentSplitArgs
        : `${currentSplitArgs} --aesthetic-threshold -1`.trim();

      return {
        ...previous,
        captioning_algorithm: recommended.captioning_algorithm,
        embedding_algorithm: recommended.embedding_algorithm,
        splitting_algorithm: recommended.splitting_algorithm,
        dedup_eps: recommended.dedup_eps,
        dedup_clusters: recommended.dedup_clusters,
        generate_previews: true,
        motion_filter: "score-only",
        qwen_filter: "disable",
        split_extra_args: splitArgs,
      };
    });
  };

  const submitPipeline = async (dryRun: boolean) => {
    setPipelineSubmitError(null);
    setPipelineSubmitResult(null);
    setIsPipelineSubmitting(true);

    try {
      const response = await postCosmosCurateSubmit({
        ...pipelineConfig,
        split_extra_args: pipelineConfig.split_extra_args?.trim() ?? "",
        dedup_extra_args: pipelineConfig.dedup_extra_args?.trim() ?? "",
        dry_run: dryRun,
      });
      setPipelineSubmitResult(response);
    } catch (err) {
      setPipelineSubmitError(err instanceof Error ? err.message : "Failed to submit Cosmos-Curate job");
    } finally {
      setIsPipelineSubmitting(false);
    }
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

  const captionChoices = pipelineOptions?.choices.captioning_algorithm ?? FALLBACK_CAPTION_CHOICES;
  const embeddingChoices = pipelineOptions?.choices.embedding_algorithm ?? FALLBACK_EMBEDDING_CHOICES;
  const splittingChoices = pipelineOptions?.choices.splitting_algorithm ?? FALLBACK_SPLITTING_CHOICES;
  const motionChoices = pipelineOptions?.choices.motion_filter ?? FALLBACK_FILTER_CHOICES;
  const qwenChoices = pipelineOptions?.choices.qwen_filter ?? FALLBACK_FILTER_CHOICES;
  const scriptAvailable = pipelineOptions?.script_available ?? true;

  return (
    <Panel className={className}>
      <div className="flex-1 overflow-auto panel-scroll px-3 py-2 space-y-4 text-xs">
        <section className="space-y-2">
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Pipeline (Split + Dedup)</div>
          <div className="rounded border border-border bg-muted/40 px-2 py-2 space-y-2">
            <div className="text-[11px] text-muted-foreground">
              Submit Cosmos-Curate via SLURM using the local helper script.
            </div>

            {pipelineError && <div className="text-[11px] text-destructive">{pipelineError}</div>}
            {!scriptAvailable && (
              <div className="text-[11px] text-destructive">
                SLURM helper script unavailable on backend.
              </div>
            )}

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">raw videos</span>
              <input
                value={pipelineConfig.raw_videos_dir}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    raw_videos_dir: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              />
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">split out</span>
              <input
                value={pipelineConfig.split_output_dir}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    split_output_dir: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              />
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">dedup out</span>
              <input
                value={pipelineConfig.dedup_output_dir}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    dedup_output_dir: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              />
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">captioning</span>
              <select
                value={pipelineConfig.captioning_algorithm}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    captioning_algorithm: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                {captionChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">embedding</span>
              <select
                value={pipelineConfig.embedding_algorithm}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    embedding_algorithm: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                {embeddingChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">split algo</span>
              <select
                value={pipelineConfig.splitting_algorithm}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    splitting_algorithm: event.target.value,
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                {splittingChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">split limit</span>
                <input
                  type="number"
                  min={0}
                  value={pipelineConfig.split_limit}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      split_limit: Math.max(0, Math.trunc(parseNumber(event.target.value, previous.split_limit))),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>

              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">clusters</span>
                <input
                  type="number"
                  min={1}
                  value={pipelineConfig.dedup_clusters}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      dedup_clusters: Math.max(
                        1,
                        Math.trunc(parseNumber(event.target.value, previous.dedup_clusters))
                      ),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">dedup eps</span>
                <input
                  type="number"
                  step={0.001}
                  min={0.0001}
                  value={pipelineConfig.dedup_eps}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      dedup_eps: Math.max(0.0001, parseNumber(event.target.value, previous.dedup_eps)),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>

              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">max tokens</span>
                <input
                  type="number"
                  min={1}
                  value={pipelineConfig.captioning_max_output_tokens}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      captioning_max_output_tokens: Math.max(
                        1,
                        Math.trunc(
                          parseNumber(event.target.value, previous.captioning_max_output_tokens)
                        )
                      ),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">tnv2 thresh</span>
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  value={pipelineConfig.transnetv2_threshold}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      transnetv2_threshold: Math.max(
                        0,
                        parseNumber(event.target.value, previous.transnetv2_threshold)
                      ),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>

              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">tnv2 min s</span>
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  value={pipelineConfig.transnetv2_min_length_s}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      transnetv2_min_length_s: Math.max(
                        0,
                        parseNumber(event.target.value, previous.transnetv2_min_length_s)
                      ),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">tnv2 max s</span>
                <input
                  type="number"
                  step={1}
                  min={0}
                  value={pipelineConfig.transnetv2_max_length_s}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      transnetv2_max_length_s: Math.max(
                        0,
                        parseNumber(event.target.value, previous.transnetv2_max_length_s)
                      ),
                    }))
                  }
                  className="ml-auto w-16 bg-transparent text-right text-foreground outline-none"
                />
              </label>

              <label className="flex items-center gap-2 rounded border border-border bg-background px-2 h-7">
                <span className="text-muted-foreground">previews</span>
                <input
                  type="checkbox"
                  checked={pipelineConfig.generate_previews}
                  onChange={(event) =>
                    setPipelineConfig((previous) => ({
                      ...previous,
                      generate_previews: event.target.checked,
                    }))
                  }
                  className="ml-auto accent-primary"
                />
              </label>
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">motion filter</span>
              <select
                value={pipelineConfig.motion_filter}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    motion_filter: event.target.value as "disable" | "enable" | "score-only",
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                {motionChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
            </div>

            <div className="text-[11px] text-muted-foreground">
              Score-only tip: set <span className="font-mono">motion filter = score-only</span> and add
              <span className="font-mono"> --aesthetic-threshold -1</span> in split args.
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">qwen filter</span>
              <select
                value={pipelineConfig.qwen_filter}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    qwen_filter: event.target.value as "disable" | "enable" | "score-only",
                  }))
                }
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground"
              >
                {qwenChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">split args</span>
              <input
                value={pipelineConfig.split_extra_args ?? ""}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    split_extra_args: event.target.value,
                  }))
                }
                placeholder="advanced split flags"
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
              />
            </div>

            <div className="flex items-center gap-2">
              <span className="w-28 text-muted-foreground">dedup args</span>
              <input
                value={pipelineConfig.dedup_extra_args ?? ""}
                onChange={(event) =>
                  setPipelineConfig((previous) => ({
                    ...previous,
                    dedup_extra_args: event.target.value,
                  }))
                }
                placeholder="advanced dedup flags"
                className="flex-1 h-7 rounded bg-background border border-border px-2 text-foreground placeholder:text-muted-foreground"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className="h-7 px-2 rounded bg-muted text-foreground hover:bg-muted/80 flex items-center gap-1"
                onClick={applyNuScenesPreset}
                disabled={!pipelineOptions}
              >
                <WandSparkles className="h-3.5 w-3.5" />
                nuScenes preset
              </button>

              <button
                type="button"
                className="h-7 px-2 rounded bg-muted text-foreground hover:bg-muted/80 disabled:opacity-50"
                onClick={() => {
                  void submitPipeline(true);
                }}
                disabled={isPipelineSubmitting || !scriptAvailable}
              >
                Dry run
              </button>

              <button
                type="button"
                className="h-7 px-2 rounded bg-primary text-primary-foreground hover:opacity-90 flex items-center gap-1 disabled:opacity-50"
                onClick={() => {
                  void submitPipeline(false);
                }}
                disabled={isPipelineSubmitting || !scriptAvailable}
              >
                <Play className="h-3.5 w-3.5" />
                {isPipelineSubmitting ? "Submitting…" : "Submit SLURM job"}
              </button>
            </div>

            {pipelineSubmitError && <div className="text-[11px] text-destructive">{pipelineSubmitError}</div>}

            {pipelineSubmitResult && (
              <div className="rounded border border-border bg-background px-2 py-2 space-y-1">
                <div className="text-[11px] text-muted-foreground">
                  {pipelineSubmitResult.dry_run
                    ? "Dry run generated command preview."
                    : pipelineSubmitResult.job_id
                      ? `Submitted SLURM job ${pipelineSubmitResult.job_id}.`
                      : "Submission finished."}
                </div>
                <div className="font-mono text-[11px] whitespace-pre-wrap break-all text-foreground/90">
                  {pipelineSubmitResult.command_preview}
                </div>
                {pipelineSubmitResult.output && (
                  <pre className="text-[11px] whitespace-pre-wrap max-h-36 overflow-auto text-muted-foreground">
                    {pipelineSubmitResult.output}
                  </pre>
                )}
              </div>
            )}
          </div>
        </section>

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
              <div className="space-y-1">
                <div className="text-[10px] text-muted-foreground">
                  Counts are dataset-wide. Click a tag to toggle `tags any` and apply immediately.
                </div>
                <div className="flex flex-wrap gap-1">
                {tagTopList.map(([tag, count]) => (
                  <button
                    key={tag}
                    type="button"
                    className={`h-6 rounded border px-2 text-[11px] hover:bg-muted ${
                      activeIncludeTagsAny.has(tag)
                        ? "border-primary bg-primary/10 text-foreground"
                        : "border-border bg-background"
                    }`}
                    title={`tagged on ${count} samples`}
                    onClick={() => toggleTopTagFilter(tag)}
                  >
                    {tag} ({count})
                  </button>
                ))}
                </div>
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
          <div className="text-[11px] uppercase tracking-wide text-muted-foreground">Review Filters</div>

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
