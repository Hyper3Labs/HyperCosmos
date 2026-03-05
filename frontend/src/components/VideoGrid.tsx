"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import justifiedLayout from "justified-layout";
import { useStore } from "@/store/useStore";
import { getVideoUrl } from "@/lib/api";
import { Panel } from "./Panel";
import { CheckIcon } from "./icons";
import { Route } from "lucide-react";
import type { Sample } from "@/types";

interface VideoGridProps {
  samples: Sample[];
  onLoadMore?: () => void;
  hasMore?: boolean;
}

function normalizeTagToken(tag: string): string {
  return tag.trim().toLowerCase().replace(/\s+/g, " ");
}

function hasMeaningfulCurationFilters(query: Record<string, unknown>): boolean {
  return Object.entries(query).some(([key, value]) => {
    if (key === "offset" || key === "limit" || key === "include_thumbnails") {
      return false;
    }
    if (Array.isArray(value)) return value.length > 0;
    if (typeof value === "string") return value.trim().length > 0;
    return value !== undefined && value !== null;
  });
}

const BOX_SPACING = 2;
const TARGET_ROW_HEIGHT = 180;
const DEFAULT_ASPECT_RATIO = 1;

function getAspectRatio(sample: Sample): number {
  if (sample.width && sample.height && sample.height > 0) {
    return sample.width / sample.height;
  }
  return DEFAULT_ASPECT_RATIO;
}

function computeLayout(
  samples: Sample[],
  containerWidth: number
): {
  boxes: Array<{ width: number; height: number; top: number; left: number }>;
  containerHeight: number;
} {
  if (samples.length === 0 || containerWidth <= 0) {
    return { boxes: [], containerHeight: 0 };
  }

  const aspectRatios = samples.map(getAspectRatio);

  const geometry = justifiedLayout(aspectRatios, {
    containerWidth,
    containerPadding: 0,
    boxSpacing: BOX_SPACING,
    targetRowHeight: TARGET_ROW_HEIGHT,
    targetRowHeightTolerance: 0.25,
    showWidows: true,
  });

  return {
    boxes: geometry.boxes,
    containerHeight: geometry.containerHeight,
  };
}

interface RowData {
  startIndex: number;
  endIndex: number;
  top: number;
  height: number;
}

function groupIntoRows(
  boxes: Array<{ width: number; height: number; top: number; left: number }>
): RowData[] {
  if (boxes.length === 0) return [];

  const rows: RowData[] = [];
  let currentRowTop = boxes[0].top;
  let currentRowStart = 0;
  let currentRowHeight = boxes[0].height;

  for (let i = 1; i < boxes.length; i++) {
    const box = boxes[i];
    if (Math.abs(box.top - currentRowTop) > 1) {
      rows.push({
        startIndex: currentRowStart,
        endIndex: i,
        top: currentRowTop,
        height: currentRowHeight,
      });
      currentRowStart = i;
      currentRowTop = box.top;
      currentRowHeight = box.height;
    } else {
      currentRowHeight = Math.max(currentRowHeight, box.height);
    }
  }

  rows.push({
    startIndex: currentRowStart,
    endIndex: boxes.length,
    top: currentRowTop,
    height: currentRowHeight,
  });

  return rows;
}

function hasVideo(sample: Sample): boolean {
  const metadata = sample.metadata as Record<string, unknown>;
  const videoPath = metadata.video_path;
  const clipLocation = metadata.clip_location;

  if (typeof videoPath === "string" && videoPath.trim()) return true;
  if (typeof clipLocation === "string" && clipLocation.trim()) return true;
  return sample.filepath.toLowerCase().endsWith(".mp4");
}

function metadataScore(sample: Sample, key: string): string {
  const metadata = sample.metadata as Record<string, unknown>;
  const value = metadata[key];
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(1);
}

function metadataDuration(sample: Sample): number | null {
  const metadata = sample.metadata as Record<string, unknown>;

  for (const key of ["duration", "duration_seconds", "clip_duration", "video_duration_seconds"]) {
    const value = metadata[key];
    if (typeof value === "number" && Number.isFinite(value) && value > 0) {
      return value;
    }
  }

  const span = metadata.span ?? metadata.duration_span;
  if (
    Array.isArray(span) &&
    span.length >= 2 &&
    typeof span[0] === "number" &&
    typeof span[1] === "number"
  ) {
    const duration = span[1] - span[0];
    if (Number.isFinite(duration) && duration > 0) {
      return duration;
    }
  }

  return null;
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;

  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function carTrackInfo(sample: Sample): { id: string; step: number | null; length: number | null } | null {
  const metadata = sample.metadata as Record<string, unknown>;
  const trackId = metadata.car_track_id;
  if (typeof trackId !== "string" || !trackId.trim()) return null;

  const step = typeof metadata.car_track_step === "number" ? metadata.car_track_step : null;
  const length = typeof metadata.car_track_length === "number" ? metadata.car_track_length : null;
  return { id: trackId, step, length };
}

function representativePreviewTime(duration: number): number {
  if (!Number.isFinite(duration) || duration <= 0) return 0;
  if (duration <= 0.4) return 0;
  const candidate = duration * 0.22;
  return Math.min(Math.max(candidate, 0.2), Math.max(duration - 0.1, 0));
}

function safePlay(video: HTMLVideoElement) {
  const playPromise = video.play();
  if (!playPromise) return;
  playPromise.catch((error) => {
    if (!(error instanceof DOMException) || error.name !== "AbortError") {
      console.debug("Preview play failed", error);
    }
  });
}

export function VideoGrid({ samples, onLoadMore, hasMore }: VideoGridProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const previewVideoRefs = useRef<Record<string, HTMLVideoElement | null>>({});
  const [containerWidth, setContainerWidth] = useState(0);
  const [unavailablePreviewIds, setUnavailablePreviewIds] = useState<Set<string>>(new Set());

  const {
    selectedIds,
    isLassoSelection,
    selectionSource,
    toggleSelection,
    addToSelection,
    setHoveredId,
    hoveredId,
    labelFilter,
    activeVideoId,
    setActiveVideoId,
    setVideoDuration,
    videoDurations,
    previewVideoId,
    setPreviewVideoId,
    curationQuery,
    setCurationFilters,
    setCurationQuery,
  } = useStore();

  const activeIncludeTagSet = useMemo(() => {
    const tags = curationQuery?.include_tags_any ?? [];
    return new Set(tags.map(normalizeTagToken).filter((tag) => tag.length > 0));
  }, [curationQuery]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const updateWidth = () => {
      const width = container.clientWidth;
      if (width > 0 && width !== containerWidth) {
        setContainerWidth(width);
      }
    };

    updateWidth();

    const resizeObserver = new ResizeObserver(() => {
      requestAnimationFrame(updateWidth);
    });
    resizeObserver.observe(container);

    return () => resizeObserver.disconnect();
  }, [containerWidth]);

  const { boxes, containerHeight } = useMemo(
    () => computeLayout(samples, containerWidth),
    [samples, containerWidth]
  );

  const rows = useMemo(() => groupIntoRows(boxes), [boxes]);

  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => containerRef.current,
    estimateSize: (index) => rows[index]?.height ?? TARGET_ROW_HEIGHT,
    overscan: 3,
    getItemKey: (index) => {
      const row = rows[index];
      if (!row) return `row-${index}`;
      const rowSamples = samples.slice(row.startIndex, row.endIndex);
      return rowSamples.map((s) => s.id).join("-") || `row-${index}`;
    },
  });

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !onLoadMore || !hasMore) return;

    const handleScroll = () => {
      const { scrollTop, scrollHeight, clientHeight } = container;
      if (scrollHeight - scrollTop - clientHeight < 500) {
        onLoadMore();
      }
    };

    container.addEventListener("scroll", handleScroll);
    return () => container.removeEventListener("scroll", handleScroll);
  }, [onLoadMore, hasMore]);

  useEffect(() => {
    containerRef.current?.scrollTo({ top: 0 });
  }, [labelFilter]);

  useEffect(() => {
    if (selectionSource !== "scatter" && selectionSource !== "lasso") return;
    if (selectedIds.size === 0) return;

    try {
      virtualizer.scrollToIndex(0, { align: "start" });
    } catch {
      containerRef.current?.scrollTo({ top: 0 });
    }
  }, [selectedIds, selectionSource, virtualizer]);

  const markPreviewUnavailable = useCallback((sampleId: string) => {
    setUnavailablePreviewIds((prev) => {
      if (prev.has(sampleId)) return prev;
      const next = new Set(prev);
      next.add(sampleId);
      return next;
    });
  }, []);

  const setPreviewVideoRef = useCallback((sampleId: string, node: HTMLVideoElement | null) => {
    if (node) {
      previewVideoRefs.current[sampleId] = node;
      return;
    }
    delete previewVideoRefs.current[sampleId];
  }, []);

  const playPreviewVideo = useCallback((sampleId: string) => {
    const video = previewVideoRefs.current[sampleId];
    if (!video) return;
    safePlay(video);
  }, []);

  const pausePreviewVideo = useCallback((sampleId: string) => {
    const video = previewVideoRefs.current[sampleId];
    if (!video) return;
    video.pause();
  }, []);

  const handleClick = useCallback(
    (sample: Sample, event: React.MouseEvent) => {
      setActiveVideoId(sample.id);

      if (event.metaKey || event.ctrlKey) {
        toggleSelection(sample.id);
      } else if (event.shiftKey && selectedIds.size > 0) {
        const selectedArray = Array.from(selectedIds);
        const lastSelected = selectedArray[selectedArray.length - 1];
        const lastIndex = samples.findIndex((s) => s.id === lastSelected);
        const currentIndex = samples.findIndex((s) => s.id === sample.id);

        if (lastIndex !== -1 && currentIndex !== -1) {
          const start = Math.min(lastIndex, currentIndex);
          const end = Math.max(lastIndex, currentIndex);
          const rangeIds = samples.slice(start, end + 1).map((s) => s.id);
          addToSelection(rangeIds);
        }
      } else {
        const newSet = new Set<string>();
        newSet.add(sample.id);
        useStore.getState().setSelectedIds(newSet, "grid");
      }
    },
    [samples, selectedIds, toggleSelection, addToSelection, setActiveVideoId]
  );

  const handleTagChipClick = useCallback(
    (tag: string, event: React.MouseEvent<HTMLButtonElement>) => {
      event.stopPropagation();

      const normalizedTag = normalizeTagToken(tag);
      if (!normalizedTag) return;

      const currentQuery = curationQuery ?? {};
      const includeAny = (currentQuery.include_tags_any ?? [])
        .map(normalizeTagToken)
        .filter((value, index, array) => value.length > 0 && array.indexOf(value) === index);

      const nextTags = new Set(includeAny);
      if (nextTags.has(normalizedTag)) {
        nextTags.delete(normalizedTag);
      } else {
        nextTags.add(normalizedTag);
      }

      const includeTagsAny = Array.from(nextTags);
      const nextQuery = {
        ...currentQuery,
        include_tags_any: includeTagsAny.length > 0 ? includeTagsAny : undefined,
        offset: 0,
      };

      setCurationFilters({ includeTagsAny: includeTagsAny.join(", ") });
      setCurationQuery(hasMeaningfulCurationFilters(nextQuery) ? nextQuery : null);
    },
    [curationQuery, setCurationFilters, setCurationQuery]
  );

  const virtualRows = virtualizer.getVirtualItems();

  return (
    <Panel>
      <div className="flex-1 min-h-0 overflow-hidden">
        <div ref={containerRef} className="panel-scroll h-full min-h-0 overflow-auto">
          <div
            style={{
              height: containerHeight || "100%",
              width: "100%",
              position: "relative",
            }}
          >
            {virtualRows.map((virtualRow) => {
              const row = rows[virtualRow.index];
              if (!row) return null;

              const rowSamples = samples.slice(row.startIndex, row.endIndex);
              const rowBoxes = boxes.slice(row.startIndex, row.endIndex);

              return (
                <div
                  key={virtualRow.key}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: row.height,
                    transform: `translateY(${row.top}px)`,
                  }}
                >
                  {rowSamples.map((sample, i) => {
                    const box = rowBoxes[i];
                    if (!box) return null;

                    const isSelected = selectedIds.has(sample.id);
                    const isHovered = hoveredId === sample.id;
                    const isVideo = hasVideo(sample);
                    const showPreview = isVideo && previewVideoId === sample.id;
                    const isActiveVideo = activeVideoId === sample.id;
                    const showVideoPreview = isVideo && !unavailablePreviewIds.has(sample.id);
                    const knownDuration = videoDurations[sample.id] ?? metadataDuration(sample);
                    const durationLabel = knownDuration ? formatDuration(knownDuration) : null;
                    const track = carTrackInfo(sample);
                    const sampleTags = Array.isArray(sample.tags)
                      ? sample.tags
                      : (Array.isArray((sample.metadata as Record<string, unknown>)._hyperview_tags)
                        ? ((sample.metadata as Record<string, unknown>)._hyperview_tags as string[])
                        : []);

                    return (
                      <div
                        key={sample.id}
                        style={{
                          position: "absolute",
                          left: box.left,
                          top: 0,
                          width: box.width,
                          height: box.height,
                        }}
                        className={`
                          overflow-hidden cursor-pointer
                          transition-shadow duration-150 ease-out bg-muted/40
                          ${isSelected ? "ring-2 ring-inset ring-foreground/70" : ""}
                          ${isActiveVideo && !isSelected ? "ring-2 ring-inset ring-foreground/50" : ""}
                          ${isHovered && !isSelected ? "ring-2 ring-inset ring-foreground/35" : ""}
                        `}
                        onClick={(e) => handleClick(sample, e)}
                        onMouseEnter={() => {
                          setHoveredId(sample.id);
                          setPreviewVideoId(isVideo ? sample.id : null);
                          if (isVideo) {
                            playPreviewVideo(sample.id);
                          }
                        }}
                        onMouseLeave={() => {
                          setHoveredId(null);
                          if (isVideo) {
                            pausePreviewVideo(sample.id);
                          }
                          if (previewVideoId === sample.id) {
                            setPreviewVideoId(null);
                          }
                        }}
                      >
                        {showVideoPreview ? (
                          <video
                            ref={(node) => setPreviewVideoRef(sample.id, node)}
                            src={getVideoUrl(sample.id)}
                            className="w-full h-full object-cover bg-muted"
                            muted
                            loop={showPreview}
                            playsInline
                            preload="metadata"
                            onLoadedMetadata={(event) => {
                              const duration = event.currentTarget.duration || 0;
                              setVideoDuration(sample.id, duration);
                              const seekTime = representativePreviewTime(duration);
                              if (seekTime > 0) {
                                event.currentTarget.currentTime = seekTime;
                                return;
                              }
                              if (showPreview) {
                                safePlay(event.currentTarget);
                              } else {
                                event.currentTarget.pause();
                              }
                            }}
                            onSeeked={(event) => {
                              if (showPreview) {
                                safePlay(event.currentTarget);
                              } else {
                                event.currentTarget.pause();
                              }
                            }}
                            onError={() => markPreviewUnavailable(sample.id)}
                          />
                        ) : sample.thumbnail ? (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={`data:image/jpeg;base64,${sample.thumbnail}`}
                            alt={sample.filename}
                            className="w-full h-full object-cover bg-muted"
                            loading="lazy"
                          />
                        ) : (
                          <div className="w-full h-full bg-muted flex items-center justify-center">
                            <span className="text-muted-foreground text-xs">No preview</span>
                          </div>
                        )}

                        {durationLabel && (
                          <div className="absolute top-1 left-1 rounded bg-black/70 px-1 py-0.5 text-white text-[10px]">
                            {durationLabel}
                          </div>
                        )}

                        {track && (
                          <div
                            className={`absolute left-1 flex flex-col overflow-hidden rounded border border-white/20 bg-black/70 shadow-sm backdrop-blur-sm ${durationLabel ? "top-6" : "top-1"}`}
                          >
                            <div className="flex items-center gap-1 px-1.5 py-0.5 text-white text-[10px] font-medium">
                              <Route className="w-3 h-3 text-white/70" />
                              <span className="truncate max-w-[80px]">{track.id.split('-').slice(-2).join('-')}</span>
                              {typeof track.step === "number" && typeof track.length === "number" && (
                                <span className="text-white/70 ml-0.5">{track.step}/{track.length}</span>
                              )}
                            </div>
                            {typeof track.step === "number" && typeof track.length === "number" && track.length > 0 && (
                              <div className="h-0.5 w-full bg-white/20">
                                <div
                                  className="h-full bg-white/70"
                                  style={{ width: `${(track.step / track.length) * 100}%` }}
                                />
                              </div>
                            )}
                          </div>
                        )}

                        <div className="absolute top-1 right-1 rounded bg-black/70 px-1 py-0.5 text-white text-[10px]">
                          A {metadataScore(sample, "aesthetic_score")} · M {metadataScore(sample, "motion_score")}
                        </div>

                        {sampleTags.length > 0 && (
                          <div className="absolute left-1 right-1 bottom-4 flex flex-wrap gap-1">
                            {sampleTags.slice(0, 2).map((tag) => (
                              <button
                                key={`${sample.id}-${tag}`}
                                type="button"
                                className={`rounded px-1 py-0.5 text-[10px] leading-none text-white ${
                                  activeIncludeTagSet.has(normalizeTagToken(tag))
                                    ? "bg-primary/80"
                                    : "bg-black/70"
                                }`}
                                onClick={(event) => handleTagChipClick(tag, event)}
                                title="Toggle curation tag filter"
                              >
                                {tag}
                              </button>
                            ))}
                            {sampleTags.length > 2 && (
                              <span className="rounded bg-black/70 px-1 py-0.5 text-[10px] leading-none text-white">
                                +{sampleTags.length - 2}
                              </span>
                            )}
                          </div>
                        )}

                        {isSelected && (
                          <div className="absolute top-0.5 right-0.5 w-4 h-4 rounded-full border border-blue-400/60 bg-black/80 flex items-center justify-center">
                            <CheckIcon />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </Panel>
  );
}
