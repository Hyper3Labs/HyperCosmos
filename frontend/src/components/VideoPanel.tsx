"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Panel } from "./Panel";
import { fetchAnnotations, getVideoUrl } from "@/lib/api";
import { useStore } from "@/store/useStore";
import type { VideoAnnotation } from "@/types";
import { TrackSequenceViewer } from "./TrackSequenceViewer";

interface VideoPanelProps {
  className?: string;
  sampleId?: string;
}

function formatScore(value: number | null): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(2);
}

function formatTrackStep(step: number | null, length: number | null): string {
  if (typeof step !== "number" || typeof length !== "number") return "—";
  return `${step}/${length}`;
}

function parseBbox(value: VideoAnnotation["car_track_bbox"]): [number, number, number, number] | null {
  if (!Array.isArray(value) || value.length < 4) return null;

  const xmin = Number(value[0]);
  const ymin = Number(value[1]);
  const xmax = Number(value[2]);
  const ymax = Number(value[3]);

  if (
    Number.isNaN(xmin) ||
    Number.isNaN(ymin) ||
    Number.isNaN(xmax) ||
    Number.isNaN(ymax) ||
    xmax <= xmin ||
    ymax <= ymin
  ) {
    return null;
  }

  return [xmin, ymin, xmax, ymax];
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function VideoPanel({ className = "", sampleId }: VideoPanelProps) {
  const {
    selectedIds,
    activeVideoId,
    setActiveVideoId,
    globalSeekTime,
    setGlobalSeekTime,
    isTimelinePlaying,
    setTimelinePlaying,
    isTimelineLooping,
    timelinePlaybackRate,
    setVideoDuration,
    annotationCache,
    cacheAnnotation,
  } = useStore();

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoContainerRef = useRef<HTMLDivElement | null>(null);

  const activeSampleId = useMemo(() => {
    if (sampleId) return sampleId;
    if (activeVideoId) return activeVideoId;
    if (selectedIds.size === 0) return null;
    return Array.from(selectedIds)[0] ?? null;
  }, [activeVideoId, sampleId, selectedIds]);

  const [annotation, setAnnotation] = useState<VideoAnnotation | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const [renderedVideoBounds, setRenderedVideoBounds] = useState<{
    left: number;
    top: number;
    width: number;
    height: number;
  } | null>(null);

  const updateRenderedVideoBounds = useCallback(() => {
    const video = videoRef.current;
    const container = videoContainerRef.current;
    if (!video || !container) {
      setRenderedVideoBounds(null);
      return;
    }

    const videoWidth = video.videoWidth;
    const videoHeight = video.videoHeight;
    if (videoWidth <= 0 || videoHeight <= 0) {
      setRenderedVideoBounds(null);
      return;
    }

    const { width: containerWidth, height: containerHeight } = container.getBoundingClientRect();
    if (containerWidth <= 0 || containerHeight <= 0) {
      setRenderedVideoBounds(null);
      return;
    }

    const videoAspect = videoWidth / videoHeight;
    const containerAspect = containerWidth / containerHeight;

    let width = containerWidth;
    let height = containerHeight;
    let left = 0;
    let top = 0;

    if (videoAspect > containerAspect) {
      height = containerWidth / videoAspect;
      top = (containerHeight - height) / 2;
    } else {
      width = containerHeight * videoAspect;
      left = (containerWidth - width) / 2;
    }

    setRenderedVideoBounds({ left, top, width, height });
  }, []);

  useEffect(() => {
    setVideoFailed(false);
    setRenderedVideoBounds(null);
  }, [activeSampleId]);

  useEffect(() => {
    if (!activeSampleId) return;
    if (activeVideoId === activeSampleId) return;
    setActiveVideoId(activeSampleId);
  }, [activeSampleId, activeVideoId, setActiveVideoId]);

  useEffect(() => {
    if (!activeSampleId) {
      setAnnotation(null);
      setError(null);
      setTimelinePlaying(false);
      return;
    }

    const cached = annotationCache[activeSampleId];
    if (cached) {
      setAnnotation(cached);
      setError(null);
      setIsLoading(false);
      return;
    }

    let cancelled = false;
    setIsLoading(true);
    setError(null);

    fetchAnnotations(activeSampleId)
      .then((data) => {
        if (cancelled) return;
        setAnnotation(data);
        cacheAnnotation(activeSampleId, data);
      })
      .catch((err) => {
        if (cancelled) return;
        setAnnotation(null);
        setError(err instanceof Error ? err.message : "Failed to load annotations");
      })
      .finally(() => {
        if (cancelled) return;
        setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeSampleId, annotationCache, cacheAnnotation, setTimelinePlaying]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    video.playbackRate = timelinePlaybackRate;

    const delta = Math.abs(video.currentTime - globalSeekTime);
    if (!isTimelinePlaying && delta > 0.08) {
      video.currentTime = globalSeekTime;
    }

    if (isTimelinePlaying) {
      video.play().catch((err) => {
        if (err.name !== "AbortError") throw err;
      });
    } else {
      video.pause();
    }
  }, [activeSampleId, globalSeekTime, isTimelinePlaying, timelinePlaybackRate]);

  useEffect(() => {
    const container = videoContainerRef.current;
    if (!container) return;

    const observer = new ResizeObserver(() => {
      updateRenderedVideoBounds();
    });
    observer.observe(container);

    return () => observer.disconnect();
  }, [activeSampleId, updateRenderedVideoBounds]);

  const carTrackBoxStyle = useMemo(() => {
    if (!annotation || !renderedVideoBounds) return null;

    const bbox = parseBbox(annotation.car_track_bbox);
    if (!bbox) return null;

    const [xmin, ymin, xmax, ymax] = bbox;
    const video = videoRef.current;

    const isNormalized = xmin >= 0 && ymin >= 0 && xmax <= 1 && ymax <= 1;

    let scaledXmin = xmin;
    let scaledYmin = ymin;
    let scaledXmax = xmax;
    let scaledYmax = ymax;

    if (isNormalized) {
      scaledXmin *= renderedVideoBounds.width;
      scaledYmin *= renderedVideoBounds.height;
      scaledXmax *= renderedVideoBounds.width;
      scaledYmax *= renderedVideoBounds.height;
    } else {
      const sourceWidth = video?.videoWidth ?? 0;
      const sourceHeight = video?.videoHeight ?? 0;
      if (sourceWidth <= 0 || sourceHeight <= 0) return null;

      scaledXmin = (xmin / sourceWidth) * renderedVideoBounds.width;
      scaledYmin = (ymin / sourceHeight) * renderedVideoBounds.height;
      scaledXmax = (xmax / sourceWidth) * renderedVideoBounds.width;
      scaledYmax = (ymax / sourceHeight) * renderedVideoBounds.height;
    }

    const clippedXmin = clamp(scaledXmin, 0, renderedVideoBounds.width);
    const clippedYmin = clamp(scaledYmin, 0, renderedVideoBounds.height);
    const clippedXmax = clamp(scaledXmax, 0, renderedVideoBounds.width);
    const clippedYmax = clamp(scaledYmax, 0, renderedVideoBounds.height);

    const width = clippedXmax - clippedXmin;
    const height = clippedYmax - clippedYmin;
    if (width <= 1 || height <= 1) return null;

    return {
      left: renderedVideoBounds.left + clippedXmin,
      top: renderedVideoBounds.top + clippedYmin,
      width,
      height,
    };
  }, [annotation, renderedVideoBounds]);

  if (!activeSampleId) {
    return (
      <Panel className={className}>
        <div className="flex-1 flex items-center justify-center text-sm text-muted-foreground px-6 text-center">
          Select a clip preview in the grid or scatter plot to open its video.
        </div>
      </Panel>
    );
  }

  return (
    <Panel className={className}>
      <div className="flex-1 min-h-0 bg-black/90">
        <div ref={videoContainerRef} className="relative h-full w-full">
          {!videoFailed ? (
            <>
              <video
                ref={videoRef}
                key={activeSampleId}
                src={getVideoUrl(activeSampleId)}
                preload="metadata"
                playsInline
                className="h-full w-full object-contain"
                onLoadedMetadata={(event) => {
                  const duration = event.currentTarget.duration || 0;
                  setVideoDuration(activeSampleId, duration);
                  if (globalSeekTime > duration && duration > 0) {
                    setGlobalSeekTime(duration);
                  }
                  updateRenderedVideoBounds();
                }}
                onTimeUpdate={(event) => {
                  if (!isTimelinePlaying) return;
                  setGlobalSeekTime(event.currentTarget.currentTime);
                }}
                onSeeked={(event) => {
                  setGlobalSeekTime(event.currentTarget.currentTime);
                }}
                onEnded={(event) => {
                  if (isTimelineLooping) {
                    event.currentTarget.currentTime = 0;
                    setGlobalSeekTime(0);
                    void event.currentTarget.play();
                    return;
                  }
                  setTimelinePlaying(false);
                }}
                onError={() => {
                  setVideoFailed(true);
                  setTimelinePlaying(false);
                }}
              />
              {carTrackBoxStyle ? (
                <div
                  className="pointer-events-none absolute border-2 border-blue-400 shadow-[0_0_0_1px_rgba(15,23,42,0.85)]"
                  style={carTrackBoxStyle}
                />
              ) : null}
            </>
          ) : (
            <div className="h-full w-full flex items-center justify-center text-sm text-muted-foreground px-6 text-center">
              Video failed to load for this clip.
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-border px-3 py-2 space-y-2 text-xs max-h-[42%] min-h-0 overflow-y-auto panel-scroll">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-muted px-2 py-0.5">aesthetic: {formatScore(annotation?.aesthetic_score ?? null)}</span>
          <span className="rounded bg-muted px-2 py-0.5">motion: {formatScore(annotation?.motion_score ?? null)}</span>
          <span className="rounded bg-muted px-2 py-0.5">
            dedup: {annotation?.dedup_status ?? "unknown"}
          </span>
          <span className="rounded bg-muted px-2 py-0.5">
            sim: {formatScore(annotation?.cosine_sim_score ?? null)}
          </span>
          {annotation?.car_track_id ? (
            <>
              <span className="rounded bg-muted px-2 py-0.5">track: {annotation.car_track_id}</span>
              <span className="rounded bg-muted px-2 py-0.5">
                step: {formatTrackStep(annotation.car_track_step, annotation.car_track_length)}
              </span>
              <span className="rounded bg-muted px-2 py-0.5">
                speed(px): {formatScore(annotation.car_track_speed_px ?? null)}
              </span>
            </>
          ) : null}
        </div>

        {isLoading ? (
          <div className="text-muted-foreground">Loading annotations…</div>
        ) : error ? (
          <div className="text-destructive">{error}</div>
        ) : (
          <>
            <div className="text-foreground leading-relaxed">
              {annotation?.caption ?? annotation?.raw_caption ?? "No caption available."}
            </div>
            {annotation?.reasoning ? (
              <details className="text-muted-foreground">
                <summary className="cursor-pointer">Reasoning</summary>
                <div className="mt-1 whitespace-pre-wrap leading-relaxed">{annotation.reasoning}</div>
              </details>
            ) : null}
            {annotation?.car_track_signal ? (
              <div className="rounded bg-muted px-2 py-1 text-muted-foreground">
                {annotation.car_track_signal}
              </div>
            ) : null}
            {annotation?.car_track_id ? (
              <TrackSequenceViewer
                trackId={annotation.car_track_id}
                activeSampleId={activeSampleId}
              />
            ) : null}
          </>
        )}
      </div>
    </Panel>
  );
}
