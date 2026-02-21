"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Panel } from "./Panel";
import { fetchAnnotations, getVideoUrl } from "@/lib/api";
import { useStore } from "@/store/useStore";
import type { VideoAnnotation } from "@/types";

interface VideoPanelProps {
  className?: string;
  sampleId?: string;
}

function formatScore(value: number | null): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(2);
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
    setVideoDuration,
    annotationCache,
    cacheAnnotation,
  } = useStore();

  const videoRef = useRef<HTMLVideoElement | null>(null);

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

  useEffect(() => {
    setVideoFailed(false);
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

    const delta = Math.abs(video.currentTime - globalSeekTime);
    if (!isTimelinePlaying && delta > 0.08) {
      video.currentTime = globalSeekTime;
    }

    if (isTimelinePlaying) {
      void video.play();
    } else {
      video.pause();
    }
  }, [activeSampleId, globalSeekTime, isTimelinePlaying]);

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
        {!videoFailed ? (
          <video
            ref={videoRef}
            key={activeSampleId}
            src={getVideoUrl(activeSampleId)}
            controls
            preload="metadata"
            className="h-full w-full object-contain"
            onLoadedMetadata={(event) => {
              const duration = event.currentTarget.duration || 0;
              setVideoDuration(activeSampleId, duration);
              if (globalSeekTime > duration && duration > 0) {
                setGlobalSeekTime(duration);
              }
            }}
            onTimeUpdate={(event) => {
              if (!isTimelinePlaying) return;
              setGlobalSeekTime(event.currentTarget.currentTime);
            }}
            onSeeked={(event) => {
              setGlobalSeekTime(event.currentTarget.currentTime);
            }}
            onEnded={() => setTimelinePlaying(false)}
            onError={() => {
              setVideoFailed(true);
              setTimelinePlaying(false);
            }}
          />
        ) : (
          <div className="h-full w-full flex items-center justify-center text-sm text-muted-foreground px-6 text-center">
            Video failed to load for this clip.
          </div>
        )}
      </div>

      <div className="border-t border-border px-3 py-2 space-y-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-muted px-2 py-0.5">aesthetic: {formatScore(annotation?.aesthetic_score ?? null)}</span>
          <span className="rounded bg-muted px-2 py-0.5">motion: {formatScore(annotation?.motion_score ?? null)}</span>
          <span className="rounded bg-muted px-2 py-0.5">
            dedup: {annotation?.dedup_status ?? "unknown"}
          </span>
          <span className="rounded bg-muted px-2 py-0.5">
            sim: {formatScore(annotation?.cosine_sim_score ?? null)}
          </span>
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
          </>
        )}
      </div>
    </Panel>
  );
}
