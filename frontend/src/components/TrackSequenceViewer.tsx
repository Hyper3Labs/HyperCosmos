"use client";

import { useEffect, useState, useRef } from "react";
import { fetchTrackSequence, getPreviewUrl } from "@/lib/api";
import type { Sample } from "@/types";
import { useStore } from "@/store/useStore";
import { Play, Square, ChevronRight } from "lucide-react";

interface TrackSequenceViewerProps {
  trackId: string;
  activeSampleId: string;
}

export function TrackSequenceViewer({ trackId, activeSampleId }: TrackSequenceViewerProps) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  
  const { setActiveVideoId } = useStore();
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError(null);

    fetchTrackSequence(trackId)
      .then((data) => {
        if (cancelled) return;
        setSamples(data.samples);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load track sequence");
      })
      .finally(() => {
        if (cancelled) return;
        setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [trackId]);

  // Auto-scroll to active sample
  useEffect(() => {
    if (!scrollRef.current || samples.length === 0) return;
    const activeIndex = samples.findIndex(s => s.id === activeSampleId);
    if (activeIndex >= 0) {
      const container = scrollRef.current;
      const itemWidth = 80 + 8; // w-20 (80px) + gap-2 (8px)
      const scrollPosition = activeIndex * itemWidth - container.clientWidth / 2 + itemWidth / 2;
      container.scrollTo({ left: scrollPosition, behavior: "smooth" });
    }
  }, [activeSampleId, samples]);

  // Playback logic
  useEffect(() => {
    if (!isPlaying || samples.length === 0) return;

    const activeIndex = samples.findIndex(s => s.id === activeSampleId);
    const nextIndex = activeIndex + 1;

    if (nextIndex >= samples.length) {
      setIsPlaying(false);
      return;
    }

    const timer = setTimeout(() => {
      setActiveVideoId(samples[nextIndex].id);
    }, 1000); // 1 second per crop

    return () => clearTimeout(timer);
  }, [isPlaying, activeSampleId, samples, setActiveVideoId]);

  if (isLoading) {
    return <div className="text-xs text-muted-foreground py-2">Loading track sequence...</div>;
  }

  if (error) {
    return <div className="text-xs text-destructive py-2">{error}</div>;
  }

  if (samples.length === 0) return null;

  return (
    <div className="mt-3 border border-border rounded-md bg-black/20 overflow-hidden flex flex-col">
      <div className="flex items-center justify-between px-2 py-1.5 bg-muted/50 border-b border-border">
        <div className="flex items-center gap-2 text-xs font-medium text-foreground">
          <span className="flex h-2 w-2 rounded-full bg-blue-500 animate-pulse"></span>
          Track Sequence ({samples.length} frames)
        </div>
        <button
          onClick={() => {
            if (!isPlaying) {
              // If at the end, restart from beginning
              const activeIndex = samples.findIndex(s => s.id === activeSampleId);
              if (activeIndex === samples.length - 1) {
                setActiveVideoId(samples[0].id);
              }
            }
            setIsPlaying(!isPlaying);
          }}
          className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-medium rounded bg-blue-500/20 text-blue-400 hover:bg-blue-500/30 transition-colors"
        >
          {isPlaying ? (
            <>
              <Square className="w-3 h-3" /> Stop
            </>
          ) : (
            <>
              <Play className="w-3 h-3" /> Play Track
            </>
          )}
        </button>
      </div>
      
      <div 
        ref={scrollRef}
        className="flex gap-2 p-2 overflow-x-auto scrollbar-thin scrollbar-thumb-border scrollbar-track-transparent"
      >
        {samples.map((sample, idx) => {
          const isActive = sample.id === activeSampleId;
          return (
            <div key={sample.id} className="flex items-center gap-2 shrink-0">
              <button
                onClick={() => {
                  setIsPlaying(false);
                  setActiveVideoId(sample.id);
                }}
                className={`relative w-20 h-20 rounded overflow-hidden border-2 transition-all ${
                  isActive ? "border-blue-500 scale-105 z-10 shadow-[0_0_10px_rgba(59,130,246,0.5)]" : "border-transparent opacity-60 hover:opacity-100"
                }`}
              >
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={getPreviewUrl(sample.id)}
                  alt={`Frame ${idx + 1}`}
                  className="w-full h-full object-cover"
                  loading="lazy"
                />
                <div className="absolute bottom-0 left-0 right-0 bg-black/60 text-[9px] text-white px-1 py-0.5 text-center">
                  Step {idx + 1}
                </div>
              </button>
              {idx < samples.length - 1 && (
                <ChevronRight className="w-3 h-3 text-muted-foreground/50 shrink-0" />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
