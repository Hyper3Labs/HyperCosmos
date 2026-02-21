"use client";

import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { useMemo } from "react";
import { useStore } from "@/store/useStore";

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function GlobalSeekBar() {
  const {
    activeVideoId,
    globalSeekTime,
    setGlobalSeekTime,
    isTimelinePlaying,
    setTimelinePlaying,
    videoDurations,
  } = useStore();

  const duration = useMemo(() => {
    if (!activeVideoId) return 0;
    return videoDurations[activeVideoId] ?? 0;
  }, [activeVideoId, videoDurations]);

  const canSeek = Boolean(activeVideoId) && duration > 0;

  const jump = (delta: number) => {
    if (!canSeek) return;
    const next = Math.max(0, Math.min(duration, globalSeekTime + delta));
    setGlobalSeekTime(next);
  };

  return (
    <div className="h-8 border-b border-border bg-card px-2 flex items-center gap-2 text-[11px] text-muted-foreground">
      <button
        type="button"
        className="h-6 w-6 rounded hover:bg-muted/50 disabled:opacity-40 disabled:hover:bg-transparent flex items-center justify-center"
        onClick={() => setTimelinePlaying(!isTimelinePlaying)}
        disabled={!activeVideoId}
        title={isTimelinePlaying ? "Pause" : "Play"}
      >
        {isTimelinePlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
      </button>

      <button
        type="button"
        className="h-6 w-6 rounded hover:bg-muted/50 disabled:opacity-40 disabled:hover:bg-transparent flex items-center justify-center"
        onClick={() => jump(-5)}
        disabled={!canSeek}
        title="Back 5s"
      >
        <SkipBack className="h-3.5 w-3.5" />
      </button>

      <button
        type="button"
        className="h-6 w-6 rounded hover:bg-muted/50 disabled:opacity-40 disabled:hover:bg-transparent flex items-center justify-center"
        onClick={() => jump(5)}
        disabled={!canSeek}
        title="Forward 5s"
      >
        <SkipForward className="h-3.5 w-3.5" />
      </button>

      <span className="font-mono tabular-nums min-w-[40px] text-right">
        {formatTime(globalSeekTime)}
      </span>

      <input
        type="range"
        min={0}
        max={canSeek ? duration : 1}
        step={0.01}
        value={canSeek ? Math.min(globalSeekTime, duration) : 0}
        onChange={(event) => setGlobalSeekTime(Number(event.target.value))}
        disabled={!canSeek}
        className="flex-1 accent-primary disabled:opacity-50"
      />

      <span className="font-mono tabular-nums min-w-[40px]">{formatTime(duration)}</span>

      <div className="truncate max-w-[260px] text-[10px]">
        {activeVideoId ? `active: ${activeVideoId}` : "Select a video sample to enable global timeline"}
      </div>
    </div>
  );
}
