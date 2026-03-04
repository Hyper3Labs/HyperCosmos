"use client";

import { useMemo } from "react";
import {
  Pause,
  Play,
  Repeat,
  Square,
  SkipBack,
  SkipForward,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useStore } from "@/store/useStore";
import { Panel } from "./Panel";

const PLAYBACK_RATES = [0.5, 0.75, 1, 1.25, 1.5, 2] as const;
const STEP_SECONDS = 1;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function TimelinePanel() {
  const {
    activeVideoId,
    globalSeekTime,
    setGlobalSeekTime,
    isTimelinePlaying,
    setTimelinePlaying,
    isTimelineLooping,
    setTimelineLooping,
    videoDurations,
    timelinePlaybackRate,
    setTimelinePlaybackRate,
  } = useStore();

  const duration = useMemo(() => {
    if (!activeVideoId) return 0;
    return videoDurations[activeVideoId] ?? 0;
  }, [activeVideoId, videoDurations]);

  const canSeek = Boolean(activeVideoId) && duration > 0;
  const currentTime = canSeek ? clamp(globalSeekTime, 0, duration) : 0;
  const progressPercent = canSeek && duration > 0 ? (currentTime / duration) * 100 : 0;

  const seekTo = (time: number) => {
    if (!canSeek) return;
    setGlobalSeekTime(clamp(time, 0, duration));
  };

  const stepBy = (delta: number) => {
    if (!canSeek) return;
    seekTo(globalSeekTime + delta);
  };

  const stop = () => {
    setTimelinePlaying(false);
    if (canSeek) seekTo(0);
  };

  return (
    <Panel className="h-full">
      <div className="border-b border-border px-3 py-1.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-7 w-7 text-muted-foreground hover:text-foreground"
            onClick={stop}
            disabled={!activeVideoId}
            title="Stop"
          >
            <Square className="h-3.5 w-3.5" />
          </Button>

          <Button
            type="button"
            variant="secondary"
            size="icon"
            className="h-7 w-7"
            onClick={() => setTimelinePlaying(!isTimelinePlaying)}
            disabled={!activeVideoId}
            title={isTimelinePlaying ? "Pause" : "Play"}
          >
            {isTimelinePlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          </Button>

          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-7 w-7 text-muted-foreground hover:text-foreground"
            onClick={() => stepBy(-STEP_SECONDS)}
            disabled={!canSeek}
            title="Step back"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </Button>

          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-7 w-7 text-muted-foreground hover:text-foreground"
            onClick={() => stepBy(STEP_SECONDS)}
            disabled={!canSeek}
            title="Step forward"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </Button>

          <Button
            type="button"
            variant={isTimelineLooping ? "secondary" : "ghost"}
            size="icon"
            className={cn(
              "h-7 w-7",
              isTimelineLooping
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground"
            )}
            onClick={() => setTimelineLooping(!isTimelineLooping)}
            disabled={!activeVideoId}
            title="Loop"
          >
            <Repeat className="h-3.5 w-3.5" />
          </Button>

          <div className="ml-2 flex items-baseline gap-1 font-mono tabular-nums text-[12px]">
            <span className="text-foreground">{formatTime(currentTime)}</span>
            <span className="text-muted-foreground">/</span>
            <span className="text-muted-foreground">{formatTime(duration)}</span>
          </div>
        </div>

        <div className="ml-auto flex items-center gap-2">
          <span
            className={cn(
              "rounded px-1.5 py-0.5 text-[10px] font-medium",
              canSeek ? "bg-primary/15 text-primary" : "bg-muted text-muted-foreground"
            )}
          >
            {canSeek ? "Synced" : "Idle"}
          </span>
          <span
            className="max-w-[280px] truncate text-[10px] text-muted-foreground"
            title={activeVideoId ?? "No clip selected"}
          >
            {activeVideoId ? `clip: ${activeVideoId}` : "Select a clip to enable timeline controls"}
          </span>
          <div className="flex items-center gap-1.5">
            <span className="text-[10px] uppercase tracking-wide text-muted-foreground">Speed</span>
            <select
              value={String(timelinePlaybackRate)}
              onChange={(event) => setTimelinePlaybackRate(Number(event.target.value))}
              disabled={!activeVideoId}
              className="h-7 rounded-md border border-border bg-background px-2 text-[11px] text-foreground disabled:opacity-50"
              title="Playback speed"
            >
              {PLAYBACK_RATES.map((rate) => (
                <option key={rate} value={rate}>
                  {rate}x
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      <div className="flex-1 min-h-0 px-3 py-2 flex flex-col gap-1">
        <div className="space-y-1">
          <input
            type="range"
            min={0}
            max={canSeek ? duration : 1}
            step={0.01}
            value={currentTime}
            onChange={(event) => seekTo(Number(event.target.value))}
            disabled={!canSeek}
            className="h-5 w-full cursor-pointer accent-primary disabled:cursor-not-allowed disabled:opacity-50"
            aria-label="Timeline seek"
          />

          <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
            <div
              className="h-full bg-primary/70 transition-[width] duration-150 ease-out"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>
      </div>
    </Panel>
  );
}
