"use client";

import React from "react";
import { useStore } from "@/store/useStore";
import { fetchCurationStats } from "@/lib/api";
import { Panel } from "./Panel";
import { PanelHeader } from "./PanelHeader";
import { Search, Tag } from "lucide-react";
import { cn } from "@/lib/utils";
import { FALLBACK_LABEL_COLOR, MISSING_LABEL_COLOR, normalizeLabel } from "@/lib/labelColors";
import { useLabelLegend } from "./useLabelLegend";

interface ExplorerPanelProps {
  className?: string;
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

export function ExplorerPanel({ className }: ExplorerPanelProps) {
  const {
    datasetInfo,
    embeddingsByLayoutKey,
    activeLayoutKey,
    labelFilter,
    setLabelFilter,
    curationQuery,
    setCurationQuery,
    setCurationFilters,
    sampleTagCounts,
    setSampleTagCounts,
  } = useStore();
  const [labelSearch, setLabelSearch] = React.useState("");
  const [isSearchOpen, setIsSearchOpen] = React.useState(false);
  const searchInputRef = React.useRef<HTMLInputElement>(null);

  const resolvedLayoutKey =
    activeLayoutKey ?? datasetInfo?.layouts?.[0]?.layout_key ?? null;
  const embeddings = resolvedLayoutKey
    ? embeddingsByLayoutKey[resolvedLayoutKey] ?? null
    : null;

  const {
    labelCounts,
    labelColorMap,
    legendLabels,
  } = useLabelLegend({ datasetInfo, embeddings, labelSearch, labelFilter });

  const hasCounts = labelCounts.size > 0;

  const activeLabel = labelFilter ? normalizeLabel(labelFilter) : null;
  const activeTagFilters = React.useMemo(() => {
    const tags = curationQuery?.include_tags_any ?? [];
    return new Set(tags.map(normalizeTagToken).filter((tag) => tag.length > 0));
  }, [curationQuery]);

  const tagEntries = React.useMemo(() => {
    const query = labelSearch.trim().toLowerCase();
    const entries = Object.entries(sampleTagCounts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    if (!query) return entries;
    return entries.filter(([tag]) => tag.includes(query));
  }, [labelSearch, sampleTagCounts]);

  const toggleTagFilter = React.useCallback(
    (tag: string) => {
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
      setCurationFilters({ includeTagsAny: includeTagsAny.join(", ") });

      const nextQuery = {
        ...currentQuery,
        include_tags_any: includeTagsAny.length > 0 ? includeTagsAny : undefined,
        offset: 0,
      };

      setCurationQuery(hasMeaningfulCurationFilters(nextQuery) ? nextQuery : null);
    },
    [curationQuery, setCurationFilters, setCurationQuery]
  );

  React.useEffect(() => {
    let cancelled = false;

    fetchCurationStats()
      .then((data) => {
        if (cancelled) return;
        setSampleTagCounts(data.tag_counts ?? {});
      })
      .catch(() => {
        if (cancelled) return;
        setSampleTagCounts({});
      });

    return () => {
      cancelled = true;
    };
  }, [datasetInfo?.name, setSampleTagCounts]);

  // Focus search input when opened
  React.useEffect(() => {
    if (isSearchOpen && searchInputRef.current) {
      searchInputRef.current.focus();
    }
  }, [isSearchOpen]);

  const handleSearchToggle = () => {
    setIsSearchOpen(!isSearchOpen);
    if (isSearchOpen) {
      setLabelSearch("");
    }
  };

  return (
    <Panel className={cn("h-full flex flex-col", className)}>
      <PanelHeader title="Labels" icon={<Tag className="h-3.5 w-3.5" />}>
        {/* Search toggle button in header toolbar */}
        <button
          onClick={handleSearchToggle}
          className={cn(
            "h-6 w-6 flex items-center justify-center rounded text-muted-foreground/60 hover:text-muted-foreground hover:bg-muted/50 transition-colors",
            isSearchOpen && "text-muted-foreground bg-muted/50"
          )}
          title="Filter labels"
        >
          <Search className="h-3 w-3" />
        </button>
      </PanelHeader>

      {/* Search input - shown when search is toggled */}
      {isSearchOpen && (
        <div className="px-2 py-1 border-b border-border">
          <input
            ref={searchInputRef}
            value={labelSearch}
            onChange={(e) => setLabelSearch(e.target.value)}
            placeholder="Filter labels..."
            className="w-full h-6 px-2 rounded bg-background border border-border text-[12px] leading-[16px] text-foreground placeholder:text-muted-foreground/50 outline-none focus:ring-1 focus:ring-ring focus:border-ring"
          />
        </div>
      )}

      {/* Scrollable labels list */}
      <div className="flex-1 min-h-0 overflow-auto panel-scroll">
        <div className="py-1 space-y-3">
          <div>
            <div className="px-2 pb-1 text-[10px] uppercase tracking-wide text-muted-foreground/60">Labels</div>
            {legendLabels.length === 0 ? (
              <div className="px-2 py-2 text-[11px] text-muted-foreground/50">
                No labels available
              </div>
            ) : (
              <div className="space-y-px">
                {legendLabels.map((label) => {
                  const color =
                    label === "undefined"
                      ? MISSING_LABEL_COLOR
                      : labelColorMap[label] ?? FALLBACK_LABEL_COLOR;
                  const normalized = normalizeLabel(label);
                  const isActive = activeLabel === normalized;
                  const isDimmed = activeLabel && !isActive;

                  return (
                    <button
                      key={label}
                      type="button"
                      onClick={() => setLabelFilter(isActive ? null : normalized)}
                      className={cn(
                        "flex items-center gap-2 w-full h-6 px-2 text-[12px] leading-[16px] text-left text-muted-foreground hover:text-foreground",
                        "hover:bg-muted/40 transition-colors",
                        isActive && "bg-muted/60 text-foreground",
                        isDimmed && "opacity-40"
                      )}
                    >
                      <span
                        className="w-2 h-2 rounded-full flex-shrink-0"
                        style={{ backgroundColor: color }}
                      />
                      <span className="truncate flex-1" title={label}>
                        {label}
                      </span>
                      {hasCounts && (
                        <span className="text-[10px] text-muted-foreground/50 font-mono tabular-nums flex-shrink-0">
                          {labelCounts.get(label) ?? 0}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div>
            <div className="px-2 pb-1 text-[10px] uppercase tracking-wide text-muted-foreground/60">Tags</div>
            {tagEntries.length === 0 ? (
              <div className="px-2 py-2 text-[11px] text-muted-foreground/50">
                No tags available
              </div>
            ) : (
              <div className="space-y-px">
                {tagEntries.map(([tag, count]) => {
                  const isActive = activeTagFilters.has(normalizeTagToken(tag));
                  return (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => toggleTagFilter(tag)}
                      className={cn(
                        "flex items-center gap-2 w-full h-6 px-2 text-[12px] leading-[16px] text-left text-muted-foreground hover:text-foreground",
                        "hover:bg-muted/40 transition-colors",
                        isActive && "bg-muted/60 text-foreground"
                      )}
                    >
                      <span className="w-2 h-2 rounded-full flex-shrink-0 bg-primary/80" />
                      <span className="truncate flex-1" title={tag}>
                        {tag}
                      </span>
                      <span className="text-[10px] text-muted-foreground/50 font-mono tabular-nums flex-shrink-0">
                        {count}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </Panel>
  );
}
