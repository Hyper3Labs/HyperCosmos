import { create } from "zustand";
import type {
  CurationFilterRequest,
  DatasetInfo,
  EmbeddingsData,
  Sample,
  VideoAnnotation,
} from "@/types";
import { normalizeLabel } from "@/lib/labelColors";

type SelectionSource = "scatter" | "grid" | "lasso" | "label" | "curation" | null;

export interface CurationFilterState {
  minAestheticScore: number;
  minMotionScore: number;
  maxCosineSimilarity: number;
  captionQuery: string;
  dedupStatus: "all" | "kept" | "removed" | "unknown";
  includeTagsAny: string;
  includeTagsAll: string;
  excludeTagsAny: string;
}

const DEFAULT_CURATION_FILTERS: CurationFilterState = {
  minAestheticScore: 0,
  minMotionScore: 0,
  maxCosineSimilarity: 1,
  captionQuery: "",
  dedupStatus: "all",
  includeTagsAny: "",
  includeTagsAll: "",
  excludeTagsAny: "",
};

function computeLabelSelection(embeddings: EmbeddingsData, label: string): Set<string> {
  const target = normalizeLabel(label);
  const ids = new Set<string>();
  for (let i = 0; i < embeddings.labels.length; i++) {
    if (normalizeLabel(embeddings.labels[i]) === target) {
      ids.add(embeddings.ids[i]);
    }
  }
  return ids;
}

interface AppState {
  leftPanelOpen: boolean;
  rightPanelOpen: boolean;
  bottomPanelOpen: boolean;
  setLeftPanelOpen: (open: boolean) => void;
  setRightPanelOpen: (open: boolean) => void;
  setBottomPanelOpen: (open: boolean) => void;

  datasetInfo: DatasetInfo | null;
  setDatasetInfo: (info: DatasetInfo) => void;

  samples: Sample[];
  totalSamples: number;
  samplesLoaded: number;
  setSamples: (samples: Sample[], total: number) => void;
  appendSamples: (samples: Sample[]) => void;
  addSamplesIfMissing: (samples: Sample[]) => void;
  applySampleTags: (sampleTags: Record<string, string[]>) => void;

  embeddingsByLayoutKey: Record<string, EmbeddingsData>;
  setEmbeddingsForLayout: (layoutKey: string, data: EmbeddingsData) => void;

  activeLayoutKey: string | null;
  setActiveLayoutKey: (layoutKey: string | null) => void;

  labelFilter: string | null;
  setLabelFilter: (label: string | null) => void;

  selectedIds: Set<string>;
  isLassoSelection: boolean;
  selectionSource: SelectionSource;
  setSelectedIds: (ids: Set<string>, source?: "scatter" | "grid" | "label" | "curation") => void;
  toggleSelection: (id: string) => void;
  addToSelection: (ids: string[]) => void;
  clearSelection: () => void;

  lassoQuery: { layoutKey: string; polygon: number[] } | null;
  lassoSamples: Sample[];
  lassoTotal: number;
  lassoIsLoading: boolean;
  beginLassoSelection: (query: { layoutKey: string; polygon: number[] }) => void;
  setLassoResults: (samples: Sample[], total: number, append?: boolean) => void;
  clearLassoSelection: () => void;

  activeVideoId: string | null;
  setActiveVideoId: (id: string | null) => void;
  globalSeekTime: number;
  setGlobalSeekTime: (seconds: number) => void;
  isTimelinePlaying: boolean;
  setTimelinePlaying: (playing: boolean) => void;
  isTimelineLooping: boolean;
  setTimelineLooping: (looping: boolean) => void;
  timelinePlaybackRate: number;
  setTimelinePlaybackRate: (rate: number) => void;
  videoDurations: Record<string, number>;
  setVideoDuration: (sampleId: string, duration: number) => void;
  previewVideoId: string | null;
  setPreviewVideoId: (sampleId: string | null) => void;

  curationFilters: CurationFilterState;
  setCurationFilters: (patch: Partial<CurationFilterState>) => void;
  resetCurationFilters: () => void;
  curationQuery: CurationFilterRequest | null;
  setCurationQuery: (query: CurationFilterRequest | null) => void;
  sampleTagCounts: Record<string, number>;
  setSampleTagCounts: (counts: Record<string, number>) => void;

  annotationCache: Record<string, VideoAnnotation>;
  cacheAnnotation: (sampleId: string, annotation: VideoAnnotation) => void;

  hoveredId: string | null;
  setHoveredId: (id: string | null) => void;

  isLoading: boolean;
  setIsLoading: (loading: boolean) => void;

  error: string | null;
  setError: (error: string | null) => void;
}

export const useStore = create<AppState>((set) => ({
  leftPanelOpen: false,
  rightPanelOpen: false,
  bottomPanelOpen: false,
  setLeftPanelOpen: (open) => set({ leftPanelOpen: open }),
  setRightPanelOpen: (open) => set({ rightPanelOpen: open }),
  setBottomPanelOpen: (open) => set({ bottomPanelOpen: open }),

  datasetInfo: null,
  setDatasetInfo: (info) => set({ datasetInfo: info }),

  samples: [],
  totalSamples: 0,
  samplesLoaded: 0,
  setSamples: (samples, total) => set({ samples, totalSamples: total, samplesLoaded: samples.length }),
  appendSamples: (newSamples) =>
    set((state) => {
      const existingIds = new Set(state.samples.map((s) => s.id));
      const toAdd = newSamples.filter((s) => !existingIds.has(s.id));
      const samplesLoaded = state.samplesLoaded + newSamples.length;
      if (toAdd.length === 0) return { samplesLoaded };
      return { samples: [...state.samples, ...toAdd], samplesLoaded };
    }),
  addSamplesIfMissing: (newSamples) =>
    set((state) => {
      const existingIds = new Set(state.samples.map((s) => s.id));
      const toAdd = newSamples.filter((s) => !existingIds.has(s.id));
      if (toAdd.length === 0) return state;
      return { samples: [...state.samples, ...toAdd] };
    }),
  applySampleTags: (sampleTags) =>
    set((state) => {
      const sampleIds = Object.keys(sampleTags);
      if (sampleIds.length === 0) return state;

      const patchSamples = (items: Sample[]) =>
        items.map((sample) => {
          const nextTags = sampleTags[sample.id];
          if (nextTags === undefined) return sample;
          return {
            ...sample,
            tags: nextTags,
            metadata: {
              ...sample.metadata,
              _hyperview_tags: nextTags,
            },
          };
        });

      return {
        samples: patchSamples(state.samples),
        lassoSamples: patchSamples(state.lassoSamples),
      };
    }),

  embeddingsByLayoutKey: {},
  setEmbeddingsForLayout: (layoutKey, data) =>
    set((state) => {
      const selectionUpdate =
        state.labelFilter &&
        state.selectionSource === "label" &&
        state.activeLayoutKey === layoutKey
          ? {
              selectedIds: computeLabelSelection(data, state.labelFilter),
              selectionSource: "label" as const,
            }
          : {};

      return {
        embeddingsByLayoutKey: { ...state.embeddingsByLayoutKey, [layoutKey]: data },
        ...selectionUpdate,
      };
    }),

  activeLayoutKey: null,
  setActiveLayoutKey: (layoutKey) =>
    set((state) => {
      if (!layoutKey) return { activeLayoutKey: null };
      if (!state.labelFilter || state.selectionSource !== "label") {
        return { activeLayoutKey: layoutKey };
      }

      const embeddings = state.embeddingsByLayoutKey[layoutKey];
      if (!embeddings) {
        return {
          activeLayoutKey: layoutKey,
          selectedIds: new Set<string>(),
          selectionSource: "label",
        };
      }

      return {
        activeLayoutKey: layoutKey,
        selectedIds: computeLabelSelection(embeddings, state.labelFilter),
        selectionSource: "label",
      };
    }),

  labelFilter: null,
  setLabelFilter: (label) =>
    set((state) => {
      const nextLabel = label ? normalizeLabel(label) : null;
      const nextState: Partial<AppState> = { labelFilter: nextLabel };

      if (nextLabel) {
        const layoutKey = state.activeLayoutKey;
        const embeddings = layoutKey ? state.embeddingsByLayoutKey[layoutKey] : null;
        nextState.selectedIds = embeddings ? computeLabelSelection(embeddings, nextLabel) : new Set<string>();
        nextState.selectionSource = "label";
        nextState.isLassoSelection = false;
        nextState.lassoQuery = null;
        nextState.lassoSamples = [];
        nextState.lassoTotal = 0;
        nextState.lassoIsLoading = false;
      } else if (state.selectionSource === "label") {
        nextState.selectedIds = new Set<string>();
        nextState.selectionSource = null;
      }

      return nextState;
    }),

  selectedIds: new Set<string>(),
  isLassoSelection: false,
  selectionSource: null,
  setSelectedIds: (ids, source = "grid") =>
    set((state) => {
      const nextActive =
        ids.size > 0 && source !== "label"
          ? (Array.from(ids)[0] ?? state.activeVideoId)
          : state.activeVideoId;

      return {
        selectedIds: ids,
        selectionSource: ids.size > 0 ? source : null,
        isLassoSelection: false,
        lassoQuery: null,
        lassoSamples: [],
        lassoTotal: 0,
        lassoIsLoading: false,
        activeVideoId: nextActive,
      };
    }),
  toggleSelection: (id) =>
    set((state) => {
      const newSet = new Set(state.selectedIds);
      if (newSet.has(id)) {
        newSet.delete(id);
      } else {
        newSet.add(id);
      }
      return {
        selectedIds: newSet,
        selectionSource: newSet.size > 0 ? "grid" : null,
        isLassoSelection: false,
        lassoQuery: null,
        lassoSamples: [],
        lassoTotal: 0,
        lassoIsLoading: false,
        activeVideoId:
          newSet.size > 0
            ? (newSet.has(id) ? id : (Array.from(newSet)[0] ?? state.activeVideoId))
            : state.activeVideoId,
      };
    }),
  addToSelection: (ids) =>
    set((state) => {
      const newSet = new Set(state.selectedIds);
      ids.forEach((id) => newSet.add(id));
      return {
        selectedIds: newSet,
        selectionSource: newSet.size > 0 ? "grid" : null,
        isLassoSelection: false,
        lassoQuery: null,
        lassoSamples: [],
        lassoTotal: 0,
        lassoIsLoading: false,
        activeVideoId: ids[ids.length - 1] ?? state.activeVideoId,
      };
    }),
  clearSelection: () =>
    set({
      selectedIds: new Set<string>(),
      selectionSource: null,
      isLassoSelection: false,
      lassoQuery: null,
      lassoSamples: [],
      lassoTotal: 0,
      lassoIsLoading: false,
    }),

  lassoQuery: null,
  lassoSamples: [],
  lassoTotal: 0,
  lassoIsLoading: false,
  beginLassoSelection: (query) =>
    set({
      isLassoSelection: true,
      selectedIds: new Set<string>(),
      selectionSource: "lasso",
      lassoQuery: query,
      lassoSamples: [],
      lassoTotal: 0,
      lassoIsLoading: true,
    }),
  setLassoResults: (samples, total, append = false) =>
    set((state) => {
      const merged = append ? [...state.lassoSamples, ...samples] : samples;
      const deduped: Sample[] = [];
      const seen = new Set<string>();
      for (const sample of merged) {
        if (seen.has(sample.id)) continue;
        seen.add(sample.id);
        deduped.push(sample);
      }

      const selectedIds = new Set(deduped.map((sample) => sample.id));

      return {
        lassoSamples: deduped,
        lassoTotal: total,
        lassoIsLoading: false,
        selectedIds,
        selectionSource: selectedIds.size > 0 ? "lasso" : state.selectionSource,
        activeVideoId: deduped[0]?.id ?? state.activeVideoId,
      };
    }),
  clearLassoSelection: () =>
    set({
      isLassoSelection: false,
      selectionSource: null,
      lassoQuery: null,
      lassoSamples: [],
      lassoTotal: 0,
      lassoIsLoading: false,
    }),

  activeVideoId: null,
  setActiveVideoId: (id) => set({ activeVideoId: id }),
  globalSeekTime: 0,
  setGlobalSeekTime: (seconds) => set({ globalSeekTime: Math.max(0, seconds) }),
  isTimelinePlaying: false,
  setTimelinePlaying: (playing) => set({ isTimelinePlaying: playing }),
  isTimelineLooping: false,
  setTimelineLooping: (looping) => set({ isTimelineLooping: looping }),
  timelinePlaybackRate: 1,
  setTimelinePlaybackRate: (rate) => set({ timelinePlaybackRate: Math.max(0.25, Math.min(4, rate)) }),
  videoDurations: {},
  setVideoDuration: (sampleId, duration) =>
    set((state) => ({
      videoDurations: {
        ...state.videoDurations,
        [sampleId]: Math.max(0, duration),
      },
    })),
  previewVideoId: null,
  setPreviewVideoId: (sampleId) => set({ previewVideoId: sampleId }),

  curationFilters: DEFAULT_CURATION_FILTERS,
  setCurationFilters: (patch) =>
    set((state) => ({ curationFilters: { ...state.curationFilters, ...patch } })),
  resetCurationFilters: () => set({ curationFilters: { ...DEFAULT_CURATION_FILTERS }, curationQuery: null }),
  curationQuery: null,
  setCurationQuery: (query) =>
    set({
      curationQuery: query,
      isLassoSelection: false,
      lassoQuery: null,
      lassoSamples: [],
      lassoTotal: 0,
      lassoIsLoading: false,
      selectionSource: query ? "curation" : null,
    }),
  sampleTagCounts: {},
  setSampleTagCounts: (counts) => set({ sampleTagCounts: counts }),

  annotationCache: {},
  cacheAnnotation: (sampleId, annotation) =>
    set((state) => ({
      annotationCache: {
        ...state.annotationCache,
        [sampleId]: annotation,
      },
    })),

  hoveredId: null,
  setHoveredId: (id) => set({ hoveredId: id }),

  isLoading: false,
  setIsLoading: (loading) => set({ isLoading: loading }),

  error: null,
  setError: (error) => set({ error }),
}));
