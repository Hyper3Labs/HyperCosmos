export interface Sample {
  id: string;
  filepath: string;
  filename: string;
  label: string | null;
  thumbnail: string | null;
  metadata: Record<string, unknown>;
  width: number | null;
  height: number | null;
}

export type Geometry = "euclidean" | "poincare";

export interface SpaceInfo {
  space_key: string;
  model_id: string;
  dim: number;
  count: number;
  provider: string;
  geometry: Geometry | string;
  config: Record<string, unknown> | null;
}

export interface LayoutInfo {
  layout_key: string;
  space_key: string;
  method: string;
  geometry: Geometry;
  count: number;
  params: Record<string, unknown> | null;
}

export interface DatasetInfo {
  name: string;
  num_samples: number;
  labels: string[];
  spaces: SpaceInfo[];
  layouts: LayoutInfo[];
}

export interface EmbeddingsData {
  layout_key: string;
  geometry: Geometry;
  ids: string[];
  labels: (string | null)[];
  coords: [number, number][];
}

export interface SamplesResponse {
  total: number;
  offset: number;
  limit: number;
  samples: Sample[];
}

export interface VideoAnnotation {
  id: string;
  caption: string | null;
  reasoning: string | null;
  raw_caption: string | null;
  aesthetic_score: number | null;
  motion_score: number | null;
  dedup_status: string | null;
  dedup_keep: boolean | null;
  cosine_sim_score: number | null;
  source_video: string | null;
  video_path: string | null;
  span: [number, number] | number[] | null;
}

export interface HistogramBin {
  start: number;
  end: number;
  count: number;
}

export interface ScoreSummary {
  count: number;
  min: number | null;
  max: number | null;
  avg: number | null;
}

export interface CurationStats {
  total_samples: number;
  with_video: number;
  with_caption: number;
  dedup_counts: Record<string, number>;
  score_summary: {
    aesthetic: ScoreSummary;
    motion: ScoreSummary;
  };
  aesthetic_histogram: HistogramBin[];
  motion_histogram: HistogramBin[];
}

export type DedupStatus = "kept" | "removed" | "unknown";

export interface CurationFilterRequest {
  min_aesthetic_score?: number;
  min_motion_score?: number;
  max_cosine_similarity?: number;
  caption_query?: string;
  dedup_status?: DedupStatus;
  offset?: number;
  limit?: number;
  include_thumbnails?: boolean;
}

export interface CurationFilterResponse {
  total: number;
  offset: number;
  limit: number;
  sample_ids: string[];
  samples: Sample[];
}
