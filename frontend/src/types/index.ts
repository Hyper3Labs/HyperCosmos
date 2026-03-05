export interface Sample {
  id: string;
  filepath: string;
  filename: string;
  label: string | null;
  tags?: string[];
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
  car_track_id: string | null;
  car_track_step: number | null;
  car_track_length: number | null;
  car_track_progress: number | null;
  car_track_speed_px: number | null;
  car_track_motion_px: number | null;
  car_track_group: string | null;
  car_track_signal: string | null;
  car_track_bbox: [number, number, number, number] | number[] | null;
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
  tagged_samples: number;
  tracked_car_samples?: number;
  car_tracks?: number;
  tag_counts: Record<string, number>;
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
  include_tags_any?: string[];
  include_tags_all?: string[];
  exclude_tags_any?: string[];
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

export interface SampleTagMutationRequest {
  sample_ids: string[];
  add_tags?: string[];
  remove_tags?: string[];
}

export interface SampleTagMutationResponse {
  requested_count: number;
  changed_count: number;
  updated_count: number;
  missing_sample_ids: string[];
  sample_tags: Record<string, string[]>;
  tag_counts: Record<string, number>;
  tagged_samples: number;
}

export interface CosmosCurateOptionsResponse {
  script_available: boolean;
  defaults: CosmosCurateSubmitRequest;
  choices: {
    captioning_algorithm: string[];
    embedding_algorithm: string[];
    splitting_algorithm: string[];
    motion_filter: string[];
    qwen_filter: string[];
  };
  recommended_for_nuscenes: {
    captioning_algorithm: string;
    embedding_algorithm: string;
    splitting_algorithm: string;
    dedup_eps: number;
    dedup_clusters: number;
  };
}

export interface CosmosCurateSubmitRequest {
  raw_videos_dir: string;
  split_output_dir: string;
  dedup_output_dir: string;
  captioning_algorithm: string;
  embedding_algorithm: string;
  splitting_algorithm: string;
  split_limit: number;
  dedup_eps: number;
  dedup_clusters: number;
  transnetv2_threshold: number;
  transnetv2_min_length_s: number;
  transnetv2_max_length_s: number;
  motion_filter: "disable" | "enable" | "score-only";
  qwen_filter: "disable" | "enable" | "score-only";
  captioning_max_output_tokens: number;
  generate_previews: boolean;
  split_extra_args?: string;
  dedup_extra_args?: string;
  dry_run?: boolean;
}

export interface CosmosCurateSubmitResponse {
  submitted: boolean;
  dry_run: boolean;
  job_id: string | null;
  command_preview: string;
  output: string;
}
