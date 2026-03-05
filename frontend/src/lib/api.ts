import type {
  CosmosCurateOptionsResponse,
  CosmosCurateSubmitRequest,
  CosmosCurateSubmitResponse,
  CurationFilterRequest,
  CurationFilterResponse,
  CurationStats,
  DatasetInfo,
  EmbeddingsData,
  SampleTagMutationRequest,
  SampleTagMutationResponse,
  Sample,
  SamplesResponse,
  VideoAnnotation,
} from "@/types";

const API_BASE = process.env.NODE_ENV === "development" ? "http://127.0.0.1:6263" : "";

async function readErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const data = await res.json();
    const detail = data?.detail;
    if (typeof detail === "string" && detail.trim().length > 0) return detail;
    if (detail && typeof detail === "object") {
      const message = (detail as { message?: unknown }).message;
      if (typeof message === "string" && message.trim().length > 0) return message;
    }
  } catch {
    // no-op: use fallback
  }
  return fallback;
}

export async function fetchDataset(): Promise<DatasetInfo> {
  const res = await fetch(`${API_BASE}/api/dataset`);
  if (!res.ok) {
    throw new Error(`Failed to fetch dataset: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchSamples(
  offset: number = 0,
  limit: number = 100,
  label?: string
): Promise<SamplesResponse> {
  const params = new URLSearchParams({
    offset: offset.toString(),
    limit: limit.toString(),
  });
  if (label) {
    params.set("label", label);
  }

  const res = await fetch(`${API_BASE}/api/samples?${params}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch samples: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchEmbeddings(layoutKey?: string): Promise<EmbeddingsData> {
  const params = new URLSearchParams();
  if (layoutKey) {
    params.set("layout_key", layoutKey);
  }
  const query = params.toString();
  const res = await fetch(`${API_BASE}/api/embeddings${query ? `?${query}` : ""}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch embeddings: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchSample(sampleId: string): Promise<Sample> {
  const res = await fetch(`${API_BASE}/api/samples/${sampleId}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch sample: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchSamplesBatch(sampleIds: string[]): Promise<Sample[]> {
  const res = await fetch(`${API_BASE}/api/samples/batch`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ sample_ids: sampleIds }),
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch samples batch: ${res.statusText}`);
  }
  const data = await res.json();
  return data.samples;
}

export interface LassoSelectionResponse {
  total: number;
  offset: number;
  limit: number;
  sample_ids: string[];
  samples: Sample[];
}

export async function fetchLassoSelection(args: {
  layoutKey: string;
  polygon: ArrayLike<number>;
  offset?: number;
  limit?: number;
  includeThumbnails?: boolean;
  signal?: AbortSignal;
}): Promise<LassoSelectionResponse> {
  const res = await fetch(`${API_BASE}/api/selection/lasso`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      layout_key: args.layoutKey,
      polygon: Array.from(args.polygon),
      offset: args.offset ?? 0,
      limit: args.limit ?? 100,
      include_thumbnails: args.includeThumbnails ?? true,
    }),
    signal: args.signal,
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch lasso selection: ${res.statusText}`);
  }
  return res.json();
}

export function getVideoUrl(sampleId: string): string {
  return `${API_BASE}/api/video/${sampleId}`;
}

export function getPreviewUrl(sampleId: string): string {
  return `${API_BASE}/api/preview/${sampleId}`;
}

export async function fetchAnnotations(sampleId: string): Promise<VideoAnnotation> {
  const res = await fetch(`${API_BASE}/api/annotations/${sampleId}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch annotations: ${res.statusText}`);
  }
  return res.json();
}

export interface TrackSequenceResponse {
  track_id: string;
  length: number;
  samples: Sample[];
}

export async function fetchTrackSequence(trackId: string): Promise<TrackSequenceResponse> {
  const res = await fetch(`${API_BASE}/api/tracks/${trackId}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch track sequence: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchCurationStats(): Promise<CurationStats> {
  const res = await fetch(`${API_BASE}/api/curation/stats`);
  if (!res.ok) {
    throw new Error(`Failed to fetch curation stats: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchCosmosCurateOptions(): Promise<CosmosCurateOptionsResponse> {
  const res = await fetch(`${API_BASE}/api/cosmos-curate/options`);
  if (!res.ok) {
    const message = await readErrorMessage(res, `Failed to fetch Cosmos-Curate options: ${res.statusText}`);
    throw new Error(message);
  }
  return res.json();
}

export async function postCosmosCurateSubmit(
  request: CosmosCurateSubmitRequest
): Promise<CosmosCurateSubmitResponse> {
  const res = await fetch(`${API_BASE}/api/cosmos-curate/submit`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!res.ok) {
    const message = await readErrorMessage(res, `Failed to submit Cosmos-Curate job: ${res.statusText}`);
    throw new Error(message);
  }

  return res.json();
}

export async function postCurationFilter(
  request: CurationFilterRequest
): Promise<CurationFilterResponse> {
  const res = await fetch(`${API_BASE}/api/curation/filter`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!res.ok) {
    throw new Error(`Failed to filter curation samples: ${res.statusText}`);
  }
  return res.json();
}

export async function postSampleTags(
  request: SampleTagMutationRequest
): Promise<SampleTagMutationResponse> {
  const res = await fetch(`${API_BASE}/api/tags/samples`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!res.ok) {
    throw new Error(`Failed to update sample tags: ${res.statusText}`);
  }
  return res.json();
}
