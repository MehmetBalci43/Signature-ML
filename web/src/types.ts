export interface HealthResponse {
  status: string;
  device: string;
  checkpoint: string;
  cpu_latency_ms_k3: number | null;
}

export interface DemoWriter {
  writer_id: string;
  genuine_count: number;
  forgery_count: number;
}

export interface DemoDataset {
  id: string;
  label: string;
  writers: DemoWriter[];
}

export interface PerRefDistance {
  index: number;
  label: string;
  distance: number;
}

export interface SuspiciousRegion {
  rank: number;
  x: number;
  y: number;
  w: number;
  h: number;
  area: number;
  severity: number;
  mean_anomaly: number;
  location: string;
  summary: string;
}

export interface VerifyResponse {
  decision: "ACCEPT" | "REVIEW" | "REJECT";
  score: number;
  raw_score: number;
  threshold: number;
  similarity_pct: number;
  d_intra: number;
  d_eff: number;
  alpha: number;
  k_refs: number;
  elapsed_ms: number;
  ground_truth: string | null;
  per_ref_distances: PerRefDistance[];
  suspicious_regions: SuspiciousRegion[];
  notes: string;
  disclaimer: string;
  images: {
    overlay_png: string;
    aligned_test_png: string;
    heatmap_rgba_png: string;
    alignment_overlay_png: string;
    ref_preprocessed_pngs: string[];
    test_preprocessed_png: string;
  };
}
