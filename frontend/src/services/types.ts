export interface VideoMetadata {
  path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  codec: string;
}

export type JobStatus =
  | "queued" | "extracting" | "processing" | "retargeting" | "exporting" | "done" | "failed";

export interface Job {
  job_id: string;
  status: JobStatus;
  progress: number;
  message: string;
  video_metadata?: VideoMetadata;
  error?: string;
}

export interface ConstraintViolation {
  frame_index: number;
  joint: string;
  kind: string;
  detail: string;
}

export interface DiagnosticsReport {
  frame_count: number;
  duration_sec: number;
  mean_confidence: number;
  jitter_score: number;
  mean_joint_velocity: Record<string, number>;
  mean_joint_acceleration: Record<string, number>;
  bone_length_cv: Record<string, number>;
  discontinuity_count: number;
  foot_sliding_mm_equiv: Record<string, number>;
  constraint_violations: ConstraintViolation[];
  notes: string[];
}

export interface BeforeAfterDiagnostics {
  before: DiagnosticsReport;
  after: DiagnosticsReport;
  improvement_summary: Record<string, number>;
}

export interface MotionFrame {
  frame_index: number;
  timestamp_sec: number;
  landmarks_2d: number[][] | null;
  landmark_visibility: number[] | null;
  positions_processed: number[][];
  positions_raw: number[][];
  confidences: number[];
  rotations: Record<string, number[]>;
  foot_contact: Record<string, boolean>;
}

export interface MotionData {
  fps: number;
  joint_names: string[];
  frames: MotionFrame[];
}

export type SmoothingMethod = "none" | "moving_average" | "savgol" | "one_euro" | "butterworth";

export interface ProcessingSettings {
  smoothing_method: SmoothingMethod;
  moving_average_window: number;
  savgol_window: number;
  savgol_polyorder: number;
  one_euro_min_cutoff: number;
  one_euro_beta: number;
  one_euro_dcutoff: number;
  butterworth_order: number;
  butterworth_cutoff_hz: number;
  max_interpolation_gap_frames: number;
  foot_contact_velocity_percentile: number;
  foot_contact_min_consecutive_frames: number;
  apply_foot_lock: boolean;
  apply_joint_constraints: boolean;
  use_ml_corrector: boolean;
}

export const DEFAULT_SETTINGS: ProcessingSettings = {
  smoothing_method: "one_euro",
  moving_average_window: 5,
  savgol_window: 9,
  savgol_polyorder: 2,
  one_euro_min_cutoff: 1.0,
  one_euro_beta: 0.3,
  one_euro_dcutoff: 1.0,
  butterworth_order: 2,
  butterworth_cutoff_hz: 6.0,
  max_interpolation_gap_frames: 8,
  foot_contact_velocity_percentile: 25.0,
  foot_contact_min_consecutive_frames: 3,
  apply_foot_lock: true,
  apply_joint_constraints: true,
  use_ml_corrector: false,
};

// Parent map mirroring backend/core/skeleton.py — kept duplicated for the same reason
// retarget_and_export.py duplicates it: the frontend cannot import the Python package.
export const JOINT_PARENT: Record<string, string | null> = {
  Hips: null, Spine: "Hips", Chest: "Spine", Neck: "Chest", Head: "Neck",
  LeftShoulder: "Chest", LeftElbow: "LeftShoulder", LeftWrist: "LeftElbow",
  RightShoulder: "Chest", RightElbow: "RightShoulder", RightWrist: "RightElbow",
  LeftHip: "Hips", LeftKnee: "LeftHip", LeftAnkle: "LeftKnee", LeftToe: "LeftAnkle",
  RightHip: "Hips", RightKnee: "RightHip", RightAnkle: "RightKnee", RightToe: "RightAnkle",
};
