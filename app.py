from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from scipy.signal import find_peaks, savgol_filter

# Use a non-interactive backend for server environments.
matplotlib.use("Agg")

app = FastAPI(
    title="NeuroTrack AI Gait Analysis API",
    description="FastAPI conversion of the provided gait analysis notebook with identical core logic.",
    version="1.0.0",
)

# Initialize MediaPipe Pose Model (High Complexity for Clinical Accuracy)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

mp_drawing = mp.solutions.drawing_utils

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class AnalyzeRequest(BaseModel):
    input_video: str = Field(..., description="Path to input video file")
    output_video: str = Field("annotated_gait.mp4", description="Path to save annotated output video")
    patient_gender: str = Field(..., description="male or female")


class AnalyzeResponse(BaseModel):
    features: Dict[str, float]
    left_peaks: List[int]
    right_peaks: List[int]
    interpretation: str
    output_video: str
    plot_png_base64: str


def smooth_signal(data, window_length=9, polyorder=3):
    """Applies Savitzky-Golay filter to remove MediaPipe tracking jitter."""
    if len(data) < window_length:
        return data
    return savgol_filter(data, window_length, polyorder)


def extract_validate_and_visualize(input_video_path, output_video_path):
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    # Setup Video Writer
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    signals = {
        "l_ankle_y": [],
        "r_ankle_y": [],
        "l_wrist_y": [],
        "r_wrist_y": [],
        "mid_hip_x": [],
        "mid_hip_y": [],
    }

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = pose.process(image_rgb)
        image_rgb.flags.writeable = True

        # Convert back to BGR for OpenCV drawing
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

            # Extract Data
            signals["l_ankle_y"].append(lm[27].y)
            signals["r_ankle_y"].append(lm[28].y)
            signals["l_wrist_y"].append(lm[15].y - lm[11].y)
            signals["r_wrist_y"].append(lm[16].y - lm[12].y)
            signals["mid_hip_x"].append((lm[23].x + lm[24].x) / 2)
            signals["mid_hip_y"].append((lm[23].y + lm[24].y) / 2)

            # Draw Skeleton Overlay
            mp_drawing.draw_landmarks(
                image_bgr,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 0, 255), thickness=4, circle_radius=4
                ),  # Red
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(255, 255, 255), thickness=2
                ),  # White
            )

        # Write the annotated frame
        out.write(image_bgr)

    cap.release()
    out.release()

    if len(signals["mid_hip_x"]) == 0:
        raise ValueError("No person detected in the video.")

    # --- ORIENTATION CHECK ---
    x_variance = np.var(signals["mid_hip_x"])
    if x_variance > 0.015:
        raise ValueError(
            "❌ SIDE-VIEW DETECTED: Symmetry and Arm Swing cannot be accurately computed from this angle. Please upload a FRONT-VIEW video."
        )
    else:
        print(f"✅ Front-View orientation verified. Annotated video saved to {output_video_path}")

    # Smooth all signals
    for key in signals:
        signals[key] = smooth_signal(np.array(signals[key]))

    return signals, fps


def compute_gait_features(signals, fps):
    features = {}

    l_peaks, _ = find_peaks(signals["l_ankle_y"], distance=fps / 2)
    r_peaks, _ = find_peaks(signals["r_ankle_y"], distance=fps / 2)

    l_stride_times = np.diff(l_peaks) / fps if len(l_peaks) > 1 else []
    r_stride_times = np.diff(r_peaks) / fps if len(r_peaks) > 1 else []

    all_stride_times = np.concatenate([l_stride_times, r_stride_times])

    # 1. Stride Variability
    if len(all_stride_times) > 0:
        mean_stride = np.mean(all_stride_times)
        std_stride = np.std(all_stride_times)
        features["stride_variability"] = (std_stride / mean_stride) * 100
    else:
        features["stride_variability"] = 0

    # 2. Cadence
    total_steps = len(l_peaks) + len(r_peaks)
    duration_minutes = len(signals["l_ankle_y"]) / fps / 60
    features["cadence"] = total_steps / duration_minutes if duration_minutes > 0 else 0

    # 3. Symmetry
    if len(l_stride_times) > 0 and len(r_stride_times) > 0:
        l_mean = np.mean(l_stride_times)
        r_mean = np.mean(r_stride_times)
        features["symmetry_ratio"] = min(l_mean, r_mean) / max(l_mean, r_mean)
    else:
        features["symmetry_ratio"] = 0

    # 4. & 5. Arm Swing & Asymmetry
    l_arm_amp = np.std(signals["l_wrist_y"])
    r_arm_amp = np.std(signals["r_wrist_y"])
    features["avg_arm_swing"] = (l_arm_amp + r_arm_amp) / 2

    features["l_arm_amp"] = l_arm_amp  # Saved for plotting
    features["r_arm_amp"] = r_arm_amp  # Saved for plotting

    if l_arm_amp > 0 and r_arm_amp > 0:
        features["arm_asymmetry_index"] = (
            abs(l_arm_amp - r_arm_amp) / max(l_arm_amp, r_arm_amp) * 100
        )
    else:
        features["arm_asymmetry_index"] = 100

    # UPDATED RETURN: Now returns peaks for plotting
    return features, l_peaks, r_peaks


def interpret_clinical_features(features, gender):
    lines: List[str] = []

    header_1 = "\n" + "=" * 50
    header_2 = f" HEMAS NEUROTRACK: CLINICAL INTERPRETATION ({gender.upper()})"
    header_3 = "=" * 50
    print(header_1)
    print(header_2)
    print(header_3)
    lines.extend([header_1, header_2, header_3])

    # --- 1. STRIDE VARIABILITY ---
    cv = features["stride_variability"]
    line = f"\n▶ STRIDE TIME VARIABILITY: {cv:.2f}%"
    print(line)
    lines.append(line)
    if gender.lower() == "male":
        if cv <= 2.5:
            status = "   ↳ Status: NORMAL (Healthy rhythm)"
        elif cv <= 4.0:
            status = "   ↳ Status: MILD DEVIATION (Slight irregularity)"
        elif cv <= 6.0:
            status = "   ↳ Status: MODERATE IMPAIRMENT (Noticeable rhythm fluctuation)"
        else:
            status = "   ↳ Status: HIGH IMPAIRMENT (Severe gait instability detected)"
        print(status)
        lines.append(status)
    elif gender.lower() == "female":
        if cv <= 3.0:
            status = "   ↳ Status: NORMAL (Healthy rhythm)"
        elif cv <= 4.5:
            status = "   ↳ Status: MILD DEVIATION (Slight irregularity)"
        elif cv <= 6.5:
            status = "   ↳ Status: MODERATE IMPAIRMENT (Noticeable rhythm fluctuation)"
        else:
            status = "   ↳ Status: HIGH IMPAIRMENT (Severe gait instability detected)"
        print(status)
        lines.append(status)

    # --- 2. CADENCE ---
    cad = features["cadence"]
    line = f"\n▶ CADENCE: {cad:.1f} steps/min"
    print(line)
    lines.append(line)
    if gender.lower() == "male":
        if cad >= 100:
            status = "   ↳ Status: NORMAL (Healthy pace)"
        elif cad >= 90:
            status = "   ↳ Status: MILD REDUCTION (Slightly slower pace)"
        elif cad >= 80:
            status = "   ↳ Status: MODERATE REDUCTION (Bradykinesia indicator)"
        else:
            status = "   ↳ Status: HIGH REDUCTION (Severe shuffling or freezing tendency)"
        print(status)
        lines.append(status)
    elif gender.lower() == "female":
        if cad >= 105:
            status = "   ↳ Status: NORMAL (Healthy pace)"
        elif cad >= 95:
            status = "   ↳ Status: MILD REDUCTION (Slightly slower pace)"
        elif cad >= 85:
            status = "   ↳ Status: MODERATE REDUCTION (Bradykinesia indicator)"
        else:
            status = "   ↳ Status: HIGH REDUCTION (Severe shuffling or freezing tendency)"
        print(status)
        lines.append(status)

    # --- 3. SYMMETRY (Qualitative Only) ---
    print("\n▶ GAIT SYMMETRY:")
    lines.append("\n▶ GAIT SYMMETRY:")
    sym = features["symmetry_ratio"]
    if sym >= 0.95:
        status = "   ↳ Status: HIGHLY SYMMETRIC (Healthy left/right balance)"
    elif sym >= 0.85:
        status = "   ↳ Status: MILD ASYMMETRY (Slight favoring of one leg)"
    else:
        status = "   ↳ Status: SIGNIFICANT ASYMMETRY (Typical of unilateral Parkinsonian symptoms)"
    print(status)
    lines.append(status)

    # --- 4. ARM SWING (Qualitative Only) ---
    print("\n▶ OVERALL ARM SWING:")
    lines.append("\n▶ OVERALL ARM SWING:")
    swing = features["avg_arm_swing"]
    # Thresholds based on normalized pose landmarks
    if swing > 0.05:
        status = "   ↳ Status: HEALTHY RANGE OF MOTION (Fluid arm swing)"
    elif swing > 0.02:
        status = "   ↳ Status: REDUCED AMPLITUDE (Stiffened arm movement)"
    else:
        status = "   ↳ Status: SEVERELY RESTRICTED (En-bloc / Rigid posture detected)"
    print(status)
    lines.append(status)

    # --- 5. ARM ASYMMETRY (Qualitative Only) ---
    print("\n▶ ARM SWING ASYMMETRY:")
    lines.append("\n▶ ARM SWING ASYMMETRY:")
    arm_asym = features["arm_asymmetry_index"]
    if arm_asym <= 15.0:
        status = "   ↳ Status: BALANCED (Both arms swing equally)"
    elif arm_asym <= 30.0:
        status = "   ↳ Status: MILD ASYMMETRY (One arm shows slight rigidity)"
    else:
        status = "   ↳ Status: UNILATERAL RIGIDITY (One arm is significantly stiffer than the other)"
    print(status)
    lines.append(status)

    footer = "\n" + "=" * 50
    print(footer)
    lines.append(footer)

    return "\n".join(lines)


def plot_clinical_biomarkers(signals, features, l_peaks, r_peaks, fps):
    # Create a 3x2 grid of plots
    fig, axs = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("NeuroTrack AI: Kinematic Gait Analysis", fontsize=20, fontweight="bold", color="#1f77b4")
    time_axis = np.arange(len(signals["l_ankle_y"])) / fps

    # Plot 1: Ankle Vertical Movement (Step Cycles)
    axs[0, 0].plot(time_axis, signals["l_ankle_y"], label="Left Ankle", color="blue", alpha=0.7)
    axs[0, 0].plot(time_axis, signals["r_ankle_y"], label="Right Ankle", color="orange", alpha=0.7)
    axs[0, 0].set_title("Ankle Vertical Displacement (Step Rhythm)")
    axs[0, 0].set_ylabel("Normalized Y-Coordinate")
    axs[0, 0].invert_yaxis()  # MediaPipe Y=0 is the top of the image
    axs[0, 0].legend()

    # Plot 2: Peak Detection (Algorithm Proof)
    axs[0, 1].plot(time_axis, signals["l_ankle_y"], color="gray", alpha=0.5)
    axs[0, 1].plot(
        time_axis[l_peaks],
        signals["l_ankle_y"][l_peaks],
        "X",
        color="red",
        markersize=8,
        label="Left Heel Strikes",
    )
    axs[0, 1].plot(
        time_axis[r_peaks],
        signals["l_ankle_y"][r_peaks],
        "X",
        color="green",
        markersize=8,
        label="Right Heel Strikes",
    )
    axs[0, 1].set_title("Algorithmic Step Detection (Peaks)")
    axs[0, 1].invert_yaxis()
    axs[0, 1].legend()

    # Plot 3: Stride Times Comparison
    l_stride_times = np.diff(l_peaks) / fps if len(l_peaks) > 1 else []
    r_stride_times = np.diff(r_peaks) / fps if len(r_peaks) > 1 else []
    axs[1, 0].plot(l_stride_times, marker="o", linestyle="-", color="blue", label="Left Stride Duration")
    axs[1, 0].plot(r_stride_times, marker="o", linestyle="-", color="orange", label="Right Stride Duration")
    axs[1, 0].set_title(f"Stride Time Variability (CV: {features['stride_variability']:.2f}%)")
    axs[1, 0].set_ylabel("Seconds")
    axs[1, 0].set_xlabel("Step Number")
    axs[1, 0].legend()

    # Plot 4: Arm Swing Trajectories
    axs[1, 1].plot(time_axis, signals["l_wrist_y"], label="Left Arm Swing", color="purple", alpha=0.7)
    axs[1, 1].plot(time_axis, signals["r_wrist_y"], label="Right Arm Swing", color="brown", alpha=0.7)
    axs[1, 1].set_title("Arm Swing Amplitude (Wrist relative to Shoulder)")
    axs[1, 1].set_ylabel("Distance")
    axs[1, 1].legend()

    # Plot 5: Arm Asymmetry Bar Chart
    axs[2, 0].bar(["Left Arm", "Right Arm"], [features["l_arm_amp"], features["r_arm_amp"]], color=["purple", "brown"])
    axs[2, 0].set_title(f"Arm Asymmetry Index: {features['arm_asymmetry_index']:.1f}%")
    axs[2, 0].set_ylabel("Average Amplitude")

    # Plot 6: Postural Sway (Front-View Stability)
    axs[2, 1].plot(time_axis, signals["mid_hip_x"], color="teal")
    axs[2, 1].set_title("Postural Sway (Hip X-Axis Stability)")
    axs[2, 1].set_xlabel("Time (Seconds)")
    axs[2, 1].set_ylabel("Horizontal Displacement")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def run_pipeline(input_video: str, output_video: str, patient_gender: str) -> AnalyzeResponse:
    if patient_gender.lower() not in {"male", "female"}:
        raise HTTPException(status_code=400, detail="patient_gender must be 'male' or 'female'")

    print("1. Overlaying skeleton and extracting kinematics...")
    signals, fps = extract_validate_and_visualize(input_video, output_video)

    print("2. Computing clinical biomarkers...")
    features, l_peaks, r_peaks = compute_gait_features(signals, fps)

    interpretation = interpret_clinical_features(features, patient_gender)

    print("\nGenerating Clinical Visualization Dashboard...")
    plot_png_base64 = plot_clinical_biomarkers(signals, features, l_peaks, r_peaks, fps)

    return AnalyzeResponse(
        features={k: float(v) for k, v in features.items()},
        left_peaks=[int(x) for x in l_peaks.tolist()],
        right_peaks=[int(x) for x in r_peaks.tolist()],
        interpretation=interpretation,
        output_video=str(output_video),
        plot_png_base64=plot_png_base64,
    )


@app.get("/")
def root():
    return {
        "message": "NeuroTrack AI Gait Analysis API is running.",
        "swagger_ui": "/docs",
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_by_path(request: AnalyzeRequest):
    input_video = Path(request.input_video)
    if not input_video.exists():
        raise HTTPException(status_code=404, detail=f"Input video not found: {request.input_video}")

    output_video = Path(request.output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    try:
        return run_pipeline(str(input_video), str(output_video), request.patient_gender)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}") from e


@app.post("/analyze-upload", response_model=AnalyzeResponse)
async def analyze_by_upload(
    video: UploadFile = File(...),
    patient_gender: str = Form(...),
):
    suffix = Path(video.filename or "uploaded_video.mp4").suffix or ".mp4"
    input_path = OUTPUT_DIR / f"input_{os.urandom(8).hex()}{suffix}"
    output_path = OUTPUT_DIR / f"annotated_{os.urandom(8).hex()}.mp4"

    content = await video.read()
    input_path.write_bytes(content)

    try:
        response = run_pipeline(str(input_path), str(output_path), patient_gender)
        response.output_video = str(output_path)
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}") from e


@app.get("/video")
def get_annotated_video(path: str):
    video_path = Path(path)
    if not video_path.exists() or not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(str(video_path), media_type="video/mp4", filename=video_path.name)
