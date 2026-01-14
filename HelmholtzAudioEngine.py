bl_info = {
    "name": "Helmholtz Audio Engine",
    "author": "You",
    "version": (4, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Helmholtz",
    "description": "Crash-proof physics-based procedural audio from camera motion",
    "category": "Sequencer",
}

import bpy
import os
import random
import numpy as np
import time
import wave
from scipy.io import wavfile
from scipy import signal


# =========================
# USER CONFIGURATION
# =========================
SOUNDS_PATH = r"D:\sounds"
OUTPUT_PATH = r"D:\sounds\generated"

BASE_VOLUME = 0.15
MAX_VOLUME = 1.2
MIN_VELOCITY_THRESHOLD = 0.01  # Mute audio when camera is stationary (normalized velocity)
IMPACT_THRESHOLD = 15.0


# =========================
# CORE ENGINE (UNCHANGED)
# =========================
def run_helmholtz_audio_engine():

    print(f"\n🎧 STARTING HELMHOLTZ AUDIO ENGINE (SAFE MODE)...")

    if not os.path.exists(SOUNDS_PATH):
        raise Exception(f"❌ Please create {SOUNDS_PATH} and put WAV files inside!")

    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    scene = bpy.context.scene
    camera = scene.camera
    if not camera:
        raise Exception("❌ NO CAMERA FOUND")

    fps = scene.render.fps

    if scene.sequence_editor is None:
        scene.sequence_editor_create()
    seq = scene.sequence_editor

    # Clean old strips
    for strip in seq.strips_all:
        if strip.name.startswith(("HEL_",)):
            seq.strips.remove(strip)

    # -----------------------------
    # STEP 1: LOAD & VALIDATE SOURCE TEXTURE
    # -----------------------------
    def load_valid_wind_sample(path):
        candidates = [f for f in os.listdir(path) if f.lower().endswith('.wav')]
        if not candidates:
            return None, None, None

        ranked = []
        for k in ['wind', 'air', 'ambience', 'hum', 'noise']:
            for f in candidates:
                if k in f.lower() and f not in ranked:
                    ranked.append(f)
        for f in candidates:
            if f not in ranked:
                ranked.append(f)

        for filename in ranked:
            filepath = os.path.join(path, filename)
            try:
                sr, raw_data = wavfile.read(filepath)
                print(f"  ✓ Valid Texture Found: {filename}")
                return filepath, sr, raw_data
            except ValueError:
                print(f"  ⚠️ SKIPPING {filename}: MP3 renamed as WAV")
            except Exception as e:
                print(f"  ⚠️ SKIPPING {filename}: Read error ({e})")

        return None, None, None

    wind_file, sr, raw_data = load_valid_wind_sample(SOUNDS_PATH)

    if raw_data is None:
        raise Exception("❌ CRITICAL: No valid WAV files found")

    if raw_data.dtype == 'int16':
        raw_data = raw_data.astype(np.float32) / 32768.0
    elif raw_data.dtype == 'int32':
        raw_data = raw_data.astype(np.float32) / 2147483648.0
    elif raw_data.dtype == 'uint8':
        raw_data = (raw_data.astype(np.float32) - 128.0) / 128.0

    # Convert to mono (center all audio)
    if len(raw_data.shape) == 2:
        # If stereo, average both channels to create mono
        raw_data = np.mean(raw_data, axis=1)
    # raw_data is now mono (1D array)

    # -----------------------------
    # STEP 2: MOTION EXTRACTION
    # -----------------------------
    frame_start = scene.frame_start
    frame_end = scene.frame_end
    total_frames = frame_end - frame_start + 1

    # Store positions for all frames first
    positions = []
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        mat = camera.matrix_world
        positions.append((frame, mat.translation.copy(), mat))

    velocities = np.zeros(total_frames)
    accelerations = np.zeros(total_frames)
    lateral_movement = np.zeros(total_frames)

    # Calculate velocities - use forward difference for first frame
    for i in range(total_frames):
        if i < total_frames - 1:
            # Forward difference: use next frame for velocity
            pos_curr = positions[i][1]
            pos_next = positions[i + 1][1]
            world_vel = (pos_next - pos_curr) * fps
            speed = world_vel.length
            velocities[i] = speed
            
            if i > 0:
                accel = speed - velocities[i - 1]
                accelerations[i] = accel
        else:
            # Last frame: use previous frame
            if i > 0:
                pos_prev = positions[i - 1][1]
                pos_curr = positions[i][1]
                world_vel = (pos_curr - pos_prev) * fps
                speed = world_vel.length
                velocities[i] = speed
                accel = speed - velocities[i - 1]
                accelerations[i] = accel

    # Calculate lateral movement
    for i in range(total_frames):
        if velocities[i] > 0.001 and i < total_frames - 1:
            mat = positions[i][2]
            pos_curr = positions[i][1]
            pos_next = positions[i + 1][1]
            world_vel = (pos_next - pos_curr) * fps
            local_vel = mat.to_3x3().inverted() @ world_vel
            lateral_movement[i] = local_vel.x / (velocities[i] + 0.001)

    # Smooth with smaller window to reduce delay
    window = 3
    velocities = np.convolve(velocities, np.ones(window)/window, mode='same')
    accelerations = np.convolve(accelerations, np.ones(window)/window, mode='same')
    lateral_movement = np.convolve(lateral_movement, np.ones(window)/window, mode='same')

    # Restore original frame
    scene.frame_set(frame_start)

    max_vel = np.max(velocities)
    if max_vel == 0:
        max_vel = 1.0
    norm_vel = np.clip(velocities / max_vel, 0, 1)

    # -----------------------------
    # STEP 3: SCULPTING THE AUDIO
    # -----------------------------
    # Calculate exact samples per frame for precise synchronization
    samples_per_frame = sr / fps
    # Use exact duration: total_frames / fps seconds
    exact_duration = total_frames / fps
    target_samples = int(np.round(exact_duration * sr))

    if target_samples == 0:
        raise Exception("❌ Duration is 0!")

    repeats = int(np.ceil(target_samples / len(raw_data)))
    tiled_data = np.tile(raw_data, repeats)[:target_samples]

    # tiled_data is now mono (1D array)
    mono_audio = tiled_data.copy()

    # Create volume curve with exact frame-to-sample mapping (no resampling)
    vol_curve = np.zeros(target_samples)
    for frame_idx in range(total_frames):
        # Calculate sample range for this frame using exact mapping
        sample_start = int(np.round(frame_idx * samples_per_frame))
        sample_end = int(np.round((frame_idx + 1) * samples_per_frame))
        sample_end = min(sample_end, target_samples)
        
        if sample_start < target_samples and sample_end > sample_start:
            # Apply velocity value to all samples in this frame
            vol_value = norm_vel[frame_idx]
            vol_curve[sample_start:sample_end] = vol_value

    vol_curve = np.clip(vol_curve, 0, 1)

    # Mute audio when camera is stationary (below velocity threshold)
    vol_curve = np.where(vol_curve < MIN_VELOCITY_THRESHOLD, 0, vol_curve)

    final_vol = BASE_VOLUME + (vol_curve * (MAX_VOLUME - BASE_VOLUME))

    # Apply volume to mono audio (no panning)
    mono_audio *= final_vol

    try:
        sos = signal.butter(5, 500, 'hp', fs=sr, output='sos')
        hiss = signal.sosfilt(sos, mono_audio)

        mix_ratio = np.clip(vol_curve - 0.2, 0, 1)
        mono_audio += hiss * mix_ratio * 0.5
    except Exception as e:
        print("  ⚠️ Filter error:", e)

    max_amp = np.max(np.abs(mono_audio))
    if max_amp > 0:
        mono_audio /= max_amp

    # Convert mono to int16 (1D array for mono audio)
    mono_int16 = np.int16(mono_audio * 32767)

    uid = int(time.time())
    out_file = os.path.join(
        OUTPUT_PATH,
        f"HEL_Textured_Wind_{uid}.wav"
    )

    wavfile.write(out_file, sr, mono_int16)

    s = seq.strips.new_sound(
        f"HEL_Wind_{uid}",
        out_file,
        1,
        frame_start
    )
    s.show_waveform = True
    # Blender will automatically set the strip duration based on the audio file length
    # The audio file has exactly target_samples samples, which matches the frame range

    # -----------------------------
    # STEP 4: IMPACTS
    # -----------------------------
    deceleration = -accelerations
    peaks, _ = signal.find_peaks(
        deceleration,
        height=IMPACT_THRESHOLD,
        distance=fps/4
    )

    valid_impacts = []
    for f in os.listdir(SOUNDS_PATH):
        if f.lower().endswith('.wav'):
            try:
                wavfile.read(os.path.join(SOUNDS_PATH, f))
                valid_impacts.append(os.path.join(SOUNDS_PATH, f))
            except:
                pass

    if valid_impacts:
        chan = 2
        for p in peaks:
            f_num = frame_start + p
            s_strip = seq.strips.new_sound(
                f"HEL_Impact_{f_num}",
                random.choice(valid_impacts),
                chan,
                f_num
            )

            impact_force = (deceleration[p] - IMPACT_THRESHOLD) / 50.0
            s_strip.volume = min(0.3 + impact_force, 1.0)
            s_strip.pitch = 0.9 + (random.random() * 0.2)

            chan += 1
            if chan > 5:
                chan = 2

    print("\n✓ HELMHOLTZ AUDIO ENGINE DONE")


# =========================
# OPERATOR + UI
# =========================
class HELMHOLTZ_OT_generate_audio(bpy.types.Operator):
    bl_idname = "helmholtz.generate_audio"
    bl_label = "Generate Helmholtz Audio"

    def execute(self, context):
        try:
            run_helmholtz_audio_engine()
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        self.report({"INFO"}, "Helmholtz audio generated")
        return {"FINISHED"}


class HELMHOLTZ_PT_panel(bpy.types.Panel):
    bl_label = "Helmholtz Audio Engine"
    bl_idname = "HELMHOLTZ_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Helmholtz"

    def draw(self, context):
        self.layout.operator(
            "helmholtz.generate_audio",
            icon="SOUND"
        )


# =========================
# REGISTER
# =========================
classes = (
    HELMHOLTZ_OT_generate_audio,
    HELMHOLTZ_PT_panel,
)

def register():
    for c in classes:
        bpy.utils.register_class(c)

def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
