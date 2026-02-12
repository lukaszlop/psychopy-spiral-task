#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Neuromotor Assessment Task - Spiral Drawing
============================================
Target OS: macOS (Ventura+)
Input: Wacom Intuos S tablet
Library: PsychoPy with native AppKit tablet polling on macOS

This script measures fine motor control via a spiral drawing task,
collecting high-precision data on position, pressure, and kinematics.
"""

import os
import sys
import atexit
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.signal import find_peaks, welch
from scipy.spatial import KDTree
from psychopy import visual, core, event, monitors

# For clipboard access (paste functionality)
try:
    import pyperclip
    HAS_PYPERCLIP = True
except ImportError:
    HAS_PYPERCLIP = False
    # Fallback to tkinter
    try:
        import tkinter as tk
        HAS_TKINTER = True
    except ImportError:
        HAS_TKINTER = False

# =============================================================================
# Configuration & Constants
# =============================================================================

# Spiral Parameters (Archimedean spiral: r = a + b * theta)
SPIRAL_TURNS = 3.5          # Number of full turns
SPIRAL_A = 0.01             # Starting offset from center (prevents singularity)
# Calculate SPIRAL_B so that spiral fits on screen with margin
# For height units: Y range = [-0.5, 0.5], so max radius should be ~0.40
# r_max = a + b * theta_max => b = (r_max - a) / theta_max
# theta_max = 2 * pi * 3.5 ≈ 21.99
# b = (0.40 - 0.01) / 21.99 ≈ 0.0177
SPIRAL_B = 0.018            # Growth rate per radian
SPIRAL_POINTS = 2000        # Number of points to generate spiral
SPIRAL_LINE_WIDTH = 36      # Line width in pixels (3x original for better visibility)

# Safe zone for boundary crossing calculation
# Defined as half the spiral line width (in height units, calculated dynamically)
SAFE_ZONE_MULTIPLIER = 1.5  # How much wider than spiral line is "safe"

# Drawing/Trace Parameters
TRACE_COLOR = '#E53935'     # Red color for user trace
TRACE_LINE_WIDTH = 15       # Thicker trace for clearer visibility on tablet
# Pressure threshold to classify a sample as drawing (helps ignore micro-noise)
DRAWING_PRESSURE_THRESHOLD = 0.02
# Minimum run length used to debounce drawing/hovering transitions
MIN_STATE_RUN_SAMPLES = 2

# Window Settings
WIN_SIZE = [1200, 800]      # Logical pixels (will be scaled on Retina)
WIN_FULLSCREEN = False      # Set to True for production; False for debugging
WIN_UNITS = 'height'        # Use height-relative units for cross-resolution compatibility
BG_COLOR = '#FAFAFA'        # Off-white background

# Data Output
DATA_DIR = 'data'
TIMESTAMP_FORMAT = '%Y%m%d_%H%M%S'
RESULTS_FILENAME = 'results.csv'
# In production "results_only" mode, keep raw export off by default.
SAVE_RAW_DATA = False

# =============================================================================
# Class: SpiralStimulus
# =============================================================================

class SpiralStimulus:
    """
    Handles the visual representation of:
    1. The target Archimedean spiral (loaded from PNG image)
    2. The user's drawing trace (red line)

    The spiral is loaded from a pre-rendered PNG image for guaranteed
    uniform line thickness. Mathematical vertices are still generated
    for RMSE calculations.
    """

    # Path to spiral image
    SPIRAL_IMAGE_PATH = 'assets/spiral.png'

    def __init__(self, win, turns=SPIRAL_TURNS, a=SPIRAL_A, b=SPIRAL_B):
        self.win = win
        self.turns = turns
        self.a = a
        self.b = b

        # Generate vertices for RMSE calculations (not for display)
        self.vertices = self._generate_spiral()

        # Load spiral image instead of generating line segments
        self.spiral_image = self._load_spiral_image()

        # User Trace - use list of line segments for better performance
        self.trace_segments = []
        self.trace_vertices = []
        self.last_trace_point = None

    def _load_spiral_image(self):
        """Load pre-rendered spiral image for uniform thickness."""
        import os

        # Get absolute path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        image_path = os.path.join(script_dir, self.SPIRAL_IMAGE_PATH)

        if not os.path.exists(image_path):
            print(f"[SPIRAL] WARNING: Image not found at {image_path}")
            print("[SPIRAL] Falling back to generated spiral")
            return None

        # Calculate size to fit in window (use 80% of height)
        spiral_size = 0.8  # in height units

        stim = visual.ImageStim(
            win=self.win,
            image=image_path,
            pos=(0, 0),
            size=(spiral_size, spiral_size),  # Square
            autoLog=False
        )
        print(f"[SPIRAL] Loaded image from {image_path}")
        return stim

    def _generate_spiral(self):
        """
        Generates Archimedean spiral vertices for RMSE calculations.
        These vertices match the spiral image dimensions (0.8 height units).
        Direction: clockwise (negative y component)
        """
        # Spiral image is 0.8 height units, so max radius is 0.4
        SPIRAL_DISPLAY_SIZE = 0.8
        MAX_RADIUS = SPIRAL_DISPLAY_SIZE / 2

        theta = np.linspace(0, 2 * np.pi * self.turns, SPIRAL_POINTS)
        # Radius grows linearly from near-zero to MAX_RADIUS
        r = (theta / (2 * np.pi * self.turns)) * MAX_RADIUS

        # Convert polar to cartesian
        # For clockwise direction, negate the sin component
        x = r * np.cos(theta)
        y = -r * np.sin(theta)  # Negative for clockwise

        vertices = np.column_stack((x, y))

        # Debug output
        print(f"[SPIRAL] Generated {SPIRAL_POINTS} vertices for RMSE calculations")
        print(f"[SPIRAL] Max radius: {np.max(r):.4f} (display size: {SPIRAL_DISPLAY_SIZE})")
        print(f"[SPIRAL] Bounds X: [{np.min(x):.4f}, {np.max(x):.4f}]")
        print(f"[SPIRAL] Bounds Y: [{np.min(y):.4f}, {np.max(y):.4f}]")

        return vertices

    def _create_line_segment(self, p1, p2):
        """Creates a line segment between two points."""
        return visual.Line(
            win=self.win,
            start=p1,
            end=p2,
            lineWidth=TRACE_LINE_WIDTH,
            lineColor=TRACE_COLOR,
            autoLog=False
        )

    def draw(self):
        """Draws the spiral and all trace segments."""
        # Draw spiral image
        if self.spiral_image is not None:
            self.spiral_image.draw()

        # Draw all trace segments
        for segment in self.trace_segments:
            segment.draw()

    def add_trace_point(self, pos):
        """
        Adds a point to the user's trace.
        Creates line segments between consecutive points for smooth drawing.
        """
        pos = list(pos)  # Ensure it's a list
        self.trace_vertices.append(pos)

        if self.last_trace_point is not None:
            # Create a line segment from last point to current
            segment = self._create_line_segment(self.last_trace_point, pos)
            self.trace_segments.append(segment)

        self.last_trace_point = pos

    def lift_pen(self):
        """
        Break the visual trace continuity.
        Call when pen leaves the tablet or drawing should not be continuous.
        """
        self.last_trace_point = None

    def reset_trace(self):
        """Clears all trace data."""
        self.trace_segments = []
        self.trace_vertices = []
        self.last_trace_point = None

    def get_safe_zone_threshold(self, win_height_px):
        """
        Calculate safe zone threshold in height units.
        Based on spiral line width converted to height units.
        """
        # SPIRAL_LINE_WIDTH is in pixels
        # Convert to height units: px / win_height_px
        line_width_height = SPIRAL_LINE_WIDTH / win_height_px
        return (line_width_height * SAFE_ZONE_MULTIPLIER) / 2.0

# =============================================================================
# Class: MacOSTabletInput - Native macOS tablet support via NSApplication
# =============================================================================

class MacOSTabletInput:
    """
    Native macOS tablet input using NSApplication.currentEvent().
    Provides pressure data from Wacom tablets without requiring special permissions.

    This method works by reading pressure from the current NSEvent during
    the PsychoPy event loop, which has access to tablet data.
    """

    def __init__(self, win):
        self.win = win
        self._app = None
        self._has_appkit = False

        # Import AppKit (macOS only)
        try:
            from AppKit import NSApplication
            self._app = NSApplication.sharedApplication()
            self._has_appkit = True
            print("[TABLET] AppKit loaded - tablet pressure available")
        except ImportError as e:
            print(f"[TABLET] AppKit not available: {e}")
            self._has_appkit = False

    def get_tablet_data(self):
        """
        Get current tablet data from NSApplication.currentEvent().
        Returns dict with pressure.
        """
        pressure = 0.0

        if not self._has_appkit or not self._app:
            return {'pressure': pressure}

        try:
            current_evt = self._app.currentEvent()

            if current_evt:
                # Get pressure (works for tablet events)
                try:
                    pressure = current_evt.pressure()
                except:
                    pass

        except Exception:
            pass

        return {
            'pressure': pressure,
        }

    def is_available(self):
        """Check if tablet input is available."""
        return self._has_appkit


# =============================================================================
# Class: TabletInput - Unified tablet/mouse input handler
# =============================================================================

class TabletInput:
    """
    Handles tablet input with pressure data from Wacom tablets on macOS.
    Uses NSApplication.currentEvent() to get real-time pressure data.

    On macOS: Full pressure support via AppKit (no special permissions needed)
    On Windows: Would use iohub/Wintab (not implemented in this version)
    Fallback: Standard mouse with binary pressure (0 or 1)
    """

    def __init__(self, win):
        self.win = win
        self.mouse = None
        self.macos_tablet = None
        self.using_macos_native = False
        self.last_pressure = 0.0

        # Initialize standard mouse for position
        self.mouse = event.Mouse(win=win)

        # Try to initialize macOS tablet support
        if sys.platform == 'darwin':
            try:
                self.macos_tablet = MacOSTabletInput(win)
                if self.macos_tablet.is_available():
                    self.using_macos_native = True
                    print("[INPUT] macOS tablet pressure support enabled")
                else:
                    print("[INPUT] macOS tablet support not available")
            except Exception as e:
                print(f"[INPUT] macOS tablet init failed: {e}")

        if not self.using_macos_native:
            print("[INPUT] Using standard mouse (binary pressure only)")

        # Register cleanup on exit
        atexit.register(self.close)

    def get_events(self):
        """
        Returns list of input events with tablet data.

        Each event contains:
        - time: timestamp (PsychoPy time)
        - x, y: position in window units
        - pressure: pen pressure (0.0-1.0) - REAL DATA from Wacom!
        - button_state: button press state
        """
        events = []

        # Get position from mouse
        pos = self.mouse.getPos()
        buttons = self.mouse.getPressed()
        is_pressed = any(buttons)

        # Get tablet data (pressure)
        tablet_data = {'pressure': 0.0}
        if self.using_macos_native and self.macos_tablet:
            tablet_data = self.macos_tablet.get_tablet_data()

        # Use tablet pressure if available, otherwise use button state
        pressure = tablet_data['pressure']
        if pressure < 0.01 and is_pressed:
            pressure = 1.0  # Fallback to binary if no tablet pressure

        # Store last known pressure
        if pressure > 0:
            self.last_pressure = pressure

        events.append({
            'time': core.getTime(),
            'x': pos[0],
            'y': pos[1],
            'x_screen': 0,
            'y_screen': 0,
            'pressure': pressure,
            'rotation': 0,
            'z': 0,
            'tangential_pressure': 0,
            'button_state': 1 if is_pressed else 0,
        })

        return events

    def clear_events(self):
        """Clear any pending events."""
        event.clearEvents()

    def close(self):
        """Properly close all connections."""
        pass  # No cleanup needed for this implementation

# =============================================================================
# Class: DataAnalyzer
# =============================================================================

class DataAnalyzer:
    """
    Calculates post-hoc metrics from the collected trial data.

    Metrics calculated:
    1. Kinematic: Total Time, Path Length, Mean Velocity, Mean Acceleration, NIV, Air/Surface time
    2. Error/Precision: RMSE, Boundary Crossings
    2b. Contact/Segmentation: Stroke Count, Pen Lift Count
    3. Tremor: Spectral power in 3-7 Hz band
    """

    RESULT_COLUMNS = [
        'SubjectID',
        'Trial',
        'Timestamp',
        'TotalTime_s',
        'PathLength_units',
        'MeanVelocity_units_s',
        'MeanAcceleration_units_s2',
        'NIV',
        'SurfaceTime_s',
        'AirTime_s',
        'RMSE_units',
        'BoundaryCrossings',
        'StrokeCount',
        'PenLiftCount',
        'TremorPower_3_7Hz',
        'MeanPressure',
        'PressureVariability',
        'HasRealPressure',
        'TotalSamples',
        'DrawingSamples',
        'HoveringSamples',
    ]

    def __init__(self, trial_data, subject_id, trial_num, spiral_vertices, safe_zone_threshold):
        self.data = trial_data
        self.sid = subject_id
        self.trial_num = trial_num
        self.target_spiral = spiral_vertices
        self.safe_zone_threshold = safe_zone_threshold
        self.metrics = {}

    def analyze(self):
        """Perform all analyses and return metrics dictionary."""
        if self.data.empty or len(self.data) < 2:
            print("[ANALYZER] Not enough data points for analysis")
            return self._empty_metrics()

        # Extract data arrays
        t = self.data['time'].values.astype(float)
        x = self.data['x'].values.astype(float)
        y = self.data['y'].values.astype(float)
        pressure = self.data['pressure'].values.astype(float)
        if 'status' in self.data.columns:
            status = self.data['status'].astype(str).values
        else:
            status = np.where(pressure > DRAWING_PRESSURE_THRESHOLD, 'drawing', 'hovering')

        # button_click samples should not contribute to stroke/lift counting
        valid_state_mask = status != 'button_click'

        # Filter to only drawing points for most metrics
        drawing_mask = pressure > DRAWING_PRESSURE_THRESHOLD
        drawing_mask = np.logical_and(drawing_mask, valid_state_mask)

        # =====================================================================
        # 1. KINEMATIC METRICS
        # =====================================================================

        # Total Time (all recorded data)
        total_time = t[-1] - t[0] if len(t) > 1 else 0

        # Path Length (only drawing points)
        if np.sum(drawing_mask) > 1:
            x_draw = x[drawing_mask]
            y_draw = y[drawing_mask]
            dx = np.diff(x_draw)
            dy = np.diff(y_draw)
            distances = np.sqrt(dx**2 + dy**2)
            total_path_length = np.sum(distances)
        else:
            total_path_length = 0
            distances = np.array([])

        # Velocity & Acceleration
        dt = np.diff(t)
        dt[dt == 0] = 1e-9  # Avoid division by zero

        if len(distances) > 0:
            # Use drawing points time intervals
            t_draw = t[drawing_mask]
            dt_draw = np.diff(t_draw)
            dt_draw[dt_draw == 0] = 1e-9

            velocity = distances / dt_draw
            mean_velocity = np.mean(velocity) if len(velocity) > 0 else 0

            if len(velocity) > 1:
                dv = np.diff(velocity)
                acceleration = dv / dt_draw[:-1]
                mean_acceleration = np.mean(np.abs(acceleration))
            else:
                mean_acceleration = 0
                acceleration = np.array([])
        else:
            velocity = np.array([])
            mean_velocity = 0
            mean_acceleration = 0

        # NIV (Number of Inversions in Velocity)
        # Count peaks in velocity profile
        if len(velocity) > 3:
            peaks, _ = find_peaks(velocity)
            niv = len(peaks)
        else:
            niv = 0

        # Air-time vs Surface-time
        # Air-time: when pressure == 0 (hovering)
        # Surface-time: when pressure > 0 (drawing)
        if len(t) > 1:
            # Calculate time spent in each state
            surface_time = 0
            air_time = 0

            for i in range(len(t) - 1):
                interval = t[i + 1] - t[i]
                if status[i] == 'button_click':
                    continue
                if drawing_mask[i]:
                    surface_time += interval
                else:
                    air_time += interval
        else:
            surface_time = 0
            air_time = 0

        # =====================================================================
        # 2. ERROR/PRECISION METRICS
        # =====================================================================

        # RMSE (Root Mean Square Error)
        # Calculate radial error of each drawn point against nearest ideal spiral point
        if len(self.target_spiral) > 0 and np.sum(drawing_mask) > 0:
            tree = KDTree(self.target_spiral)
            points_draw = np.column_stack((x[drawing_mask], y[drawing_mask]))
            dist, _ = tree.query(points_draw)
            rmse = np.sqrt(np.mean(dist**2))

            # Boundary Crossings
            # Count transitions from inside to outside safe zone (= exits outside contour)
            is_outside = dist > self.safe_zone_threshold
            transitions = np.diff(is_outside.astype(int))
            boundary_crossings = np.sum(transitions > 0)  # Count exits
        else:
            rmse = 0
            boundary_crossings = 0

        # =====================================================================
        # 3. TREMOR ANALYSIS (Spectral)
        # =====================================================================

        # FFT on velocity signal to detect tremor (3-7 Hz band)
        tremor_power = 0

        if len(velocity) > 20:
            try:
                # Resample to uniform time grid for FFT
                fs_interp = 100.0  # 100 Hz interpolation
                t_draw = t[drawing_mask]

                if len(t_draw) > 1:
                    t_uniform = np.arange(t_draw[0], t_draw[-1], 1/fs_interp)

                    if len(t_uniform) > 10:
                        vel_interp = np.interp(t_uniform, t_draw[:-1], velocity)

                        # Welch's method for power spectral density
                        nperseg = min(len(vel_interp), 256)
                        freqs, psd = welch(vel_interp, fs=fs_interp, nperseg=nperseg)

                        # Extract power in tremor band (3-7 Hz)
                        tremor_band = np.logical_and(freqs >= 3, freqs <= 7)
                        tremor_power = np.sum(psd[tremor_band])
            except Exception as e:
                print(f"[ANALYZER] Tremor analysis failed: {e}")
                tremor_power = 0

        # =====================================================================
        # 4. PRESSURE ANALYSIS (if real pressure data available)
        # =====================================================================

        mean_pressure = 0.0
        pressure_variability = 0.0
        has_real_pressure = False

        if np.sum(drawing_mask) > 0:
            drawing_pressures = pressure[drawing_mask]
            # Check if we have real pressure data (not just 0/1)
            unique_pressures = np.unique(drawing_pressures)
            has_real_pressure = len(unique_pressures) > 2 or (len(unique_pressures) == 2 and 0.0 not in unique_pressures and 1.0 not in unique_pressures)

            if has_real_pressure:
                mean_pressure = np.mean(drawing_pressures)
                pressure_variability = np.std(drawing_pressures)
            else:
                mean_pressure = np.mean(drawing_pressures)  # Will be ~1.0 for binary

        # =====================================================================
        # 5. CONTACT SEGMENTATION METRICS (strokes/pen lifts)
        # =====================================================================
        state_sequence = drawing_mask[valid_state_mask].astype(int)
        state_sequence = self._debounce_binary_state(state_sequence, MIN_STATE_RUN_SAMPLES)
        stroke_count, pen_lift_count = self._count_strokes_and_lifts(state_sequence)

        # =====================================================================
        # COMPILE METRICS
        # =====================================================================

        self.metrics = {
            'SubjectID': self.sid,
            'Trial': self.trial_num,
            'Timestamp': datetime.now().strftime(TIMESTAMP_FORMAT),
            # Kinematic
            'TotalTime_s': round(total_time, 4),
            'PathLength_units': round(total_path_length, 6),
            'MeanVelocity_units_s': round(mean_velocity, 6),
            'MeanAcceleration_units_s2': round(mean_acceleration, 6),
            'NIV': niv,
            'SurfaceTime_s': round(surface_time, 4),
            'AirTime_s': round(air_time, 4),
            # Error/Precision
            'RMSE_units': round(rmse, 6),
            'BoundaryCrossings': boundary_crossings,
            'StrokeCount': stroke_count,
            'PenLiftCount': pen_lift_count,
            # Tremor
            'TremorPower_3_7Hz': round(tremor_power, 6),
            # Pressure metrics (tablet-specific)
            'MeanPressure': round(mean_pressure, 4),
            'PressureVariability': round(pressure_variability, 4),
            'HasRealPressure': has_real_pressure,
            # Sample counts
            'TotalSamples': len(self.data),
            'DrawingSamples': int(np.sum(drawing_mask)),
            'HoveringSamples': int(np.sum(~drawing_mask)),
        }

        return self.metrics

    @staticmethod
    def _debounce_binary_state(state_sequence, min_run_samples):
        """
        Remove short one-off drawing spikes from drawing/hovering state.
        Keep short hovering runs so pen lifts are not undercounted.
        """
        if len(state_sequence) == 0 or min_run_samples <= 1:
            return state_sequence.astype(bool)

        state = state_sequence.astype(int).copy()

        while True:
            changed = False
            change_points = np.where(np.diff(state) != 0)[0] + 1
            starts = np.concatenate(([0], change_points))
            ends = np.concatenate((change_points, [len(state)]))

            for i, (start, end) in enumerate(zip(starts, ends)):
                run_len = end - start
                if run_len >= min_run_samples:
                    continue
                # Debounce only short drawing spikes: hover -> drawing -> hover
                if state[start] != 1:
                    continue

                prev_val = state[starts[i - 1]] if i > 0 else None
                next_val = state[starts[i + 1]] if i + 1 < len(starts) else None

                if prev_val is None and next_val is None:
                    continue
                if prev_val is None:
                    replacement = next_val
                elif next_val is None:
                    replacement = prev_val
                else:
                    replacement = prev_val if prev_val == next_val else None

                if replacement is not None and np.any(state[start:end] != replacement):
                    state[start:end] = replacement
                    changed = True

            if not changed:
                break

        return state.astype(bool)

    @staticmethod
    def _count_strokes_and_lifts(state_sequence):
        """
        Count drawing segments and pen lifts from debounced drawing state.
        """
        if len(state_sequence) == 0:
            return 0, 0

        state_int = state_sequence.astype(int)
        transitions = np.diff(state_int)
        stroke_count = int(np.sum(transitions == 1) + (1 if state_int[0] == 1 else 0))
        pen_lift_count = int(np.sum(transitions == -1))
        return stroke_count, pen_lift_count

    def _empty_metrics(self):
        """Return empty metrics structure."""
        return {
            'SubjectID': self.sid,
            'Trial': self.trial_num,
            'Timestamp': datetime.now().strftime(TIMESTAMP_FORMAT),
            'TotalTime_s': 0,
            'PathLength_units': 0,
            'MeanVelocity_units_s': 0,
            'MeanAcceleration_units_s2': 0,
            'NIV': 0,
            'SurfaceTime_s': 0,
            'AirTime_s': 0,
            'RMSE_units': 0,
            'BoundaryCrossings': 0,
            'StrokeCount': 0,
            'PenLiftCount': 0,
            'TremorPower_3_7Hz': 0,
            'MeanPressure': 0,
            'PressureVariability': 0,
            'HasRealPressure': False,
            'TotalSamples': 0,
            'DrawingSamples': 0,
            'HoveringSamples': 0,
        }

# =============================================================================
# Class: ExperimentFlow
# =============================================================================

class ExperimentFlow:
    """
    Manages the experiment state machine:
    1. Login Screen - Subject ID input
    2. Instructions Screen - Task explanation
    3. Task Screen - Spiral drawing with recording
    """

    def __init__(self):
        # Initialize Monitor
        self.mon = monitors.Monitor('spiralMonitor')
        self.mon.setWidth(30)      # Screen width in cm (approximate)
        self.mon.setDistance(60)   # Viewing distance in cm
        self.mon.setSizePix(WIN_SIZE)

        # Initialize Window
        self.win = visual.Window(
            size=WIN_SIZE,
            fullscr=WIN_FULLSCREEN,
            units=WIN_UNITS,
            color=BG_COLOR,
            allowGUI=True,
            monitor=self.mon,
            checkTiming=False,
            useFBO=True,
        )

        # Store actual window size (may differ on Retina)
        self.actual_size = self.win.size
        print(f"[WINDOW] Requested: {WIN_SIZE}, Actual: {self.actual_size}")
        print(f"[WINDOW] Units: {WIN_UNITS}")

        # Calculate aspect ratio and coordinate ranges
        self.aspect_ratio = self.actual_size[0] / self.actual_size[1]
        print(f"[WINDOW] Aspect ratio: {self.aspect_ratio:.2f}")
        print(f"[WINDOW] Coordinate range X: [{-self.aspect_ratio/2:.3f}, {self.aspect_ratio/2:.3f}]")
        print(f"[WINDOW] Coordinate range Y: [-0.5, 0.5]")

        # Initialize input handler
        self.tablet_input = TabletInput(self.win)

        # Initialize stimulus (will be created after login)
        self.stimulus = None

        # Experiment state
        self.subject_id = ""
        self.trial_count = 0

        # Prepare data directory
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
            print(f"[DATA] Created directory: {DATA_DIR}")

    def _get_clipboard(self):
        """Get text from system clipboard (supports Cmd+V / Ctrl+V paste)."""
        try:
            if HAS_PYPERCLIP:
                return pyperclip.paste()
            elif HAS_TKINTER:
                root = tk.Tk()
                root.withdraw()  # Hide window
                try:
                    text = root.clipboard_get()
                except tk.TclError:
                    text = ""
                root.destroy()
                return text
            else:
                print("[INPUT] No clipboard library available")
                return ""
        except Exception as e:
            print(f"[INPUT] Clipboard error: {e}")
            return ""

    def _set_clipboard(self, text):
        """Set text to system clipboard (supports Cmd+C / Ctrl+C workflow)."""
        try:
            if HAS_PYPERCLIP:
                pyperclip.copy(text)
                return True
            elif HAS_TKINTER:
                root = tk.Tk()
                root.withdraw()  # Hide window
                root.clipboard_clear()
                root.clipboard_append(text)
                root.update()  # Keep clipboard content after window closes
                root.destroy()
                return True
            else:
                print("[INPUT] No clipboard library available")
                return False
        except Exception as e:
            print(f"[INPUT] Clipboard set error: {e}")
            return False

    def _show_finish_confirmation(self):
        """
        Shows a confirmation dialog before finishing the experiment.
        Returns True if user confirms, False if cancelled.
        """
        # Semi-transparent overlay
        overlay = visual.Rect(
            self.win,
            width=2.0,
            height=2.0,
            pos=(0, 0),
            fillColor='black',
            opacity=0.7,
            autoLog=False
        )

        # Dialog box
        dialog_box = visual.Rect(
            self.win,
            width=0.6,
            height=0.42,
            pos=(0, 0),
            fillColor='white',
            lineColor='#333333',
            lineWidth=3,
            autoLog=False
        )

        # Title
        dialog_title = visual.TextStim(
            self.win,
            text="Zakończyć badanie?",
            pos=(0, 0.14),
            height=0.045,
            color='#333333',
            bold=True,
            autoLog=False
        )

        # Message
        dialog_msg = visual.TextStim(
            self.win,
            text="Czy na pewno chcesz zakończyć?\nDane zostaną zapisane.\nNumer ID będzie potrzebny w dalszej części badania.",
            pos=(0, 0.055),
            height=0.028,
            color='#666666',
            wrapWidth=0.56,
            autoLog=False
        )

        # Bold subject ID for easy verification/copying
        dialog_id = visual.TextStim(
            self.win,
            text=f"ID: {self.subject_id}",
            pos=(0, -0.015),
            height=0.04,
            color='#1565C0',
            bold=True,
            autoLog=False
        )

        # Transient copy feedback (shown after pressing "Skopiuj")
        copy_status = visual.TextStim(
            self.win,
            text="",
            pos=(0, -0.065),
            height=0.023,
            color='#2E7D32',
            autoLog=False
        )

        # Buttons
        btn_copy = visual.Rect(
            self.win,
            width=0.15,
            height=0.06,
            pos=(-0.12, -0.145),
            fillColor='#1E88E5',
            lineColor='#1565C0',
            lineWidth=2,
            autoLog=False
        )
        btn_copy_text = visual.TextStim(
            self.win,
            text="Skopiuj",
            pos=(-0.12, -0.145),
            height=0.03,
            color='white',
            bold=True,
            autoLog=False
        )

        btn_finish = visual.Rect(
            self.win,
            width=0.15,
            height=0.06,
            pos=(0.12, -0.145),
            fillColor='#D32F2F',
            lineColor='#B71C1C',
            lineWidth=2,
            autoLog=False
        )
        btn_finish_text = visual.TextStim(
            self.win,
            text="Zakończ",
            pos=(0.12, -0.145),
            height=0.03,
            color='white',
            bold=True,
            autoLog=False
        )

        # Wait for response
        result = None
        mouse = event.Mouse(win=self.win)
        click_released = False
        copy_feedback_until = 0.0

        while result is None:
            # Draw dialog
            overlay.draw()
            dialog_box.draw()
            dialog_title.draw()
            dialog_msg.draw()
            dialog_id.draw()
            if core.getTime() < copy_feedback_until:
                copy_status.draw()
            btn_copy.draw()
            btn_copy_text.draw()
            btn_finish.draw()
            btn_finish_text.draw()
            self.win.flip()

            # Check keyboard
            keys = event.getKeys(modifiers=True)
            for key_data in keys:
                if isinstance(key_data, tuple):
                    key, mods = key_data
                else:
                    key, mods = key_data, {}

                if key in ('return', 'space'):
                    result = True
                    break
                if key in ('escape',):
                    result = False
                    break

            # Check mouse
            if not mouse.getPressed()[0]:
                click_released = True

            if mouse.getPressed()[0] and click_released:
                pos = mouse.getPos()
                # Copy button
                if -0.195 < pos[0] < -0.045 and -0.175 < pos[1] < -0.115:
                    if self._set_clipboard(self.subject_id):
                        copy_status.text = f"Skopiowano ID: {self.subject_id}"
                        copy_status.color = '#2E7D32'
                    else:
                        copy_status.text = "Nie udało się skopiować ID do schowka."
                        copy_status.color = '#C62828'
                    copy_feedback_until = core.getTime() + 1.8
                    click_released = False
                # Finish button
                elif 0.045 < pos[0] < 0.195 and -0.175 < pos[1] < -0.115:
                    result = True

        core.wait(0.2)  # Brief delay before returning
        return result

    def run_login(self):
        """
        Screen 1: Login
        Custom PsychoPy-based input field (no external dialog)
        """
        self.win.mouseVisible = True

        # Title
        title = visual.TextStim(
            self.win,
            text="Badanie Spirali - Logowanie",
            pos=(0, 0.3),
            height=0.06,
            color='#333333',
            bold=True
        )

        # Label
        label = visual.TextStim(
            self.win,
            text="Wprowadź ID uczestnika:",
            pos=(0, 0.1),
            height=0.04,
            color='#333333'
        )

        # Text input box (simulated)
        input_box = visual.Rect(
            self.win,
            width=0.5,
            height=0.08,
            pos=(0, 0),
            fillColor='white',
            lineColor='#666666',
            lineWidth=2
        )
        input_left_x = input_box.pos[0] - (input_box.width / 2) + 0.02

        # Input text display
        input_text = visual.TextStim(
            self.win,
            text="",
            pos=(input_left_x, input_box.pos[1]),
            height=0.04,
            color='#333333',
            alignText='left',
            anchorHoriz='left'
        )

        # Button
        button_rect = visual.Rect(
            self.win,
            width=0.2,
            height=0.08,
            pos=(0, -0.2),
            fillColor='#4CAF50',
            lineColor='#388E3C',
            lineWidth=2
        )
        button_text = visual.TextStim(
            self.win,
            text="Dalej",
            pos=(0, -0.2),
            height=0.035,
            color='white',
            bold=True
        )

        # Instruction
        hint = visual.TextStim(
            self.win,
            text="Wpisz ID i naciśnij Enter lub kliknij 'Dalej'",
            pos=(0, -0.35),
            height=0.025,
            color='#888888'
        )

        # Input handling
        current_input = ""
        running = True
        input_focused = False
        focus_color = '#2196F3'
        unfocus_color = '#666666'
        unfocus_line_width = 2
        focus_line_width = unfocus_line_width * 3
        mouse = event.Mouse(win=self.win)
        click_released = False

        while running:
            input_box.lineColor = focus_color if input_focused else unfocus_color
            input_box.lineWidth = focus_line_width if input_focused else unfocus_line_width

            # Draw all elements
            title.draw()
            label.draw()
            input_box.draw()

            # Draw input text (without cursor)
            input_text.text = current_input
            input_text.draw()

            button_rect.draw()
            button_text.draw()
            hint.draw()
            self.win.flip()

            # Handle keyboard input (with modifiers for paste support)
            keys = event.getKeys(modifiers=True)
            for key_data in keys:
                if isinstance(key_data, tuple):
                    key, mods = key_data
                else:
                    key, mods = key_data, {}

                # Check for Cmd+V (macOS) or Ctrl+V (Windows/Linux)
                # macOS Command key can be reported as: cmd, command, lcommand, rcommand, lcmd, rcmd
                has_cmd = any(mods.get(k, False) for k in ['cmd', 'command', 'lcommand', 'rcommand', 'lcmd', 'rcmd', 'meta', 'lmeta', 'rmeta'])
                has_ctrl = mods.get('ctrl', False) or mods.get('lctrl', False) or mods.get('rctrl', False)
                is_paste = (key == 'v' and (has_cmd or has_ctrl))

                if key == 'escape':
                    self.close()
                    core.quit()
                elif key == 'return':
                    if current_input.strip():
                        running = False
                elif key == 'backspace' and input_focused:
                    current_input = current_input[:-1]
                elif is_paste and input_focused:
                    # Paste from clipboard
                    clipboard_text = self._get_clipboard()
                    if clipboard_text:
                        # Clean clipboard text (remove newlines, limit length)
                        clipboard_text = clipboard_text.strip().replace('\n', '').replace('\r', '')
                        current_input += clipboard_text[:50]  # Limit to 50 chars
                elif key == 'space' and input_focused:
                    current_input += ' '
                elif len(key) == 1 and input_focused and not mods.get('cmd', False) and not mods.get('ctrl', False):
                    # Single character (ignore if modifier pressed)
                    current_input += key

            # Check mouse click (focus + button)
            if not mouse.getPressed()[0]:
                click_released = True

            if mouse.getPressed()[0] and click_released:
                pos = mouse.getPos()
                in_input_box = (
                    input_box.pos[0] - (input_box.width / 2) < pos[0] < input_box.pos[0] + (input_box.width / 2) and
                    input_box.pos[1] - (input_box.height / 2) < pos[1] < input_box.pos[1] + (input_box.height / 2)
                )
                if -0.1 < pos[0] < 0.1 and -0.24 < pos[1] < -0.16:
                    input_focused = False
                    if current_input.strip():
                        running = False
                    core.wait(0.2)  # Debounce
                else:
                    input_focused = in_input_box
                click_released = False

        self.subject_id = current_input.strip() or "UNKNOWN"
        print(f"[LOGIN] Subject ID: {self.subject_id}")

    def run_instructions(self):
        """
        Screen 2: Instructions
        Displays task instructions in Polish
        """
        self.win.mouseVisible = True

        # Title
        title = visual.TextStim(
            self.win,
            text="Instrukcja",
            pos=(0, 0.35),
            height=0.06,
            color='#333333',
            bold=True
        )

        # Instructions text (Polish)
        instructions = (
            "Twoim zadaniem jest narysowanie czerwonej linii\n"
            "po konturze wyświetlonej spirali.\n\n"
            "1. Po wyświetleniu spirali naciśnij SPACJĘ,\n"
            "   aby rozpocząć rysowanie.\n\n"
            "2. Rysuj linię od zewnątrz spirali do środka,\n"
            "   starając się jak najdokładniej podążać za szarą linią.\n\n"
            "3. Po zakończeniu kliknij 'Zatrzymaj', a następnie 'Zakończ'.\n"
            "   Możesz też nacisnąć SPACJĘ aby wstrzymać rysowanie."
        )

        instr_text = visual.TextStim(
            self.win,
            text=instructions,
            pos=(0, 0),
            height=0.035,
            color='#333333',
            wrapWidth=1.2,
            alignText='left'
        )

        # Start button
        button_rect = visual.Rect(
            self.win,
            width=0.25,
            height=0.1,
            pos=(0, -0.35),
            fillColor='#2196F3',
            lineColor='#1976D2',
            lineWidth=2
        )
        button_text = visual.TextStim(
            self.win,
            text="Start",
            pos=(0, -0.35),
            height=0.04,
            color='white',
            bold=True
        )

        running = True
        while running:
            title.draw()
            instr_text.draw()
            button_rect.draw()
            button_text.draw()
            self.win.flip()

            keys = event.getKeys()
            if 'escape' in keys:
                self.close()
                core.quit()
            if 'space' in keys or 'return' in keys:
                running = False

            # Check mouse click
            mouse = event.Mouse(win=self.win)
            if mouse.getPressed()[0]:
                pos = mouse.getPos()
                if -0.125 < pos[0] < 0.125 and -0.4 < pos[1] < -0.3:
                    running = False
                    core.wait(0.2)

    def run_task(self):
        """
        Screen 3: Task
        Displays spiral and records user drawing
        """
        self.trial_count += 1

        # Initialize stimulus for this trial
        self.stimulus = SpiralStimulus(self.win)
        self.stimulus.reset_trace()

        self.win.mouseVisible = True
        self.tablet_input.clear_events()

        # UI Elements
        id_text = visual.TextStim(
            self.win,
            text=f"ID: {self.subject_id}",
            pos=(-self.aspect_ratio/2 + 0.1, 0.45),
            height=0.03,
            color='#333333',
            anchorHoriz='left'
        )

        status_text = visual.TextStim(
            self.win,
            text="Naciśnij SPACJĘ aby rozpocząć",
            pos=(0, -0.45),
            height=0.03,
            color='#666666'
        )

        # Action button (changes: Zatrzymaj -> Zakończ)
        btn_x = self.aspect_ratio/2 - 0.15
        action_rect = visual.Rect(
            self.win,
            width=0.20,
            height=0.07,
            pos=(btn_x, -0.42),
            fillColor='#FF9800',  # Orange for "Zatrzymaj"
            lineColor='#F57C00',
            lineWidth=2
        )
        action_text = visual.TextStim(
            self.win,
            text="Zatrzymaj",
            pos=(btn_x, -0.42),
            height=0.028,
            color='white',
            bold=True
        )

        # State machine: waiting -> recording -> paused -> finished
        # Button states: hidden (waiting) -> "Zatrzymaj" (recording) -> "Zakończ" (paused)
        state = 'waiting'
        data_records = []
        recording_start_time = None
        total_recording_time = 0.0  # Accumulated recording time
        button_clicked = False  # Debounce flag

        # Main loop
        running = True

        while running:
            # Draw elements
            self.stimulus.draw()
            id_text.draw()

            if state == 'waiting':
                status_text.text = "Naciśnij SPACJĘ aby rozpocząć"
                status_text.color = '#666666'
                # Don't show button in waiting state
            elif state == 'recording':
                status_text.text = "● RYSOWANIE"
                status_text.color = '#E53935'
                # Show "Zatrzymaj" button (orange)
                action_rect.fillColor = '#FF9800'
                action_rect.lineColor = '#F57C00'
                action_text.text = "Zatrzymaj"
                action_rect.draw()
                action_text.draw()
            elif state == 'paused':
                # Show frozen time (no updates while paused)
                status_text.text = "⏸ ZATRZYMANO"
                status_text.color = '#FF9800'
                # Show "Zakończ" button (red)
                action_rect.fillColor = '#F44336'
                action_rect.lineColor = '#D32F2F'
                action_text.text = "Zakończ"
                action_rect.draw()
                action_text.draw()

            status_text.draw()

            self.win.flip()

            # Get input events
            keys = event.getKeys()
            input_events = self.tablet_input.get_events()

            # Handle escape
            if 'escape' in keys:
                self.close()
                core.quit()

            # State transitions
            mouse = event.Mouse(win=self.win)
            mouse_pressed = mouse.getPressed()[0]
            mouse_pos = mouse.getPos()

            # Button click detection (with debounce)
            btn_clicked = False
            if mouse_pressed and not button_clicked:
                if btn_x - 0.10 < mouse_pos[0] < btn_x + 0.10 and -0.455 < mouse_pos[1] < -0.385:
                    btn_clicked = True
                    button_clicked = True
            elif not mouse_pressed:
                button_clicked = False  # Reset debounce

            if state == 'waiting':
                if 'space' in keys:
                    state = 'recording'
                    recording_start_time = core.getTime()
                    print(f"[TASK] Recording started at {recording_start_time:.3f}")

            elif state == 'recording':
                # Process input events and record data (ONLY in recording state)
                for evt in input_events:
                    x = evt['x']
                    y = evt['y']
                    pressure = evt['pressure']
                    is_drawing = pressure > DRAWING_PRESSURE_THRESHOLD

                    # Skip points in button area (prevent line to button)
                    is_in_button_area = (
                        btn_x - 0.12 < x < btn_x + 0.12 and
                        -0.48 < y < -0.36
                    )

                    # Add to visual trace if drawing and not in button area
                    if is_drawing and not is_in_button_area:
                        self.stimulus.add_trace_point([x, y])
                    else:
                        # Prevent linking a new stroke with a previous one
                        self.stimulus.lift_pen()

                    # Determine pen status
                    if is_in_button_area:
                        pen_status = 'button_click'
                    elif is_drawing:
                        pen_status = 'drawing'
                    else:
                        pen_status = 'hovering'

                    # Record all events with full tablet data
                    data_records.append({
                        'time': evt['time'],
                        'x': x,
                        'y': y,
                        'x_screen': evt.get('x_screen', 0),
                        'y_screen': evt.get('y_screen', 0),
                        'pressure': pressure,
                        'rotation': evt.get('rotation', 0),
                        'z': evt.get('z', 0),
                        'tangential_pressure': evt.get('tangential_pressure', 0),
                        'button_state': evt.get('button_state', 0),
                        'status': pen_status
                    })

                # Check for pause (spacebar or button)
                if 'space' in keys or btn_clicked:
                    # Accumulate recording time before pausing
                    total_recording_time += core.getTime() - recording_start_time
                    # Make sure resumed drawing starts a new stroke visually
                    self.stimulus.lift_pen()
                    state = 'paused'
                    print(f"[TASK] Recording paused (total time: {total_recording_time:.1f}s)")

            elif state == 'paused':
                # Check for finish confirmation
                if btn_clicked:
                    # Show confirmation dialog
                    if self._show_finish_confirmation():
                        state = 'finished'
                        running = False
                        print(f"[TASK] Recording finished (confirmed)")
                    else:
                        # User cancelled - resume recording
                        recording_start_time = core.getTime()  # Reset segment start
                        state = 'recording'
                        print(f"[TASK] Recording resumed")

                # Space to resume
                if 'space' in keys:
                    recording_start_time = core.getTime()  # Reset segment start
                    state = 'recording'
                    print(f"[TASK] Recording resumed (spacebar)")

        # Save and analyze data
        self._save_trial_data(data_records)

    def _save_trial_data(self, data_records):
        """Save raw data and computed metrics."""
        if not data_records:
            print("[TASK] No data recorded!")
            return

        # Create DataFrame
        df = pd.DataFrame(data_records)

        # Generate filenames with timestamp
        timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
        base_name = f"{self.subject_id}_trial{self.trial_count}_{timestamp}"

        # Save raw data only in diagnostic mode
        if SAVE_RAW_DATA:
            raw_filename = os.path.join(DATA_DIR, f"{base_name}_raw.csv")
            df.to_csv(raw_filename, index=False)
            print(f"[DATA] Raw data saved: {raw_filename}")
        else:
            print("[DATA] Raw export disabled (SAVE_RAW_DATA=False, results_only mode)")
        print(f"[DATA] Total samples: {len(df)}")

        # Calculate safe zone threshold
        safe_zone = self.stimulus.get_safe_zone_threshold(self.actual_size[1])

        # Run analysis
        analyzer = DataAnalyzer(
            trial_data=df,
            subject_id=self.subject_id,
            trial_num=self.trial_count,
            spiral_vertices=self.stimulus.vertices,
            safe_zone_threshold=safe_zone
        )
        metrics = analyzer.analyze()

        # Save one-row summary to shared results.csv
        results_filename = os.path.join(DATA_DIR, RESULTS_FILENAME)
        ordered_metrics = {col: metrics.get(col, np.nan) for col in DataAnalyzer.RESULT_COLUMNS}
        df_summary = pd.DataFrame([ordered_metrics], columns=DataAnalyzer.RESULT_COLUMNS)

        # Migrate old results schema if needed (e.g., remove deprecated tilt columns)
        if os.path.exists(results_filename):
            try:
                existing_df = pd.read_csv(results_filename)
                existing_cols = list(existing_df.columns)
                if existing_cols != DataAnalyzer.RESULT_COLUMNS:
                    print("[DATA] Migrating results.csv to current column schema")
                    for col in DataAnalyzer.RESULT_COLUMNS:
                        if col not in existing_df.columns:
                            existing_df[col] = np.nan
                    existing_df = existing_df[DataAnalyzer.RESULT_COLUMNS]
                    existing_df.to_csv(results_filename, index=False)
            except Exception as e:
                print(f"[DATA] WARNING: Could not auto-migrate existing results.csv: {e}")
                print("[DATA] Continuing with append attempt using current schema")

        # Append or create with stable column order
        if os.path.exists(results_filename):
            df_summary.to_csv(results_filename, mode='a', header=False, index=False)
        else:
            df_summary.to_csv(results_filename, index=False)

        print(f"[DATA] Summary saved: {results_filename}")
        print(f"[METRICS] Trial {self.trial_count} results:")
        for key, value in metrics.items():
            print(f"    {key}: {value}")

    def close(self):
        """Clean up resources."""
        print("[APP] Closing...")
        if self.tablet_input:
            self.tablet_input.close()
        if self.win:
            self.win.close()

    def run(self):
        """Main experiment flow."""
        try:
            self.run_login()
            self.run_instructions()
            self.run_task()
        except Exception as e:
            print(f"[ERROR] {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.close()

# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Neuromotor Assessment Task - Spiral Drawing")
    print("=" * 60)

    app = ExperimentFlow()
    app.run()

    print("=" * 60)
    print("Experiment completed.")
    print("=" * 60)
    core.quit()
