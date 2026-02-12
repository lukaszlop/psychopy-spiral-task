#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wacom Tablet Test Script
========================

This script tests tablet input functionality on macOS.
It verifies that pressure, tilt, and position data are being captured correctly.

REQUIREMENTS:
1. macOS with Wacom tablet connected
2. Input Monitoring permission granted:
   System Settings > Privacy & Security > Input Monitoring
   Add Terminal.app (or your IDE) to the list

Usage:
    python test_tablet.py
"""

import sys
import time

# Check platform
if sys.platform != 'darwin':
    print("This test is designed for macOS.")
    print("On Windows, use the main experiment.py - it will use Wintab API.")
    sys.exit(1)

print("=" * 60)
print("WACOM TABLET TEST - macOS Native API")
print("=" * 60)
print()

# Test Quartz availability
print("[1/4] Testing Quartz framework availability...")
try:
    from Quartz import (
        CGEventTapCreate, CGEventTapEnable,
        kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionListenOnly,
        CGEventMaskBit, kCGEventLeftMouseDown, kCGEventLeftMouseUp,
        kCGEventLeftMouseDragged, kCGEventMouseMoved,
        kCGEventTabletPointer, kCGEventTabletProximity,
        CGEventGetDoubleValueField, CGEventGetIntegerValueField, CGEventGetLocation,
        CFMachPortCreateRunLoopSource, CFRunLoopGetCurrent, CFRunLoopAddSource,
        kCFRunLoopDefaultMode, CFRunLoopRunInMode
    )
    print("  ✓ Quartz framework loaded successfully")
except ImportError as e:
    print(f"  ✗ Quartz not available: {e}")
    print("  Install with: pip install pyobjc-framework-Quartz")
    sys.exit(1)

# Tablet field constants
kCGTabletEventPointPressure = 5
kCGTabletEventTiltX = 6
kCGTabletEventTiltY = 7
kCGTabletEventRotation = 8
kCGTabletEventPointZ = 3

print()
print("[2/4] Creating event tap...")

# Storage for events
samples = []
stats = {
    'total_events': 0,
    'tablet_events': 0,
    'max_pressure': 0.0,
    'has_tilt': False,
}

def callback(proxy, type_, event, refcon):
    """Event callback."""
    global stats

    try:
        loc = CGEventGetLocation(event)
        pressure = CGEventGetDoubleValueField(event, kCGTabletEventPointPressure)
        tilt_x = CGEventGetDoubleValueField(event, kCGTabletEventTiltX)
        tilt_y = CGEventGetDoubleValueField(event, kCGTabletEventTiltY)

        stats['total_events'] += 1

        # Check for tablet data
        if pressure > 0.001 or abs(tilt_x) > 0.001 or abs(tilt_y) > 0.001:
            stats['tablet_events'] += 1
            stats['max_pressure'] = max(stats['max_pressure'], pressure)
            if abs(tilt_x) > 0.001 or abs(tilt_y) > 0.001:
                stats['has_tilt'] = True

            # Store sample
            samples.append({
                'time': time.time(),
                'x': loc.x,
                'y': loc.y,
                'pressure': pressure,
                'tilt_x': tilt_x,
                'tilt_y': tilt_y,
            })

            # Print live data
            print(f"\r  Tablet: x={loc.x:7.1f}, y={loc.y:7.1f}, "
                  f"pressure={pressure:.4f}, tilt=({tilt_x:+.3f}, {tilt_y:+.3f})  ", end='')
    except:
        pass

    return event

# Create event mask
mask = (CGEventMaskBit(kCGEventLeftMouseDown) |
        CGEventMaskBit(kCGEventLeftMouseUp) |
        CGEventMaskBit(kCGEventLeftMouseDragged) |
        CGEventMaskBit(kCGEventMouseMoved) |
        CGEventMaskBit(kCGEventTabletPointer) |
        CGEventMaskBit(kCGEventTabletProximity))

# Create event tap
tap = CGEventTapCreate(
    kCGSessionEventTap,
    kCGHeadInsertEventTap,
    kCGEventTapOptionListenOnly,
    mask,
    callback,
    None
)

if tap is None:
    print("  ✗ ERROR: Could not create event tap!")
    print()
    print("  SOLUTION: Grant Input Monitoring permission")
    print("  1. Open System Settings")
    print("  2. Go to Privacy & Security > Input Monitoring")
    print("  3. Add Terminal.app (or your IDE/Python)")
    print("  4. Restart this script")
    print()
    sys.exit(1)

print("  ✓ Event tap created successfully")
print()
print("[3/4] Testing tablet input (10 seconds)...")
print()
print("  ╔════════════════════════════════════════════════════════════╗")
print("  ║  Move your Wacom pen over the tablet and draw something!  ║")
print("  ║  Press the pen against the tablet to test pressure.       ║")
print("  ╚════════════════════════════════════════════════════════════╝")
print()

# Add to run loop
source = CFMachPortCreateRunLoopSource(None, tap, 0)
CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopDefaultMode)
CGEventTapEnable(tap, True)

# Run for 10 seconds
print("  Recording", end='', flush=True)
for i in range(10):
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0, False)
    print(".", end='', flush=True)
print(" Done!")
print()

# Disable tap
CGEventTapEnable(tap, False)

# Results
print("[4/4] Results:")
print()
print(f"  Total events captured: {stats['total_events']}")
print(f"  Tablet events (with pressure/tilt): {stats['tablet_events']}")
print()

if stats['tablet_events'] > 0:
    print("  ✓ TABLET DATA DETECTED!")
    print()
    print(f"  Maximum pressure recorded: {stats['max_pressure']:.4f}")
    print(f"  Tilt data available: {'Yes' if stats['has_tilt'] else 'No'}")
    print()

    # Analyze pressure range
    if stats['max_pressure'] > 0.9:
        print("  Pressure range: FULL (0.0 - 1.0)")
    elif stats['max_pressure'] > 0.5:
        print("  Pressure range: GOOD (0.0 - 0.9)")
    elif stats['max_pressure'] > 0.1:
        print("  Pressure range: LIMITED (pen may not be fully pressed)")
    else:
        print("  Pressure range: MINIMAL (try pressing harder)")

    print()
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║  SUCCESS! Your tablet is working correctly.             ║")
    print("  ║  You can now run the main experiment:                   ║")
    print("  ║                                                         ║")
    print("  ║    python experiment.py                                 ║")
    print("  ╚══════════════════════════════════════════════════════════╝")
else:
    print("  ✗ NO TABLET DATA DETECTED")
    print()
    if stats['total_events'] > 0:
        print("  Mouse events were detected, but no tablet-specific data.")
        print("  Possible causes:")
        print("  1. Wacom tablet not connected or drivers not installed")
        print("  2. Pen was not touching the tablet")
        print("  3. Tablet not recognized by macOS")
        print()
        print("  Try:")
        print("  - Check Wacom tablet connection")
        print("  - Install/update Wacom drivers")
        print("  - Test tablet in other apps (e.g., Preview)")
    else:
        print("  No events captured at all.")
        print("  - Verify Input Monitoring permission is granted")
        print("  - Try restarting Terminal/IDE after granting permission")

print()
print("=" * 60)
print("Test complete.")
print("=" * 60)
