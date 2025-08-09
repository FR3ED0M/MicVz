#!/usr/bin/env python

# This script creates a real-time audio visualizer using Pygame for dynamic graphics
# and PyAudio for capturing microphone input.

# Required libraries:
# pip install pyaudio numpy pygame

import pyaudio
import numpy as np
import pygame
import sys

# --- Audio Stream Parameters ---
CHUNK = 1024  # Number of audio frames per buffer
FORMAT = pyaudio.paInt16  # Audio format (16-bit signed integer)
CHANNELS = 1  # Number of audio channels
RATE = 44100  # Sample rate (samples per second)

# --- Pygame Setup ---
pygame.init()
WIDTH, HEIGHT = 1000, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pygame Audio Visualizer")
clock = pygame.time.Clock()

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
CYAN = (0, 255, 255)

# --- PyAudio Setup ---
p = None      # Initialize p to None for safe cleanup
stream = None # Initialize stream to None for safe cleanup

# --- Main Visualization Loop ---

try:
    p = pyaudio.PyAudio()

    # Open the audio stream using the default input device
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    print("Starting audio stream...")
    
    # --- Visualization Parameters ---
    # Create a grid of points for the circles
    GRID_SPACING = 35
    grid_points = []
    for x in range(GRID_SPACING, WIDTH - GRID_SPACING, GRID_SPACING):
        for y in range(GRID_SPACING, HEIGHT - GRID_SPACING, GRID_SPACING):
            grid_points.append((x, y))

    # Calculate frequencies for each grid point
    # We will map a range of frequencies to each point in the grid
    num_points = len(grid_points)
    fft_range = RATE // 2  # Max frequency is half the sample rate
    freq_indices = np.linspace(0, CHUNK // 2 - 1, num_points, dtype=int)

    # Main Pygame loop
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # Read a chunk of audio data
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            data_int = np.frombuffer(data, dtype=np.int16)
        except IOError:
            continue # Skip this frame if there's an I/O error
            
        # Apply the Fast Fourier Transform (FFT)
        fft_data = np.abs(np.fft.rfft(data_int))
        
        # Clear the screen
        screen.fill(BLACK)
        
        # Draw the visualizer
        for i, point in enumerate(grid_points):
            # Map the frequency to the current grid point
            freq_index = freq_indices[i]
            amplitude = fft_data[freq_index]
            
            # Use the amplitude to determine the circle's radius and color
            # Normalize the amplitude for better visual scaling
            normalized_amp = min(amplitude / 15000, 1.0)
            radius = 2 + int(normalized_amp * GRID_SPACING / 2)
            
            # Map the amplitude to a color
            color_value = int(255 * normalized_amp)
            color = (color_value, 255 - color_value, 255) # A dynamic color shift
            
            pygame.draw.circle(screen, color, point, radius, 0)
        
        # Update the display
        pygame.display.flip()
        
        # Limit the frame rate
        clock.tick(60)

except KeyboardInterrupt:
    print("Stopping audio stream...")
except Exception as e:
    print(f"An error occurred: {e}")

finally:
    # --- Cleanup ---
    if 'stream' in locals() and stream is not None:
        stream.stop_stream()
        stream.close()
    if p is not None:
        p.terminate()
    pygame.quit()
    sys.exit()
