#!/usr/bin/env python3
"""
Generate Scene Images

Creates two images for each scene folder:
1. scene_layout.png - Simple layout showing just obstacles and site boundary (no simulation)
2. scene_simulation.png - Rendered in the EXACT style of the training script (visualize_layout_with_quality)

Usage:
    python scripts/generate_scene_images.py
"""
import sys
import os
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

from utils.scene_loader import load_scene, Scene
from envs.building_layout_env import BuildingLayoutEnv


# =============================================================================
# FIXED PHYSICAL CONSTANTS
# =============================================================================
BUILDING_WIDTH = 30
BUILDING_DEPTH = 15


def render_scene_layout(scene: Scene, save_path: str):
    """
    Render a simple layout image showing just obstacles and site boundary.
    No sunlight simulation, no heatmap - just the geometric layout.
    """
    # Use scene dimensions (per-scene configurable)
    site_width = scene.site_width
    site_height = scene.site_height
    
    # Keep figure size consistent for readable fonts
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Background
    ax.set_facecolor('#f5f5f5')
    
    # Site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='black', facecolor='none',
    )
    ax.add_patch(site_rect)
    
    # Draw obstacles in gray
    for obs in scene.obstacles:
        x_min = obs.x - obs.width / 2
        y_min = obs.y - obs.depth / 2
        
        obstacle_rect = FancyBboxPatch(
            (x_min, y_min), obs.width, obs.depth,
            boxstyle="round,pad=0.02",
            linewidth=2,
            edgecolor='#404040',  # Dark gray edge
            facecolor='#808080',  # Medium gray fill
            alpha=0.9,
        )
        ax.add_patch(obstacle_rect)
        
        # Label
        ax.annotate(
            obs.name,
            (obs.x, obs.y),
            ha='center', va='center',
            fontsize=9, fontweight='bold',
            color='white',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#404040', alpha=0.8),
        )
    
    ax.set_xlim(0, site_width)
    ax.set_ylim(0, site_height)
    ax.set_aspect('equal')
    ax.set_xlabel('X (East-West) [m]', fontsize=11)
    ax.set_ylabel('Y (North-South) [m]', fontsize=11)
    ax.set_title(f'Scene Layout: {scene.name}\n(No simulation)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {save_path}")


def render_scene_simulation(scene: Scene, save_path: str):
    """
    Render the scene in the EXACT style of visualize_layout_with_quality()
    from the training script. This creates:
    - Left panel: Sunlight heatmap with obstacles
    - Right panel: Narrow info panel with colorbar and scene details
    """
    # Create environment with real sunlight simulation to get the sunlight grid
    scene_path = None
    for folder in Path("scenes").iterdir():
        if folder.is_dir():
            yaml_file = folder / "scene.yaml"
            if yaml_file.exists():
                loaded = load_scene(str(yaml_file))
                if loaded.name == scene.name:
                    scene_path = str(yaml_file)
                    break
    
    if scene_path is None:
        print(f"  WARNING: Could not find scene path for {scene.name}")
        return
    
    print(f"  Running sunlight simulation for {scene.name}...")
    env = BuildingLayoutEnv(
        use_mock_simulation=False,
        scene_path=scene_path,
        force_cpu=True,
        render_mode='rgb_array'
    )
    obs, info = env.reset()
    
    # Get the sunlight grid (normalized 0-1, where 1 = 480 minutes)
    sunlight_grid = env.sunlight_grid.copy()
    
    env.close()
    
    # Now render in the exact style of visualize_layout_with_quality
    _render_with_quality_style(scene, sunlight_grid, save_path)


def _render_with_quality_style(scene: Scene, sunlight_map: np.ndarray, save_path: str):
    """
    Render scene in the exact style of visualize_layout_with_quality() from training script.
    """
    # Use scene dimensions (per-scene configurable)
    site_width = scene.site_width
    site_height = scene.site_height
    
    # Keep figure size consistent for readable fonts
    figsize = (13, 10)
    
    # Create figure with GridSpec: main plot (left) + narrow info panel (right)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, 2, width_ratios=[6, 1], wspace=0.01)
    
    ax_main = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])
    
    # ==========================================================================
    # Main Plot (Left): Scene with Sunlight Heatmap
    # ==========================================================================
    
    # Colormap for sunlight: black (invalid) -> purple -> blue -> green -> yellow
    colors_sunlight = ['#1a1a2e', '#4a148c', '#1565c0', '#2e7d32', '#f9a825', '#ff6f00']
    cmap_sunlight = LinearSegmentedColormap.from_list('Sunlight', colors_sunlight)
    
    # Convert to minutes (480 is max based on config)
    sunlight_minutes = sunlight_map * 480.0
    
    # Create display array: invalid areas (< 120 min) = 0, valid areas scaled
    display_sunlight = np.zeros_like(sunlight_minutes)
    valid_mask = sunlight_minutes >= 120.0
    # Invalid areas (< 120 min) stay at 0 (black/dark)
    # Valid areas (>= 120 min) are scaled from 0.15 to 1.0
    display_sunlight[valid_mask] = 0.15 + 0.85 * (sunlight_minutes[valid_mask] - 120) / (480 - 120)
    display_sunlight = np.clip(display_sunlight, 0, 1)
    
    ax_main.imshow(
        display_sunlight,
        origin='lower',
        extent=[0, site_width, 0, site_height],
        cmap=cmap_sunlight,
        alpha=0.85,
        vmin=0,
        vmax=1,
    )
    
    # Site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='white', facecolor='none',
    )
    ax_main.add_patch(site_rect)
    
    # Plot quadrant divisions
    ax_main.axhline(y=site_height/2, color='white', linestyle=':', alpha=0.3, linewidth=1)
    ax_main.axvline(x=site_width/2, color='white', linestyle=':', alpha=0.3, linewidth=1)
    
    # Draw obstacles in gray
    for obs in scene.obstacles:
        x_min = obs.x - obs.width / 2
        y_min = obs.y - obs.depth / 2
        
        obstacle_rect = FancyBboxPatch(
            (x_min, y_min), obs.width, obs.depth,
            boxstyle="round,pad=0.02",
            linewidth=2,
            edgecolor='#404040',  # Dark gray edge
            facecolor='#808080',  # Medium gray fill
            alpha=0.9,
        )
        ax_main.add_patch(obstacle_rect)
        
        # Obstacle label
        ax_main.annotate(
            obs.name,
            (obs.x, obs.y),
            ha='center', va='center',
            fontsize=9, fontweight='bold',
            color='white',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#404040', alpha=0.8),
        )
    
    ax_main.set_xlim(0, site_width)
    ax_main.set_ylim(0, site_height)
    ax_main.set_aspect('equal')
    ax_main.set_xlabel('X (East-West) [m]', fontsize=11, color='#333')
    ax_main.set_ylabel('Y (North-South) [m]', fontsize=11, color='#333')
    ax_main.set_title(f'Scene: {scene.name} (0 buildings)', fontsize=14, fontweight='bold', pad=10)
    ax_main.grid(True, alpha=0.2, color='white')
    
    # ==========================================================================
    # Info Panel (Right): Sunlight Colorbar + Scene Info
    # ==========================================================================
    ax_info.set_facecolor('#f5f5f5')
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis('off')
    
    # --- Sunlight Colorbar ---
    cbar_left = 0.0
    cbar_width = 0.40
    cbar_bottom = 0.55
    cbar_height = 0.40
    
    # Draw colorbar gradient matching actual data mapping
    gradient = np.zeros((256, 1))
    gradient[:38] = 0.0  # Invalid region: solid black
    gradient[38:] = np.linspace(0.15, 1.0, 256 - 38).reshape(-1, 1)  # Valid region: gradient
    
    cbar_ax = fig.add_axes([
        ax_info.get_position().x0 + cbar_left * ax_info.get_position().width,
        ax_info.get_position().y0 + cbar_bottom * ax_info.get_position().height,
        cbar_width * ax_info.get_position().width,
        cbar_height * ax_info.get_position().height
    ])
    cbar_ax.imshow(gradient, aspect='auto', cmap=cmap_sunlight, origin='lower', vmin=0, vmax=1)
    cbar_ax.set_xticks([])
    cbar_ax.set_yticks([19, 38, 110, 183, 255])
    cbar_ax.set_yticklabels(['<120\n(invalid)', '120', '240', '360', '480'], fontsize=9)
    cbar_ax.yaxis.tick_right()
    cbar_ax.set_title('Sunlight\n(minutes)', fontsize=10, fontweight='bold', pad=8)
    
    # --- Scene Info ---
    info_y = 0.48
    ax_info.text(0.05, info_y, 'Scene Info', ha='left', va='top',
                 fontsize=12, fontweight='bold', transform=ax_info.transAxes)
    
    # Count valid positions
    valid_positions = np.sum(valid_mask)
    total_positions = site_width * site_height
    
    info_text = (
        f"Name: {scene.name}\n"
        f"Obstacles: {len(scene.obstacles)}\n"
        f"Buildings: 0\n"
        f"Valid area: {valid_positions/total_positions*100:.1f}%"
    )
    ax_info.text(0.05, info_y - 0.06, info_text, ha='left', va='top',
                 fontsize=10, fontfamily='monospace', transform=ax_info.transAxes,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', 
                          edgecolor='orange', alpha=0.9))
    
    # --- Obstacle Details ---
    obs_y = 0.28
    ax_info.text(0.05, obs_y, 'Obstacles', ha='left', va='top',
                 fontsize=12, fontweight='bold', transform=ax_info.transAxes)
    
    if len(scene.obstacles) > 0:
        obs_lines = []
        for obs in scene.obstacles:
            obs_lines.append(f"{obs.name}:")
            obs_lines.append(f"  pos: ({obs.x},{obs.y})")
            obs_lines.append(f"  size: {obs.width}x{obs.depth}x{obs.height}")
        obs_text = '\n'.join(obs_lines[:12])  # Limit lines
        
        ax_info.text(0.05, obs_y - 0.05, obs_text, ha='left', va='top',
                     fontsize=8, fontfamily='monospace', transform=ax_info.transAxes,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                              edgecolor='gray', alpha=0.9))
    else:
        ax_info.text(0.05, obs_y - 0.05, "(none)", ha='left', va='top',
                     fontsize=9, transform=ax_info.transAxes)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {save_path}")


def main():
    """Generate images for all scene folders"""
    print("\n" + "="*70)
    print("GENERATING SCENE IMAGES")
    print("="*70)
    
    scenes_dir = Path("scenes")
    
    for scene_folder in sorted(scenes_dir.iterdir()):
        if not scene_folder.is_dir():
            continue
        
        scene_yaml = scene_folder / "scene.yaml"
        if not scene_yaml.exists():
            print(f"\nSkipping {scene_folder.name}: no scene.yaml found")
            continue
        
        print(f"\nProcessing: {scene_folder.name}")
        
        # Load scene
        scene = load_scene(str(scene_yaml))
        print(f"  Scene: {scene.name}")
        print(f"  Size: {scene.site_width}x{scene.site_height}m")
        print(f"  Obstacles: {len(scene.obstacles)}")
        
        # Remove old scene.png if it exists
        old_combined = scene_folder / "scene.png"
        if old_combined.exists():
            old_combined.unlink()
            print(f"  Removed old: scene.png")
        
        # Generate layout image (no simulation)
        layout_path = scene_folder / "scene_layout.png"
        render_scene_layout(scene, str(layout_path))
        
        # Generate simulation image (training script style)
        simulation_path = scene_folder / "scene_simulation.png"
        render_scene_simulation(scene, str(simulation_path))
    
    print("\n" + "="*70)
    print("DONE")
    print("="*70)
    print("\nGenerated for each scene:")
    print("  - scene_layout.png     (simple layout, no simulation)")
    print("  - scene_simulation.png (training script style with sunlight)")
    print()


if __name__ == '__main__':
    main()
