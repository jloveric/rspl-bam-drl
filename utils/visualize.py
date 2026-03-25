"""
Visualization Utilities

Functions for visualizing building layouts, sunlight maps, and training progress.
"""
import json
import os
import time
from typing import List, Tuple, Optional, Dict, Any, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon
from matplotlib.collections import PatchCollection
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, Normalize


# =============================================================================
# FIXED PHYSICAL CONSTANTS (DO NOT MODIFY)
# =============================================================================
BUILDING_WIDTH = 35      # East-West dimension in meters
BUILDING_DEPTH = 16      # North-South dimension in meters

# Default site dimensions (can be overridden per-scene)
DEFAULT_SITE_WIDTH = 200   # Site width in meters
DEFAULT_SITE_HEIGHT = 200  # Site height in meters
# =============================================================================

# region agent log helpers
DEBUG_LOG_PATH = "/mnt/project_modelware_roce/zhaojian/lizikang/Building_sunlight/building_sunlight/.cursor/debug-ede02f.log"
DEBUG_SESSION_ID = "ede02f"


def _append_debug_log(
    run_id: str,
    hypothesis_id: str,
    location: str,
    message: str,
    data: Dict[str, Any],
) -> None:
    """Append a single NDJSON debug entry for this investigation."""
    payload = {
        "sessionId": DEBUG_SESSION_ID,
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as debug_file:
            debug_file.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        pass
# endregion


def _parse_building(
    building: Union[Tuple[int, int], Tuple[int, int, float]]
) -> Tuple[int, int, float]:
    """Parse building tuple into (x, y, rotation_deg)."""
    if len(building) >= 3:
        x, y, rotation = building[0], building[1], building[2]
        return int(x), int(y), float(rotation)
    x, y = building[0], building[1]
    return int(x), int(y), 0.0


def _serialize_layout_for_summary(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
) -> List[Tuple[int, int]]:
    """Normalize layout entries to position-only tuples for new summaries."""
    return [(int(building[0]), int(building[1])) for building in buildings]


def _get_rotated_corners(x: float, y: float, rotation_deg: float) -> np.ndarray:
    """Get rotated building footprint corners."""
    half_w = BUILDING_WIDTH / 2.0
    half_d = BUILDING_DEPTH / 2.0
    corners = np.array([
        [-half_w, -half_d],
        [half_w, -half_d],
        [half_w, half_d],
        [-half_w, half_d],
    ], dtype=np.float32)
    
    if rotation_deg != 0.0:
        rad = np.deg2rad(rotation_deg)
        cos_r = np.cos(rad)
        sin_r = np.sin(rad)
        rot = np.array([[cos_r, -sin_r], [sin_r, cos_r]], dtype=np.float32)
        corners = corners @ rot.T
    
    corners[:, 0] += float(x)
    corners[:, 1] += float(y)
    return corners


def _draw_building_patch(
    ax: plt.Axes,
    x: float,
    y: float,
    rotation_deg: float,
    edgecolor: str,
    facecolor: str,
    linewidth: float = 2.0,
    alpha: float = 1.0,
) -> None:
    """Draw a building footprint as rectangle or polygon."""
    if rotation_deg == 0.0:
        rect = Rectangle(
            (x - BUILDING_WIDTH / 2.0, y - BUILDING_DEPTH / 2.0),
            BUILDING_WIDTH,
            BUILDING_DEPTH,
            linewidth=linewidth,
            edgecolor=edgecolor,
            facecolor=facecolor,
            alpha=alpha,
        )
        ax.add_patch(rect)
        return
    
    corners = _get_rotated_corners(x, y, rotation_deg)
    poly = Polygon(
        corners,
        closed=True,
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=alpha,
    )
    ax.add_patch(poly)

# =============================================================================
# SUNLIGHT COLORMAP DEFINITION
# =============================================================================
# Gradient colors at hour boundaries:
# 0h: Red, 1h: Yellow, 2h: Green, 3h: Cyan,
# 4h: Blue, 5h: Magenta, 6h: White, 7h+: Gray
# Colors smoothly transition between these anchor points.
SUNLIGHT_COLORS = [
    '#ff0000',  # 0h: Red (R)
    '#ffff00',  # 1h: Yellow (Y)
    '#00ff00',  # 2h: Green (G)
    '#00ffff',  # 3h: Cyan (C)
    '#0000ff',  # 4h: Blue (B)
    '#ff00ff',  # 5h: Magenta (M)
    '#ffffff',  # 6h: White
    '#808080',  # 7h: Gray
    '#808080',  # 8h: Gray (same as 7h for end)
]
# Boundaries in minutes (0, 60, 120, 180, 240, 300, 360, 420, 480)
SUNLIGHT_BOUNDARIES_MINUTES = [0, 60, 120, 180, 240, 300, 360, 420, 480]
# Boundaries in hours for labels
SUNLIGHT_HOUR_LABELS = ['0', '1', '2', '3', '4', '5', '6', '7', '8']


def get_sunlight_cmap_and_norm():
    """
    Get the gradient sunlight colormap and normalizer.
    
    Returns:
        Tuple of (LinearSegmentedColormap, Normalize) for sunlight visualization.
        The colormap creates smooth gradients between hour boundaries:
        - 0h: Red -> 1h: Yellow -> 2h: Green -> 3h: Cyan
        - 4h: Blue -> 5h: Magenta -> 6h: White -> 7h+: Gray
    """
    # Create color positions normalized to 0-1 (480 minutes = 1.0)
    positions = [m / 480.0 for m in SUNLIGHT_BOUNDARIES_MINUTES]
    
    # Create LinearSegmentedColormap with gradient between colors
    cmap = LinearSegmentedColormap.from_list(
        'SunlightGradient',
        list(zip(positions, SUNLIGHT_COLORS)),
    )
    
    # Normalize to 0-480 minutes range
    norm = Normalize(vmin=0, vmax=480)
    return cmap, norm
# =============================================================================


def visualize_layout(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    sunlight_map: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (12, 10),
    site_width: int = DEFAULT_SITE_WIDTH,
    site_height: int = DEFAULT_SITE_HEIGHT,
) -> Optional[plt.Figure]:
    """
    Visualize a building layout on the site.
    
    Args:
        buildings: List of (x, y) or (x, y, rotation_deg) tuples
        sunlight_map: Optional 2D array of sunlight values
        valid_mask: Optional 2D array of valid placement mask
        save_path: Path to save the figure
        title: Plot title
        show: Whether to display the plot
        figsize: Figure size
        site_width: Site width in meters (default 200)
        site_height: Site height in meters (default 200)
    
    Returns:
        Matplotlib figure if show=False, else None
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Plot sunlight map if provided
    if sunlight_map is not None:
        im = ax.imshow(
            sunlight_map,
            origin='lower',
            extent=[0, site_width, 0, site_height],
            cmap='YlOrRd',
            alpha=0.7,
        )
        plt.colorbar(im, ax=ax, label='Sunlight (normalized)', shrink=0.8)
    else:
        # Plain background
        ax.set_facecolor('#f0f0f0')
    
    # Plot site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='black', facecolor='none',
        linestyle='-'
    )
    ax.add_patch(site_rect)
    
    normalized_buildings = [_parse_building(b) for b in buildings]
    
    # Plot buildings
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(normalized_buildings)))
    
    for idx, (cx, cy, rotation) in enumerate(normalized_buildings):
        _draw_building_patch(
            ax,
            cx,
            cy,
            rotation,
            edgecolor='darkblue',
            facecolor=colors[idx],
            linewidth=2,
            alpha=0.8,
        )
        
        # Building center marker
        ax.plot(cx, cy, 'ko', markersize=5)
        
        # Building label
        ax.annotate(
            f'B{idx + 1}',
            (cx, cy),
            ha='center', va='center',
            fontsize=10, fontweight='bold',
            color='white',
        )
        
        # Mark southern edge (for sunlight check)
        # Mark southern edge (for sunlight check) using rotated south edge
        corners = _get_rotated_corners(cx, cy, rotation)
        ax.plot(
            [corners[0, 0], corners[1, 0]],
            [corners[0, 1], corners[1, 1]],
            'r-', linewidth=2, alpha=0.7,
        )
    
    # Set axis properties
    ax.set_xlim(-5, site_width + 5)
    ax.set_ylim(-5, site_height + 5)
    ax.set_aspect('equal')
    ax.set_xlabel('X (East-West) [m]', fontsize=12)
    ax.set_ylabel('Y (North-South) [m]', fontsize=12)
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    else:
        ax.set_title(f'Building Layout ({len(normalized_buildings)} buildings)', fontsize=14)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Rectangle((0, 0), 1, 1, facecolor='steelblue', edgecolor='darkblue',
                  alpha=0.8, label='Building footprint'),
        Line2D([0], [0], color='red', linewidth=2, label='Southern edge'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


def visualize_episode(
    placements_history: List[Dict[str, Any]],
    final_buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = True,
    site_width: int = DEFAULT_SITE_WIDTH,
    site_height: int = DEFAULT_SITE_HEIGHT,
) -> Optional[plt.Figure]:
    """
    Visualize the progression of placements during an episode.
    
    Args:
        placements_history: List of placement records
        final_buildings: Final list of building centers (optionally with rotation)
        save_path: Path to save the figure
        title: Plot title
        show: Whether to display the plot
        site_width: Site width in meters (default 200)
        site_height: Site height in meters (default 200)
    
    Returns:
        Matplotlib figure if show=False, else None
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left plot: Final layout
    ax1 = axes[0]
    ax1.set_facecolor('#f0f0f0')
    
    # Site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='black', facecolor='none',
    )
    ax1.add_patch(site_rect)
    
    # Valid region
    valid_x_min = BUILDING_WIDTH // 2
    valid_y_min = (BUILDING_DEPTH + 1) // 2
    valid_x_max = site_width - valid_x_min
    valid_y_max = site_height - valid_y_min
    valid_rect = Rectangle(
        (valid_x_min, valid_y_min),
        valid_x_max - valid_x_min + 1,
        valid_y_max - valid_y_min + 1,
        linewidth=1, edgecolor='green', facecolor='lightgreen',
        alpha=0.2, linestyle='--'
    )
    ax1.add_patch(valid_rect)
    
    normalized_final = [_parse_building(b) for b in final_buildings]
    
    # Buildings with order annotation
    for idx, (cx, cy, rotation) in enumerate(normalized_final):
        _draw_building_patch(
            ax1,
            cx,
            cy,
            rotation,
            edgecolor='darkblue',
            facecolor='steelblue',
            linewidth=2,
            alpha=0.7,
        )
        ax1.annotate(
            f'{idx + 1}',
            (cx, cy), ha='center', va='center',
            fontsize=12, fontweight='bold', color='white',
        )
    
    ax1.set_xlim(-5, site_width + 5)
    ax1.set_ylim(-5, site_height + 5)
    ax1.set_aspect('equal')
    ax1.set_xlabel('X (East-West) [m]')
    ax1.set_ylabel('Y (North-South) [m]')
    ax1.set_title(f'Final Layout ({len(normalized_final)} buildings)')
    ax1.grid(True, alpha=0.3)
    
    # Right plot: Placement success/failure timeline
    ax2 = axes[1]
    
    steps = [p['step'] for p in placements_history]
    valid = [1 if p['valid'] else 0 for p in placements_history]
    colors = ['green' if v else 'red' for v in valid]
    
    ax2.bar(steps, [1] * len(steps), color=colors, alpha=0.7, width=0.8)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Placement Attempt')
    ax2.set_title('Placement Attempts (Green=Valid, Red=Invalid)')
    ax2.set_ylim(0, 1.5)
    
    # Add summary text
    valid_count = sum(valid)
    invalid_count = len(valid) - valid_count
    # BUG FIX: Guard against division by zero when placement history is empty
    success_rate = (valid_count / len(valid) * 100) if len(valid) > 0 else 0.0
    ax2.text(
        0.95, 0.95,
        f'Valid: {valid_count}\nInvalid: {invalid_count}\nSuccess rate: {success_rate:.1f}%',
        transform=ax2.transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        fontsize=11,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    )
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig


def create_layout_animation(
    placements_history: List[Dict[str, Any]],
    save_path: str,
    fps: int = 2,
    site_width: int = DEFAULT_SITE_WIDTH,
    site_height: int = DEFAULT_SITE_HEIGHT,
) -> None:
    """
    Create an animation of the building placement process.
    
    Args:
        placements_history: List of placement records (must include 'center' for valid)
        save_path: Path to save the animation (e.g., 'animation.gif')
        fps: Frames per second
        site_width: Site width in meters (default 200)
        site_height: Site height in meters (default 200)
    """
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except ImportError:
        print("Animation requires PIL. Install with: pip install Pillow")
        return
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def init():
        ax.clear()
        ax.set_xlim(-5, site_width + 5)
        ax.set_ylim(-5, site_height + 5)
        ax.set_aspect('equal')
        return []
    
    def update(frame):
        ax.clear()
        ax.set_facecolor('#f0f0f0')
        
        # Site boundary
        site_rect = Rectangle(
            (0, 0), site_width, site_height,
            linewidth=2, edgecolor='black', facecolor='none',
        )
        ax.add_patch(site_rect)
        
        # Valid region (compute dynamically based on site dimensions)
        valid_x_min = BUILDING_WIDTH // 2  # = 17
        valid_y_min = (BUILDING_DEPTH + 1) // 2  # = 8
        valid_width = site_width - BUILDING_WIDTH  # e.g., 200 - 30 = 170
        valid_height = site_height - (BUILDING_DEPTH + 1)  # e.g., 200 - 16 = 184
        valid_rect = Rectangle(
            (valid_x_min, valid_y_min), valid_width, valid_height,
            linewidth=1, edgecolor='green', facecolor='lightgreen',
            alpha=0.2, linestyle='--'
        )
        ax.add_patch(valid_rect)
        
        # Draw buildings up to current frame
        buildings = []
        for p in placements_history[:frame + 1]:
            if p['valid'] and 'center' in p:
                buildings.append(_parse_building(p['center']))
        
        for idx, (cx, cy, rotation) in enumerate(buildings):
            alpha = 1.0 if idx == len(buildings) - 1 else 0.6
            _draw_building_patch(
                ax,
                cx,
                cy,
                rotation,
                edgecolor='darkblue',
                facecolor='steelblue',
                linewidth=2,
                alpha=alpha,
            )
        
        ax.set_xlim(-5, site_width + 5)
        ax.set_ylim(-5, site_height + 5)
        ax.set_aspect('equal')
        ax.set_title(f'Step {frame + 1}: {len(buildings)} buildings')
        ax.grid(True, alpha=0.3)
        
        return []
    
    anim = FuncAnimation(
        fig, update, init_func=init,
        frames=len(placements_history),
        blit=True, repeat=False,
    )
    
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def visualize_placement_with_sunlight(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    sunlight_grid: np.ndarray,
    episode_num: int,
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (16, 7),
    site_width: int = DEFAULT_SITE_WIDTH,
    site_height: int = DEFAULT_SITE_HEIGHT,
) -> Optional[plt.Figure]:
    """
    Visualize building placement with sunlight heatmap in a dual-panel layout.
    
    Used for periodic evaluation during training to visualize final placements.
    
    Args:
        buildings: List of (x, y) or (x, y, rotation_deg) tuples
        sunlight_grid: 2D array of sunlight duration values (in minutes or normalized)
        episode_num: Episode number for labeling
        save_path: Path to save the figure
        show: Whether to display the plot
        figsize: Figure size
        site_width: Site width in meters (default 200)
        site_height: Site height in meters (default 200)
    
    Returns:
        Matplotlib figure if show=False, else None
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # ==========================================================================
    # Left Panel: Building Layout
    # ==========================================================================
    ax1 = axes[0]
    ax1.set_facecolor('#f5f5f5')
    
    # Site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='black', facecolor='none',
    )
    ax1.add_patch(site_rect)
    
    normalized_buildings = [_parse_building(b) for b in buildings]
    
    # Plot buildings with gradient colors based on placement order
    colors = None
    if len(normalized_buildings) > 0:
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(normalized_buildings)))
        
        for idx, (cx, cy, rotation) in enumerate(normalized_buildings):
            _draw_building_patch(
                ax1,
                cx,
                cy,
                rotation,
                edgecolor='darkblue',
                facecolor=colors[idx],
                linewidth=2,
                alpha=0.85,
            )
            
            # Building label
            ax1.annotate(
                f'{idx + 1}',
                (cx, cy),
                ha='center', va='center',
                fontsize=11, fontweight='bold',
                color='white',
            )
            
            # Southern edge marker (for sunlight check reference)
            corners = _get_rotated_corners(cx, cy, rotation)
            ax1.plot(
                [corners[0, 0], corners[1, 0]],
                [corners[0, 1], corners[1, 1]],
                'r-', linewidth=2, alpha=0.6,
            )
    
    ax1.set_xlim(-5, site_width + 5)
    ax1.set_ylim(-5, site_height + 5)
    ax1.set_aspect('equal')
    ax1.set_xlabel('X (East-West) [m]', fontsize=11)
    ax1.set_ylabel('Y (North-South) [m]', fontsize=11)
    ax1.set_title(
        f'Building Layout ({len(normalized_buildings)} buildings)',
        fontsize=13,
        fontweight='bold'
    )
    ax1.grid(True, alpha=0.3)
    
    # ==========================================================================
    # Right Panel: Sunlight Heatmap with discrete color bands
    # ==========================================================================
    ax2 = axes[1]
    
    # Sunlight duration range: 0 to 480 minutes (input is normalized 0-1)
    # Use discrete color bands based on hour ranges
    # Get the discrete colormap and norm
    cmap_sunlight, norm_sunlight = get_sunlight_cmap_and_norm()
    
    # Convert normalized sunlight grid to minutes for proper color mapping
    sunlight_minutes = sunlight_grid * 480.0
    
    im = ax2.imshow(
        sunlight_minutes,
        origin='lower',
        extent=[0, site_width, 0, site_height],
        cmap=cmap_sunlight,
        norm=norm_sunlight,
        aspect='equal',
    )
    
    # Add colorbar with hour labels
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8, pad=0.02)
    cbar.set_label('Sunlight Duration (hours)', fontsize=11)
    cbar.set_ticks(SUNLIGHT_BOUNDARIES_MINUTES)
    cbar.set_ticklabels(SUNLIGHT_HOUR_LABELS)
    
    # Overlay buildings on sunlight map (match layout panel styling)
    if colors is not None:
        for idx, (cx, cy, rotation) in enumerate(normalized_buildings):
            _draw_building_patch(
                ax2,
                cx,
                cy,
                rotation,
                edgecolor='darkblue',
                facecolor=colors[idx],
                linewidth=2,
                alpha=1.0,
            )
            
            # Building number
            ax2.annotate(
                f'{idx + 1}',
                (cx, cy),
                ha='center', va='center',
                fontsize=11, fontweight='bold',
                color='white',
            )
    
    ax2.set_xlim(0, site_width)
    ax2.set_ylim(0, site_height)
    ax2.set_xlabel('X (East-West) [m]', fontsize=11)
    ax2.set_ylabel('Y (North-South) [m]', fontsize=11)
    ax2.set_title('Sunlight Duration Heatmap', fontsize=13, fontweight='bold')
    
    # Main title
    fig.suptitle(
        f'Periodic Evaluation - Episode {episode_num}',
        fontsize=14, fontweight='bold', y=1.02
    )
    
    plt.tight_layout()
    
    # Add building coordinates below the figure (outside plot area)
    if len(normalized_buildings) > 0:
        coord_text = 'Coordinates: ' + '  '.join(
            [f'B{i+1}:({x},{y},{rot})' for i, (x, y, rot) in enumerate(normalized_buildings)]
        )
        plt.subplots_adjust(bottom=0.12)
        fig.text(
            0.5, 0.02, coord_text,
            ha='center', va='bottom',
            fontsize=9,
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'),
        )
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        plt.close(fig)
        return None
    else:
        plt.close(fig)
        return fig


def visualize_layout_with_quality(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    quality_details: Dict[str, float],
    sunlight_map: Optional[np.ndarray] = None,
    obstacles: Optional[List[Any]] = None,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (13, 10),
    site_width: int = DEFAULT_SITE_WIDTH,
    site_height: int = DEFAULT_SITE_HEIGHT,
) -> Optional[plt.Figure]:
    """
    Visualize a building layout with quality metrics and sunlight heatmap.
    
    Layout: Main plot on the left, narrow info panel with sunlight colorbar on the right.
    Areas where buildings cannot be placed (sunlight < 120 minutes) are shown in black.
    
    Args:
        buildings: List of (x, y) or (x, y, rotation_deg) tuples
        quality_details: Dictionary with quality scores (sunlight_score, distribution_score, combined_score)
        sunlight_map: Optional 2D array of sunlight duration values (normalized 0-1)
        obstacles: Optional list of Obstacle objects to render (from scene)
        save_path: Path to save the figure
        title: Plot title
        show: Whether to display the plot
        figsize: Figure size
        site_width: Site width in meters (default 200)
        site_height: Site height in meters (default 200)
    
    Returns:
        Matplotlib figure if show=False, else None
    """
    from matplotlib.gridspec import GridSpec
    import matplotlib.cm as cm
    
    # Create figure with GridSpec: main plot (left) + narrow info panel (right)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, 2, width_ratios=[6, 1], wspace=0.01)
    
    ax_main = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])
    
    # ==========================================================================
    # Main Plot (Left): Building Layout with Sunlight Heatmap
    # ==========================================================================
    
    # Get discrete colormap and norm for sunlight hours
    cmap_sunlight, norm_sunlight = get_sunlight_cmap_and_norm()
    
    if sunlight_map is not None:
        # Convert to minutes (480 is max based on config)
        sunlight_minutes = sunlight_map * 480.0
        
        ax_main.imshow(
            sunlight_minutes,
            origin='lower',
            extent=[0, site_width, 0, site_height],
            cmap=cmap_sunlight,
            norm=norm_sunlight,
            alpha=0.85,
        )
    else:
        ax_main.set_facecolor('#2a2a3a')
    
    # Site boundary
    site_rect = Rectangle(
        (0, 0), site_width, site_height,
        linewidth=2, edgecolor='white', facecolor='none',
    )
    ax_main.add_patch(site_rect)
    
    # Plot quadrant divisions
    ax_main.axhline(y=site_height/2, color='white', linestyle=':', alpha=0.3, linewidth=1)
    ax_main.axvline(x=site_width/2, color='white', linestyle=':', alpha=0.3, linewidth=1)
    
    # Plot obstacles (from scene) - render before buildings so buildings appear on top
    if obstacles:
        for obs in obstacles:
            obs_x_min = obs.x - obs.width / 2
            obs_y_min = obs.y - obs.depth / 2
            
            obstacle_rect = FancyBboxPatch(
                (obs_x_min, obs_y_min), obs.width, obs.depth,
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
                fontsize=8, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#404040', alpha=0.8),
            )
    
    normalized_buildings = [_parse_building(b) for b in buildings]
    
    # Plot buildings
    if len(normalized_buildings) > 0:
        colors = plt.cm.Blues(np.linspace(0.5, 0.95, len(normalized_buildings)))
        
        for idx, (cx, cy, rotation) in enumerate(normalized_buildings):
            _draw_building_patch(
                ax_main,
                cx,
                cy,
                rotation,
                edgecolor='white',
                facecolor=colors[idx],
                linewidth=2,
                alpha=0.9,
            )
            
            # Building label
            ax_main.annotate(
                f'{idx + 1}',
                (cx, cy),
                ha='center', va='center',
                fontsize=10, fontweight='bold',
                color='white',
            )
            
            # Southern edge marker
            corners = _get_rotated_corners(cx, cy, rotation)
            ax_main.plot(
                [corners[0, 0], corners[1, 0]],
                [corners[0, 1], corners[1, 1]],
                color='#ff5252', linewidth=2, alpha=0.8,
            )
    
    ax_main.set_xlim(-5, site_width + 5)
    ax_main.set_ylim(-5, site_height + 5)
    ax_main.set_aspect('equal')
    ax_main.set_xlabel('X (East-West) [m]', fontsize=11, color='#333')
    ax_main.set_ylabel('Y (North-South) [m]', fontsize=11, color='#333')
    
    if title:
        ax_main.set_title(title, fontsize=14, fontweight='bold', pad=10)
    else:
        ax_main.set_title(
            f'Building Layout ({len(normalized_buildings)} buildings)',
            fontsize=14,
            fontweight='bold',
            pad=10
        )
    
    ax_main.grid(True, alpha=0.2, color='white')
    
    # ==========================================================================
    # Info Panel (Right): Sunlight Colorbar + Quality Metrics + Coordinates
    # ==========================================================================
    ax_info.set_facecolor('#f5f5f5')
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis('off')
    
    # --- Sunlight Colorbar ---
    # Create a vertical colorbar manually with gradient colors
    cbar_left = 0.0
    cbar_width = 0.40
    cbar_bottom = 0.55
    cbar_height = 0.40
    
    # Draw colorbar with smooth gradient (0-480 minutes)
    gradient = np.linspace(0, 480, 256).reshape(-1, 1)
    
    cbar_ax = fig.add_axes([
        ax_info.get_position().x0 + cbar_left * ax_info.get_position().width,
        ax_info.get_position().y0 + cbar_bottom * ax_info.get_position().height,
        cbar_width * ax_info.get_position().width,
        cbar_height * ax_info.get_position().height
    ])
    cbar_ax.imshow(gradient, aspect='auto', cmap=cmap_sunlight, norm=norm_sunlight, origin='lower')
    cbar_ax.set_xticks([])
    # Tick positions at hour boundaries (0-8 hours)
    # Map to pixel positions: 0 min -> 0, 60 min -> 32, ..., 480 min -> 256
    tick_positions = [int(h * 256 / 480) for h in SUNLIGHT_BOUNDARIES_MINUTES]
    cbar_ax.set_yticks(tick_positions)
    cbar_ax.set_yticklabels(SUNLIGHT_HOUR_LABELS, fontsize=9)
    cbar_ax.yaxis.tick_right()
    cbar_ax.set_title('Sunlight\n(hours)', fontsize=10, fontweight='bold', pad=8)
    
    # --- Quality Metrics ---
    combined = quality_details.get('combined_score', 0)
    sunlight_score = quality_details.get('sunlight_score', 0)
    distribution = quality_details.get('distribution_score', 0)
    
    metrics_y = 0.48
    ax_info.text(0.05, metrics_y, 'Quality', ha='left', va='top',
                 fontsize=12, fontweight='bold', transform=ax_info.transAxes)
    
    metrics_text = (
        f"Comb: {combined:.3f}\n"
        f"Sun:  {sunlight_score:.3f}\n"
        f"Dist: {distribution:.3f}"
    )
    ax_info.text(0.05, metrics_y - 0.06, metrics_text, ha='left', va='top',
                 fontsize=11, fontfamily='monospace', transform=ax_info.transAxes,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', 
                          edgecolor='orange', alpha=0.9))
    
    # --- Building Coordinates ---
    coord_y = 0.32
    ax_info.text(0.05, coord_y, 'Coords', ha='left', va='top',
                 fontsize=12, fontweight='bold', transform=ax_info.transAxes)
    
    if len(normalized_buildings) > 0:
        # Two-column format for better readability with many buildings
        n_buildings = len(normalized_buildings)
        half = (n_buildings + 1) // 2  # First column gets extra item if odd
        
        # Build two columns
        col1_lines = [
            f'{i+1}:({x},{y},{rot})'
            for i, (x, y, rot) in enumerate(normalized_buildings[:half])
        ]
        col2_lines = [
            f'{i+1+half}:({x},{y},{rot})'
            for i, (x, y, rot) in enumerate(normalized_buildings[half:])
        ]
        
        # Pad shorter column if needed
        max_len = max(len(col1_lines), len(col2_lines))
        while len(col1_lines) < max_len:
            col1_lines.append('')
        while len(col2_lines) < max_len:
            col2_lines.append('')
        
        # Combine columns with spacing
        coord_lines = [f'{c1:<14}{c2}' for c1, c2 in zip(col1_lines, col2_lines)]
        coord_text = '\n'.join(coord_lines)
        
        ax_info.text(0.05, coord_y - 0.05, coord_text, ha='left', va='top',
                     fontsize=8, fontfamily='monospace', transform=ax_info.transAxes,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                              edgecolor='gray', alpha=0.9))
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    if show:
        plt.show()
        plt.close(fig)
        return None
    else:
        plt.close(fig)
        return fig


def generate_final_layouts(
    model_path: str,
    output_dir: str,
    n_layouts: int = 10,
    max_buildings: Optional[int] = None,
    use_mock: bool = True,
    seed: int = 42,
    scene_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate and save multiple layout diagrams from a trained model.
    
    Runs n_layouts evaluation episodes with the trained model and saves
    visualization diagrams for each layout.
    
    Args:
        model_path: Path to the trained model (.zip file)
        output_dir: Directory to save the layout diagrams
        n_layouts: Number of layouts to generate
        max_buildings: Maximum buildings per layout (None = no limit)
        use_mock: Whether to use mock simulation
        seed: Random seed for reproducibility
        scene_path: Path to scene YAML file with obstacles (None = empty scene)
    
    Returns:
        Dictionary with summary statistics and best layout info
    """
    import sys
    from pathlib import Path
    
    # Ensure project root is in path
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from envs.building_layout_env import BuildingLayoutEnv
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("GENERATING FINAL LAYOUT DIAGRAMS")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Output: {output_dir}")
    print(f"Layouts: {n_layouts}")
    if max_buildings:
        print(f"Max buildings: {max_buildings}")
    print(f"{'='*60}\n")
    
    # Load model
    model = MaskablePPO.load(model_path)
    best_update_debug_logs = 0
    
    # region agent log
    _append_debug_log(
        run_id="pre-fix",
        hypothesis_id="H4",
        location="utils/visualize.py:generate_final_layouts:model_loaded",
        message="final layout generation started",
        data={
            "model_path": str(model_path),
            "output_dir": str(output_dir),
            "n_layouts": int(n_layouts),
            "max_buildings": int(max_buildings) if max_buildings is not None else None,
            "use_mock": bool(use_mock),
            "scene_path": str(scene_path) if scene_path is not None else None,
            "model_class": type(model).__name__,
        },
    )
    # endregion
    
    def mask_fn(env):
        return env.get_action_mask()
    
    # Run evaluation episodes
    all_results = []
    best_quality = 0.0
    best_idx = 0
    best_layout = []
    best_details = {}
    best_sunlight_grid = None
    obstacles = None  # Will be loaded from first environment
    
    # Load scene for obstacle information
    from utils.scene_loader import load_scene, Scene
    if scene_path is not None:
        scene = load_scene(scene_path)
    else:
        scene = Scene.empty()
    
    for ep in range(n_layouts):
        # Create fresh environment for each episode
        env = BuildingLayoutEnv(
            use_mock_simulation=use_mock,
            max_buildings=max_buildings,
            remain_threshold=0.001,
            render_mode='rgb_array',
            scene_path=scene_path,
        )
        env = ActionMasker(env, mask_fn)
        
        obs, info = env.reset(seed=seed + ep)
        done = False
        step_count = 0
        
        # Get obstacles from the scene (only need to do this once)
        if obstacles is None and hasattr(env.unwrapped, 'scene'):
            obstacles = env.unwrapped.scene.obstacles
        
        while not done:
            # Get action mask from environment
            action_masks = env.unwrapped.action_mask_1d
            if action_masks is None:
                action_masks = env.unwrapped.get_action_mask()
            
            # Check if any valid actions remain
            if not np.any(action_masks):
                print(f"    Episode {ep+1}: No valid actions at step {step_count}")
                break
            
            # Predict with action mask for MaskablePPO
            # Use deterministic policy for reproducible final layouts
            action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1
        
        # Get final layout and quality
        buildings = list(env.unwrapped.buildings)
        quality, details = env.unwrapped.compute_layout_quality()
        
        if ep == 0:
            # region agent log
            _append_debug_log(
                run_id="pre-fix",
                hypothesis_id="H1",
                location="utils/visualize.py:generate_final_layouts:first_episode_layout",
                message="first generated layout sample",
                data={
                    "episode": int(ep + 1),
                    "num_buildings": int(len(buildings)),
                    "sample_building": repr(buildings[0]) if buildings else None,
                    "sample_type": type(buildings[0]).__name__ if buildings else None,
                    "sample_arity": int(len(buildings[0])) if buildings else None,
                },
            )
            # endregion
        
        # Get sunlight grid for visualization using proper simulator method
        # Pass obstacles so their shadows are included in the sunlight heatmap
        sunlight_grid = None
        if not use_mock and len(buildings) > 0:
            from envs.sunlight_wrapper import SunlightSimulator
            sim = SunlightSimulator(
                obstacles=scene.obstacles,
                site_width=scene.site_width,
                site_height=scene.site_height
            )
            sunlight_matrix = sim.get_sunlight_matrix(buildings)
            # Normalize to 0-1 (max 480 minutes from config)
            sunlight_grid = np.clip(sunlight_matrix / 480.0, 0.0, 1.0)
        elif hasattr(env.unwrapped, 'sunlight_grid') and env.unwrapped.sunlight_grid is not None:
            sunlight_grid = env.unwrapped.sunlight_grid.copy()
        
        result = {
            'episode': ep + 1,
            'buildings': buildings,
            'num_buildings': len(buildings),
            'quality': quality,
            'details': details,
        }
        all_results.append(result)
        
        # Track best
        if quality > best_quality:
            best_quality = quality
            best_idx = ep
            best_layout = buildings
            best_details = details
            best_sunlight_grid = sunlight_grid
            if best_update_debug_logs < 2:
                # region agent log
                _append_debug_log(
                    run_id="pre-fix",
                    hypothesis_id="H2",
                    location="utils/visualize.py:generate_final_layouts:best_layout_updated",
                    message="best layout updated from environment buildings",
                    data={
                        "episode": int(ep + 1),
                        "quality": float(quality),
                        "best_layout_size": int(len(best_layout)),
                        "sample_building": repr(best_layout[0]) if best_layout else None,
                        "sample_arity": int(len(best_layout[0])) if best_layout else None,
                    },
                )
                # endregion
                best_update_debug_logs += 1
        
        # Save visualization with sunlight heatmap
        save_path = os.path.join(output_dir, f'layout_{ep + 1:02d}.png')
        visualize_layout_with_quality(
            buildings=buildings,
            quality_details=details,
            sunlight_map=sunlight_grid,
            obstacles=obstacles,
            save_path=save_path,
            title=f'Layout {ep + 1}: {len(buildings)} buildings, Quality={quality:.4f}',
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )
        
        print(f"  Layout {ep + 1:2d}: {len(buildings)} buildings, "
              f"Quality={quality:.4f} (S={details.get('sunlight_score', 0):.3f}, "
              f"D={details.get('distribution_score', 0):.3f})")
        
        env.close()
    
    # Save best layout with special name and sunlight heatmap
    best_save_path = os.path.join(output_dir, 'best_layout.png')
    visualize_layout_with_quality(
        buildings=best_layout,
        quality_details=best_details,
        sunlight_map=best_sunlight_grid,
        obstacles=scene.obstacles,
        save_path=best_save_path,
        title=f'BEST Layout: {len(best_layout)} buildings, Quality={best_quality:.4f}',
        show=False,
        site_width=scene.site_width,
        site_height=scene.site_height,
    )
    
    # Summary statistics
    qualities = [r['quality'] for r in all_results]
    building_counts = [r['num_buildings'] for r in all_results]
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_native(obj):
        """Recursively convert numpy types to native Python types."""
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_to_native(v) for v in obj)
        return obj
    
    # region agent log
    _append_debug_log(
        run_id="pre-fix",
        hypothesis_id="H3",
        location="utils/visualize.py:generate_final_layouts:before_best_layout_native",
        message="serializing best layout summary",
        data={
            "best_layout_size": int(len(best_layout)),
            "sample_buildings": [repr(building) for building in best_layout[:3]],
            "sample_arities": [int(len(building)) for building in best_layout[:3]],
            "best_quality": float(best_quality),
        },
    )
    # endregion
    best_layout_native = _serialize_layout_for_summary(best_layout)
    best_details_native = convert_to_native(best_details)
    all_results_native = convert_to_native(all_results)
    
    summary = {
        'n_layouts': n_layouts,
        'best_quality': float(best_quality),
        'best_layout': best_layout_native,
        'best_details': best_details_native,
        'mean_quality': float(np.mean(qualities)),
        'std_quality': float(np.std(qualities)),
        'mean_buildings': float(np.mean(building_counts)),
        'all_results': all_results_native,
    }
    
    # Save summary JSON
    summary_path = os.path.join(output_dir, 'layouts_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Best quality: {best_quality:.4f} (Layout {best_idx + 1})")
    print(f"Mean quality: {np.mean(qualities):.4f} +/- {np.std(qualities):.4f}")
    print(f"Mean buildings: {np.mean(building_counts):.1f}")
    print(f"Best layout: {best_layout}")
    print(f"\nDiagrams saved to: {output_dir}/")
    print(f"Summary saved to: {summary_path}")
    print(f"{'='*60}\n")
    
    return summary


def plot_training_curves(
    log_dir: str,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """
    Plot training curves from TensorBoard logs.
    
    Args:
        log_dir: Directory containing TensorBoard logs
        save_path: Path to save the figure
        show: Whether to display the plot
    
    Returns:
        Matplotlib figure if show=False, else None
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("This function requires tensorboard. Install with: pip install tensorboard")
        return None
    
    # Find event files
    event_files = []
    for root, dirs, files in os.walk(log_dir):
        for file in files:
            if 'events.out.tfevents' in file:
                event_files.append(os.path.join(root, file))
    
    if not event_files:
        print(f"No TensorBoard event files found in {log_dir}")
        return None
    
    # Load latest event file
    event_acc = EventAccumulator(event_files[-1])
    event_acc.Reload()
    
    # Get available scalars
    tags = event_acc.Tags().get('scalars', [])
    
    if not tags:
        print("No scalar data found in logs")
        return None
    
    # Plot common metrics
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_plot = [
        ('rollout/ep_rew_mean', 'Episode Reward (Mean)'),
        ('rollout/ep_len_mean', 'Episode Length (Mean)'),
        ('train/loss', 'Training Loss'),
        ('train/entropy_loss', 'Entropy Loss'),
    ]
    
    for ax, (tag, label) in zip(axes.flat, metrics_to_plot):
        if tag in tags:
            events = event_acc.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            ax.plot(steps, values)
            ax.set_xlabel('Steps')
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f'{tag}\nnot found', ha='center', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
        return None
    else:
        return fig

