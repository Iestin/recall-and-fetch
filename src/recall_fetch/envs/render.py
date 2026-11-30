import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np

# Draw straight to image files instead of opening a window. Must come before
# importing pyplot, and lets drawing work over SSH where there is no screen.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as ShapePath
from matplotlib.transforms import Affine2D

from .field import FIELD_RADIUS, Field
from .rays import RAY_LENGTH, ray_angles

# How far past the field edge the picture extends, so a dog that walks off
# the field is still visible.
VIEW_PADDING = 2.0

# Colors from the Okabe-Ito palette, which stays distinguishable for the
# common kinds of color blindness. Every object also has its own shape, so
# the pictures still work without any color at all.
DOG_COLOR = "#0072B2"  # blue
OWNER_COLOR = "#D55E00"  # vermillion
RAY_HIT_COLOR = "#333333"  # dark gray
RAY_MISS_COLOR = "#999999"  # light gray

# The dog's marker: a dart pointing along +x (heading 0). A regular triangle
# would look the same rotated by 120 degrees, so it couldn't show a heading;
# the dart has one clear tip. A Path is a list of corner points; CLOSEPOLY
# joins the last corner back to the first.
DOG_SHAPE = ShapePath(
    [(1.0, 0.0), (-0.7, 0.6), (-0.35, 0.0), (-0.7, -0.6), (1.0, 0.0)],
    [ShapePath.MOVETO, ShapePath.LINETO, ShapePath.LINETO, ShapePath.LINETO, ShapePath.CLOSEPOLY],
)

# Size of the image in inches. Combined with dpi when saving, this sets the
# size in pixels (5 inches x 100 dpi = 500 pixels).
FIGURE_SIZE = (5, 5)

# Extra height in inches added below the field, for the legend and stats, so
# they never cover the field.
BOTTOM_BAND_HEIGHT = 1.2

# Where the legend and stats start, in fractions of the axes: just below the
# axes' bottom edge (y = 0).
BELOW_AXES = -0.08


def new_figure() -> tuple[plt.Figure, Axes]:
    """Create a figure with one set of axes and an empty band below them.

    Returns:
        The figure and its axes.
    """
    width, height = FIGURE_SIZE
    height += BOTTOM_BAND_HEIGHT

    # Create a new figure (the whole image) with one set of axes (the area we
    # draw on). Using our own figure, instead of pyplot's shared "current"
    # figure, means separate calls never draw on top of each other.
    fig, ax = plt.subplots(figsize=(width, height))

    # subplots_adjust() sets how much of the figure the axes may use, as
    # fractions of the figure. Raising bottom leaves an empty band below the
    # axes for the legend and stats.
    fig.subplots_adjust(bottom=BOTTOM_BAND_HEIGHT / height + 0.05)

    return fig, ax


def draw_rays(ax: Axes, field: Field, ray_readings: np.ndarray) -> None:
    """Draw each of the dog's rays, out to where it hit something.

    Rays that hit something are solid and dark; rays that saw nothing are
    dotted and light, so the two differ by more than color.

    Args:
        ax: The axes to draw on.
        field: The field, for the dog's position and heading.
        ray_readings: The dog's ray readings for this field, shaped
            (RAY_COUNT, slots) as returned by cast_rays.
    """
    angles = ray_angles(field.dog.heading)
    for angle, reading in zip(angles, ray_readings):
        # The last two slots are "hit nothing" and the distance, whatever
        # kinds of object the game can detect.
        hit_something = reading[-2] == 0
        length = reading[-1] * RAY_LENGTH

        end_x = field.dog.x + length * math.cos(math.radians(angle))
        end_y = field.dog.y + length * math.sin(math.radians(angle))

        # linewidth sets the line's thickness in points. ":" is a dotted line.
        # zorder=1 keeps the rays underneath the dog and owner markers.
        if hit_something:
            ax.plot([field.dog.x, end_x], [field.dog.y, end_y],
                    color=RAY_HIT_COLOR, linewidth=1.2, zorder=1)
        else:
            ax.plot([field.dog.x, end_x], [field.dog.y, end_y],
                    color=RAY_MISS_COLOR, linestyle=":", linewidth=0.8, zorder=1)


def draw_scene(
    ax: Axes,
    field: Field,
    trail: Sequence[tuple[float, float]] | None = None,
    ray_readings: np.ndarray | None = None,
) -> None:
    """Draw the field boundary, owner and dog onto existing axes.

    Args:
        ax: The axes to draw on. Their limits and aspect are set here.
        field: The field to draw.
        trail: Points the dog has visited, drawn as a faint line behind it.
            None draws no trail.
        ray_readings: The dog's ray readings for this field (see draw_rays).
            None hides the rays.
    """
    # Set the visible range of each axis, in the same units as the game.
    view = FIELD_RADIUS + VIEW_PADDING
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)

    # Make one unit the same length on both axes, so the square field looks
    # square and angles look correct.
    ax.set_aspect("equal")

    # plot() draws straight lines through a list of points. Five corners,
    # with the last repeating the first, close the boundary square.
    r = FIELD_RADIUS
    ax.plot([-r, r, r, -r, -r], [-r, -r, r, r, -r], color="black")

    # The same plot() call draws the dog's path: zip(*trail) turns a list of
    # (x, y) pairs into one list of xs and one list of ys. linestyle="--"
    # makes it dashed, so it can't be mistaken for the solid boundary. alpha
    # sets transparency (0 is invisible, 1 is solid), so the path stays in
    # the background.
    if trail:
        xs, ys = zip(*trail)
        ax.plot(xs, ys, color=DOG_COLOR, linestyle="--", alpha=0.5)

    if ray_readings is not None:
        draw_rays(ax, field, ray_readings)

    # scatter() draws a marker at each point. marker sets the shape ("*" is a
    # star) and s is the marker size.
    ax.scatter(field.owner.x, field.owner.y, marker="*", color=OWNER_COLOR, s=300)

    # MarkerStyle turns a shape into a marker, and transform changes it
    # before it's drawn. Affine2D().rotate_deg() rotates counter-clockwise by
    # the given degrees, the same direction headings use, so the dart's tip
    # points where the dog is facing. zorder controls what is drawn on top: a
    # higher value keeps the dog above the trail.
    dog_marker = MarkerStyle(DOG_SHAPE, transform=Affine2D().rotate_deg(field.dog.heading))
    ax.scatter(
        field.dog.x,
        field.dog.y,
        marker=dog_marker,
        color=DOG_COLOR,
        s=300,
        zorder=3,
    )

    # legend() normally copies the markers actually drawn, which would make
    # the legend's dart turn with the dog. Passing handles builds the key from
    # our own sample markers instead: Line2D with no data and linestyle=""
    # is just a marker, and the dart here is never rotated, so it stays still.
    # markersize is in points, a different scale from scatter()'s s.
    legend_entries = [
        Line2D([], [], marker="*", color=OWNER_COLOR, linestyle="", markersize=14, label="owner"),
        Line2D([], [], marker=MarkerStyle(DOG_SHAPE), color=DOG_COLOR, linestyle="",
               markersize=14, label="dog"),
    ]
    if ray_readings is not None:
        legend_entries += [
            Line2D([], [], color=RAY_HIT_COLOR, linewidth=1.2, label="ray: hit"),
            Line2D([], [], color=RAY_MISS_COLOR, linestyle=":", linewidth=0.8,
                   label="ray: nothing"),
        ]

    # loc picks which corner of the legend is placed at bbox_to_anchor, a
    # point in axes fractions (transAxes). (1, BELOW_AXES) is just below the
    # axes' right edge, so the legend hangs into the empty band under the
    # field instead of covering it.
    ax.legend(
        handles=legend_entries,
        loc="upper right",
        bbox_to_anchor=(1.0, BELOW_AXES),
        bbox_transform=ax.transAxes,
    )


def draw_field(field: Field, path: str | Path, ray_readings: np.ndarray | None = None) -> None:
    """Save a single picture of the field.

    Args:
        field: The field to draw.
        path: Where to save the image. The extension sets the format (e.g.
            .png), and missing folders are created.
        ray_readings: The dog's ray readings for this field (see draw_rays).
            None hides the rays.
    """
    fig, ax = new_figure()

    draw_scene(ax, field, ray_readings=ray_readings)

    # Create the folder the image goes in, plus any missing parent folders.
    # exist_ok=True means it's fine if the folder is already there.
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # savefig() writes the image to disk. The file type comes from the
    # extension in path (.png here).
    fig.savefig(path)

    # close() frees the figure's memory. Without it, every call would keep
    # its figure alive, which adds up fast when drawing hundreds of frames.
    plt.close(fig)


def field_to_array(field: Field, ray_readings: np.ndarray | None = None) -> np.ndarray:
    """Draw the field and return the picture as pixels instead of a file.

    Args:
        field: The field to draw.
        ray_readings: The dog's ray readings for this field (see draw_rays).
            None hides the rays.

    Returns:
        An array of shape (height, width, 3): one red, green and blue value
        from 0 to 255 for each pixel.
    """
    fig, ax = new_figure()
    draw_scene(ax, field, ray_readings=ray_readings)

    # draw() renders the figure into the canvas's memory, and buffer_rgba()
    # exposes those pixels as red, green, blue and alpha (transparency)
    # values. [..., :3] keeps red, green and blue. copy() is needed because
    # the buffer belongs to the figure, which close() is about to free.
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    plt.close(fig)
    return pixels


def save_episode_gif(
    frames: Sequence[Field],
    path: str | Path,
    fps: int = 20,
    title: str | None = None,
    stats: Sequence[Mapping[str, str]] | None = None,
    final_hold_seconds: float = 2.0,
    ray_readings: Sequence[np.ndarray] | None = None,
) -> None:
    """Save an episode as an animated GIF, with the dog's path drawn behind it.

    Args:
        frames: A separate Field snapshot for each step, in order.
        path: Where to save the GIF. Missing folders are created.
        fps: Frames per second, i.e. how fast the GIF plays.
        title: Text shown above the field on every frame, e.g. which agent
            this is and the seed. None shows the step number instead.
        stats: One mapping per frame, from a stat's name to its value already
            formatted as text, e.g. {"steps": "12", "total reward": "-0.002"}.
            Shown below the field as "name: value" lines. None shows no stats.
        final_hold_seconds: How long the last frame stays on screen before the
            GIF loops, so the final result can be read.
        ray_readings: The dog's ray readings for each frame (see draw_rays).
            None, the default, hides the rays.
    """
    # One figure is reused for every frame, rather than one figure per frame.
    fig, ax = new_figure()

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # PillowWriter builds a GIF frame by frame. saving() opens the file, and
    # the "with" block makes sure it's finished and closed at the end, even
    # if something goes wrong partway through.
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=80):
        for step, field in enumerate(frames):
            # clear() wipes the axes so this frame doesn't draw on top of the
            # last one. It also resets the limits and aspect, which is why
            # draw_scene sets them every time.
            ax.clear()

            trail = [(f.dog.x, f.dog.y) for f in frames[: step + 1]]
            rays = ray_readings[step] if ray_readings is not None else None
            draw_scene(ax, field, trail, rays)

            # set_title() writes a heading above the axes.
            ax.set_title(title if title is not None else f"step {step}")

            if stats is not None:
                lines = [f"{name}: {value}" for name, value in stats[step].items()]

                # text() writes text at a position. transform=ax.transAxes
                # means the position is measured in fractions of the axes
                # rather than game units: (0, 0) is the axes' bottom-left
                # corner, so a negative y puts the text below them. va="top"
                # hangs the text down from that point. A monospace font keeps
                # the numbers from shifting sideways as they change.
                ax.text(
                    0.0,
                    BELOW_AXES,
                    "\n".join(lines),
                    transform=ax.transAxes,
                    va="top",
                    family="monospace",
                )

            # grab_frame() takes a picture of the figure as it is now and
            # adds it to the GIF.
            writer.grab_frame()

        # Every GIF frame lasts 1/fps seconds, so holding the last frame means
        # grabbing it again: the figure still shows it, unchanged.
        for _ in range(round(final_hold_seconds * fps)):
            writer.grab_frame()

    plt.close(fig)
