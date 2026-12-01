import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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
from matplotlib.patches import Circle, Patch
from matplotlib.path import Path as ShapePath
from matplotlib.transforms import Affine2D

from .field import FIELD_RADIUS, TREE_RADIUS, Field
from .rays import RAY_LENGTH, ray_angles

# Episode is only needed for type hints. Importing it normally would make this
# file and recording.py import each other in a loop, so it's imported only
# when a type checker reads the code, and written in quotes ("Episode") below.
if TYPE_CHECKING:
    from ..recording import Episode

# How far past the field edge the picture extends, so a dog that walks off
# the field is still visible.
VIEW_PADDING = 2.0

# Colors from the Okabe-Ito palette, which stays distinguishable for the
# common kinds of color blindness. Every object also has its own shape, so
# the pictures still work without any color at all.
DOG_COLOR = "#0072B2"  # blue
OWNER_COLOR = "#D55E00"  # vermillion
BALL_COLOR = "#009E73"  # bluish green
TREE_COLOR = "#555555"  # dark gray
SQUIRREL_COLOR = "#CC79A7"  # reddish purple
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


def legend_handles(field: Field, show_rays: bool = False) -> list:
    """Return the legend's sample markers for what this field can contain.

    Args:
        field: The field being drawn. Its ball and enabled extras decide which
            entries appear.
        show_rays: Whether to include the ray entries.

    Returns:
        Matplotlib legend handles, one per kind of thing drawn.
    """
    # legend() normally copies the markers actually drawn, which would make
    # the legend's dart turn with the dog. Passing handles builds the key from
    # our own sample markers instead: Line2D with no data and linestyle=""
    # is just a marker, and the dart here is never rotated, so it stays still.
    # markersize is in points, a different scale from scatter()'s s.
    entries = [
        Line2D([], [], marker="*", color=OWNER_COLOR, linestyle="", markersize=14, label="owner"),
        Line2D([], [], marker=MarkerStyle(DOG_SHAPE), color=DOG_COLOR, linestyle="",
               markersize=14, label="dog"),
    ]
    if field.ball is not None:
        entries.append(
            Line2D([], [], marker="o", color=BALL_COLOR, markeredgecolor="black", linestyle="",
                   markersize=9, label="ball")
        )
    # Patch is a legend sample for a filled shape, here showing the hatching.
    if field.trees_enabled:
        entries.append(
            Patch(fill=False, hatch="///", edgecolor=TREE_COLOR, label="tree")
        )
    if field.squirrels_enabled:
        entries.append(
            Line2D([], [], marker="D", color=SQUIRREL_COLOR, markeredgecolor="black",
                   linestyle="", markersize=8, label="squirrel")
        )
    if show_rays:
        entries += [
            Line2D([], [], color=RAY_HIT_COLOR, linewidth=1.2, label="ray: hit"),
            Line2D([], [], color=RAY_MISS_COLOR, linestyle=":", linewidth=0.8,
                   label="ray: nothing"),
        ]

    return entries


def draw_scene(
    ax: Axes,
    field: Field,
    trail: Sequence[tuple[float, float]] | None = None,
    ray_readings: np.ndarray | None = None,
    show_legend: bool = True,
) -> None:
    """Draw the field boundary, owner and dog onto existing axes.

    Args:
        ax: The axes to draw on. Their limits and aspect are set here.
        field: The field to draw.
        trail: Points the dog has visited, drawn as a faint line behind it.
            None draws no trail.
        ray_readings: The dog's ray readings for this field (see draw_rays).
            None hides the rays.
        show_legend: Whether to draw the legend.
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

    # Circle is a shape drawn at its real size in game units, unlike a marker,
    # whose size is in points. Trees block movement, so the picture shows the
    # exact space they take up. hatch fills the shape with a stripe pattern,
    # so trees stand out without relying on color. fill=False leaves the
    # inside clear apart from the stripes.
    for tree in field.trees:
        ax.add_patch(Circle((tree.x, tree.y), TREE_RADIUS, fill=False, hatch="///",
                            edgecolor=TREE_COLOR, linewidth=1.2, zorder=2))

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

    # edgecolor draws a black outline, so the ball stands out when it sits on
    # top of the dog. zorder=4 keeps it above the dog while carried.
    if field.ball is not None:
        ax.scatter(field.ball.x, field.ball.y, marker="o", color=BALL_COLOR,
                   edgecolor="black", s=90, zorder=4)

    # "D" is a diamond marker.
    for squirrel in field.squirrels:
        ax.scatter(squirrel.x, squirrel.y, marker="D", color=SQUIRREL_COLOR,
                   edgecolor="black", s=70, zorder=4)

    if not show_legend:
        return

    legend_entries = legend_handles(field, show_rays=ray_readings is not None)

    # loc picks which corner of the legend is placed at bbox_to_anchor, a
    # point in axes fractions (transAxes). (1, BELOW_AXES) is just below the
    # axes' right edge, so the legend hangs into the empty band under the
    # field instead of covering it. ncol sets how many columns the entries
    # fill: past four entries, two columns keep the legend short enough to fit
    # the band.
    ax.legend(
        handles=legend_entries,
        loc="upper right",
        bbox_to_anchor=(1.0, BELOW_AXES),
        bbox_transform=ax.transAxes,
        ncol=2 if len(legend_entries) > 4 else 1,
        fontsize="small",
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


def draw_episode_frame(
    ax: Axes,
    episode: "Episode",
    index: int,
    title: str,
    show_rays: bool = False,
    show_legend: bool = True,
) -> None:
    """Draw one frame of a recorded episode, with its trail, title and stats.

    Args:
        ax: The axes to draw on. Anything already on them is cleared first.
        episode: The recorded episode.
        index: Which frame to draw. Past the last frame, the last frame is
            drawn, so shorter episodes can wait while longer ones finish.
        title: Text shown above the field.
        show_rays: Whether to draw the dog's rays.
        show_legend: Whether to draw the legend.
    """
    index = min(index, len(episode.frames) - 1)

    # clear() wipes the axes so this frame doesn't draw on top of the last
    # one. It also resets the limits and aspect, which is why draw_scene sets
    # them every time.
    ax.clear()

    trail = [(f.dog.x, f.dog.y) for f in episode.frames[: index + 1]]
    rays = episode.ray_readings[index] if show_rays else None
    draw_scene(ax, episode.frames[index], trail, rays, show_legend)

    # set_title() writes a heading above the axes.
    ax.set_title(title)

    lines = [f"{name}: {value}" for name, value in episode.stats[index].items()]

    # text() writes text at a position. transform=ax.transAxes means the
    # position is measured in fractions of the axes rather than game units:
    # (0, 0) is the axes' bottom-left corner, so a negative y puts the text
    # below them. va="top" hangs the text down from that point. A monospace
    # font keeps the numbers from shifting sideways as they change.
    ax.text(0.0, BELOW_AXES, "\n".join(lines), transform=ax.transAxes, va="top",
            family="monospace")


def save_episode_gif(
    episode: "Episode",
    path: str | Path,
    title: str,
    show_rays: bool = False,
    fps: int = 20,
    final_hold_seconds: float = 2.0,
) -> None:
    """Save one recorded episode as an animated GIF.

    Args:
        episode: The recorded episode.
        path: Where to save the GIF. Missing folders are created.
        title: Text shown above the field, e.g. which dog this is and the seed.
        show_rays: Whether to draw the dog's rays.
        fps: Frames per second, i.e. how fast the GIF plays.
        final_hold_seconds: How long the last frame stays on screen before the
            GIF loops, so the final result can be read.
    """
    # One figure is reused for every frame, rather than one figure per frame.
    fig, ax = new_figure()
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # PillowWriter builds a GIF frame by frame. saving() opens the file, and
    # the "with" block makes sure it's finished and closed at the end, even
    # if something goes wrong partway through.
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=80):
        for index in range(len(episode.frames)):
            draw_episode_frame(ax, episode, index, title, show_rays)

            # grab_frame() takes a picture of the figure as it is now and
            # adds it to the GIF.
            writer.grab_frame()

        # Every GIF frame lasts 1/fps seconds, so holding the last frame means
        # grabbing it again: the figure still shows it, unchanged.
        for _ in range(round(final_hold_seconds * fps)):
            writer.grab_frame()

    plt.close(fig)


def save_grid_gif(
    episodes: Sequence["Episode"],
    path: str | Path,
    title: str,
    columns: int = 2,
    fps: int = 20,
    final_hold_seconds: float = 2.0,
) -> None:
    """Save several recorded episodes side by side, playing at the same time.

    Episodes that finish early wait on their last frame until the longest one
    is done. Each panel is titled with its seed.

    Args:
        episodes: The recorded episodes, one per panel.
        path: Where to save the GIF. Missing folders are created.
        title: Text shown above the whole grid, e.g. the training step.
        columns: Panels per row.
        fps: Frames per second, i.e. how fast the GIF plays.
        final_hold_seconds: How long the last frame stays on screen before the
            GIF loops.
    """
    rows = math.ceil(len(episodes) / columns)
    width, height = FIGURE_SIZE

    # subplots(rows, columns) makes a grid of axes and returns them as a 2D
    # array; flatten() turns it into a simple list, one entry per panel.
    # squeeze=False keeps it 2D even for a single row, so flatten() always
    # works.
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * width, rows * (height + BOTTOM_BAND_HEIGHT)),
        squeeze=False,
    )
    axes = axes.flatten()

    # hspace is the gap between rows, as a fraction of a panel's height: room
    # for each panel's stats. top leaves room for the title and legend.
    fig.subplots_adjust(hspace=0.45, top=0.88, bottom=0.1)

    # suptitle() is a title for the whole figure, above all the panels.
    fig.suptitle(title, fontsize=14)

    # fig.legend() is one legend for the whole figure, rather than one per
    # panel. A single row (ncol = every entry) just under the title keeps it
    # clear of every panel's stats.
    entries = legend_handles(episodes[0].frames[0])
    fig.legend(handles=entries, loc="upper center", bbox_to_anchor=(0.5, 0.95),
               ncol=len(entries), frameon=False)

    # A grid with fewer episodes than panels leaves the spare ones blank.
    # axis("off") hides a panel's frame and tick marks entirely.
    for spare in axes[len(episodes):]:
        spare.axis("off")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    longest = max(len(episode.frames) for episode in episodes)

    writer = PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=60):
        for index in range(longest):
            for ax, episode in zip(axes, episodes):
                draw_episode_frame(ax, episode, index, f"seed {episode.seed}",
                                   show_legend=False)
            writer.grab_frame()

        for _ in range(round(final_hold_seconds * fps)):
            writer.grab_frame()

    plt.close(fig)


def save_montage_gif(
    episodes: Sequence["Episode"],
    titles: Sequence[str],
    path: str | Path,
    fps: int = 20,
    hold_seconds: float = 1.0,
) -> None:
    """Save several recorded episodes one after another, as a single GIF.

    Used to show the same layout played by the dog at each stage of training.

    Args:
        episodes: The recorded episodes, in the order they should play.
        titles: One title per episode, e.g. the training step.
        path: Where to save the GIF. Missing folders are created.
        fps: Frames per second, i.e. how fast the GIF plays.
        hold_seconds: How long each episode's last frame stays on screen
            before the next episode starts.
    """
    fig, ax = new_figure()
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    writer = PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=80):
        for episode, title in zip(episodes, titles):
            for index in range(len(episode.frames)):
                draw_episode_frame(ax, episode, index, title)
                writer.grab_frame()

            for _ in range(round(hold_seconds * fps)):
                writer.grab_frame()

    plt.close(fig)
