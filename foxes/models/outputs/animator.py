"""Synchronized composition of Matplotlib artist-frame generators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.artist import Artist
    from matplotlib.figure import Figure


class Animator:
    """Synchronized animation composition from figure/artist generators.

    Configure the shared figure.
    """

    def __init__(self, fig: Figure | None = None) -> None:
        """
        Parameters
        ----------
        fig
            Shared figure, or ``None`` to use the first yielded figure.
        """
        self.fig = fig
        self._gens: list[Any] = []
        self._update_frame: Callable[[int], Sequence[Artist]] | None = None

    def add_generator(self, gen: Any) -> None:
        """Add a synchronized artist generator.

        Parameters
        ----------
        gen
            Generator yielding ``(figure, artists)`` pairs. An empty artist
            collection still advances the animation by one frame.
        """
        self._gens.append(gen)

    @property
    def generators(self) -> list[Any]:
        """The synchronized artist generators.

        Returns
        -------
        generators
            Generators yielding figures and artist collections.
        """
        return self._gens

    def animate(self, verbosity: int = 1, **kwargs: Any) -> Any:
        """Create a Matplotlib artist animation.

        Parameters
        ----------
        verbosity
            Zero is silent. Level one announces creation and the completed
            frame count; higher levels report each composed frame.
        kwargs
            Options for ``matplotlib.animation.ArtistAnimation``.

        Returns
        -------
        animation
            Composed animation, or ``None`` when no generator yields a frame.

        Raises
        ------
        ValueError
            If a generator yields an invalid pair or a different figure, or
            frames were yielded without a figure.
        """
        from matplotlib.animation import ArtistAnimation

        if len(self.generators) == 0:
            return None

        if verbosity > 0:
            print("Creating animation data")

        # Consume generators in lockstep, including frames without artists.
        frame_index = 0
        frames = []
        while True:
            frame_artists = []
            yielded = False
            for generator in self.generators:
                try:
                    frame = next(generator)
                except StopIteration:
                    continue

                if len(frame) != 2:
                    raise ValueError(
                        f"Expecting yield (fig, artists) from generator {generator}"
                    )

                fig, artists = frame
                if self.fig is None:
                    self.fig = fig
                elif fig is not self.fig:
                    raise ValueError(f"Wrong figure returned by generator {generator}")
                frame_artists.extend(artists)
                yielded = True

            if not yielded:
                break
            if verbosity > 1:
                print(f"  Frame {frame_index}")
            frames.append(frame_artists)
            frame_index += 1

        if verbosity > 0:
            print(f"Created {len(frames)} animation frames.")

        if not frames:
            return None
        if self.fig is None:
            raise ValueError("Animator: Generator frames require a figure")

        # Retain established playback defaults unless explicitly overridden.
        options = dict(interval=200, blit=True, repeat_delay=2000)
        options.update(kwargs)
        if self._update_frame is None:
            return ArtistAnimation(self.fig, frames, **options)

        # Reuse dynamic artists without keeping their frame-by-frame data.
        from matplotlib.animation import FuncAnimation

        update_frame = self._update_frame
        previous: list[Artist] = []

        def initialize() -> Sequence[Artist]:
            for artists in frames:
                for artist in artists:
                    artist.set_visible(False)
            previous.clear()
            return update_frame(0)

        def draw(index: int) -> Sequence[Artist]:
            for artist in previous:
                artist.set_visible(False)
            previous[:] = frames[index]
            for artist in previous:
                artist.set_visible(True)
            return [*previous, *update_frame(index)]

        return FuncAnimation(
            self.fig,
            draw,
            frames=range(len(frames)),
            init_func=initialize,
            cache_frame_data=False,
            **options,
        )
