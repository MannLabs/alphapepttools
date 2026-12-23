# at_colors.py:

# Defines the basic look and color layout of alphapepttools. This includes:

# - BaseColors (for getting individual RGBA colors in alphapepttools-style), defining colors based on
# - BasePalettes (for getting individual discrete palettes in alphapepttools-style), defined as a custom
#   rearranged version of the spectral colorscale for maximum separation when iterating.
# - BaseColormaps: Perceptually uniform colormaps (based on the https://github.com/callumrollo/cmcrameri.git)


import colorsys
from typing import Any, ClassVar, cast

import cmcrameri.cm as cmc
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mpl_colors
from matplotlib.colors import Colormap

from alphapepttools._logging import get_logger
from alphapepttools.pl import defaults

logger = get_logger()

config = defaults.plot_settings.to_dict()


def show_rgba_color_list(colors: list) -> None:
    """Display a horizontal bar of RGBA colors for visual inspection

    Creates a matplotlib figure showing the provided colors as a horizontal bar,
    useful for quickly visualizing color palettes or verifying color schemes.
    The figure width is automatically adjusted based on the number of colors
    (up to a maximum of 10 units).

    Parameters
    ----------
    colors : list
        List of RGBA color tuples, where each tuple contains (red, green, blue, alpha)
        values in the range [0, 1].

    Returns
    -------
    None

    Examples
    --------
    Visualize a custom color palette:

    >>> colors = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]
    >>> apt.pl.show_rgba_color_list(colors)

    Inspect colors from a colormap:

    >>> cmap_colors = apt.pl.BaseColormaps.get("sequential", n=5)
    >>> apt.pl.show_rgba_color_list(cmap_colors)

    """
    fig, ax = plt.subplots(figsize=(np.min([len(colors), 10]), 1))
    ax.imshow([colors], aspect="auto")
    ax.axis("off")
    plt.show()


def _lighten_color(
    color: tuple,
    factor: float = 0.5,
) -> tuple:
    """Adjust the lightness of a color by a given factor

    Converts the color to HLS (Hue, Lightness, Saturation) space, adjusts the
    lightness component, and converts back to RGB(A). Positive factors lighten
    the color, negative factors darken it. The alpha channel is preserved if present.

    Parameters
    ----------
    color : tuple
        RGB or RGBA color tuple with values in the range [0, 1].
    factor : float, default=0.5
        Lightness adjustment factor. Positive values lighten the color by moving
        toward white, negative values darken by moving toward black. The adjustment
        is applied to the interval between the current lightness and the target
        (1 for positive, 0 for negative).

    Returns
    -------
    tuple
        Adjusted RGB or RGBA color tuple with values in the range [0, 1].

    Examples
    --------
    Lighten a red color:

    >>> red = (1.0, 0.0, 0.0, 1.0)
    >>> _lighten_color(red, factor=0.3)
    (1.0, 0.3, 0.3, 1.0)

    Darken a blue color:

    >>> blue = (0.0, 0.0, 1.0)
    >>> _lighten_color(blue, factor=-0.5)
    (0.0, 0.0, 0.5)

    """
    if len(color) == 4:  # noqa: PLR2004
        # dealing with RGBA
        alpha = color[-1]
        color = color[:3]
    else:
        alpha = None

    r, g, b = color
    h, l, s = colorsys.rgb_to_hls(r, g, b)

    # apply factor to lightness interval between current l to 1 and add to current l
    l = min(1, l + factor * (1 - l))

    r, g, b = colorsys.hls_to_rgb(h, l, s)
    color = [r, g, b]

    if alpha is not None:
        color += [alpha]

    return tuple(color)


def clip_colormap(
    cmap: mpl.colors.Colormap,
    lowpoint: float = 0.0,
    highpoint: float = 1.0,
    n: int = 256,
) -> mcolors.LinearSegmentedColormap:
    """Create a truncated version of a colormap by clipping to a specified range

    Extracts a subset of colors from an existing colormap between the specified
    low and high points, creating a new LinearSegmentedColormap. This is useful
    for avoiding extreme colors (e.g., very dark or very light regions) that may
    have poor visibility or contrast.

    Parameters
    ----------
    cmap : mpl.colors.Colormap
        The source colormap to be truncated.
    lowpoint : float, default=0.0
        Lower bound of the colormap range to extract, in the range [0, 1].
    highpoint : float, default=1.0
        Upper bound of the colormap range to extract, in the range [0, 1].
    n : int, default=256
        Number of discrete color levels in the resulting colormap.

    Returns
    -------
    mcolors.LinearSegmentedColormap
        New colormap containing only colors between lowpoint and highpoint.

    Examples
    --------
    Clip the devon colormap to avoid very dark colors:

    >>> import cmcrameri.cm as cmc
    >>> clipped = clip_colormap(cmc.devon, lowpoint=0, highpoint=0.8)
    >>> clipped(1.0) == cmc.devon(0.8)
    True

    Restrict a colormap to its middle range:

    >>> viridis = plt.get_cmap("viridis")
    >>> mid_range = clip_colormap(viridis, lowpoint=0.2, highpoint=0.8)
    >>> mid_range(0.0) == viridis(0.2)
    True

    """
    new_colors = cmap(np.linspace(lowpoint, highpoint, n))
    return mcolors.LinearSegmentedColormap.from_list(f"{cmap.name}_trunc", new_colors)


def _cycle_palette(
    palette: list,
    n: int,
) -> list:
    """Extend a color palette to n colors by cycling through the palette

    If the requested number of colors exceeds the palette length, the palette
    is repeated as many times as necessary. This ensures that all requested
    colors are assigned, though colors may be reused when n > len(palette).

    Parameters
    ----------
    palette : list
        List of colors (as RGBA tuples, hex strings, or color names).
    n : int
        Number of colors to return.

    Returns
    -------
    list
        List of n colors, cycling through the original palette if necessary.

    Examples
    --------
    Extend a 3-color palette to 5 colors:

    >>> _cycle_palette(["red", "green", "blue"], n=5)
    ['red', 'green', 'blue', 'red', 'green']

    Request fewer colors than available:

    >>> _cycle_palette(["red", "green", "blue", "yellow"], n=2)
    ['red', 'green']

    """
    if n > len(palette):
        palette = palette * (n // len(palette) + 1)
    return palette[:n]


def _get_colors_from_cmap(
    cmap_name: str | mpl.colors.Colormap,
    values: int | np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
) -> list | np.ndarray:
    """Retrieve colors from a colormap for discrete or continuous data

    This function supports two modes of operation: (1) extracting a fixed number
    of evenly-spaced colors for categorical data, or (2) mapping continuous numeric
    values to colors by normalizing the data range to the colormap range.

    Parameters
    ----------
    cmap_name : str | mpl.colors.Colormap
        Name of the colormap or a Colormap instance. If a string, tries to retrieve
        the corresponding colormap from matplotlib.
    values : int | np.ndarray
        If int, retrieve that many evenly spaced colors from the colormap as a list
        of RGBA tuples. If np.ndarray, normalize the values to the range of the
        colormap and retrieve the corresponding colors in whatever shape the input
        array was. In the case of 2D input arrays, the output will be a mxnx4 array
        of RGBA tuples.
    vmin : float, optional
        Minimum value for normalization when values is an array. If None, uses the minimum of the array.
    vmax : float, optional
        Maximum value for normalization when values is an array. If None, uses the maximum of the array.

    Returns
    -------
    list[tuple[float, float, float, float]] | np.ndarray
        List of RGBA tuples if values is int, or an array of RGBA tuples with the
        same shape as values if values is np.ndarray.

    Examples
    --------
    Extract 5 evenly spaced colors from a colormap as a list of RGBA tuples:

    >>> colors = _get_colors_from_cmap("viridis", 5)
    >>> len(colors)
    5

    Map continuous data to colors preserving array shape, the last dimension is RGBA:

    >>> data = np.array([[0.0, 0.2, 0.4], [0.6, 0.8, 1.0]])
    >>> _get_colors_from_cmap("Spectral", data).shape
    (2, 3, 4)

    Single color from a colormap:

    >>> colors = _get_colors_from_cmap("Spectral", 1)
    >>> [round(float(channel), 3) for channel in colors[0]]
    [0.62, 0.004, 0.259, 1.0]

    """
    cmap = plt.get_cmap(cmap_name)

    if isinstance(values, int):
        return [tuple(color) for color in cmap(np.linspace(0, 1, values))]

    if not pd.api.types.is_numeric_dtype(values):
        raise TypeError("values must be an integer or a numeric numpy array")

    vmin = vmin if vmin is not None else np.nanmin(values)
    vmax = vmax if vmax is not None else np.nanmax(values)

    values = mpl_colors.Normalize(vmin=vmin, vmax=vmax)(values)
    return cmap(values)


def _base_qualitative_colorscale() -> list:
    """Generate base qualitative colorscale with maximum color separability

    This colorscale is derived from matplotlib's 'Spectral' colormap and aims for
    maximum separability when sequentially assigned to categorical data. The palette
    starts with four basic colors: red, green, blue, orange. If extended beyond 4
    colors, bright yellow is introduced for maximum contrast. Beyond that, lightened
    versions of the 4 basic colors are used for a maximum of 9 distinct colors.

    Returns
    -------
    list
        List of 9 RGBA tuples optimized for categorical data visualization.

    Examples
    --------
    Retrieve and display the base qualitative colorscale:

    >>> colors = _base_qualitative_colorscale()
    >>> len(colors)
    9
    >>> show_rgba_color_list(colors)

    """
    colors = _get_colors_from_cmap("Spectral", 12)

    # hand-selected colors
    color_indices = [0, 9, 10, 2, 5, 1, 8, 10, 3]
    picked_colors = [colors[i] for i in color_indices]

    # handle special case: light blue
    picked_colors[-2] = _lighten_color(picked_colors[-2], 0.3)

    # handle special case: light red
    picked_colors[-4] = _lighten_color(picked_colors[-4], 0.2)

    # handle special case: darken yellow
    picked_colors[4] = _lighten_color(picked_colors[4], -1)

    return picked_colors


def _perceptually_uniform_qualitative_colorscale() -> list:
    """Generate perceptually uniform qualitative colorscale for categorical data

    This colorscale is sampled from the cmcrameri batlow colormap. Since this colormap
    is meant for qualitative data where differentiating different levels is paramount,
    the colors are interlaced and lightness-adjusted to maximize perceptual distance
    between sequential colors when assigned to categorical data.

    Returns
    -------
    list
        List of 9 RGBA tuples with perceptually uniform color distribution.

    Examples
    --------
    Retrieve and display the perceptually uniform qualitative colorscale:

    >>> colors = _perceptually_uniform_qualitative_colorscale()
    >>> len(colors)
    9
    >>> show_rgba_color_list(colors)

    """
    colors = _get_colors_from_cmap(cmc.cmaps["batlow"], 9)

    # interlace colors 1-5, 2-6, etc. to maximize color distance
    # Custom hue for maximum contrast between levels
    return [
        colors[0],
        _lighten_color(colors[3], 0.1),
        colors[6],
        _lighten_color(colors[1], 0.3),
        _lighten_color(colors[4], 0.3),
        _lighten_color(colors[7], -0.3),
        _lighten_color(colors[2], 0.3),
        _lighten_color(colors[5], 0.0),
        _lighten_color(colors[8], 0.0),
    ]


def get_color_mapping(values: np.ndarray, palette: list[str | tuple] | mpl.colors.Colormap) -> dict:
    """Map categorical values to colors

    Maps unique values in `values` to colors from `palette`. If `palette` is a list of colors,
    colors are assigned in a cycling manner, which can lead to non-unique assignments if there
    are more unique values than colors in the palette. If `palette` is a colormap, colors are
    assigned uniquely based on the number of unique values. Missing values (as defined in
    `config["na_identifiers"]`) are assigned the default NA color (`config["na_color"]`).

    Parameters
    ----------
    values : np.ndarray
        Values to map to colors
    palette : list[str | tuple] | mpl.colors.Colormap
        If palette is a list, it is used as a discrete colormap with cycling colors (potential for non-unique assignment).
        If palette is a colormap, it is used as a continuous colormap (guaranteed unique assignment).

    Returns
    -------
    dict
        Dictionary mapping values to colors

    Examples
    --------
    Map categorical levels to a color palette:

    >>> levels = np.array(["A", "B", "C", "A", "B"])
    >>> color_dict = apt.pl.get_color_mapping(levels, ["red", "green", "blue"])
    >>> color_dict["A"], color_dict["B"], color_dict["C"]
    ('red', 'green', 'blue')

    Map using a matplotlib colormap:

    >>> levels = np.array(["low", "medium", "high"])
    >>> color_dict = apt.pl.get_color_mapping(levels, plt.get_cmap("viridis"))
    >>> len(color_dict)
    3

    """
    values = pd.unique(values.astype(str))

    # Set missing values aside for later addition with default NA-color
    na_values = [v for v in values if v in config["na_identifiers"]]
    na_dict = dict(zip(na_values, [config["na_color"]] * len(na_values), strict=True))

    # Continue with non-missing values only
    values = np.array([v for v in values if v not in config["na_identifiers"]])

    # Ensure predictable color mapping
    values = np.sort(values)

    # Map color levels to a palette or a colormap
    if isinstance(palette, list):
        _palette = _cycle_palette(palette, n=len(values))
    elif isinstance(palette, mpl.colors.Colormap):
        # Use the color mapping with an integer number of values, i.e. get equally spaced colors from the colormap
        _palette = _get_colors_from_cmap(palette, values=len(values))
    else:
        raise TypeError("palette must be a list of colors or a matplotlib colormap")

    result_dict = dict(zip(values, _palette, strict=True))

    # Add missing values to the mapping with the default na color
    if len(na_values) > 0:
        result_dict.update(na_dict)

    return result_dict


def _base_binary_colorscale() -> list:
    """Generate base colorscale for binary data with high contrast

    Selects two colors from complementary cmcrameri colormaps (batlow and devon)
    to maximize contrast and aesthetics for binary data visualization.

    Returns
    -------
    list
        List of 2 RGBA tuples optimized for binary data visualization.

    Examples
    --------
    Retrieve and display the binary colorscale:

    >>> colors = _base_binary_colorscale()
    >>> len(colors)
    2
    >>> show_rgba_color_list(colors)

    """
    colors_left = _get_colors_from_cmap("cmc.batlow", 10)
    colors_right = _get_colors_from_cmap("cmc.devon", 10)

    # hand-selected colors along the respective palettes to obtain good contrast and aesthetics
    return [colors_left[7], colors_right[3]]


class BaseColors:
    """Default color palette for alphapepttools plots

    Provides access to a curated set of default colors optimized for data
    visualization. Colors are derived from the base qualitative colorscale
    with additional utility colors (grey, black, white).

    """

    _colorscale = _base_qualitative_colorscale()
    default_colors: ClassVar[dict] = {
        "red": _colorscale[0],
        "green": _colorscale[1],
        "blue": _colorscale[2],
        "orange": _colorscale[3],
        "yellow": _colorscale[4],
        "lightred": _colorscale[5],
        "lightgreen": _colorscale[6],
        "lightblue": _colorscale[7],
        "lightorange": _colorscale[8],
        "grey": mpl_colors.to_rgba("lightgrey"),
        "black": mpl_colors.to_rgba("black"),
        "white": mpl_colors.to_rgba("white"),
    }

    @classmethod
    def get(
        cls,
        color_name: str | tuple,
        lighten: float | None = None,
        alpha: float | None = None,
    ) -> tuple | str:
        """Retrieve a color by name with optional lightness and alpha adjustments

        Retrieves colors from the default color palette, matplotlib named colors,
        or passes through RGBA tuples. Optionally adjusts lightness and alpha
        transparency.

        Parameters
        ----------
        color_name : str | tuple
            Name of color from default_colors, matplotlib color name, or RGBA tuple.
        lighten : float, optional
            Lightness adjustment factor. Positive values lighten, negative darken.
        alpha : float, optional
            Alpha transparency value in range [0, 1].

        Returns
        -------
        tuple
            RGBA color tuple with values in range [0, 1].

        Examples
        --------
        Get a default color as RGBA tuple:

        >>> red_color = apt.pl.BaseColors.get("red")
        >>> len(red_color)
        4

        Get a lightened color:

        >>> light_blue = apt.pl.BaseColors.get("blue", lighten=0.3)
        >>> light_blue != apt.pl.BaseColors.get("blue")
        True

        Get a color with custom alpha, e.g. red with 50% transparency:

        >>> transparent_red = apt.pl.BaseColors.get("red", alpha=0.5)
        >>> transparent_red[3]
        0.5

        Use matplotlib color names:

        >>> from matplotlib.colors import to_rgba
        >>> apt.pl.BaseColors.get("coral") == to_rgba("coral")
        True

        """
        # First, avoid trying to map RGBA tuples to colors
        if isinstance(color_name, tuple):
            color = color_name
        # Second, check if the color name is available in the defaults
        elif color_name in cls.default_colors:
            color = cls.default_colors[color_name]
        # Third, try to get the color from matplotlib
        else:
            try:
                color = mpl_colors.to_rgba(color_name)
            except ValueError:
                logger.warning(f"Unknown color name: {color_name}, cannot parse to RGBA or change lightness/alpha")
                return color_name

        if lighten is not None:
            color = _lighten_color(color, lighten)

        if alpha is not None:
            color = tuple(list(color)[:3] + [alpha])

        return color


class BasePalettes:
    """Discrete color palettes for alphapepttools plots

    Provides access to curated discrete color palettes optimized for categorical
    data visualization. Palettes can be retrieved by name and will cycle to
    provide the requested number of colors.

    """

    default_palettes: ClassVar[dict] = {
        "qualitative_spectral": _base_qualitative_colorscale(),
        "qualitative": _perceptually_uniform_qualitative_colorscale(),
        "binary": _base_binary_colorscale(),
    }
    """Dictionary of available palettes:

    - 'qualitative_spectral' - Spectral-based palette with maximum separability
    - 'qualitative' - Perceptually uniform palette from cmcrameri
    - 'binary' - Two-color palette for binary data
    """

    @classmethod
    def get(
        cls,
        palette_name: str,
        n: int = 9,
    ) -> list:
        """Retrieve a color palette by name with specified number of colors

        Retrieves palettes from the default palette collection or matplotlib
        colormaps. Automatically cycles the palette to provide the requested
        number of colors.

        Parameters
        ----------
        palette_name : str
            Name of palette from default_palettes or matplotlib colormap name.
        n : int, default=9
            Number of colors to return. Palette will cycle if n exceeds palette length.

        Returns
        -------
        list
            List of n RGBA color tuples.

        Examples
        --------
        Get 5 colors from a default palette:

        >>> colors = apt.pl.BasePalettes.get("qualitative", n=5)
        >>> len(colors)
        5

        Get a palette from a matplotlib colormap:

        >>> colors = apt.pl.BasePalettes.get("viridis", n=10)
        >>> len(colors)
        10

        Get binary colors for two groups:

        >>> colors = apt.pl.BasePalettes.get("binary", n=2)
        >>> len(colors)
        2

        """
        palette = None
        if palette_name in cls.default_palettes:
            palette = cls.default_palettes[palette_name]
        if palette is None:
            try:
                palette = _get_colors_from_cmap(palette_name, values=n)
            except ValueError as exc:
                raise ValueError(f"Unknown palette name: {palette_name}") from exc

        # both branches above assign a list (`_get_colors_from_cmap` with an int returns a list)
        return _cycle_palette(cast("list", palette), n)


# TODO: Fix so a defined number of colors can be retrieved with .get, as well as the whole colormap
class BaseColormaps:
    """Continuous colormaps for alphapepttools plots

    Provides access to perceptually uniform colormaps optimized for continuous
    data visualization. Uses cmcrameri colormaps to avoid visual distortion :cite:p:`Crameri.2018`.

    References
    ----------
    - :cite:p:`Crameri.2018` Crameri, F. Scientific colour maps. Zenodo (2018). https://doi.org/10.5281/zenodo.1243862

    """

    # Use perceptually uniform color palettes to avoid visual distortion (Crameri, F. (2018a), Scientific colour maps. Zenodo. http://doi.org/10.5281/zenodo.1243862)
    default_colormaps: ClassVar[dict] = {
        "sequential": cmc.cmaps["devon"],
        "diverging": cmc.cmaps["managua_r"],
        "sequential_r": cmc.cmaps["devon_r"],
        "diverging_r": cmc.cmaps["managua"],
        "sequential_clipped": clip_colormap(cmc.cmaps["devon"], lowpoint=0, highpoint=0.8),
        "sequential_r_clipped": clip_colormap(cmc.cmaps["devon_r"], lowpoint=0.2, highpoint=1),
        "magma_clipped": clip_colormap(plt.get_cmap("magma"), lowpoint=0, highpoint=0.8),
    }

    @classmethod
    def get(
        cls,
        colormap_name: str,
        n: int | None = None,
    ) -> Colormap | list:
        """Retrieve a colormap by name or sample discrete colors from it

        Retrieves colormaps from the default colormap collection or matplotlib.
        Can return either the full continuous colormap or a discrete set of
        n evenly-spaced colors sampled from it.

        Parameters
        ----------
        colormap_name : str
            Name of colormap from default_colormaps or matplotlib colormap name.
        n : int, optional
            Number of discrete colors to sample from the colormap. If None, returns
            the full continuous colormap object.

        Returns
        -------
        Colormap | list
            If n is None, returns matplotlib Colormap object. If n is specified,
            returns list of n RGBA color tuples sampled evenly from the colormap.

        Examples
        --------
        Get a full colormap for continuous data, for use with imshow, contourf, etc.:

        >>> cmap = apt.pl.BaseColormaps.get("sequential")
        >>> cmap.name
        'devon'

        Sample evenly-spaced discrete RGBA colors from a colormap:

        >>> colors = apt.pl.BaseColormaps.get("sequential", n=5)
        >>> len(colors)
        5

        Use a diverging colormap:

        >>> cmap = apt.pl.BaseColormaps.get("diverging")
        >>> cmap.name
        'managua_r'

        Get a clipped colormap to avoid extreme colors, here the sequential colormap with the darkest 20% removed:

        >>> cmap = apt.pl.BaseColormaps.get("sequential_clipped")
        >>> cmap.name
        'devon_trunc'

        """
        colormap = None
        if colormap_name in cls.default_colormaps:
            colormap = cls.default_colormaps[colormap_name]

        if colormap is None:
            try:
                colormap = plt.get_cmap(colormap_name)
            except ValueError as exc:
                raise ValueError(f"Unknown colormap name: {colormap_name}") from exc

        if n is not None:
            return [colormap(i) for i in np.linspace(0, 1, n)]

        return colormap


class MappedColormaps:
    """Percentile-based colormap normalization for outlier-robust visualization

    Mapping a continuous colorscale to data can suffer from compression due to outliers.
    For example, if 90 % of values lie between 0 and 1 but 10 % of values are between 1 and 100,
    these extreme values will cause all other values to be compressed into a small range of colors.
    By applying normalization to a certain percentile range of the data, the colormap can be adjusted
    accordingly. Values outside the percentile will receive the same color as the minimum or maximum,
    respectively.

    Parameters
    ----------
    cmap : str
        Name of the colormap to be used

    percentile : tuple[float, float], optional
        Percentile range to be used for normalization. If None, the full range of data is used.
        For example, (5, 95) will map colors between the 5th and 95th percentile.

    Attributes
    ----------
    vmin : float or None
        Lower normalization bound. ``None`` until :meth:`fit` or :meth:`fit_transform` has been called.
        Public and writable by design, mirroring :class:`matplotlib.colors.Normalize`, so callers can pin
        hard bounds after fitting.
    vmax : float or None
        Upper normalization bound. Same semantics as ``vmin``.

    """

    def __init__(
        self,
        cmap: str,
        percentile: tuple[float, float] | None = None,
    ):
        """Initialize MappedColormaps with a colormap and optional percentile range for normalization

        Parameters
        ----------
        cmap : str
            Name of the colormap to be used for mapping data to colors. Can be a name from BaseColormaps or any matplotlib colormap name.
        percentile : tuple[float, float], optional
            Percentile range to be used for normalization. If None, the full range of data is used. For example, (5, 95) will map colors between the 5th and 95th percentile of the data.

        """
        # `get` without `n` always returns a continuous Colormap, never the discrete-color list
        self.cmap = cast("Colormap", BaseColormaps.get(cmap))
        self.percentile = percentile
        self.vmin = None
        self.vmax = None

    def fit_transform(
        self,
        data: np.ndarray,
        *,
        as_hex: bool = False,
    ) -> np.ndarray:
        """Normalize data and transform it to colors

        Convenience wrapper around :meth:`fit` followed by :meth:`transform`: the
        normalization bounds are derived from the data (the full range, or the
        configured ``percentile`` range) and the data is then mapped to colors.
        Values outside the normalization range are clamped to the colormap's end
        colors. Use :meth:`fit` and :meth:`transform` separately to reuse one color
        scale across several arrays with differing ranges.

        Parameters
        ----------
        data : np.ndarray
            Data to be transformed into colors. Based on this data, the colormap
            will be normalized. Can be any shape; colors are returned in the same shape.
        as_hex : bool, default=False
            If True, return hex color strings. If False, return RGBA tuples.

        Returns
        -------
        np.ndarray
            Array of colors with the same shape as input data. If as_hex=False,
            the last dimension will be 4 (RGBA). If as_hex=True, returns array
            of hex strings.

        Examples
        --------
        Transform 1D data to an array of RGBA colors. The outlier 100 does not dominate the color range:

        >>> data = np.array([1, 2, 3, 100])
        >>> mapper = apt.pl.MappedColormaps(cmap="sequential", percentile=(5, 95))
        >>> mapper.fit_transform(data).shape
        (4, 4)

        Transform 2D heatmap data:

        >>> data = np.arange(12).reshape(3, 4)
        >>> mapper = apt.pl.MappedColormaps(cmap="diverging")
        >>> mapper.fit_transform(data).shape
        (3, 4, 4)

        Get hex colors for plotting:

        >>> data = np.array([1, 2, 3])
        >>> mapper = apt.pl.MappedColormaps(cmap="sequential")
        >>> mapper.fit_transform(data, as_hex=True).tolist()
        ['#2c1a4cff', '#7e8fddff', '#ffffffff']

        """
        return self.fit(data).transform(data, as_hex=as_hex)

    def fit(
        self,
        data: np.ndarray | None = None,
        *,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> "MappedColormaps":
        """Determine and store the normalization bounds without producing colors

        Bounds are derived from ``data`` (the full range, or the configured
        ``percentile`` range), unless explicit ``vmin``/``vmax`` are given, which
        override on a per-bound basis.

        Parameters
        ----------
        data : np.ndarray, optional
            Data from which to derive the bounds. Required unless both ``vmin`` and
            ``vmax`` are provided. NaNs are ignored.
        vmin : float, optional
            Explicit lower bound, overriding the data-derived minimum.
        vmax : float, optional
            Explicit upper bound, overriding the data-derived maximum.

        Returns
        -------
        MappedColormaps
            The fitted instance (``self``).

        Raises
        ------
        ValueError
            If a bound cannot be determined from ``data`` or explicit values.

        Examples
        --------
        Pin the colormap to fixed bounds without any data:

        >>> mapper = apt.pl.MappedColormaps(cmap="cmc.vik")
        >>> mapper = mapper.fit(vmin=0, vmax=1)
        >>> mapper.vmin, mapper.vmax
        (0, 1)

        """
        if data is not None:
            arr = np.asarray(data)
            if self.percentile is not None:
                data_min = np.nanpercentile(arr, self.percentile[0])
                data_max = np.nanpercentile(arr, self.percentile[1])
            else:
                data_min, data_max = np.nanmin(arr), np.nanmax(arr)
        else:
            data_min = data_max = None

        self.vmin = vmin if vmin is not None else data_min
        self.vmax = vmax if vmax is not None else data_max

        if self.vmin is None or self.vmax is None:
            raise ValueError("fit() requires `data`, or both `vmin` and `vmax`, to set the bounds.")
        return self

    def transform(
        self,
        data: np.ndarray,
        *,
        as_hex: bool = False,
    ) -> np.ndarray[tuple[Any, ...], np.dtype[Any]]:
        """Map data to colors using the previously fitted normalization bounds

        Uses the ``vmin``/``vmax`` set by :meth:`fit` or :meth:`fit_transform`
        without re-deriving them from ``data``. Values outside ``[vmin, vmax]`` are
        clamped to the colormap's end colors.

        Parameters
        ----------
        data : np.ndarray
            Data to be transformed into colors. Can be any shape; colors are
            returned in the same shape.
        as_hex : bool, default=False
            If True, return hex color strings. If False, return RGBA tuples.

        Returns
        -------
        np.ndarray
            Array of colors with the same shape as input data. If as_hex=False,
            the last dimension will be 4 (RGBA). If as_hex=True, returns array
            of hex strings.

        Raises
        ------
        ValueError
            If called before :meth:`fit` or :meth:`fit_transform`.

        """
        if self.vmin is None or self.vmax is None:
            raise ValueError("Call fit() or fit_transform() before transform().")

        rgba = _get_colors_from_cmap(self.cmap, np.asarray(data), vmin=self.vmin, vmax=self.vmax)
        if as_hex:
            return np.apply_along_axis(mpl_colors.to_hex, -1, rgba, keep_alpha=True)
        return np.asarray(rgba)

    @property
    def scalar_mappable(self) -> mpl.cm.ScalarMappable:
        """Return a ScalarMappable for use in colorbars

        This property provides a ScalarMappable instance that can be used to create colorbars consistent with
        the normalization applied by :meth:`fit` or :meth:`fit_transform`.
        It uses the same vmin, vmax, and colormap, ensuring that the colorbar accurately reflects the mapping of data values to colors.

        Returns
        -------
        mpl.cm.ScalarMappable
            ScalarMappable instance with the same colormap and normalization as the fitted bounds.

        Raises
        ------
        ValueError
            If accessed before :meth:`fit` or :meth:`fit_transform`.

        """
        if self.vmin is None or self.vmax is None:
            raise ValueError("Call fit() or fit_transform() before accessing scalar_mappable.")
        sm = plt.cm.ScalarMappable(norm=mpl_colors.Normalize(vmin=self.vmin, vmax=self.vmax), cmap=self.cmap)
        sm.set_array([])
        return sm


def invert_color(
    color: tuple | str,
) -> tuple | str:
    """Invert a color by subtracting RGB values from 1

    Inverts the RGB components of a color while preserving the alpha channel.
    Useful for creating contrasting colors or generating color opposites for
    visualization purposes.

    Parameters
    ----------
    color : tuple | str
        Color to be inverted. Can be an RGBA tuple with values in [0, 1] or a
        color name/hex string.

    Returns
    -------
    tuple | str
        Inverted color in the same format as input. If input is a tuple, returns
        RGBA tuple. If input is a string, returns hex string.

    Examples
    --------
    Invert an RGBA tuple, red becomes cyan:

    >>> from alphapepttools.pl.colors import invert_color
    >>> inverted = invert_color((1.0, 0.0, 0.0, 1.0))
    >>> tuple(float(channel) for channel in inverted)
    (0.0, 1.0, 1.0, 1.0)

    Invert a color name, blue becomes yellow:

    >>> inverted = invert_color("blue")
    >>> tuple(float(channel) for channel in inverted)
    (1.0, 1.0, 0.0, 1.0)

    Invert a hex color:

    >>> inverted = invert_color("#FF5733")
    >>> tuple(round(float(channel), 2) for channel in inverted)
    (0.0, 0.66, 0.8, 1.0)
    """
    if isinstance(color, str):
        color = mpl_colors.to_rgba(color)

    inverted_color = (*tuple(1 - np.array(color[:3])), color[3])  # Preserve alpha channel if present

    return mpl_colors.to_hex(inverted_color, keep_alpha=True) if isinstance(color, str) else inverted_color
