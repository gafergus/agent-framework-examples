from __future__ import annotations

import io
import os
import re
import tempfile
import warnings
import zipfile
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from matplotlib import colormaps
from matplotlib.figure import Figure

CENSUS_URL = "https://api.census.gov/data/2022/acs/acs5"
BOUNDARIES_URL = "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_state_20m.zip"
SNAPSHOT_FILE = "state_population_acs5_2022.csv"

# Alaska, Hawaii and Puerto Rico are left off the contiguous-US map.
NON_CONTIGUOUS = ("AK", "HI", "PR")
# NAD83 / Conus Albers: an equal-area projection, so polygon areas are true areas.
EQUAL_AREA_CRS = "EPSG:5070"

# Classification schemes the agents may choose, mapped to mapclassify class names.
SCHEMES = {
    "quantiles": "Quantiles",
    "natural_breaks": "NaturalBreaks",
    "equal_interval": "EqualInterval",
    "fisher_jenks": "FisherJenks",
}
SOURCE_NOTE = "Source: US Census Bureau, ACS 2022 5-year estimates; cartographic boundaries"
COLORMAPS = ("YlOrRd", "YlOrBr", "OrRd", "Reds", "Blues", "Purples", "viridis", "plasma", "magma")


class CensusAPIError(RuntimeError):
    """
    The Census API did not return data, usually because of a missing or invalid key.
    """


def fetch_population(api_key: str | None = None, timeout: float = 30) -> pd.DataFrame:
    """
    Fetch total population by state from the 2022 ACS 5-year estimates (table B01003).

    With no key the bundled snapshot is used, because the Census API rejects keyless requests.

    :param api_key: Census API key, defaults to $CENSUS_API_KEY
    :param timeout: Request timeout in seconds
    :return: DataFrame with state (2-digit FIPS), name and population, source in attrs
    :raises CensusAPIError: when the Census API does not return data
    """
    key = api_key or os.getenv("CENSUS_API_KEY")
    if not key:
        return load_population_snapshot()

    # requests error messages contain the URL and key, so they are not passed on.
    try:
        response = requests.get(
            CENSUS_URL,
            params={"get": "NAME,B01003_001E", "for": "state:*", "key": key},
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise CensusAPIError(f"Could not reach the Census API ({type(exc).__name__}).") from None
    # A bad key is answered with a redirect to an HTML error page, not a 4xx.
    if response.is_redirect or response.headers.get("x-datawebapi-keyerror"):
        raise CensusAPIError(
            "The Census API rejected CENSUS_API_KEY. Check the key, or unset it to use "
            "the bundled 2022 snapshot."
        )
    if response.status_code >= 400:
        raise CensusAPIError(f"The Census API returned HTTP {response.status_code}.")
    try:
        rows = response.json()
    except ValueError:
        raise CensusAPIError("The Census API returned a non-JSON response.") from None

    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df.rename(columns={"NAME": "name", "B01003_001E": "population"})
    df = _clean_population(df)
    df.attrs["source"] = "Census API (ACS 2022 5-year, live)"
    return df


def load_population_snapshot() -> pd.DataFrame:
    """
    Load the bundled copy of ACS 2022 5-year table B01003 by state.

    :return: DataFrame with state, name and population
    """
    snapshot = resources.files("agent_frameworks").joinpath("data", SNAPSHOT_FILE)
    with snapshot.open("r") as handle:
        df = pd.read_csv(handle, dtype={"state": str})
    df = _clean_population(df)
    df.attrs["source"] = "ACS 2022 5-year snapshot bundled with this repo"
    return df


def _clean_population(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the population columns and normalize their types.

    :param df: Raw population table
    :return: DataFrame with zero-padded state FIPS and numeric population
    """
    df = df[["state", "name", "population"]].copy()
    df["state"] = df["state"].astype(str).str.zfill(2)
    df["population"] = pd.to_numeric(df["population"])
    return df.reset_index(drop=True)


def fetch_boundaries(url: str = BOUNDARIES_URL, timeout: float = 120) -> gpd.GeoDataFrame:
    """
    Download US state boundaries from the Census cartographic boundary files (1:20M).

    :param url: URL of the zipped shapefile
    :param timeout: Request timeout in seconds
    :return: GeoDataFrame of state boundaries
    :raises ValueError: when the archive has no shapefile
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    with tempfile.TemporaryDirectory() as extract_dir:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(extract_dir)
        shapefiles = list(Path(extract_dir).glob("*.shp"))
        if not shapefiles:
            raise ValueError(f"No shapefile found in {url}")
        gdf = gpd.read_file(shapefiles[0])
    gdf["STATEFP"] = gdf["STATEFP"].astype(str).str.zfill(2)
    return gdf


def compute_density(
    population: pd.DataFrame,
    boundaries: gpd.GeoDataFrame,
    exclude: tuple[str, ...] | list[str] = NON_CONTIGUOUS,
) -> gpd.GeoDataFrame:
    """
    Join population to boundaries and compute people per square kilometre.

    Area is land area (ALAND) when present, otherwise polygon area in an equal-area projection.

    :param population: Population table by state
    :param boundaries: State boundaries
    :param exclude: State postal codes to leave out
    :return: GeoDataFrame with area_sq_km and density columns
    :raises ValueError: when no states match or every state is excluded
    """
    merged = boundaries.merge(
        population[["state", "population"]], left_on="STATEFP", right_on="state", how="inner"
    )
    if merged.empty:
        raise ValueError("No states matched between the population table and the boundaries.")
    if "ALAND" in merged.columns:
        merged["area_sq_km"] = pd.to_numeric(merged["ALAND"]) / 1e6
    else:
        merged["area_sq_km"] = merged.geometry.to_crs(EQUAL_AREA_CRS).area / 1e6
    merged["density"] = merged["population"] / merged["area_sq_km"]
    if exclude:
        merged = merged[~merged["STUSPS"].isin(list(exclude))]
    if merged.empty:
        raise ValueError("Every state was excluded.")
    return merged.reset_index(drop=True)


def density_summary(gdf: gpd.GeoDataFrame) -> dict[str, object]:
    """
    Summarize density as plain numbers an LLM can reason about.

    :param gdf: GeoDataFrame with a density column
    :return: Count, min, median, mean, max, densest and sparsest state, and max/min ratio
    """
    density = gdf["density"]
    densest = gdf.loc[density.idxmax()]
    sparsest = gdf.loc[density.idxmin()]
    return {
        "states": int(len(gdf)),
        "min": round(float(density.min()), 2),
        "median": round(float(density.median()), 2),
        "mean": round(float(density.mean()), 2),
        "max": round(float(density.max()), 2),
        "densest": str(densest.get("NAME", densest.get("STUSPS"))),
        "sparsest": str(sparsest.get("NAME", sparsest.get("STUSPS"))),
        "max_to_min_ratio": round(float(density.max() / density.min()), 1),
    }


@dataclass
class MapStyle:
    """
    The visual choices an agent is allowed to make.

    :param colormap: Matplotlib colormap name
    :param scheme: Classification scheme, a key of SCHEMES
    :param classes: Number of classes
    :param log_scale: Whether to classify log10 of density
    """

    colormap: str = "YlOrRd"
    scheme: str = "quantiles"
    classes: int = 5
    log_scale: bool = False

    def validated(self) -> MapStyle:
        """
        Return a copy with every field forced into its allowed range.

        :return: A valid MapStyle
        """
        colormap = self.colormap if self.colormap in colormaps else "YlOrRd"
        scheme = self.scheme if self.scheme in SCHEMES else "quantiles"
        classes = min(max(int(self.classes), 3), 9)
        return MapStyle(colormap, scheme, classes, bool(self.log_scale))

    def as_dict(self) -> dict[str, object]:
        """
        Convert the style to a dictionary.

        :return: The style fields
        """
        return asdict(self)


STYLE_FORMAT = (
    "colormap: <one of " + ", ".join(COLORMAPS) + ">\n"
    "scheme: <one of " + ", ".join(SCHEMES) + ">\n"
    "classes: <integer 3-9>\n"
    "log_scale: <yes or no>"
)


def parse_map_style(text: str, default: MapStyle | None = None) -> MapStyle:
    """
    Read key: value style lines (see STYLE_FORMAT) out of free LLM text.

    Markdown emphasis and backticks are ignored.

    :param text: LLM reply text
    :param default: Style used for unknown or missing values
    :return: The parsed, validated MapStyle
    """
    style = MapStyle(**(default or MapStyle()).as_dict())
    lookup = {name.lower(): name for name in COLORMAPS}
    for raw_line in text.splitlines():
        line = raw_line.replace("*", "").replace("`", "").strip().lstrip("-").strip()
        match = re.match(r"(colormap|scheme|classes|log_scale)\s*:\s*(.+)", line, re.IGNORECASE)
        if not match:
            continue
        key, value = match.group(1).lower(), match.group(2).strip().strip(".").strip()
        first = value.split()[0] if value.split() else ""
        if key == "colormap":
            if first in colormaps:
                style.colormap = first
            elif first.lower() in lookup:
                style.colormap = lookup[first.lower()]
        elif key == "scheme":
            normalized = re.sub(r"[\s\-]+", "_", value.lower()).strip("._")
            for name in SCHEMES:
                if normalized.startswith(name):
                    style.scheme = name
                    break
        elif key == "classes":
            digits = re.match(r"\d+", first)
            if digits:
                style.classes = int(digits.group())
        elif key == "log_scale":
            style.log_scale = first.lower() in {"yes", "true", "y", "1"}
    return style.validated()


def plot_choropleth(
    gdf: gpd.GeoDataFrame,
    output_path: str | Path,
    style: MapStyle | None = None,
    title: str = "US Population Density by State",
    source_note: str = SOURCE_NOTE,
) -> Path:
    """
    Draw and save a choropleth map of density.

    :param gdf: GeoDataFrame with a density column
    :param output_path: Path to save the image
    :param style: Map style, defaults to MapStyle()
    :param title: Map title
    :param source_note: Source note shown under the map
    :return: Path of the saved image
    """
    style = (style or MapStyle()).validated()
    data = gdf.to_crs(EQUAL_AREA_CRS).copy()
    column = "density"
    legend_title = "People per sq km"
    if style.log_scale:
        data["log10_density"] = np.log10(data["density"])
        column = "log10_density"
        legend_title = "log10(people per sq km)"
    classes = min(style.classes, data[column].nunique())

    fig = Figure(figsize=(14, 9))
    ax = fig.add_subplot()
    with warnings.catch_warnings():
        # Numba is an optional speed-up for mapclassify.
        warnings.filterwarnings("ignore", message="Numba not installed")
        _draw(data, column, style, classes, legend_title, ax)
    ax.set_title(title, fontsize=16)
    ax.set_axis_off()
    fig.text(0.02, 0.02, source_note, fontsize=9, color="gray")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return output_path


def _draw(data, column: str, style: MapStyle, classes: int, legend_title: str, ax) -> None:
    """
    Plot the classified data onto an axis.

    :param data: GeoDataFrame in the equal-area projection
    :param column: Column to classify
    :param style: Validated map style
    :param classes: Number of classes
    :param legend_title: Legend title
    :param ax: Matplotlib axis to draw on
    """
    data.plot(
        column=column,
        cmap=style.colormap,
        scheme=SCHEMES[style.scheme],
        k=classes,
        linewidth=0.6,
        edgecolor="0.85",
        legend=True,
        legend_kwds={"title": legend_title, "loc": "lower right", "fmt": "{:,.1f}"},
        ax=ax,
    )


# Fixed map features, told to agents so they do not ask for changes no tool can make.
MAP_FIXED_FEATURES = (
    "Every map already has, with no setting needed: the title 'US Population Density by "
    "State'; a legend listing each class's value range, titled 'People per sq km' (or "
    "'log10(people per sq km)' when log scale is on), with density per sq km of land area; "
    "the source note 'US Census Bureau, ACS 2022 5-year'; an equal-area projection "
    "(EPSG:5070); light grey state borders. It shows the 48 contiguous states plus DC "
    "(Alaska, Hawaii and Puerto Rico are left off). Units are always people per sq km. Only "
    "colormap, classification scheme, number of classes and log scale can be changed."
)


def describe_map(gdf: gpd.GeoDataFrame, style: MapStyle) -> dict[str, object]:
    """
    Describe a map so a reviewer can check it without seeing the image.

    :param gdf: GeoDataFrame with a density column
    :param style: Map style
    :return: Title, legend, projection, style, class bounds and counts, and density summary
    """
    import mapclassify

    style = style.validated()
    values = np.log10(gdf["density"]) if style.log_scale else gdf["density"]
    classes = min(style.classes, values.nunique())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Numba not installed")
        classifier = getattr(mapclassify, SCHEMES[style.scheme])(values.to_numpy(), k=classes)
    bounds = 10 ** np.asarray(classifier.bins) if style.log_scale else classifier.bins
    return {
        "title": "US Population Density by State",
        "legend_title": "log10(people per sq km)" if style.log_scale else "People per sq km",
        "projection": EQUAL_AREA_CRS,
        "source_note": SOURCE_NOTE,
        "style": style.as_dict(),
        "class_upper_bounds_people_per_sq_km": [round(float(bound), 1) for bound in bounds],
        "states_per_class": [int(count) for count in classifier.counts],
        "units_drawn": int(len(gdf)),
        "includes_dc": bool("DC" in set(gdf.get("STUSPS", []))),
        "density_summary": density_summary(gdf),
    }


class CensusToolkit:
    """
    Bundles the fetch, compute and plot tools so agents can be handed one object.

    Every framework uses the same tools, so the comparison isolates the agent pattern.
    Tests swap in a subclass whose fetch methods return small synthetic data.
    """

    def __init__(self, output_dir: str | Path = "outputs", census_api_key: str | None = None):
        """
        Initialize the toolkit.

        :param output_dir: Folder where maps are saved
        :param census_api_key: Census API key, defaults to $CENSUS_API_KEY
        """
        self.output_dir: Path = Path(output_dir)
        self.census_api_key: str | None = census_api_key

    def fetch_population(self) -> pd.DataFrame:
        """
        Fetch population by state.

        :return: DataFrame with state, name and population
        """
        return fetch_population(self.census_api_key)

    def fetch_boundaries(self) -> gpd.GeoDataFrame:
        """
        Fetch US state boundaries.

        :return: GeoDataFrame of state boundaries
        """
        return fetch_boundaries()

    def compute_density(
        self,
        population: pd.DataFrame,
        boundaries: gpd.GeoDataFrame,
        exclude: tuple[str, ...] | list[str] = NON_CONTIGUOUS,
    ) -> gpd.GeoDataFrame:
        """
        Join population to boundaries and compute density.

        :param population: Population table by state
        :param boundaries: State boundaries
        :param exclude: State postal codes to leave out
        :return: GeoDataFrame with a density column
        """
        return compute_density(population, boundaries, exclude)

    def plot(self, gdf: gpd.GeoDataFrame, filename: str, style: MapStyle | None = None) -> Path:
        """
        Draw a choropleth map and save it in the output folder.

        :param gdf: GeoDataFrame with a density column
        :param filename: File name for the image
        :param style: Map style
        :return: Path of the saved image
        """
        return plot_choropleth(gdf, self.output_dir / filename, style)
