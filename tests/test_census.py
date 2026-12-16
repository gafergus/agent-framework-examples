import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_frameworks import census
from agent_frameworks.census import (
    CensusAPIError,
    MapStyle,
    compute_density,
    density_summary,
    describe_map,
    fetch_boundaries,
    fetch_population,
    load_population_snapshot,
    parse_map_style,
    plot_choropleth,
)

from .conftest import make_boundaries, make_population


def test_snapshot_covers_states_dc_and_puerto_rico():
    """
    Check the bundled population snapshot covers all states, DC and Puerto Rico.
    """
    df = load_population_snapshot()
    assert len(df) == 52
    assert {"11", "72", "06", "56"} <= set(df["state"])  # DC, PR, CA, WY
    assert (df["population"] > 0).all()
    assert 330_000_000 < df["population"].sum() < 340_000_000
    assert "snapshot" in df.attrs["source"]


def test_fetch_population_without_key_uses_snapshot(monkeypatch):
    """
    Check that fetching population without an API key uses the snapshot, not the network.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    """

    def no_network(*args, **kwargs):
        """
        Fail the test if the network is called.

        :param args: Positional arguments of the HTTP call
        :param kwargs: Keyword arguments of the HTTP call
        :raises AssertionError: always
        """
        raise AssertionError("must not call the network without a key")

    monkeypatch.setattr(census.requests, "get", no_network)
    df = fetch_population()
    assert len(df) == 52


def _response(json_body=None, status=200, headers=None, redirect=False):
    """
    Build a fake HTTP response.

    :param json_body: Body returned by json(), or None for a non-JSON body
    :param status: HTTP status code
    :param headers: Response headers
    :param redirect: Whether the response is a redirect
    :return: An object shaped like a requests response
    """

    def json_method():
        """
        Return the JSON body of the fake response.

        :return: The JSON body
        :raises ValueError: when the body is not JSON
        """
        if json_body is None:
            raise ValueError("not json")
        return json_body

    def raise_for_status():
        """
        Raise an error for an HTTP error status.

        :raises RuntimeError: when the status is 400 or above
        """
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")

    return SimpleNamespace(
        json=json_method,
        status_code=status,
        headers=headers or {},
        is_redirect=redirect,
        raise_for_status=raise_for_status,
    )


def test_fetch_population_with_key_parses_api_rows(monkeypatch):
    """
    Check that API rows are parsed into a zero-padded population table.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    """
    seen: dict[str, Any] = {}

    def fake_get(url, params, timeout, allow_redirects):
        """
        Record the request parameters and return a two-state API response.

        :param url: Requested URL
        :param params: Query parameters
        :param timeout: Request timeout
        :param allow_redirects: Whether redirects are followed
        :return: A fake API response
        """
        seen.update(params)
        return _response(
            [
                ["NAME", "B01003_001E", "state"],
                ["Alabama", "5028092", "1"],
                ["Texas", "29243342", "48"],
            ]
        )

    monkeypatch.setattr(census.requests, "get", fake_get)
    df = fetch_population(api_key="abc")
    assert seen["key"] == "abc"
    assert list(df.columns) == ["state", "name", "population"]
    assert df["state"].tolist() == ["01", "48"]  # zero-padded FIPS
    assert df["population"].tolist() == [5028092, 29243342]
    assert "live" in df.attrs["source"]


def test_fetch_population_reads_key_from_environment(monkeypatch):
    """
    Check that the Census API key is read from the environment.

    :param monkeypatch: Pytest fixture to set the environment and patch the HTTP call
    """
    monkeypatch.setenv("CENSUS_API_KEY", "from-env")
    seen: dict[str, Any] = {}

    def fake_get(url, params, timeout, allow_redirects):
        """
        Record the request parameters and return a one-state API response.

        :param url: Requested URL
        :param params: Query parameters
        :param timeout: Request timeout
        :param allow_redirects: Whether redirects are followed
        :return: A fake API response
        """
        seen.update(params)
        return _response([["NAME", "B01003_001E", "state"], ["Ohio", "11780017", "39"]])

    monkeypatch.setattr(census.requests, "get", fake_get)
    fetch_population()
    assert seen["key"] == "from-env"


@pytest.mark.parametrize(
    "response",
    [
        _response(redirect=True),  # the API redirects bad keys to an HTML page
        _response(headers={"x-datawebapi-keyerror": "1"}),
        _response(json_body=None),  # non-JSON body
    ],
)
def test_fetch_population_rejected_key_raises_clear_error(monkeypatch, response):
    """
    Check that a rejected API key raises a CensusAPIError.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    :param response: Fake response the API returns for a bad key
    """
    monkeypatch.setattr(census.requests, "get", lambda *args, **kwargs: response)
    with pytest.raises(CensusAPIError):
        fetch_population(api_key="bad")


SECRET = "s3cr3t-census-key"


@pytest.mark.parametrize(
    "failure",
    [
        census.requests.ConnectionError(f"Max retries exceeded with url: /data?key={SECRET}"),
        census.requests.Timeout(f"Read timed out. url=https://api.census.gov/data?key={SECRET}"),
    ],
)
def test_network_errors_never_expose_the_key(monkeypatch, failure):
    """
    Check that network errors do not show the API key.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    :param failure: Network exception raised by the HTTP call
    """

    def fail(*args, **kwargs):
        """
        Raise the network failure under test.

        :param args: Positional arguments of the HTTP call
        :param kwargs: Keyword arguments of the HTTP call
        :raises Exception: the parametrized network failure
        """
        raise failure

    monkeypatch.setattr(census.requests, "get", fail)
    with pytest.raises(CensusAPIError) as caught:
        fetch_population(api_key=SECRET)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_http_errors_never_expose_the_key(monkeypatch):
    """
    Check that HTTP errors do not show the API key.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    """
    monkeypatch.setattr(census.requests, "get", lambda *args, **kwargs: _response(status=503))
    with pytest.raises(CensusAPIError, match="HTTP 503") as caught:
        fetch_population(api_key=SECRET)
    assert SECRET not in str(caught.value)


def test_fetch_boundaries_reads_zipped_shapefile(monkeypatch, tmp_path):
    """
    Check that boundaries are read from a zipped shapefile with zero-padded FIPS codes.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    :param tmp_path: Temporary directory from pytest
    """
    shp_dir = tmp_path / "shp"
    shp_dir.mkdir()
    gdf = make_boundaries()
    gdf["STATEFP"] = gdf["STATEFP"].str.lstrip("0")  # check zero padding is restored
    gdf.to_file(shp_dir / "states.shp")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in shp_dir.iterdir():
            archive.write(path, path.name)
    payload = buffer.getvalue()

    monkeypatch.setattr(
        census.requests,
        "get",
        lambda url, timeout: SimpleNamespace(content=payload, raise_for_status=lambda: None),
    )
    result = fetch_boundaries("https://example.test/states.zip")
    assert len(result) == len(gdf)
    assert result["STATEFP"].iloc[0] == "01"


def test_fetch_boundaries_without_shapefile_raises(monkeypatch):
    """
    Check that a zip file without a shapefile raises a ValueError.

    :param monkeypatch: Pytest fixture to patch the HTTP call
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "no shapes here")
    monkeypatch.setattr(
        census.requests,
        "get",
        lambda url, timeout: SimpleNamespace(
            content=buffer.getvalue(), raise_for_status=lambda: None
        ),
    )
    with pytest.raises(ValueError, match="No shapefile"):
        fetch_boundaries("https://example.test/empty.zip")


def test_compute_density_uses_land_area_and_drops_non_contiguous():
    """
    Check that density uses land area and drops non-contiguous states.
    """
    gdf = compute_density(make_population(), make_boundaries())
    assert "AK" not in set(gdf["STUSPS"]) and "PR" not in set(gdf["STUSPS"])
    alpha = gdf.set_index("STUSPS").loc["AA"]
    # 9,000,000 people on a 100 km x 100 km square = 900 people per sq km.
    assert alpha["area_sq_km"] == pytest.approx(10_000)
    assert alpha["density"] == pytest.approx(900)


def test_compute_density_without_aland_uses_equal_area_projection():
    """
    Check that density without ALAND uses an equal-area projection.
    """
    boundaries = make_boundaries().drop(columns="ALAND")
    gdf = compute_density(make_population(), boundaries, exclude=())
    assert len(gdf) == len(boundaries)
    assert (gdf["area_sq_km"] > 0).all()
    # Same-size squares at the same latitude get the same area, so density follows population.
    by_code = gdf.set_index("STUSPS")
    assert by_code.loc["AA", "area_sq_km"] == pytest.approx(by_code.loc["PR", "area_sq_km"])


def test_compute_density_custom_exclusions():
    """
    Check that a custom exclusion list replaces the default one.
    """
    gdf = compute_density(make_population(), make_boundaries(), exclude=["AA"])
    assert "AA" not in set(gdf["STUSPS"]) and "AK" in set(gdf["STUSPS"])


def test_compute_density_errors_when_nothing_matches():
    """
    Check that density raises a ValueError when no states match.
    """
    population = make_population().assign(state="99")
    with pytest.raises(ValueError, match="No states matched"):
        compute_density(population, make_boundaries())


def test_density_summary():
    """
    Check the density summary names the densest and sparsest states.
    """
    summary = density_summary(compute_density(make_population(), make_boundaries()))
    assert summary["states"] == 7
    assert summary["densest"] == "Alpha"
    assert summary["sparsest"] == "Golf"
    assert summary["min"] < summary["median"] < summary["max"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "colormap: viridis\nscheme: natural_breaks\nclasses: 7\nlog_scale: yes",
            MapStyle("viridis", "natural_breaks", 7, True),
        ),
        (
            "**Colormap:** `ylorrd`\n**Scheme:** Natural breaks.\n"
            "- classes: 6 classes\nlog_scale: No",
            MapStyle("YlOrRd", "natural_breaks", 6, False),
        ),
        ("Some prose with no style lines at all.", MapStyle()),
        (
            "colormap: rainbow-ish\nscheme: jenks?\nclasses: 40\nlog_scale: maybe",
            MapStyle("YlOrRd", "quantiles", 9, False),
        ),
    ],
)
def test_parse_map_style(text, expected):
    """
    Check that map style text is parsed and invalid values fall back to defaults.

    :param text: Map style text from the model
    :param expected: Expected MapStyle
    """
    assert parse_map_style(text) == expected


def test_map_style_validated_clamps_values():
    """
    Check that validation replaces unknown values and clamps the class count.
    """
    style = MapStyle("not-a-cmap", "bogus", 1, True).validated()
    assert style == MapStyle("YlOrRd", "quantiles", 3, True)


@pytest.mark.parametrize("scheme", list(census.SCHEMES))
@pytest.mark.parametrize("log_scale", [False, True])
def test_plot_choropleth_writes_png(tmp_path, scheme, log_scale):
    """
    Check that the choropleth is written as a PNG for every scheme.

    :param tmp_path: Temporary directory from pytest
    :param scheme: Classification scheme
    :param log_scale: Whether to classify on a log scale
    """
    gdf = compute_density(make_population(), make_boundaries())
    path = plot_choropleth(
        gdf, tmp_path / "nested" / "map.png", MapStyle("Blues", scheme, 5, log_scale)
    )
    assert path.exists()
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_choropleth_caps_classes_at_distinct_values(tmp_path):
    """
    Check that the map renders when there are fewer values than classes.

    :param tmp_path: Temporary directory from pytest
    """
    gdf = compute_density(make_population(), make_boundaries()).head(3)
    path = plot_choropleth(gdf, tmp_path / "small.png", MapStyle(classes=9))
    assert path.exists()


@pytest.mark.parametrize("log_scale", [False, True])
def test_describe_map_reports_what_a_reviewer_can_check(log_scale):
    """
    Check that the map description reports the facts a reviewer can check.

    :param log_scale: Whether to classify on a log scale
    """
    gdf = compute_density(make_population(), make_boundaries())
    style = MapStyle(colormap="viridis", scheme="quantiles", classes=3, log_scale=log_scale)
    facts = describe_map(gdf, style)
    assert facts["units_drawn"] == len(gdf)
    assert facts["style"] == style.as_dict()
    assert sum(facts["states_per_class"]) == len(gdf)
    bounds = facts["class_upper_bounds_people_per_sq_km"]
    assert bounds == sorted(bounds)
    # Bounds are in people per sq km even when classes are cut on a log scale.
    assert bounds[-1] == pytest.approx(gdf["density"].max(), rel=0.01)
    assert facts["source_note"] == census.SOURCE_NOTE
