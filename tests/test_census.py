import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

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

# ------------------------------------------------------------------ population


def test_snapshot_covers_states_dc_and_puerto_rico():
    df = load_population_snapshot()
    assert len(df) == 52
    assert {"11", "72", "06", "56"} <= set(df["state"])  # DC, PR, CA, WY
    assert (df["population"] > 0).all()
    assert 330_000_000 < df["population"].sum() < 340_000_000
    assert "snapshot" in df.attrs["source"]


def test_fetch_population_without_key_uses_snapshot(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("must not call the network without a key")

    monkeypatch.setattr(census.requests, "get", no_network)
    df = fetch_population()
    assert len(df) == 52


def _response(json_body=None, status=200, headers=None, redirect=False):
    def json_method():
        if json_body is None:
            raise ValueError("not json")
        return json_body

    def raise_for_status():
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
    seen = {}

    def fake_get(url, params, timeout, allow_redirects):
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
    monkeypatch.setenv("CENSUS_API_KEY", "from-env")
    seen = {}

    def fake_get(url, params, timeout, allow_redirects):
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
    monkeypatch.setattr(census.requests, "get", lambda *a, **k: response)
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
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(census.requests, "get", fail)
    with pytest.raises(CensusAPIError) as caught:
        fetch_population(api_key=SECRET)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_http_errors_never_expose_the_key(monkeypatch):
    monkeypatch.setattr(census.requests, "get", lambda *a, **k: _response(status=503))
    with pytest.raises(CensusAPIError, match="HTTP 503") as caught:
        fetch_population(api_key=SECRET)
    assert SECRET not in str(caught.value)


# ------------------------------------------------------------------ boundaries


def test_fetch_boundaries_reads_zipped_shapefile(monkeypatch, tmp_path):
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


# ------------------------------------------------------------------ density


def test_compute_density_uses_land_area_and_drops_non_contiguous():
    gdf = compute_density(make_population(), make_boundaries())
    assert "AK" not in set(gdf["STUSPS"]) and "PR" not in set(gdf["STUSPS"])
    alpha = gdf.set_index("STUSPS").loc["AA"]
    # 9,000,000 people on a 100 km x 100 km square = 900 people per sq km.
    assert alpha["area_sq_km"] == pytest.approx(10_000)
    assert alpha["density"] == pytest.approx(900)


def test_compute_density_without_aland_uses_equal_area_projection():
    boundaries = make_boundaries().drop(columns="ALAND")
    gdf = compute_density(make_population(), boundaries, exclude=())
    assert len(gdf) == len(boundaries)
    assert (gdf["area_sq_km"] > 0).all()
    # Same-size squares at the same latitude get the same area, so density follows population.
    by_code = gdf.set_index("STUSPS")
    assert by_code.loc["AA", "area_sq_km"] == pytest.approx(by_code.loc["PR", "area_sq_km"])


def test_compute_density_custom_exclusions():
    gdf = compute_density(make_population(), make_boundaries(), exclude=["AA"])
    assert "AA" not in set(gdf["STUSPS"]) and "AK" in set(gdf["STUSPS"])


def test_compute_density_errors_when_nothing_matches():
    population = make_population().assign(state="99")
    with pytest.raises(ValueError, match="No states matched"):
        compute_density(population, make_boundaries())


def test_density_summary():
    summary = density_summary(compute_density(make_population(), make_boundaries()))
    assert summary["states"] == 7
    assert summary["densest"] == "Alpha"
    assert summary["sparsest"] == "Golf"
    assert summary["min"] < summary["median"] < summary["max"]


# ------------------------------------------------------------------ style + map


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
    assert parse_map_style(text) == expected


def test_map_style_validated_clamps_values():
    style = MapStyle("not-a-cmap", "bogus", 1, True).validated()
    assert style == MapStyle("YlOrRd", "quantiles", 3, True)


@pytest.mark.parametrize("scheme", list(census.SCHEMES))
@pytest.mark.parametrize("log_scale", [False, True])
def test_plot_choropleth_writes_png(tmp_path, scheme, log_scale):
    gdf = compute_density(make_population(), make_boundaries())
    path = plot_choropleth(
        gdf, tmp_path / "nested" / "map.png", MapStyle("Blues", scheme, 5, log_scale)
    )
    assert path.exists()
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_choropleth_caps_classes_at_distinct_values(tmp_path):
    gdf = compute_density(make_population(), make_boundaries()).head(3)
    path = plot_choropleth(gdf, tmp_path / "small.png", MapStyle(classes=9))
    assert path.exists()


@pytest.mark.parametrize("log_scale", [False, True])
def test_describe_map_reports_what_a_reviewer_can_check(log_scale):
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
