"""Read config/param_map.yaml: which GRIB field is which of our variables (Phase 2a, step 2).

The extractor asks this module "for HRDPS, which files hold the wind,
what must they contain, and what do we call the result?" instead of
knowing any model's names itself. So supporting a new model's variable
is a config edit, and the extractor has no model-specific `if`s.

Everything is checked when the file is loaded, before any GRIB file is
opened: an unknown unit conversion, a source that models.yaml doesn't
download, a wind entry without both u and v. The store job loads it once
when it starts (ingest/store.py main), so a config mistake stops the job
with a clear message instead of surfacing halfway through a run. The
tests load the real file too, so it's normally caught before deploying.

Look at it by hand:
    python -m ingest.params
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from ingest.models import REPO_ROOT, ModelConfig, load_models

DEFAULT_PARAM_MAP = REPO_ROOT / "config" / "param_map.yaml"

# Unit conversions we know: (unit in the file, unit we store) -> function.
# Units in files are written the way ecCodes writes them ("m s**-1");
# stored units are written plainly ("m/s"). A pair not listed here is
# refused at load time, so a typo can't silently store unconverted numbers.
# Adding a variable in a new unit (say air temperature) means adding one
# line here, once; after that, every model's entry is config only.
CONVERSIONS: dict[tuple[str, str], Callable[[float], float]] = {
    ("m", "m"): lambda x: x,
    ("s", "s"): lambda x: x,
    ("m s**-1", "m/s"): lambda x: x,
    ("Degree true", "degrees"): lambda x: x,  # clockwise from true north
    ("K", "degC"): lambda x: x - 273.15,      # kelvin to Celsius
    # Buoy sources (config/obs_map.yaml, Dec 9): the same units, each
    # source writing them its own way, plus ECCC's km/h.
    ("km/h", "m/s"): lambda x: x / 3.6,       # 36.0 km/h = 10.0 m/s
    ("m s-1", "m/s"): lambda x: x,            # SmartAtlantic (CF style)
    ("m/s", "m/s"): lambda x: x,              # NDBC
    ("°", "degrees"): lambda x: x,            # SWOB
    ("degree", "degrees"): lambda x: x,       # SmartAtlantic
    ("degT", "degrees"): lambda x: x,         # NDBC: degrees from true north
    ("degrees_north", "degrees"): lambda x: x,
    ("degrees_east", "degrees"): lambda x: x,
    ("sec", "s"): lambda x: x,                # NDBC
    ("°C", "degC"): lambda x: x,              # SWOB air and sea temperature
}

# The GRIB keys an entry may require. All are numbers. Limiting them to
# this list catches a misspelt key, which would otherwise be "missing"
# from every file and refuse every run with a confusing message.
GRIB_KEYS = (
    "discipline",
    "parameterCategory",
    "parameterNumber",
    "typeOfFirstFixedSurface",
    "level",
)


class ParamMapError(Exception):
    """config/param_map.yaml says something impossible. The message says what."""


@dataclass(frozen=True)
class Field:
    """One GRIB field we read, and what it must contain."""

    source: str                    # variable name in models.yaml / the filename, e.g. "UGRD"
    grib: tuple[tuple[str, int], ...]  # required (key, value) pairs, e.g. (("discipline", 0), ...)
    unit_in_file: str              # e.g. "m s**-1"

    def mismatches(self, actual: dict[str, int]) -> list[str]:
        """Every required GRIB code the file doesn't match, as readable text.

        actual: the same keys as read from the file. Empty list = all good.
        """
        return [
            f"{key} is {actual.get(key)}, expected {want}"
            for key, want in self.grib
            if actual.get(key) != want
        ]


@dataclass(frozen=True)
class Wind:
    """A u/v pair, stored as wind_speed and wind_direction."""

    u: Field
    v: Field
    check: Field | None  # the model's own direction, as an answer key; None = no check


@dataclass(frozen=True)
class Scalar:
    """A plain field, stored under our name in our unit."""

    name: str    # our variable name, e.g. "wave_height"
    field: Field
    unit: str    # the unit we store, e.g. "m"

    def convert(self, value: float) -> float:
        return CONVERSIONS[(self.field.unit_in_file, self.unit)](value)


@dataclass(frozen=True)
class ModelParams:
    """Everything param_map.yaml says about one model."""

    model: str
    wind: Wind | None
    scalars: tuple[Scalar, ...]

    def fields(self) -> list[Field]:
        """Every field this model's extraction reads."""
        out = [f for f in (self.wind.u, self.wind.v, self.wind.check) if f] if self.wind else []
        return out + [s.field for s in self.scalars]


def load_param_map(
    path: Path = DEFAULT_PARAM_MAP, models: dict[str, ModelConfig] | None = None
) -> dict[str, ModelParams]:
    """Read config/param_map.yaml into {"HRDPS": ModelParams, ...}.

    models: config/models.yaml, to check every `source` is a variable we
    actually download. Read from the default file if not given.
    """
    models = load_models() if models is None else models
    # safe_load: see the note in models.load_models().
    with open(path) as f:
        raw = yaml.safe_load(f)

    out = {}
    for name, entry in raw["models"].items():
        if name not in models:
            raise ParamMapError(f"{name}: not a model in models.yaml")
        downloaded = {v.name for v in models[name].variables}

        def field(spec: dict, where: str) -> Field:
            return _field(spec, f"{name} {where}", downloaded)

        wind = None
        if "wind" in entry:
            w = entry["wind"]
            if "u" not in w or "v" not in w:
                raise ParamMapError(f"{name} wind: needs both u and v")
            wind = Wind(
                u=field(w["u"], "wind u"),
                v=field(w["v"], "wind v"),
                check=field(w["check"], "wind check") if "check" in w else None,
            )
            # Wind is always stored as m/s and degrees, so its file units
            # must be ones we know how to read as such.
            for f in (wind.u, wind.v):
                _known(f.unit_in_file, "m/s", f"{name} wind {f.source}")
            if wind.check:
                _known(wind.check.unit_in_file, "degrees", f"{name} wind check {wind.check.source}")

        scalars = []
        for our_name, spec in (entry.get("scalars") or {}).items():
            s = Scalar(name=our_name, field=field(spec, our_name), unit=spec.get("unit", ""))
            _known(s.field.unit_in_file, s.unit, f"{name} {our_name}")
            scalars.append(s)

        if wind is None and not scalars:
            raise ParamMapError(f"{name}: no wind and no scalars, nothing to extract")
        out[name] = ModelParams(model=name, wind=wind, scalars=tuple(scalars))
    return out


def _field(spec: dict, where: str, downloaded: set[str]) -> Field:
    """Build a Field from its YAML entry, refusing anything we can't check."""
    for key in ("source", "grib", "unit_in_file"):
        if key not in spec:
            raise ParamMapError(f"{where}: missing '{key}'")
    if spec["source"] not in downloaded:
        raise ParamMapError(
            f"{where}: source {spec['source']} isn't in models.yaml's variables, so it's never downloaded"
        )
    unknown = set(spec["grib"]) - set(GRIB_KEYS)
    if unknown:
        raise ParamMapError(f"{where}: unknown GRIB key(s) {sorted(unknown)}; allowed: {GRIB_KEYS}")
    for key, value in spec["grib"].items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise ParamMapError(f"{where}: GRIB code {key} must be a whole number, got {value!r}")
    # Fixed key order, so two Fields from the same YAML compare equal.
    grib = tuple((k, spec["grib"][k]) for k in GRIB_KEYS if k in spec["grib"])
    return Field(source=spec["source"], grib=grib, unit_in_file=spec["unit_in_file"])


def _known(unit_in_file: str, unit: str, where: str) -> None:
    if (unit_in_file, unit) not in CONVERSIONS:
        raise ParamMapError(
            f"{where}: no known conversion from {unit_in_file!r} to {unit!r} "
            f"(add one to CONVERSIONS in ingest/params.py)"
        )


def main() -> None:
    """Print the table as the extractor will see it."""
    for p in load_param_map().values():
        print(p.model)
        if p.wind:
            check = p.wind.check.source if p.wind.check else "none"
            print(f"  wind_speed, wind_direction  <- {p.wind.u.source} + {p.wind.v.source}  (direction check: {check})")
        for s in p.scalars:
            codes = ", ".join(f"{k}={v}" for k, v in s.field.grib)
            print(f"  {s.name} ({s.unit})  <- {s.field.source} [{codes}] in {s.field.unit_in_file}")


# Runs main() only when started as a program, not when imported.
if __name__ == "__main__":
    main()
