"""Unit conversion: length, mass, volume, temperature."""

from __future__ import annotations

import re

from react_agent.tools.base import Tool

_LENGTH_TO_METERS = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
    "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
}

_MASS_TO_KG = {
    "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
    "g": 0.001, "gram": 0.001, "grams": 0.001,
    "lb": 0.45359237, "lbs": 0.45359237, "pound": 0.45359237, "pounds": 0.45359237,
    "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125,
}

_VOLUME_TO_LITERS = {
    "l": 1.0, "liter": 1.0, "liters": 1.0, "litre": 1.0, "litres": 1.0,
    "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001,
    "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784,
    "qt": 0.946352946, "quart": 0.946352946, "quarts": 0.946352946,
}

_TEMPERATURE_UNITS = {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}

_INPUT_RE = re.compile(
    r"^\s*(-?[\d.,]+)\s*([a-zA-Z°]+)\s+(?:to|in|->)\s+([a-zA-Z°]+)\s*$"
)


class UnitConversionError(ValueError):
    pass


class UnitsTool(Tool):
    name = "units"
    description = (
        "Convert a numeric value between units of length, mass, volume, or "
        "temperature. Input format: '<value> <from_unit> to <to_unit>', "
        "e.g. '10 km to miles' or '98.6 fahrenheit to celsius'."
    )

    def _run(self, tool_input: str) -> str:
        value, from_unit, to_unit = _parse_input(tool_input)
        result = _convert(value, from_unit, to_unit)
        return f"{value:g} {from_unit} = {result:g} {to_unit}"


def _parse_input(tool_input: str) -> tuple[float, str, str]:
    match = _INPUT_RE.match(tool_input.strip())
    if not match:
        raise UnitConversionError(
            f"could not parse {tool_input!r}; expected '<value> <unit> to <unit>'"
        )
    raw_value, from_unit, to_unit = match.groups()
    try:
        value = float(raw_value.replace(",", ""))
    except ValueError as exc:
        raise UnitConversionError(f"not a number: {raw_value!r}") from exc
    return value, from_unit.lower(), to_unit.lower()


def _convert(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit in _TEMPERATURE_UNITS or to_unit in _TEMPERATURE_UNITS:
        return _convert_temperature(value, from_unit, to_unit)
    for table in (_LENGTH_TO_METERS, _MASS_TO_KG, _VOLUME_TO_LITERS):
        if from_unit in table and to_unit in table:
            return value * table[from_unit] / table[to_unit]
    raise UnitConversionError(f"unsupported or mismatched units: '{from_unit}' -> '{to_unit}'")


def _convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    def to_celsius(v: float, unit: str) -> float:
        if unit in ("c", "celsius"):
            return v
        if unit in ("f", "fahrenheit"):
            return (v - 32) * 5 / 9
        if unit in ("k", "kelvin"):
            return v - 273.15
        raise UnitConversionError(f"unknown temperature unit: {unit!r}")

    def from_celsius(v: float, unit: str) -> float:
        if unit in ("c", "celsius"):
            return v
        if unit in ("f", "fahrenheit"):
            return v * 9 / 5 + 32
        if unit in ("k", "kelvin"):
            return v + 273.15
        raise UnitConversionError(f"unknown temperature unit: {unit!r}")

    return from_celsius(to_celsius(value, from_unit), to_unit)
