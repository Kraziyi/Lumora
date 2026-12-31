"""Film measurements sent in by other people's AIs: the file format and what it is worth.

Design: docs/film-data.md. Guide for the AI that measures: film-data/README.md.
"""

from lumora.filmdata.check import check_measurement, derive_grades
from lumora.filmdata.schema import FilmMeasurement, FilmProfile

__all__ = ["FilmMeasurement", "FilmProfile", "check_measurement", "derive_grades"]
