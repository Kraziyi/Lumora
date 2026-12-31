"""The film library: versions of films measured from people's own scans.

Design: docs/film-data.md. Guide for the AI that adds a version: film-data/README.md.
"""

from lumora.filmdata.check import check_version, derive_grades
from lumora.filmdata.schema import FilmVersion

__all__ = ["FilmVersion", "check_version", "derive_grades"]
