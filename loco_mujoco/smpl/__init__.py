"""
Retargeting of human motion capture data to robots through the SMPL-H body model.

Contains the names of the SMPL(-H) joints and of predefined AMASS dataset groups (``const``), the SMPL parsers
(``parser``, only available with the optional ``smpl`` dependencies) and the retargeting pipeline
(``retargeting``).
"""

from .const import *

_PARSER_IMPORT_ERROR = None
try:
    from .parser import SMPL_Parser, SMPLH_Parser
except Exception as error:
    # The SMPL constants are available even when the optional parser fails to load.
    _PARSER_IMPORT_ERROR = error
